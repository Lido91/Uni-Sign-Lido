"""Unified bidirectional model whose SLG side writes DISCRETE pose tokens with the mT5 itself (12-07; user: "可以不使用
diffusion 转而使用tokenizer", "你去看一下madis或者soke本机上面的，应该有tokenzier的仓库", "实现").

SLT:  unchanged and frozen (pose encoder -> mT5 encoder -> mT5 decoder -> text).
SLG:  [T2P prompt + caption] -> the SAME mT5 encoder -> the mT5 decoder, run autoregressively over pose-token steps
      -> three heads (body 96, left hand 192, right hand 192 codes; the body head also has an end-of-sequence class)
      -> SOKE's frozen 2D-pose VQ decoders (pose_tokenizer.PoseTokenizer) -> pose, 4 frames per step.
      A step's input embedding is the sum of the three part embeddings of the previous step (step 0: a learned start
      vector), as SOKE's multi-head mBART / MaDiS's parallel streams. No diffusion, no KL-VAE latent.

What trains (everything else, the 16.26 SLT included, is frozen and runs bit for bit as before):
  * `tok.emb`, `tok.bos`, `tok.heads`: the pose-token vocabulary;
  * `gen_lora` (--gen_lora_rank > 0): LoRA on the q / v projections of the mT5 encoder self-attention and of the
    decoder self- and cross-attention, switched on ONLY inside the generation path (forward hooks; same mechanism as
    models_unified_moma.GenLoRA of 12-03);
  * --tok_decoder copy: instead of LoRA on the shared decoder, a trainable COPY of the mT5 decoder (`tok.decoder`,
    starts from the SLT decoder). The encoder stays shared; the two directions then share the encoder only.

Not in this version: the face (dims 102:138 have no tokenizer; generated face = native zeros), retrieval (RAG bank
clips would have to be tokenized first), classifier-free guidance, legibility, RL. `generate_tokens(..., temperature,
return_logp=True)` already returns exact sequence log-probabilities, which is what a GRPO / SCST step needs.

Length: the evaluation protocol of every generator here gives the GT frame count (MoMADiff protocol), so
generate_pose writes exactly frame_len // 4 steps and never emits the end class; with frame_lens=None the model
stops at its own end-of-sequence prediction.
"""
import contextlib
import copy

import torch
import torch.nn.functional as F
from torch import nn

from models_unified_rag import Uni_Sign_Unified_RAG
from models_unified import POSE2D_PART_ORDER
from pose_tokenizer import DEFAULT_PATH, PARTS, TOKEN_DIMS, UNIT, PoseTokenizer

TOK_PREFIXES = ("tok.", "gen_lora.")
MAX_TOKEN_STEPS = 100           # 400 frames


class PathLoRA(nn.Module):
    """LoRA on a list of nn.Linear layers that is active only inside `active()` (forward hooks; the wrapped weights
    and their state-dict keys are untouched, B starts at zero)."""

    def __init__(self, linears, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        self.on, self.scale = False, alpha / rank
        self.drop = nn.Dropout(dropout)
        self.A, self.B = nn.ParameterList(), nn.ParameterList()
        self._hooks = []
        for k, lin in enumerate(linears):
            a = nn.Parameter(torch.empty(rank, lin.in_features))
            nn.init.kaiming_uniform_(a, a=5 ** 0.5)
            self.A.append(a)
            self.B.append(nn.Parameter(torch.zeros(lin.out_features, rank)))
            self._hooks.append(lin.register_forward_hook(self._make(k)))

    def _make(self, k):
        def hook(module, inputs, output):
            if not self.on:
                return None
            x = self.drop(inputs[0])
            return output + F.linear(F.linear(x, self.A[k].to(x.dtype)), self.B[k].to(x.dtype)) * self.scale
        return hook

    @contextlib.contextmanager
    def active(self):
        self.on = True
        try:
            yield
        finally:
            self.on = False


def _qv(stack, cross):
    out = []
    for block in stack.block:
        atts = [block.layer[0].SelfAttention] + ([block.layer[1].EncDecAttention] if cross else [])
        for att in atts:
            out += [att.q, att.v]
    return out


class PoseTokenHead(nn.Module):
    def __init__(self, hidden, sizes, emb_std):
        super().__init__()
        self.sizes = tuple(sizes)
        self.emb = nn.ModuleList(nn.Embedding(k, hidden) for k in sizes)
        self.bos = nn.Parameter(torch.zeros(hidden))
        # part 0 (body) has one extra class: end of sequence
        self.heads = nn.ModuleList(nn.Linear(hidden, k + (1 if p == 0 else 0)) for p, k in enumerate(sizes))
        for e in self.emb:                      # the sum of the parts has the scale of an mT5 word embedding
            nn.init.normal_(e.weight, std=emb_std / len(sizes) ** 0.5)
        nn.init.normal_(self.bos, std=emb_std)
        for h in self.heads:
            nn.init.normal_(h.weight, std=0.02)
            nn.init.zeros_(h.bias)
        self.decoder = None                     # --tok_decoder copy

    def embed(self, tokens):                    # [B, L, P] -> [B, L, hidden]
        return sum(e(tokens[..., p]) for p, e in enumerate(self.emb))


class Uni_Sign_Unified_Tok(Uni_Sign_Unified_RAG):
    def __init__(self, args):
        super().__init__(args)
        self._init_tok(args)

    def _init_tok(self, args):
        hidden = self.get_llm_hidden_size()
        # not a submodule: the frozen tokenizer (56 M) is never saved in a checkpoint nor seen by the optimizer
        object.__setattr__(self, "pose_tok", PoseTokenizer(getattr(args, "tok_path", "") or DEFAULT_PATH))
        self.tok = PoseTokenHead(hidden, self.pose_tok.sizes, float(self.mt5_model.shared.weight.std()))
        self.tok_decoder_mode = getattr(args, "tok_decoder", "lora")
        assert self.tok_decoder_mode in ("lora", "copy")
        if self.tok_decoder_mode == "copy":
            shared, self.mt5_model.decoder.embed_tokens = self.mt5_model.decoder.embed_tokens, None
            self.tok.decoder = copy.deepcopy(self.mt5_model.decoder)    # without the 192 M word-embedding table:
            self.mt5_model.decoder.embed_tokens = shared                # the copy only ever gets inputs_embeds
        rank = int(getattr(args, "gen_lora_rank", 0))
        self.gen_lora = None
        if rank > 0:
            linears = _qv(self.mt5_model.encoder, cross=False)
            if self.tok_decoder_mode == "lora":
                linears += _qv(self.mt5_model.decoder, cross=True)
            self.gen_lora = PathLoRA(linears, rank, 2 * rank, 0.05)
        self.tok_temperature = float(getattr(args, "tok_temperature", 0.0))        # generate_pose: 0 = greedy
        self.tok_top_k = int(getattr(args, "tok_top_k", 0))

    # ------------------------------------------------------------------ helpers
    def _tokenizer(self, device):
        if self.pose_tok.vq["body"].quantizer.codebook.device != device:
            self.pose_tok.to(device)
        return self.pose_tok

    def sync_decoder_copy(self):
        """--tok_decoder copy: (re)start the generation decoder from the current mT5 decoder (after --slt_init)."""
        if self.tok.decoder is not None:
            self.tok.decoder.load_state_dict({k: v for k, v in self.mt5_model.decoder.state_dict().items()
                                              if not k.startswith("embed_tokens.")})

    def _lora(self):
        return self.gen_lora.active() if self.gen_lora is not None else contextlib.nullcontext()

    def _decoder(self):
        return self.tok.decoder if self.tok.decoder is not None else self.mt5_model.decoder

    def gt_tokens(self, src_input):
        """Ground-truth pose tokens of the batch: tokens [B, L, 3], token lengths [B]."""
        device = self.motion_mean.device
        motion = torch.cat([src_input[part][..., :2].flatten(2) for part in POSE2D_PART_ORDER], -1).to(
            device=device, dtype=torch.float32)                         # [B, T, 138] native coordinates
        frame_lens = src_input["src_length_batch"].to(device=device, dtype=torch.long).clamp(
            min=1, max=motion.shape[1])
        return self._tokenizer(device).encode(motion[..., :TOKEN_DIMS], frame_lens)

    def _encode_text(self, sentences, device):
        text_embeds, text_mask = self._embed_t2p_text(sentences, device)
        with self._lora():
            enc = self.mt5_model.encoder(inputs_embeds=text_embeds, attention_mask=text_mask).last_hidden_state
        return enc, text_mask

    # ------------------------------------------------------------------ training
    def forward_t2p(self, src_input, tgt_input):
        device = self.motion_mean.device
        tokens, lens = self.gt_tokens(src_input)
        if tokens.shape[1] > MAX_TOKEN_STEPS:
            tokens, lens = tokens[:, :MAX_TOKEN_STEPS], lens.clamp(max=MAX_TOKEN_STEPS)
        B, L, P = tokens.shape
        steps = torch.arange(L + 1, device=device)[None]
        valid = steps < lens[:, None]                                   # [B, L + 1] real token steps
        at_end = steps == lens[:, None]                                 # the end-of-sequence step

        enc, text_mask = self._encode_text(tgt_input["gt_sentence"], device)
        dtype = enc.dtype
        dec_in = torch.cat([self.tok.bos.to(dtype).expand(B, 1, -1), self.tok.embed(tokens).to(dtype)], 1)
        with self._lora():
            h = self._decoder()(inputs_embeds=dec_in, attention_mask=(valid | at_end).long(),
                                encoder_hidden_states=enc, encoder_attention_mask=text_mask).last_hidden_state
        h = h.float()

        pad = torch.zeros(B, 1, dtype=torch.long, device=device)
        terms, loss = {}, 0.0
        for p, (name, *_rest) in enumerate(PARTS):
            target = torch.cat([tokens[..., p], pad], 1)
            keep = valid
            if p == 0:                                                  # body: + the end class at step `len`
                target = torch.where(at_end, torch.full_like(target, self.tok.sizes[0]), target)
                keep = valid | at_end
            logits = self.tok.heads[p](h)
            ce = F.cross_entropy(logits[keep], target[keep])
            loss = loss + ce / P
            with torch.no_grad():
                terms[f"t2p_ce_{name}"] = ce.detach()
                terms[f"t2p_acc_{name}"] = (logits[valid].argmax(-1) == target[valid]).float().mean()
        self.last_terms = terms
        return {"loss": loss, **terms}

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate_tokens(self, sentences, token_lens=None, temperature=0.0, top_k=0, return_logp=False,
                        max_steps=MAX_TOKEN_STEPS):
        """Autoregressive pose tokens. token_lens given: exactly that many steps per sample (the end class is never
        chosen). None: until the body head predicts the end class. temperature 0 = greedy.
        Returns tokens [B, L, 3], token lengths [B] (and the summed log-probability of each sequence)."""
        device = self.motion_mean.device
        enc, text_mask = self._encode_text(sentences, device)
        B, dtype = enc.shape[0], enc.dtype
        if token_lens is not None:
            token_lens = token_lens.to(device=device, dtype=torch.long).clamp(min=1, max=max_steps)
            max_steps = int(token_lens.max())
        decoder = self._decoder()
        x = self.tok.bos.to(dtype).expand(B, 1, -1)
        out = torch.zeros(B, max_steps, len(PARTS), dtype=torch.long, device=device)
        logp = torch.zeros(B, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        lens = torch.full((B,), max_steps, dtype=torch.long, device=device)
        past = None
        for t in range(max_steps):
            with self._lora():
                step = decoder(inputs_embeds=x, encoder_hidden_states=enc, encoder_attention_mask=text_mask,
                               past_key_values=past, use_cache=True)
            past, h = step.past_key_values, step.last_hidden_state[:, -1].float()
            picks = []
            for p in range(len(PARTS)):
                logits = self.tok.heads[p](h)
                if p == 0:
                    if token_lens is not None or t == 0:
                        logits[:, -1] = float("-inf")                   # fixed length (or step 0): no end class
                if temperature > 0:
                    logits = logits / temperature
                    if top_k > 0:
                        kth = logits.topk(min(top_k, logits.shape[-1]), -1).values[:, -1:]
                        logits = logits.masked_fill(logits < kth, float("-inf"))
                    pick = torch.multinomial(logits.softmax(-1), 1)[:, 0]
                else:
                    pick = logits.argmax(-1)
                if token_lens is not None:
                    live = t < token_lens
                else:                                                   # a hand pick at the end step is not part
                    live = ~done if p == 0 else ~done & (picks[0] != self.tok.sizes[0])     # of the sequence
                if return_logp:
                    logp = logp + logits.log_softmax(-1).gather(1, pick[:, None])[:, 0] * live
                picks.append(pick)
            if token_lens is None:
                ended = (picks[0] == self.tok.sizes[0]) & ~done
                lens = torch.where(ended, torch.full_like(lens, t), lens)
                done = done | ended
                if done.all():
                    break
            tok_t = torch.stack([pk.clamp(max=self.tok.sizes[p] - 1) for p, pk in enumerate(picks)], -1)
            out[:, t] = tok_t
            x = self.tok.embed(tok_t[:, None]).to(dtype)
        if token_lens is not None:
            lens = token_lens
        out = out[:, :int(lens.max())] * (torch.arange(int(lens.max()), device=device)[None] < lens[:, None]
                                          ).unsqueeze(-1)
        return (out, lens, logp) if return_logp else (out, lens)

    @torch.no_grad()
    def tokens_to_parts(self, tokens, token_lens, clip_coordinates=True):
        """Decoded pose as the part dict the SLT side / the judge read. The face has no tokens: native zeros."""
        device = tokens.device
        motion = self._tokenizer(device).decode(tokens, token_lens)             # [B, T, 102] native
        face = motion.new_zeros(*motion.shape[:2], self.motion_mean.numel() - TOKEN_DIMS)
        parts = self.motion_to_parts(torch.cat([motion, face], -1).to(self.motion_mean.dtype),
                                     clip_coordinates=clip_coordinates)
        return parts, token_lens * UNIT

    @torch.no_grad()
    def generate_pose(self, sentences, frame_lens, timesteps=9, cond_scale=3.0, clip_coordinates=True, names=None):
        """Same call as the other unified generators (timesteps / cond_scale / names are unused here)."""
        was_training = self.training
        self.eval()
        token_lens = None
        if frame_lens is not None:
            token_lens = torch.div(frame_lens.to(self.motion_mean.device).long(), UNIT, rounding_mode="floor")
        tokens, lens = self.generate_tokens(sentences, token_lens, self.tok_temperature, self.tok_top_k)
        out = self.tokens_to_parts(tokens, lens.clamp(min=1), clip_coordinates)
        if was_training:
            self.train()
        return out


def tok_class(pose_encoder="stgcn"):
    if pose_encoder == "stgcn":
        return Uni_Sign_Unified_Tok
    from models_unified_shubert import SHuBERTPoseMixin

    class Uni_Sign_Unified_SHuBERT_Tok(SHuBERTPoseMixin, Uni_Sign_Unified_Tok):
        def __init__(self, args):
            super().__init__(args)
            self._init_shubert()

    return Uni_Sign_Unified_SHuBERT_Tok
