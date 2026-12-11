"""Unified bidirectional model whose SLG head is MoMADiff's generator (doc/signrag_progress.md 11-22; user:
"我认为生成头太弱了现在", "双向模型的头应该换成MoMadiff的头").

Why: every unified generator that used the shared mT5 encoder as the generation backbone (RAG or not, ST-GCN or
SHuBERT, with or without REPA / legibility) back-translates at How2Sign B-4 0.2-1.3, while MoMADiff's dedicated
generators reach 2.2 (`RAGs`, and `T5RAGs` with token-level T5 text at epoch 20). Their diffusion head is the same
LDM; the difference is the backbone below it.

SLT:  unchanged (pose encoder -> shared mT5 encoder + decoder).
SLG:  [T2P prompt + caption] -> the SHARED mT5 encoder -> token-level text features (768-D)
      -> MoMADiffHead = MoMADiff RagMaskLatentTransformer (models/mask_transformer/rag_latent_transformer.py, the
         T5 token-level branch): a 16-layer, 512-D, 8-head, ff 1024, dropout 0.2 post-norm transformer over
             [cond_emb(text tokens)] [retrieved word-clip latents] [latent slots (mask_emb where masked)]
         -> OutputProcess_Bert -> one 512-D condition vector per latent step
      -> the per-token LDM diffusion head (unchanged; identical to MoMADiff's) -> frozen KL-VAE decoder.
      The mT5 encoder no longer sees the latent slots or the retrieved clips: the two directions share the mT5
      encoder (text features for SLG, pose understanding for SLT) and the word embeddings.

Faithful to MoMADiff so that its weights load as they are:
  * parameter names and registration order equal `t2m_transformer` of a MoMADiff checkpoint (so an EMA file, which
    is a bare list in parameters_wo_clip() + diff_model.parameters() order, maps by position);
  * masking happens in latent space (mask_emb / pad_emb are 512-D latents, before input_process);
  * a retrieved token = input_process(latent) + type + word-index embedding + sinusoid of its target time
    + retr_word_proj(CLIP feature of its word) (RAGs --retr_time_align 1);
  * CFG: the unconditional pass feeds ZERO text features (MoMADiff mask_cond) and keeps the retrieval;
  * MoMADiff trains on RAW posterior latents: run without --latent_mean_path / --latent_std_path when starting from
    its weights;
  * EMA (decay 0.999 per optimizer step) of head + diffusion head; evaluation uses the EMA copy (`ema_scope`).
Not ported: the own-clip curriculum of RagBank (--rag_own_prob) and the CLIP sentence-token branch.

--gen_rag_mode keyframe (11-24; user: "我希望这个双向的生成头和momadiff的生成头一模一样", "我想的rag是把关键帧变成提示",
and chose "训练时就把检索到的关键帧写进输入，目标仍是真实 pose"):
  * the head is the ORIGINAL MoMADiff transformer, T5-token branch: no retrieval prefix, no type / unit / word
    embeddings (they stay in the module, frozen and unused), no copy loss;
  * retrieval enters the way MoMADiff takes keyframes (generate_wcond: latents written into the motion sequence): of
    every retrieved word clip, --rag_key_tokens latent tokens (1 = the middle one; a token = 4 frames) are written
    into the sequence at their target time (the clips stitched in word order and scaled to the length, as RAGs);
  * unlike MoMADiff's keyframes (the sample's own GT, kept fixed) these come from another signer, so they are HINTS:
    a hinted position that is masked shows the retrieved latent instead of mask_emb, its target is the GT latent,
    and at inference it is regenerated like every other position (it shows the hint until its MAR round);
  * training step = MoMADiff's: mask count from the padded length, loss = x0-MSE summed over the 512 dims, masked
    positions only, mean over ALL B x L positions; raw latents; no full-mask boost unless --rag_full_mask_prob > 0.
  * legibility (--legib_weight > 0, user 11-24: "我们得加上legibility loss"): as in the other unified generators
    (Uni_Sign_Unified_RAG._legib_loss): for up to --legib_max sentences a fully masked sequence WITH its hints is
    generated in --legib_steps DDIM steps, decoded, and read by the frozen SLT side (LegibSelfReader); the
    reference's cross-entropy is added to the loss and reaches only the head + diffusion head.

--reca_prob P (12-08; user: "我想使用SLT的部分来提高SLG", "你都给我试试"; RecA, arXiv 2509.07295): in training, a row
with probability P is conditioned on the model's OWN frozen SLT reading of the ground-truth pose instead of the
caption: [translate prompt][pose encoder(GT pose)] -> shared mT5 encoder -> the states at the pose positions,
averaged into --reca_tokens equal time segments (so the latents cannot be copied frame by frame) -> the head's
text-token positions (same `cond_emb`). Target, masking, retrieval prefix, copy loss and text dropout are unchanged;
no new parameter; no gradient into the SLT side; inference is unchanged (caption only). The legibility pass is
never RecA-conditioned.
"""
import contextlib
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mask_generation import cosine_schedule, lengths_to_mask, uniform
from models_unified import Uni_Sign_Unified
from models_unified_rag import MAX_UNITS, Uni_Sign_Unified_RAG
from vae_decoder import posterior_sample
from vae_encoder import DOWNSAMPLE_FACTOR, LATENT_DIM

MOMA_PREFIXES = ("moma.", "moma_ema.", "diff_head_ema.", "gen_lora.")


class _InputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()
        self.poseEmbedding = nn.Linear(input_feats, latent_dim)

    def forward(self, x):                       # (b, n, c) -> (n, b, d)
        return self.poseEmbedding(x.permute(1, 0, 2))


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0).transpose(0, 1))     # (max_len, 1, d)

    def forward(self, x):
        return self.dropout(x + self.pe[:x.shape[0]])


class _OutputProcess(nn.Module):
    def __init__(self, out_feats, latent_dim):
        super().__init__()
        self.dense = nn.Linear(latent_dim, latent_dim)
        self.LayerNorm = nn.LayerNorm(latent_dim, eps=1e-12)
        self.poseFinal = nn.Linear(latent_dim, out_feats)

    def forward(self, h):                       # (n, b, d) -> (b, n, out)
        return self.poseFinal(self.LayerNorm(F.gelu(self.dense(h)))).permute(1, 0, 2)


class GenLoRA(nn.Module):
    """LoRA on the mT5 encoder's self-attention q / v projections that is active ONLY while the caption is encoded
    for generation (user 12-03: LoRA on the generation path, "你试试吧"). The mT5 weights and their state-dict keys
    are untouched: the adapters live here and are added by forward hooks when `on` is True, so every SLT call (the
    translation itself, the legibility reader) runs the original frozen model bit for bit. B starts at zero: the
    text features start exactly as without LoRA. (LlamaFusion / X-Fusion freeze the understanding path and train
    generation-only modules; Hydra uses one LoRA as the mode switch.)"""

    def __init__(self, encoder, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        self.on, self.scale = False, alpha / rank
        self.drop = nn.Dropout(dropout)
        self.A, self.B = nn.ParameterList(), nn.ParameterList()
        self._hooks = []
        for block in encoder.block:
            att = block.layer[0].SelfAttention
            for lin in (att.q, att.v):
                k = len(self.A)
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


class _AncestralSampler:
    """MoMADiff's generate() samples every token with p_sample_loop on the 100-step respaced process (ancestral,
    fixed small variance); Uni_Sign_Unified.generate_pose calls ddim_sample_loop(eta=0). --gen_sampler ancestral
    puts this in front of the evaluation diffusion while generating."""

    def __init__(self, diffusion):
        self.diffusion = diffusion

    def ddim_sample_loop(self, model, shape, clip_denoised=False, model_kwargs=None, progress=False, eta=0.0):
        return self.diffusion.p_sample_loop(model, shape, clip_denoised=clip_denoised, model_kwargs=model_kwargs,
                                            progress=progress)


class MoMADiffHead(nn.Module):
    """Registration order = MoMADiff RagMaskLatentTransformer.parameters_wo_clip(): mask_emb, pad_emb,
    retr_type_emb, input_process, seqTransEncoder, cond_emb, output_process, retr_unit_emb, retr_word_proj."""

    def __init__(self, text_dim, word_dim=512, code_dim=LATENT_DIM, latent_dim=512, ff_size=1024, num_layers=16,
                 num_heads=8, dropout=0.2):
        super().__init__()
        self.mask_emb = nn.Parameter(torch.randn(code_dim))
        self.pad_emb = nn.Parameter(torch.zeros(code_dim), requires_grad=False)       # pad_embedding_type zero
        self.retr_type_emb = nn.Parameter(torch.zeros(latent_dim))
        self.input_process = _InputProcess(code_dim, latent_dim)
        self.position_enc = _PositionalEncoding(latent_dim, dropout)
        layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=num_heads, dim_feedforward=ff_size,
                                           dropout=dropout, activation="gelu")
        self.seqTransEncoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.cond_emb = nn.Linear(text_dim, latent_dim)
        self.output_process = _OutputProcess(code_dim, latent_dim)
        self.retr_unit_emb = nn.Embedding(MAX_UNITS, latent_dim)
        self.retr_word_proj = nn.Linear(word_dim, latent_dim)
        for m in self.modules():                                                      # MoMADiff __init_weights
            if isinstance(m, (nn.Linear, nn.Embedding)):
                m.weight.data.normal_(mean=0.0, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    m.bias.data.zero_()
        nn.init.zeros_(self.retr_word_proj.weight)

    def forward(self, latents, masked, non_pad, text_feats, text_pad, retr=None, retr_valid=None, target_time=None,
                word_feats=None):
        """latents (b, n, 512); masked / non_pad bool (b, n); text_feats (b, L, text_dim), text_pad bool (b, L)
        True = padding; retr dict (lat, seg, word), retr_valid bool (b, R), target_time long (b, R);
        word_feats (b, R, word_dim). Returns the per-step condition (b, n, 512)."""
        x = torch.where(non_pad.unsqueeze(-1), latents, self.pad_emb.to(latents.dtype))
        x = torch.where(masked.unsqueeze(-1), self.mask_emb.to(latents.dtype), x)
        x = self.position_enc(self.input_process(x))                                  # (n, b, d)
        c = self.cond_emb(text_feats).permute(1, 0, 2)                                # (L, b, d)
        parts, pads = [c], [text_pad]
        if retr is not None:
            r = self.input_process(retr["lat"].to(x.dtype))                           # (R, b, d)
            tag = (self.retr_type_emb + self.retr_unit_emb(retr["seg"])
                   + self.position_enc.pe[target_time, 0] + self.retr_word_proj(word_feats))
            parts.append(r + tag.permute(1, 0, 2))
            pads.append(~retr_valid)
        prefix = sum(p.shape[0] for p in parts)
        out = self.seqTransEncoder(torch.cat(parts + [x], dim=0),
                                   src_key_padding_mask=torch.cat(pads + [~non_pad], dim=1))[prefix:]
        return self.output_process(out)


def load_momadiff_weights(head, diff_head, path, load_cond_emb=False):
    """MoMADiff checkpoint -> (head, diff_head). `path` is either latest.tar-style (named 't2m_transformer' /
    'diff_model' state dicts) or an EMA file (torch_ema state: 'shadow_params' = a list in
    parameters_wo_clip() + diff_model.parameters() order). cond_emb is skipped unless asked for: MoMADiff's text
    features (CLIP sentence vector, or flan-T5 tokens) are not this model's mT5 features."""
    ck = torch.load(path, map_location="cpu")
    targets = [("moma." + n, p) for n, p in head.named_parameters()] + \
              [("diff_head." + n, p) for n, p in diff_head.named_parameters()]
    if "shadow_params" in ck:
        src = ck["shadow_params"]
        assert len(src) == len(targets), f"EMA list has {len(src)} tensors, the port has {len(targets)}"
        pairs = [(n, p, s) for (n, p), s in zip(targets, src)]
    else:
        named = {"moma." + k: v for k, v in ck["t2m_transformer"].items()}
        named.update({"diff_head." + k: v for k, v in ck["diff_model"].items()})
        pairs = [(n, p, named[n]) for n, p in targets]
    loaded, skipped = 0, []
    with torch.no_grad():
        for n, p, s in pairs:
            if n.startswith("moma.cond_emb.") and (not load_cond_emb or p.shape != s.shape):
                skipped.append(n)
                continue
            assert p.shape == s.shape, f"{n}: port {tuple(p.shape)} vs checkpoint {tuple(s.shape)}"
            p.copy_(s.to(p.dtype))
            loaded += 1
    print(f"[MoMA] loaded {loaded} tensors from {path}; left at init: {skipped}")


class Uni_Sign_Unified_MoMA(Uni_Sign_Unified_RAG):
    def __init__(self, args):
        super().__init__(args)
        self._init_moma(args)

    # ------------------------------------------------------------------ setup
    def _init_moma(self, args):
        assert self.repa_weight == 0, "REPA aligned the mT5 slot states; the MoMADiff head has no slots in mT5"
        self.moma_text = getattr(args, "moma_text_encoder", "mt5")          # 'flan-t5-base': port-validation only
        self.gen_rag_mode = getattr(args, "gen_rag_mode", "prefix")                 # 'keyframe': see the module docstring
        self.key_tokens = int(getattr(args, "rag_key_tokens", 1))
        assert self.gen_rag_mode in ("prefix", "keyframe") and self.key_tokens >= 1
        self.gen_sampler = getattr(args, "gen_sampler", "ddim")             # 'ancestral' = MoMADiff's sampler
        assert self.gen_sampler in ("ddim", "ancestral")
        if self.moma_text == "mt5":
            text_dim = self.get_llm_hidden_size()
        else:
            from transformers import AutoTokenizer, T5EncoderModel
            name = {"flan-t5-base": "google/flan-t5-base"}[self.moma_text]
            self._ext_tok = AutoTokenizer.from_pretrained(name)
            ext = T5EncoderModel.from_pretrained(name).eval().requires_grad_(False)
            object.__setattr__(self, "_ext_t5", ext)                       # not a submodule: never saved / trained
            text_dim = ext.config.d_model
        word_feats = torch.zeros(1, 512)
        bank_dir = getattr(args, "rag_bank_dir", "")
        if bank_dir:
            word_feats = torch.from_numpy(np.load(f"{bank_dir}/word_feats.npy")).float()   # [vocab, 512] CLIP
        self.register_buffer("moma_word_feats", word_feats, persistent=False)
        self.moma = MoMADiffHead(text_dim, word_dim=word_feats.shape[1],
                                 dropout=float(getattr(args, "gen_head_dropout", 0.2)))
        # 'upstream' = MoMADiff's own AdaLayerNorm formula in the diffusion head (diffusion_head.DiTAdaLayerNorm);
        # this repo's port had changed it, so MoMADiff weights did not run correctly (11-24 port validation: B-4
        # 1.15 instead of 2.25). The EMA copy below is deep-copied after the flag is set.
        self.diff_adaln = getattr(args, "diff_adaln", "fixed")
        assert self.diff_adaln in ("fixed", "upstream")
        for mod in self.diff_head.modules():
            if hasattr(mod, "upstream"):
                mod.upstream = self.diff_adaln == "upstream"
        # EMA copies (frozen; kept in eval mode by the entrypoint's stage freezing); made by sync_ema()
        self.moma_ema = copy.deepcopy(self.moma).requires_grad_(False)
        self.diff_head_ema = copy.deepcopy(self.diff_head).requires_grad_(False)
        accum = max(1, int(getattr(args, "gradient_accumulation_steps", 1)))
        # the EMA is advanced once per training forward (= micro-batch); parameters move once per `accum` forwards
        self.ema_decay = float(getattr(args, "gen_ema_decay", 0.999)) ** (1.0 / accum)
        self._text_cache = (None, None)
        self._true_text_mask = None
        self.reca_prob = float(getattr(args, "reca_prob", 0.0))            # see the module docstring
        self.reca_tokens = int(getattr(args, "reca_tokens", 8))
        assert 0.0 <= self.reca_prob <= 1.0 and self.reca_tokens >= 1
        self._reca = None
        rank = int(getattr(args, "gen_lora_rank", 0))
        self.gen_lora = None
        if rank > 0:
            assert self.moma_text == "mt5"
            self.gen_lora = GenLoRA(self.mt5_model.encoder, rank, 2 * rank, 0.05)

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        if self.moma_text != "mt5":
            self._ext_t5.to(self.motion_mean.device)
        return out

    def cuda(self, *args, **kwargs):
        out = super().cuda(*args, **kwargs)
        if self.moma_text != "mt5":
            self._ext_t5.to(self.motion_mean.device)
        return out

    # ------------------------------------------- cached ground-truth latents
    def gt_moments(self, src_input):
        """The frozen encoder's posterior moments of the batch, one [tokens, 1024] tensor per sample: the same
        grouping by exact length as Uni_Sign_Unified.encode_gt_latents (build_latent_cache.py stores these)."""
        motion = self.parts_to_motion(src_input)
        frame_lengths = src_input["src_length_batch"].to(device=motion.device, dtype=torch.long).clamp(
            min=1, max=motion.shape[1])
        unit = DOWNSAMPLE_FACTOR
        trunc = [max((int(l) // unit) * unit, unit) for l in frame_lengths.tolist()]
        groups = {}
        for index, length in enumerate(trunc):
            groups.setdefault(length, []).append(index)
        out = [None] * len(trunc)
        for length, indices in groups.items():
            chunk = motion[indices, :length]
            if chunk.shape[1] < length:
                chunk = torch.cat([chunk, chunk[:, -1:].expand(-1, length - chunk.shape[1], -1)], dim=1)
            moments = self.vae_encoder(chunk)
            for j, index in enumerate(indices):
                out[index] = moments[j]
        return out

    def encode_gt_latents(self, src_input, sample=True):
        """Parent's result from the cached moments (latent_cache.LatentCache, attached by the entrypoint) when the
        whole batch is cached; a fresh posterior sample per call, as online. Otherwise the online encoder."""
        cache = getattr(self, "latent_cache", None)
        if cache is not None:
            unit, num_frames = DOWNSAMPLE_FACTOR, src_input["body"].shape[1]
            lens = [max(min(max(int(l), 1), num_frames) // unit, 1) for l in src_input["src_length_batch"].tolist()]
            moments = cache.lookup(list(src_input["name_batch"]), lens)
            if moments is not None:
                device = self.motion_mean.device
                moments = moments.to(device)
                feats = posterior_sample(moments) if sample else torch.chunk(moments, 2, dim=-1)[0]
                feats = (feats - self.latent_mean.to(feats.dtype)) / self.latent_std.to(feats.dtype)
                latent_lens = torch.tensor(lens, device=device)
                return feats * lengths_to_mask(latent_lens, feats.shape[1]).unsqueeze(-1).to(feats.dtype), latent_lens
        return super().encode_gt_latents(src_input, sample)

    def _slt_src_from_parts(self, parts, lengths):
        """For LegibSelfReader: decoded pose parts -> the input dict of this model's SLT pose encoder."""
        from models_unified_dual import Uni_Sign_Unified_Dual
        return Uni_Sign_Unified_Dual._slt_src_from_parts(self, parts, lengths)

    @torch.no_grad()
    def sync_ema(self):
        self.moma_ema.load_state_dict(self.moma.state_dict())
        self.diff_head_ema.load_state_dict(self.diff_head.state_dict())

    @torch.no_grad()
    def _ema_step(self):
        for ema, live in ((self.moma_ema, self.moma), (self.diff_head_ema, self.diff_head)):
            for e, p in zip(ema.parameters(), live.parameters()):
                e.lerp_(p.detach().to(e.dtype), 1.0 - self.ema_decay)

    @contextlib.contextmanager
    def ema_scope(self):
        """Generate with the EMA weights (MoMADiff evaluates latest_ema)."""
        live = (self.moma, self.diff_head)
        self.moma, self.diff_head = self.moma_ema, self.diff_head_ema
        try:
            yield
        finally:
            self.moma, self.diff_head = live

    # ------------------------------------------------------------------ SLG
    def _embed_t2p_text(self, sentences, device):
        if self.moma_text != "mt5":             # MoMADiff T5RAGs contract: plain caption, padded to 64 tokens
            enc = self._ext_tok(list(sentences), padding="max_length", truncation=True, max_length=64,
                                return_tensors="pt").to(device)
            with torch.no_grad():
                feats = self._ext_t5(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
            self._true_text_mask = enc.attention_mask
            self._text_cache = (feats, feats.float())
            return feats, enc.attention_mask
        text_embeds, text_mask = super()._embed_t2p_text(sentences, device)
        self._true_text_mask = text_mask
        return text_embeds, text_mask

    def _text_features(self, text_embeds):
        """Shared mT5 encoder over the caption, once per caption batch (generation calls _encoder_cond 18 times).
        Always encoded with the true attention mask; the caller zeroes dropped rows afterwards."""
        key, feats = self._text_cache
        if self.moma_text != "mt5":
            assert key is text_embeds
            return feats
        if key is not text_embeds or self.training:
            with (self.gen_lora.active() if self.gen_lora is not None else contextlib.nullcontext()):
                feats = self.mt5_model.encoder(inputs_embeds=text_embeds,
                                               attention_mask=self._true_text_mask).last_hidden_state.float()
            self._text_cache = (text_embeds, feats)
        return feats

    @torch.no_grad()
    def _und_features(self, src_input, rows):
        """RecA condition for the batch rows `rows` (LongTensor): the frozen SLT side reads the ground-truth pose
        (the exact SLT input contract: translate prompt + pose encoder -> shared mT5 encoder, no generation LoRA);
        its states at the pose positions are averaged into `reca_tokens` equal time segments of the valid frames.
        Returns feats (b, K, d) float32 and pad (b, K) bool (True = empty segment, clips shorter than K frames)."""
        B = src_input["attention_mask"].shape[0]
        sub = {k: (v[rows.to(v.device)] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v)
               for k, v in src_input.items()}
        pose = self.encode_pose(sub)
        am = sub["attention_mask"].to(pose.device).long()
        prefix = self.mt5_tokenizer([f"Translate sign language video to {self.lang}: "] * len(rows),
                                    padding="longest", truncation=True, return_tensors="pt").to(pose.device)
        pre = self.mt5_model.encoder.embed_tokens(prefix["input_ids"])
        h = self.mt5_model.encoder(inputs_embeds=torch.cat([pre, pose.to(pre.dtype)], dim=1),
                                   attention_mask=torch.cat([prefix["attention_mask"], am], dim=1)
                                   ).last_hidden_state[:, pre.shape[1]:].float()
        K, T = self.reca_tokens, am.shape[1]
        lens = am.sum(1).clamp(min=1)
        seg = torch.div(torch.arange(T, device=am.device)[None] * K, lens[:, None], rounding_mode="floor")
        w = F.one_hot(seg.clamp(max=K - 1), K).to(h.dtype) * am.unsqueeze(-1).to(h.dtype)        # (b, T, K)
        count = w.sum(1)                                                                         # (b, K)
        return torch.einsum("btk,btd->bkd", w, h) / count.clamp(min=1).unsqueeze(-1), count == 0

    def _encoder_cond(self, text_embeds, text_mask, latents, masked, non_pad, retr=None, retr_valid=None,
                      repa=False):
        assert not repa
        reca, self._reca = self._reca, None          # consumed by the first (= main) call of a training forward
        if retr is not None and self.gen_rag_mode == "keyframe":
            # callers that hand over a retrieval (the inherited _legib_loss): it enters as key-token hints
            hint, has_hint = self._key_hints({**retr, "mask": retr_valid}, non_pad)
            shown = masked & has_hint
            latents = torch.where(shown.unsqueeze(-1), hint.to(latents.dtype), latents)
            masked, retr = masked & ~shown, None
        feats = self._text_features(text_embeds)
        # classifier-free guidance / text dropout: the caller zeroes a row's attention mask; MoMADiff feeds zero
        # features there and keeps the prefix positions (mask_cond)
        keep = (text_mask.sum(1) > 0).to(feats.dtype)[:, None, None]
        text_pad = ~self._true_text_mask.bool()
        if reca is not None:
            rows, und, und_pad = reca
            assert feats.shape[0] == latents.shape[0] == masked.shape[0] and int(rows.max()) < feats.shape[0]
            width = max(feats.shape[1], und.shape[1])
            sel = torch.zeros(feats.shape[0], dtype=torch.bool, device=feats.device).index_fill_(0, rows, True)
            und_all = feats.new_zeros(feats.shape[0], width, feats.shape[2])
            und_all[rows] = F.pad(und, (0, 0, 0, width - und.shape[1])).to(feats.dtype)
            pad_all = torch.ones(feats.shape[0], width, dtype=torch.bool, device=feats.device)
            pad_all[rows] = F.pad(und_pad, (0, width - und.shape[1]), value=True)
            feats = torch.where(sel[:, None, None], und_all, F.pad(feats, (0, 0, 0, width - feats.shape[1])))
            text_pad = torch.where(sel[:, None], pad_all, F.pad(text_pad, (0, width - text_pad.shape[1]), value=True))
        feats = feats * keep
        latents = latents.float()
        if retr is None:
            return self.moma(latents, masked, non_pad, feats, text_pad)
        return self.moma(latents, masked, non_pad, feats, text_pad, retr, retr_valid,
                         self._target_time(retr, non_pad), self.moma_word_feats[retr["word"]])

    def forward_t2p(self, src_input, tgt_input):
        if self.training:
            self._ema_step()
        self._reca = None
        if self.training and self.reca_prob > 0:
            B = src_input["attention_mask"].shape[0]
            rows = (torch.rand(B, device=self.motion_mean.device) < self.reca_prob).nonzero().flatten()
            if len(rows):
                self._reca = (rows, *self._und_features(src_input, rows))
        try:
            if self.gen_rag_mode == "keyframe" and self.rag_bank is not None:
                out = self._forward_t2p_key(src_input, tgt_input)
            else:
                out = super().forward_t2p(src_input, tgt_input)
        finally:
            used, self._reca = self._reca is None, None
        if self.training and self.reca_prob > 0:
            assert used or len(rows) == 0, "the RecA condition was computed but no _encoder_cond call consumed it"
            out["t2p_reca_share"] = torch.tensor(len(rows) / B, device=out["loss"].device)
        return out

    # ------------------------------------------------------- keyframe RAG
    def _key_hints(self, retr, non_pad):
        """Retrieved key tokens laid on the motion timeline: hint (B, L, 512), has_hint (B, L).
        Of each retrieved clip (n tokens) the tokens floor((2j + 1) n / (2k)), j < k = key_tokens, are kept (k = 1:
        the middle token) and go to their target step. Two key tokens on one step: the earlier word keeps it."""
        valid, seg = retr["mask"], retr["seg"]
        B, R = valid.shape
        L = non_pad.shape[1]
        device = valid.device
        onehot = F.one_hot(seg, MAX_UNITS).bool() & valid.unsqueeze(-1)        # (B, R, units)
        n_unit = onehot.sum(1)                                                  # tokens of each clip
        start = n_unit.cumsum(1) - n_unit                                       # clips are contiguous, in unit order
        local = torch.arange(R, device=device)[None] - start.gather(1, seg)    # index inside its clip
        n_tok = n_unit.gather(1, seg)
        key = torch.zeros_like(valid)
        for j in range(self.key_tokens):
            key |= local == torch.div((2 * j + 1) * n_tok, 2 * self.key_tokens, rounding_mode="floor")
        key &= valid
        tpos = self._target_time(retr, non_pad)
        order = torch.arange(R, device=device)[None].expand(B, R).masked_fill(~key, R)
        first = torch.full((B, L), R, device=device, dtype=torch.long)
        first.scatter_reduce_(1, tpos, order, reduce="amin", include_self=True)
        has_hint = (first < R) & non_pad
        hint = retr["lat"].gather(1, first.clamp(max=R - 1).unsqueeze(-1).expand(-1, -1, retr["lat"].shape[-1]))
        return hint, has_hint

    def _forward_t2p_key(self, src_input, tgt_input):
        """MoMADiff's MAR training step (MaskLatentTransformer.forward + the trainer's masked loss) with retrieved
        key tokens shown at the masked positions they fall on."""
        latents, latent_lens = self.encode_gt_latents(src_input, sample=True)
        B, L, _ = latents.shape
        device = latents.device
        non_pad = lengths_to_mask(latent_lens, L)

        probs = cosine_schedule(uniform((B,), device=device))
        if self.training and self.full_mask_prob > 0:
            probs = torch.where(torch.rand(B, device=device) < self.full_mask_prob, torch.ones_like(probs), probs)
        num_masked = (L * probs).round().clamp(min=1)                           # MoMADiff: of the padded length
        mask = (torch.rand((B, L), device=device).argsort(dim=-1) < num_masked.unsqueeze(-1)) & non_pad

        text_embeds, text_mask = self._embed_t2p_text(tgt_input["gt_sentence"], device)
        if self.training and self.cond_drop_prob > 0:
            drop = torch.rand(B, device=device) < self.cond_drop_prob
            text_mask = text_mask * (~drop).long().unsqueeze(-1)

        names = list(src_input["name_batch"])
        retr = self.rag_bank.batch(names, self.training, device)
        hint, has_hint = self._key_hints(retr, non_pad)
        if self.training and self.retr_drop_prob > 0:
            has_hint = has_hint & (torch.rand(B, 1, device=device) >= self.retr_drop_prob)
        shown = mask & has_hint
        x = torch.where(shown.unsqueeze(-1), hint.to(latents.dtype), latents)
        cond = self._encoder_cond(text_embeds, text_mask, x, mask & ~shown, non_pad)

        flat = latents.reshape(-1, LATENT_DIM)
        t, _ = self.schedule_sampler.sample(flat.shape[0], device)
        losses = self.train_diffusion.training_losses(
            self.diff_head, flat, t,
            model_kwargs={"y": {"mask": torch.ones(1, 1, device=device), "text_embed": cond.reshape(-1, LATENT_DIM)}})
        per = losses["loss"].reshape(B, L)
        loss = (per * mask).mean()

        det, rest = per.detach(), mask & ~shown
        terms = {"t2p_diff_loss": loss.detach(),                                # MoMADiff's number (all positions)
                 "t2p_masked_loss": (det * mask).sum() / mask.sum().clamp(min=1),   # per masked token
                 "t2p_hint_share": shown.sum() / mask.sum().clamp(min=1)}
        if shown.any():
            terms["t2p_hint_loss"] = det[shown].mean()                          # masked tokens that show a hint
        if rest.any():
            terms["t2p_rest_loss"] = det[rest].mean()                           # masked tokens that show mask_emb
        if self.legib_weight > 0 and self.training and self.legib is not None:
            g = self._legib_loss(tgt_input["gt_sentence"], names, latent_lens, retr)
            if g is not None:
                loss = loss + self.legib_weight * g
                terms["t2p_legib_ce"] = g.detach()
        self.last_terms = terms
        return {"loss": loss, **terms}

    @torch.no_grad()
    def generate_pose(self, sentences, frame_lens, timesteps=9, cond_scale=3.0, clip_coordinates=True, names=None):
        if self.gen_sampler != "ancestral":
            return self._generate_pose(sentences, frame_lens, timesteps, cond_scale, clip_coordinates, names)
        ddim = self.eval_diffusion
        self.eval_diffusion = _AncestralSampler(ddim)
        try:
            return self._generate_pose(sentences, frame_lens, timesteps, cond_scale, clip_coordinates, names)
        finally:
            self.eval_diffusion = ddim

    def _generate_pose(self, sentences, frame_lens, timesteps, cond_scale, clip_coordinates, names):
        if self.gen_rag_mode != "keyframe":
            return super().generate_pose(sentences, frame_lens, timesteps, cond_scale, clip_coordinates, names=names)
        if self.rag_bank is None or names is None:                              # plain MoMADiff generation
            return Uni_Sign_Unified.generate_pose(self, sentences, frame_lens, timesteps, cond_scale,
                                                  clip_coordinates)
        device = self.motion_mean.device
        m_lens = torch.div(frame_lens.to(device=device, dtype=torch.long), DOWNSAMPLE_FACTOR,
                           rounding_mode="floor").clamp(min=1)
        non_pad = lengths_to_mask(m_lens, int(m_lens.max()))
        retr = self.rag_bank.batch(list(names), False, device)
        hint, has_hint = self._key_hints(retr, non_pad)
        orig = self._encoder_cond

        def with_hints(text_embeds, text_mask, latents, masked, npad):
            # a hinted position shows its retrieved latent until its MAR round generates it (both CFG branches)
            shown = masked & has_hint
            return orig(text_embeds, text_mask, torch.where(shown.unsqueeze(-1), hint.to(latents.dtype), latents),
                        masked & ~shown, npad)

        self._encoder_cond = with_hints
        try:
            return Uni_Sign_Unified.generate_pose(self, sentences, frame_lens, timesteps, cond_scale,
                                                  clip_coordinates)
        finally:
            del self._encoder_cond


def moma_class(pose_encoder="stgcn"):
    """Unified MoMADiff-head model for the given SLT pose encoder."""
    if pose_encoder == "stgcn":
        return Uni_Sign_Unified_MoMA
    from models_unified_shubert import SHuBERTPoseMixin

    class Uni_Sign_Unified_SHuBERT_MoMA(SHuBERTPoseMixin, Uni_Sign_Unified_MoMA):
        def __init__(self, args):
            super().__init__(args)
            self._init_shubert()

    return Uni_Sign_Unified_SHuBERT_MoMA
