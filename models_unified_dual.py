"""Unified bidirectional model with a MotionGPT3-style parallel generation stream (doc/signrag_progress.md 11-23;
user: "我感觉motiongpt3这种更合理一点", "试试第一版和第二版本，都是用openasl训练以后再在h2s微调").

Why: with the shared mT5 encoder itself as the generation backbone (one set of parameters for text, retrieved clips
and latent slots, trained by both tasks) every unified generator back-translated at B-4 0.2-1.3 and SLT lost
points. MotionGPT3 (arXiv 2506.24086) keeps the pretrained language model frozen and adds a parallel motion branch
with its own parameters that reads the language branch through shared attention at every layer; Moebius
(arXiv 2611.05279) initializes the generation parameters from the understanding parameters.

SLT (frozen here):  pose -> pose encoder -> mT5 encoder -> mT5 decoder -> text.
SLG, version 1:
    understanding stream (FROZEN mT5 encoder, no gradient): [T2P prompt + caption] -> hidden states of all 12 layers
    generation stream (`gen_blocks` = 12 T5 blocks with their own parameters, `gen_final_norm`):
        tokens = [retrieved word-clip latents] [latent slots (mask_emb where masked)]
        layer l: the generation tokens attend, in ONE attention, to
                   - the caption tokens, as keys / values computed with the FROZEN layer-l mT5 projections
                   - themselves, with the generation stream's own projections
                 (one way: the caption never attends to generation tokens, as the text prefix of MotionGPT3's
                 causal text-to-motion pass), then the generation stream's own feed-forward.
        -> cond_out_head -> per-token LDM diffusion head -> frozen KL-VAE decoder.
    Initialization (`init_gen_stream('slt')`): the generation stream starts as a copy of the SLT-trained mT5
    encoder, which already processes pose tokens (Moebius).
    Positions: sinusoid at the input (as before) plus T5's relative-position bias inside the generation stream
    (own copy of the bias table); a retrieved token sits at its target time, so it is "near" the slots it should
    fill. No bias towards caption tokens.
SLG, version 2 (--retr_slt_read): in addition the retrieved clips are READ BY THE SLT SIDE: their VAE-decoded pose
    (stitched in word order) goes through the frozen pose encoder + frozen mT5 encoder as [translate prompt][pose];
    the layer-wise hidden states at the pose positions, averaged over the 4 frames of a latent step, are one more
    block of frozen keys / values (bias = relative position to the clip token's target time). This is the only SLT
    signal that also acts at inference. The raw retrieved latents stay in the generation stream (copy loss).

The understanding stream is run under no_grad by default: SLG never changes mT5 or the pose encoder, so the SLT
score of the loaded checkpoint is untouched by construction (train with --train_stage 1).

Unfrozen phase (--train_stage 3 --und_grad; MotionGPT3 stage III, user 11-23 "加解冻阶段"): everything but the VAE
trains, and with `und_grad` the keys / values of the understanding stream keep their graph, so the SLG loss also
reaches the mT5 encoder (and, in version 2, the pose encoder through the retrieved clips). Off by default.
"""
import copy

import torch
import torch.nn.functional as F
from torch import nn

from models import Uni_Sign
from models_unified import POSE2D_PART_ORDER
from models_unified_rag import Uni_Sign_Unified_RAG
from vae_encoder import DOWNSAMPLE_FACTOR

DUAL_PREFIXES = ("gen_blocks.", "gen_final_norm.")


class Uni_Sign_Unified_Dual(Uni_Sign_Unified_RAG):
    def __init__(self, args):
        super().__init__(args)
        self._init_dual(args)

    # ------------------------------------------------------------------ setup
    def _init_dual(self, args):
        assert self.repa_weight == 0, "REPA was defined on the shared-mT5 slot states; not wired to the dual stream"
        enc = self.mt5_model.encoder
        # own parameters, float32 even when mT5 is loaded in bf16 for evaluation
        self.gen_blocks = copy.deepcopy(enc.block).float()
        self.gen_final_norm = copy.deepcopy(enc.final_layer_norm).float()
        self.gen_dropout = float(enc.config.dropout_rate)
        self.retr_slt_read = bool(getattr(args, "retr_slt_read", False))
        self.und_grad = bool(getattr(args, "und_grad", False))     # False: understanding stream under no_grad
        self._true_text_mask = None
        self._text_cache = (None, None)
        self._read_cache = (None, None)

    @torch.no_grad()
    def init_gen_stream(self, mode="slt"):
        """'slt': copy the mT5 encoder as it is NOW (call after the SLT checkpoint is loaded); 'random': T5 init."""
        if mode == "slt":
            self.gen_blocks.load_state_dict(self.mt5_model.encoder.block.state_dict())
            self.gen_final_norm.load_state_dict(self.mt5_model.encoder.final_layer_norm.state_dict())
        elif mode == "random":
            self.gen_blocks.apply(self.mt5_model._init_weights)
            self.gen_final_norm.apply(self.mt5_model._init_weights)
        else:
            raise ValueError(mode)

    # ------------------------------------------------------------------ frozen understanding stream
    def _und_grad_scope(self):
        """no_grad unless `und_grad` is set (and the caller itself runs with gradients)."""
        return torch.set_grad_enabled(self.und_grad and torch.is_grad_enabled())

    def _frozen_kv(self, inputs_embeds, attention_mask, keep_from=0, pool=1):
        """Frozen mT5 encoder over a sequence -> per layer (keys, values) [B, C, 768] float32, i.e. what a token of
        the generation stream would attend to if it sat in that sequence. Positions before `keep_from` are dropped;
        `pool` > 1 averages the layer-normed states over groups of `pool` positions before the (linear) k / v."""
        with self._und_grad_scope():
            enc = self.mt5_model.encoder
            states = enc(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                         output_hidden_states=True).hidden_states        # [0..11] = the input of block l
            kv = []
            for l, block in enumerate(enc.block):
                sa = block.layer[0]
                x = sa.layer_norm(states[l])[:, keep_from:]
                if pool > 1:
                    x = x.reshape(x.shape[0], -1, pool, x.shape[-1]).mean(2)
                kv.append((sa.SelfAttention.k(x).float(), sa.SelfAttention.v(x).float()))
            return kv

    def _embed_t2p_text(self, sentences, device):
        text_embeds, text_mask = super()._embed_t2p_text(sentences, device)
        self._true_text_mask = text_mask
        return text_embeds, text_mask

    def _text_context(self, text_embeds, text_mask):
        """Caption keys / values, encoded once per caption batch (generation calls _encoder_cond 18 times) and
        always with the true attention mask; rows whose mask the caller zeroed (text dropout / the unconditional
        CFG pass) are hidden from the generation stream through the key mask."""
        key, kv = self._text_cache
        if key is not text_embeds:
            kv = self._frozen_kv(text_embeds, self._true_text_mask)
            self._text_cache = (text_embeds, kv)
        return {"kv": kv, "mask": text_mask.bool(), "pos": None}

    def _slt_src_from_parts(self, parts, lengths):
        """Uni-Sign part dict of de-normalized pose (B, T, V, >=2) -> the input dict of this model's pose encoder."""
        n = parts["body"].shape[1]
        lengths = torch.as_tensor(lengths, device=parts["body"].device).clamp(min=1)
        if hasattr(self, "shubert"):
            from shubert_port import SRC_KEYS, parts_to_streams
            streams = parts_to_streams({p: parts[p] for p in ("body", "left", "right")})
            src = {SRC_KEYS[s]: v for s, v in streams.items()}
        else:
            src = {}
            for p in POSE2D_PART_ORDER:
                xy = parts[p][..., :2].clamp(-1.0, 1.0).float()
                conf = parts[p][..., 2:3].float() if parts[p].shape[-1] > 2 else torch.ones_like(xy[..., :1])
                src[p] = torch.cat([xy, conf], dim=-1)
        src["attention_mask"] = (torch.arange(n, device=lengths.device)[None] < lengths[:, None]).long()
        src["src_length_batch"] = lengths
        return src

    def _read_context(self, retr, retr_valid, target_time):
        """Version 2: the frozen SLT side reads the retrieved clips' pose; one key / value per retrieved token."""
        with self._und_grad_scope():
            return self._read_context_impl(retr, retr_valid, target_time)

    def _read_context_impl(self, retr, retr_valid, target_time):
        key, kv = self._read_cache
        if key is not retr["lat"]:
            pose = retr["pose"]                                           # (B, R, 4, 138), z-scored VAE space
            B, R = pose.shape[:2]
            motion = pose.reshape(B, R * DOWNSAMPLE_FACTOR, -1).float()
            motion = motion * self.motion_std.to(motion.dtype) + self.motion_mean.to(motion.dtype)
            parts = self.motion_to_parts(motion, clip_coordinates=False)
            src = self._slt_src_from_parts(parts, retr["mask"].sum(1) * DOWNSAMPLE_FACTOR)
            pose_embeds = self.encode_pose(src)
            prefix = self.mt5_tokenizer([f"Translate sign language video to {self.lang}: "] * B, padding="longest",
                                        truncation=True, return_tensors="pt").to(pose_embeds.device)
            prefix_embeds = self.mt5_model.encoder.embed_tokens(prefix["input_ids"])
            kv = self._frozen_kv(torch.cat([prefix_embeds, pose_embeds.to(prefix_embeds.dtype)], dim=1),
                                 torch.cat([prefix["attention_mask"], src["attention_mask"]], dim=1),
                                 keep_from=prefix_embeds.shape[1], pool=DOWNSAMPLE_FACTOR)
            self._read_cache = (retr["lat"], kv)
        return {"kv": kv, "mask": retr_valid, "pos": target_time}

    # ------------------------------------------------------------------ generation stream
    def _gen_stream(self, h, pos, key_mask, contexts):
        """h (B, M, 768) generation tokens, pos (B, M) long positions for the relative bias, key_mask (B, M) bool;
        contexts: frozen key / value blocks {kv: 12 x (k, v) [B, C, 768], mask (B, C) bool, pos (B, C) long | None}.
        With no context and gen parameters equal to the mT5 encoder's this is exactly mT5's encoder forward."""
        B, M, _ = h.shape
        att0 = self.gen_blocks[0].layer[0].SelfAttention
        H, D = att0.n_heads, att0.key_value_proj_dim

        def heads(x):
            return x.view(B, -1, H, D).transpose(1, 2)

        def rel_bias(key_pos):                                            # (B, H, M, K)
            rel = key_pos[:, None, :] - pos[:, :, None]                   # memory - context position
            bucket = att0._relative_position_bucket(
                rel, bidirectional=True, num_buckets=att0.relative_attention_num_buckets,
                max_distance=att0.relative_attention_max_distance)
            return att0.relative_attention_bias(bucket).permute(0, 3, 1, 2)

        biases, masks = [], []
        for c in contexts:
            biases.append(rel_bias(c["pos"]) if c["pos"] is not None
                          else h.new_zeros(B, H, M, c["mask"].shape[1]))
            masks.append(c["mask"])
        biases.append(rel_bias(pos))
        masks.append(key_mask)
        mask = torch.cat(masks, dim=1)
        bias = torch.cat(biases, dim=-1) + (~mask)[:, None, None, :].to(h.dtype) * torch.finfo(h.dtype).min
        for l, block in enumerate(self.gen_blocks):
            sa, ff = block.layer[0], block.layer[1]
            att = sa.SelfAttention
            x = sa.layer_norm(h)
            k = torch.cat([c["kv"][l][0].to(h.dtype) for c in contexts] + [att.k(x)], dim=1)
            v = torch.cat([c["kv"][l][1].to(h.dtype) for c in contexts] + [att.v(x)], dim=1)
            scores = torch.matmul(heads(att.q(x)), heads(k).transpose(3, 2)) + bias
            w = F.dropout(F.softmax(scores.float(), dim=-1).type_as(scores), p=att.dropout, training=self.training)
            out = torch.matmul(w, heads(v)).transpose(1, 2).reshape(B, M, H * D)
            h = h + sa.dropout(att.o(out))
            h = ff(h)
        return F.dropout(self.gen_final_norm(h), p=self.gen_dropout, training=self.training)

    def _encoder_cond(self, text_embeds, text_mask, latents, masked, non_pad, retr=None, retr_valid=None,
                      repa=False):
        assert not repa
        n = latents.shape[1]
        slots = self.latent_in_proj(latents.float())
        slots = torch.where(masked.unsqueeze(-1), self.mask_emb.to(slots.dtype), slots)
        slots = slots * non_pad.unsqueeze(-1).to(slots.dtype)
        slots = slots + self.latent_pos_pe[:n].to(slots.dtype)
        slot_pos = torch.arange(n, device=slots.device)[None].expand(slots.shape[0], -1)
        contexts = [self._text_context(text_embeds, text_mask)]
        if retr is None:
            h, pos, key_mask, skip = slots, slot_pos, non_pad, 0
        else:
            tpos = self._target_time(retr, non_pad)
            r = self.latent_in_proj(retr["lat"].to(slots.dtype))
            r = r + self.retr_type_emb.to(r.dtype) + self.retr_unit_emb(retr["seg"]).to(r.dtype) \
                + self.latent_pos_pe[tpos].to(r.dtype)
            if self.retr_slt_read:
                contexts.append(self._read_context(retr, retr_valid, tpos))
            h, pos, key_mask = torch.cat([r, slots], dim=1), torch.cat([tpos, slot_pos], dim=1), \
                torch.cat([retr_valid, non_pad], dim=1)
            skip = r.shape[1]
        return self.cond_out_head(self._gen_stream(h, pos, key_mask, contexts)[:, skip:])


class LegibSelfReader:
    """Legibility reader = the model's OWN frozen SLT side (pose encoder + mT5): it reads the generator's few-step
    output and the cross-entropy of the reference sentence is back-propagated into the generator only. Needs the
    SLT side frozen (--train_stage 1); no label smoothing in the reader loss. A plain object, not a submodule."""

    def __init__(self, model, max_frames=256):
        assert not any(p.requires_grad for p in model.mt5_model.parameters()), \
            "the self reader would train the SLT side: use it with mT5 frozen (--train_stage 1)"
        self.model, self.max_frames, self.map = model, max_frames, {}

    def covered(self, names):
        return list(range(len(names)))

    def loss(self, parts, lengths, names, sentences=None, contrast=False):
        """parts: Uni-Sign part dict (B, T, V, 3) of de-normalized generated pose; lengths in frames.
        contrast=False: the token-mean CE of the references (unchanged path). contrast=True (--legib_contrast, 12-09,
        user "先做A的诊断，然后AB都跑"): returns (ce, nce). Every sentence i is scored on every generated pose j of the
        call, S_ij = mean_t log p(y_i,t | pose_j); nce = mean_i [logsumexp_j S_ij - S_ii] (InfoNCE over the poses: the
        sentence's language prior cancels, only what pose i carries for sentence i counts). ce = the same token-mean CE
        as the plain path, read off the diagonal. Mean-token scores, not sums: read_contrast_diag.py (12-09) gave on
        `upprefix` ep 20 a summed-score InfoNCE of 0.44 vs 0.38 on GT pose (no headroom) but 1.31 vs 0.85 with mean
        scores. Each row of pairs is checkpointed so only one (G poses x vocabulary) logit block is alive."""
        m, device = self.model, parts["body"].device
        new = [min(int(l), self.max_frames) for l in lengths]
        n_max = max(new)
        picked = {}
        for part in POSE2D_PART_ORDER:
            rows = []
            for i, nl in enumerate(new):
                l = int(lengths[i])
                t = (torch.arange(l, device=device) if l <= nl else
                     torch.linspace(0, l - 1, nl, device=device).long())
                rows.append(parts[part][i, torch.cat([t, t[-1:].expand(n_max - len(t))])])
            picked[part] = torch.stack(rows)
        src = m._slt_src_from_parts(picked, new)
        if contrast:
            return self._contrast(src, list(sentences))
        smoothing, m.args.label_smoothing = m.args.label_smoothing, 0.0
        try:
            out = Uni_Sign.forward(m, src, {"gt_sentence": list(sentences), "gt_gloss": [""] * len(new)})
        finally:
            m.args.label_smoothing = smoothing
        return out["loss"].float()

    def _contrast(self, src, sentences):
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint
        m = self.model
        emb = m.encode_pose(src)
        G = emb.shape[0]
        tok = m.mt5_tokenizer([f"Translate sign language video to {m.lang}: "] * G, padding="longest",
                              truncation=True, return_tensors="pt").to(emb.device)
        emb = torch.cat([m.mt5_model.encoder.embed_tokens(tok["input_ids"]), emb], dim=1)
        mask = torch.cat([tok["attention_mask"], src["attention_mask"]], dim=1)
        enc = m.mt5_model.encoder(inputs_embeds=emb, attention_mask=mask, return_dict=True).last_hidden_state
        lab = m.mt5_tokenizer(sentences, return_tensors="pt", padding=True, truncation=True, max_length=50)
        labels = lab["input_ids"].to(emb.device)
        labels[labels == m.mt5_tokenizer.pad_token_id] = -100

        def row(enc_, lab_i):        # sum log p(sentence i | pose j) for all j
            lab_r = lab_i.repeat(G, 1)
            logits = m.mt5_model(encoder_outputs=(enc_,), attention_mask=mask,
                                 decoder_input_ids=m.mt5_model._shift_right(lab_r), return_dict=True).logits
            return -F.cross_entropy(logits.float().transpose(1, 2), lab_r, ignore_index=-100,
                                    reduction="none").sum(1)

        s = torch.stack([checkpoint(row, enc, labels[i:i + 1], use_reentrant=False) for i in range(G)])  # (G, G)
        n = (labels != -100).sum(1).float()
        ce = -s.diagonal().sum() / n.sum()
        S = s / n[:, None]
        nce = (torch.logsumexp(S, 1) - S.diagonal()).mean()
        return ce, nce


def dual_class(pose_encoder="stgcn"):
    """Dual-stream unified model for the given SLT pose encoder."""
    if pose_encoder == "stgcn":
        return Uni_Sign_Unified_Dual
    from models_unified_shubert import SHuBERTPoseMixin

    class Uni_Sign_Unified_SHuBERT_Dual(SHuBERTPoseMixin, Uni_Sign_Unified_Dual):
        def __init__(self, args):
            super().__init__(args)
            self._init_shubert()

    return Uni_Sign_Unified_SHuBERT_Dual
