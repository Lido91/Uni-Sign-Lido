"""Bidirectional RAG baseline: retrieval in both directions of the unified sign model (doc/signrag_progress.md 11-08;
user: "我需要一个rag对于双向的基线，也就是将rag放到我们之前的pipeline去", "slg那边同时也需要其他的loss来约束生成").

SLT (pose -> text): SignRAG-style text retrieval, as in RA-SFT E1 (datasets_rag.S2T_Dataset_RAG): the top-K training
    sentences the S3dn retriever returns for the query pose enter the mT5 encoder as a text segment,
        [retrieved sentences][translate prompt][pose]
    (the early-fusion input of models_signsmd.Uni_Sign_SignSMD; no new parameters).

SLG (text -> pose): RAG-MoMADiff `RAGs` (MoMADiff rag_latent_transformer.py / rag_trainer.py): word-level pose clips
    retrieved for the sentence (MoMADiff rag_bank: mined How2Sign word segments or dictionary clips, encoded by the
    same frozen KL-VAE, bit-identical to --vae_checkpoint) enter the shared mT5 encoder as extra tokens between the
    caption and the latent slots,
        [t2p prompt + caption][retrieved latents (word 1 ... word k)][latent slots]
    A retrieved token = latent_in_proj(latent) + type embedding + word-index embedding + the sinusoid of its target
    time (clips laid out in word order with a 1-token gap, scaled to the motion length: RAGs --retr_time_align 1).
    Retrieval is dropped per sample (retr_drop_prob) in training and kept in the unconditional CFG branch.
    Extra SLG losses:
      copy (--rag_copy_weight): at masked tokens a retrieved clip covers, the x0 prediction is also pulled to the
          retrieved latent (RAGs v4; without it the diffusion MSE teaches the model to ignore retrieval);
      full-mask batches (--rag_full_mask_prob): a share of samples has every token masked (the first MAR round),
          where content can only come from text and retrieval;
      legibility (--legib_weight, optional): the generator's own full-mask few-step generation is decoded to pose and
          read by frozen cross-fitted How2Sign translators (xfit_h2s/fold{k}, each sentence by the fold that held it
          out); their cross-entropy of the reference is back-propagated (MoMADiff legib_reader.py, Wav2Lip / DMOSpeech
          style). The readers live outside the model (never saved, never optimized).
      REPA (--repa_weight, doc/slt_helps_slg_plan.md M2; Yu et al. ICLR 2025, repo sihyun-yu/REPA): the residual
          stream of the shared mT5 encoder after block --repa_layer at every valid latent slot goes through a 3-layer
          SiLU MLP (repo build_mlp, 768 -> 2048 -> 2048 -> d) and is pulled (1 - cos) to the SLT side's ST-GCN
          representation of the ground-truth pose at the same latent step (no_grad; --repa_target stgcn = the 1024-D
          per-frame feature before pose_proj, posproj = the 768-D pose token), averaged over the 4 frames a latent
          step covers. Training only, at every mask ratio / text drop (REPA aligns at all timesteps).
"""
import json
import pickle

import numpy as np
import torch
from torch import nn

from mask_generation import cosine_schedule, lengths_to_mask, uniform
from models_signsmd import Uni_Sign_SignSMD
from models_unified import POSE2D_PART_JOINTS, POSE2D_PART_ORDER, Uni_Sign_Unified
from vae_encoder import DOWNSAMPLE_FACTOR, LATENT_DIM

MAX_UNITS = 16
RAG_PREFIXES = ("retr_", "repa_")   # new parameters a plain unified / SLT checkpoint lacks
XFIT = "/data/hwu/Uni_sign_repo/out/signrag_retrieval/xfit_h2s"


BANK_PREFIX = {"How2Sign": "how2sign", "OpenASL": "openasl"}


def bank_key(name, prefix="how2sign"):
    ds, sep, rest = name.partition("/")
    if sep and ds in BANK_PREFIX:          # MergedSignDataset name '<dataset>/<clip>' (merged Stage 1, 12-09)
        name, prefix = rest, BANK_PREFIX[ds]
    name = name[:-4] if name.endswith(".mp4") else name
    return name if name.startswith(("how2sign__", "openasl__")) else f"{prefix}__{name}"


class RagBankUnified:
    """MoMADiff RagBank without the own-clip curriculum and the CLIP word features: tables[name] =
    [(word_id, h2s_unit_ids, dict_unit_ids), ...] in English word order; training picks a random unit per word (a
    How2Sign one with probability h2s_prob when there is one), evaluation the best How2Sign unit, else the best
    dictionary unit. Latents are standardized with the unified model's latent stats, like its GT latents."""

    def __init__(self, bank_dir, latent_mean, latent_std, max_tokens=128, h2s_prob=0.7, dataset="How2Sign",
                 pose_path="", slots_path="", copy_w_path=""):
        self.prefix = BANK_PREFIX[dataset]
        # optional (--rag_copy_unit_w, rag_unit_legib.py; 12-09 idea B "抄来的片段读不懂，也不要硬抄"): one copy-loss
        # weight per bank unit (mean 1 over scored units); batch() then also returns "cw" (B, R), the weight of each
        # retrieved token's unit, and _draft averages it per covered step
        self.copy_w = torch.from_numpy(np.load(copy_w_path)).float() if copy_w_path else None
        # optional (--rag_slots, rag_bank_slots.py; 12-08 "如果有就抄，如果没有的片段不要硬抄"): every content word of a
        # sentence, clip or not, gets a span on the retrieval timeline; batch() then also returns "lpos" (B, R), the
        # layout position of each retrieved token, and "ltotal" (B, 1), the layout length (_target_time uses them)
        self.slots, self.miss_len = None, 0
        if slots_path:
            with open(slots_path, "rb") as f:
                s = pickle.load(f)
            self.slots, self.miss_len = s["slots"], int(s["miss_len"])
        # optional: every bank token's VAE-decoded pose, [tokens, 4, 138] z-scored (rag_bank_decode_pose.py), for
        # models_unified_dual --retr_slt_read; then batch() also returns "pose" (B, R, 4, 138)
        self.pose = torch.from_numpy(np.load(pose_path)) if pose_path else None
        z = np.load(f"{bank_dir}/latents.npz")
        lat = torch.from_numpy(z["lat"]).float()
        self.lat = ((lat - latent_mean.float().cpu()) / latent_std.float().cpu()).half()
        self.tok_off = z["tok_offsets"]
        with open(f"{bank_dir}/bank.pkl", "rb") as f:
            self.tables = pickle.load(f)["tables"]
        self.max_tokens, self.h2s_prob = max_tokens, h2s_prob

    def coverage(self, names):
        """Share of names with a bank entry; a wrong prefix silently gives empty retrieval, so callers check this."""
        names = list(names)
        return sum(bank_key(n, self.prefix) in self.tables for n in names) / max(1, len(names))

    def batch(self, names, train, device):
        rng = np.random
        per, per_u = [], []
        for name in names:
            spans, total, uids = [], 0, []
            for k, (wid, h2s, dic) in enumerate(self.tables.get(bank_key(name, self.prefix), ())[:MAX_UNITS]):
                if train:
                    use_h2s = h2s and (not dic or rng.random() < self.h2s_prob)
                    u = int(rng.choice(h2s)) if use_h2s else int(rng.choice(dic))
                else:
                    u = h2s[0] if h2s else dic[0]
                a, b = int(self.tok_off[u]), int(self.tok_off[u + 1])
                if total + b - a > self.max_tokens:
                    break
                spans.append((a, b, k, int(wid)))
                uids.append(u)
                total += b - a
            per.append(spans)
            per_u.append(uids)
        R = max(1, max(sum(b - a for a, b, _, _ in s) for s in per))
        B = len(names)
        lat = torch.zeros(B, R, LATENT_DIM)
        seg = torch.zeros(B, R, dtype=torch.long)
        word = torch.zeros(B, R, dtype=torch.long)     # vocabulary id of the token's word (word_feats.npy row)
        mask = torch.zeros(B, R, dtype=torch.bool)
        pose = None if self.pose is None else torch.zeros(B, R, *self.pose.shape[1:])
        for i, spans in enumerate(per):
            j = 0
            for a, b, k, wid in spans:
                lat[i, j:j + b - a] = self.lat[a:b].float()
                seg[i, j:j + b - a] = k
                word[i, j:j + b - a] = wid
                mask[i, j:j + b - a] = True
                if pose is not None:
                    pose[i, j:j + b - a] = self.pose[a:b].float()
                j += b - a
        out = {"lat": lat.to(device), "seg": seg.to(device), "word": word.to(device), "mask": mask.to(device)}
        if pose is not None:
            out["pose"] = pose.to(device)
        if self.copy_w is not None:
            cw = torch.ones(B, R)
            for i, (spans, uids) in enumerate(zip(per, per_u)):
                j = 0
                for (a, b, _, _), u in zip(spans, uids):
                    cw[i, j:j + b - a] = self.copy_w[u]
                    j += b - a
            out["cw"] = cw.to(device)
        if self.slots is not None:
            lpos = torch.zeros(B, R, dtype=torch.long)
            ltotal = torch.ones(B, 1, dtype=torch.long)
            for i, (name, spans) in enumerate(zip(names, per)):
                sl = self.slots.get(bank_key(name, self.prefix))
                clip = {k: b - a for a, b, k, _ in spans}
                if sl is None:            # not in the slot file: the old layout (clips only, 1-token gap per row)
                    order = [k for _, _, k, _ in spans]
                else:                     # every content word in order; a word without a clip keeps miss_len steps
                    order = [int(r) if int(r) in clip else None for r in sl]
                start, pos = {}, 0
                for k in order:
                    if k is None:
                        pos += self.miss_len + 1
                    else:
                        start[k] = pos
                        pos += clip[k] + 1
                ltotal[i, 0] = max(pos - 1, 1)
                j = 0
                for a, b, k, _ in spans:
                    lpos[i, j:j + b - a] = start[k] + torch.arange(b - a)
                    j += b - a
            out["lpos"], out["ltotal"] = lpos.to(device), ltotal.to(device)
        return out


class LegibReadersUnified:
    """Frozen cross-fitted How2Sign translators; a plain object, so they are not submodules of the model."""

    def __init__(self, map_json, args, device, max_frames=256):
        import argparse
        rargs = argparse.Namespace(**vars(args))
        rargs.label_smoothing, rargs.dtype, rargs.rgb_support = 0.0, "bf16", False
        self.readers = []
        for k in range(4):
            m = Uni_Sign_SignSMD(args=rargs)
            state = torch.load(f"{XFIT}/fold{k}/last_checkpoint.pth", map_location="cpu")
            ret = m.load_state_dict(state.get("model", state), strict=False)
            assert not ret.missing_keys, ret.missing_keys[:5]
            m.to(device).eval()
            m.requires_grad_(False)
            self.readers.append(m)
        self.map = json.load(open(map_json))
        self.max_frames = max_frames

    def covered(self, names):
        return [i for i, n in enumerate(names) if bank_key(n) in self.map]

    def loss(self, parts, lengths, names, sentences=None):
        """parts: Uni-Sign part dict (B, T, V, 3) of de-normalized pose; lengths in frames. `sentences` is unused:
        the references come from the held-out map."""
        total, count = 0.0, 0
        folds = [self.map[bank_key(n)][0] for n in names]
        for k in sorted(set(folds)):
            idx = [i for i, f in enumerate(folds) if f == k]
            new = [min(int(lengths[i]), self.max_frames) for i in idx]
            n_max = max(new)
            src = {}
            for part in POSE2D_PART_ORDER:
                rows = []
                for i, nl in zip(idx, new):
                    l = int(lengths[i])
                    t = (torch.arange(l, device=parts[part].device) if l <= nl else
                         torch.round(torch.linspace(0, l - 1, nl, device=parts[part].device)).long())
                    t = torch.cat([t, t[-1:].expand(n_max - len(t))])
                    rows.append(parts[part][i, t])
                p = torch.stack(rows)
                src[part] = torch.cat([p[..., :2].clamp(-1.0, 1.0), p[..., 2:]], dim=-1).float()
            lt = torch.tensor(new, device=src["body"].device)
            src["attention_mask"] = (torch.arange(n_max, device=lt.device)[None] < lt[:, None]).long()
            src["src_length_batch"] = lt
            src["name_batch"] = [names[i] for i in idx]
            src["signsmd_text"] = [""] * len(idx)
            sents = [self.map[bank_key(names[i])][1] for i in idx]
            out = self.readers[k](src, {"gt_sentence": sents, "gt_gloss": [""] * len(idx)})
            total = total + out["loss"].float() * len(idx)
            count += len(idx)
        return total / max(count, 1)


class Uni_Sign_Unified_RAG(Uni_Sign_Unified):
    def __init__(self, args):
        super().__init__(args)
        hidden = self.get_llm_hidden_size()
        self.retr_type_emb = nn.Parameter(torch.zeros(hidden))
        self.retr_unit_emb = nn.Embedding(MAX_UNITS, hidden)
        nn.init.normal_(self.retr_unit_emb.weight, std=0.02)
        self.signsmd_max_tokens = int(getattr(args, "signsmd_max_tokens", 512))
        self.retr_drop_prob = float(getattr(args, "rag_retr_drop_prob", 0.1))
        self.full_mask_prob = float(getattr(args, "rag_full_mask_prob", 0.3))
        self.copy_weight = float(getattr(args, "rag_copy_weight", 1.0))
        # --rag_copy_dropped (12-10, user: "生成自己也得学出东西"): rows whose retrieval was dropped (text kept) still get
        # the copy target, so the bank becomes training-only supervision of word -> sign the generator must produce
        self.copy_dropped = bool(getattr(args, "rag_copy_dropped", False))
        self.legib_weight = float(getattr(args, "legib_weight", 0.0))
        self.legib_max = int(getattr(args, "legib_max", 8))
        self.legib_steps = int(getattr(args, "legib_steps", 4))
        self.legib_noretr_prob = float(getattr(args, "legib_noretr_prob", 0.0))
        self.legib_contrast = float(getattr(args, "legib_contrast", 0.0))
        self._legib_nce = None
        self.rag_bank = None   # RagBankUnified, attached by the entrypoint
        self.legib = None      # LegibReadersUnified, attached by the entrypoint when legib_weight > 0
        self.last_terms = {}

        self.repa_weight = float(getattr(args, "repa_weight", 0.0))
        self.repa_layer = int(getattr(args, "repa_layer", 4))
        self.repa_target = getattr(args, "repa_target", "stgcn")
        self.repa_mask_only = bool(getattr(args, "repa_mask_only", False))
        self._repa_h = None
        if self.repa_weight > 0:
            n_layers = self.mt5_model.config.num_layers
            # hidden_states[l] is the raw residual after block l only for l < n_layers (the last entry is LayerNormed)
            assert 1 <= self.repa_layer < n_layers, f"--repa_layer must be in [1, {n_layers - 1}]"
            assert self.repa_target in ("stgcn", "posproj", "shubert"), self.repa_target
            d = 256 * len(self.modes) if self.repa_target == "stgcn" else hidden
            self.repa_proj = nn.Sequential(
                nn.Linear(hidden, 2048), nn.SiLU(), nn.Linear(2048, 2048), nn.SiLU(), nn.Linear(2048, d))
            # Per-dimension standardization of the teacher (EMA over valid training tokens). Without it the
            # post-ReLU ST-GCN feature is dominated by its mean direction: in the 11-18 smoke run the cosine went
            # 0 -> 0.65 within ~14 optimizer steps and then sat at 0.68, i.e. the loss mostly rewarded the constant
            # component. (DINOv2's x_norm_patchtokens in REPA are LayerNormed.)
            self.repa_target_norm = getattr(args, "repa_target_norm", "ema")
            self.register_buffer("repa_tmean", torch.zeros(d))
            self.register_buffer("repa_tvar", torch.ones(d))
            self.register_buffer("repa_tcount", torch.zeros(()))

    # ------------------------------------------------------------- SLT side
    def slt_forward(self, src_input, tgt_input):
        if "signsmd_text" in src_input:
            return Uni_Sign_SignSMD.forward(self, src_input, tgt_input)
        return super(Uni_Sign_Unified, self).forward(src_input, tgt_input)

    # ------------------------------------------------------------- SLG side
    @staticmethod
    def _target_time(retr, non_pad):
        """(B, R) latent step each retrieved token falls on: clips stitched in word order with a 1-token gap, the
        timeline scaled to the sample's length (MoMADiff RagMaskLatentTransformer._target_time)."""
        valid = retr["mask"]
        n_motion = non_pad.sum(1, keepdim=True).float()
        if "lpos" in retr:                # --rag_slots: clip-less words keep their own span (RagBankUnified.batch)
            t = retr["lpos"].float() * (n_motion - 1).clamp(min=0) / (retr["ltotal"] - 1).clamp(min=1).float()
            return t.round().long().clamp(min=0, max=non_pad.shape[1] - 1)
        stitched = (torch.cumsum(valid.long(), 1) - 1).clamp(min=0) + retr["seg"]
        total = valid.sum(1, keepdim=True) + retr["seg"].masked_fill(~valid, 0).amax(1, keepdim=True)
        t = stitched.float() * (n_motion - 1).clamp(min=0) / (total - 1).clamp(min=1).float()
        return t.round().long().clamp(min=0, max=non_pad.shape[1] - 1)

    def _draft(self, retr, non_pad):
        """(B, L, D) retrieved latents at their target steps (mean where several land) and the (B, L) steps covered."""
        tpos = self._target_time(retr, non_pad)
        valid = retr["mask"]
        B, L = non_pad.shape
        draft = torch.zeros(B, L, LATENT_DIM, device=valid.device)
        count = torch.zeros(B, L, device=valid.device)
        draft.scatter_add_(1, tpos[..., None].expand(-1, -1, LATENT_DIM), retr["lat"] * valid[..., None])
        count.scatter_add_(1, tpos, valid.float())
        if "cw" not in retr:
            return draft / count.clamp(min=1)[..., None], count > 0
        # --rag_copy_unit_w: (B, L) copy weight per covered step = mean weight of the tokens landing there
        w = torch.zeros(B, L, device=valid.device).scatter_add_(1, tpos, retr["cw"] * valid.float())
        return draft / count.clamp(min=1)[..., None], count > 0, w / count.clamp(min=1)

    def _encoder_cond(self, text_embeds, text_mask, latents, masked, non_pad, retr=None, retr_valid=None,
                      repa=False):
        """repa=True also stores the slot positions' residual stream after block repa_layer in self._repa_h."""
        if retr is None:
            assert not repa, "REPA is implemented for the retrieval path only"
            return super()._encoder_cond(text_embeds, text_mask, latents, masked, non_pad)
        num_steps = latents.shape[1]
        slots = self.latent_in_proj(latents)
        slots = torch.where(masked.unsqueeze(-1), self.mask_emb.to(slots.dtype), slots)
        slots = slots * non_pad.unsqueeze(-1).to(slots.dtype)
        slots = slots + self.latent_pos_pe[:num_steps].to(slots.dtype)
        r = self.latent_in_proj(retr["lat"].to(slots.dtype))
        r = r + self.retr_type_emb.to(r.dtype) + self.retr_unit_emb(retr["seg"]).to(r.dtype) \
            + self.latent_pos_pe[self._target_time(retr, non_pad)].to(r.dtype)
        out = self.mt5_model.encoder(
            inputs_embeds=torch.cat([text_embeds, r, slots], dim=1),
            attention_mask=torch.cat([text_mask, retr_valid.long(), non_pad.long()], dim=1),
            output_hidden_states=repa,
        )
        offset = text_embeds.shape[1] + r.shape[1]
        if repa:
            self._repa_h = out.hidden_states[self.repa_layer][:, offset:]
        return self.cond_out_head(out.last_hidden_state[:, offset:])

    @torch.no_grad()
    def _repa_teacher(self, src_input, num_steps):
        """(B, num_steps, d) ST-GCN representation of the ground-truth pose, mean over each latent step's 4 frames."""
        posproj, pre = self.encode_pose(src_input, return_pre_proj=True)
        feats = (posproj if self.repa_target == "posproj" else pre).float()   # stgcn / shubert: before the projection
        need = num_steps * DOWNSAMPLE_FACTOR
        if feats.shape[1] < need:   # clips shorter than one latent step are edge-padded by encode_gt_latents too
            feats = torch.cat([feats, feats[:, -1:].expand(-1, need - feats.shape[1], -1)], dim=1)
        feats = feats[:, :need]
        return feats.reshape(feats.shape[0], num_steps, DOWNSAMPLE_FACTOR, -1).mean(2)

    @torch.no_grad()
    def _repa_standardize(self, target, valid, momentum=0.01):
        if self.repa_target_norm == "none":
            return target
        if self.training:
            tok = target[valid]
            m, v = tok.mean(0), tok.var(0, unbiased=False)
            if self.repa_tcount.item() == 0:
                self.repa_tmean.copy_(m)
                self.repa_tvar.copy_(v)
            else:
                self.repa_tmean.lerp_(m, momentum)
                self.repa_tvar.lerp_(v, momentum)
            self.repa_tcount.add_(1)
        return (target - self.repa_tmean) / (self.repa_tvar + 1e-5).sqrt()

    def _repa_loss(self, src_input, sel, valid):
        """mean over samples of mean over selected slots of (1 - cos(MLP(h), s)); the REPA repo's negative cosine.
        valid: (B, L) valid latent steps, for the teacher's standardization statistics."""
        target = self._repa_standardize(self._repa_teacher(src_input, sel.shape[1]), valid)
        pred = self.repa_proj(self._repa_h.float())
        cos = nn.functional.cosine_similarity(pred, target, dim=-1)          # (B, L)
        has = sel.any(1)
        per = ((1 - cos) * sel).sum(1) / sel.sum(1).clamp(min=1)
        self._repa_h = None
        return per[has].mean(), cos.detach()[sel].mean()

    def forward_t2p(self, src_input, tgt_input):
        if self.rag_bank is None:
            return super().forward_t2p(src_input, tgt_input)
        latents, latent_lens = self.encode_gt_latents(src_input, sample=True)
        B, L, _ = latents.shape
        device = latents.device
        non_pad = lengths_to_mask(latent_lens, L)

        probs = cosine_schedule(uniform((B,), device=device))
        if self.training and self.full_mask_prob > 0:
            probs = torch.where(torch.rand(B, device=device) < self.full_mask_prob, torch.ones_like(probs), probs)
        num_masked = (latent_lens.float() * probs).round().clamp(min=1)
        scores = torch.rand((B, L), device=device).masked_fill(~non_pad, 2.0)
        mask = scores.argsort(dim=-1).argsort(dim=-1) < num_masked.unsqueeze(-1)

        text_embeds, text_mask = self._embed_t2p_text(tgt_input["gt_sentence"], device)
        text_dropped = torch.zeros(B, dtype=torch.bool, device=device)
        if self.training and self.cond_drop_prob > 0:
            drop = torch.rand(B, device=device) < self.cond_drop_prob
            text_mask = text_mask * (~drop).long().unsqueeze(-1)
            text_dropped = drop
        names = list(src_input["name_batch"])
        retr = self.rag_bank.batch(names, self.training, device)
        kept = torch.ones(B, 1, dtype=torch.bool, device=device)
        if self.training and self.retr_drop_prob > 0:
            kept = torch.rand(B, 1, device=device) >= self.retr_drop_prob
        valid = retr["mask"] & kept

        use_repa = self.repa_weight > 0 and self.training
        cond = self._encoder_cond(text_embeds, text_mask, latents, mask, non_pad, retr, valid, repa=use_repa)
        flat = latents.reshape(-1, LATENT_DIM)
        t, _ = self.schedule_sampler.sample(flat.shape[0], device)
        losses = self.train_diffusion.training_losses(
            self.diff_head, flat, t,
            model_kwargs={"y": {"mask": torch.ones(1, 1, device=device), "text_embed": cond.reshape(-1, LATENT_DIM)}})
        mflat = mask.reshape(-1)
        n_masked = mflat.sum().clamp(min=1)
        diff_loss = (losses["loss"] * mflat).sum() / n_masked
        loss, terms = diff_loss, {"t2p_diff_loss": diff_loss.detach()}

        if self.copy_weight > 0:
            draft, covered, *cw = self._draft(retr, non_pad)
            rows = kept | (~text_dropped).unsqueeze(-1) if self.copy_dropped else kept
            sel = mask & covered & rows
            if sel.any():
                pred = losses["pred_xstart"].reshape(B, L, LATENT_DIM)
                err = ((pred - draft) ** 2).sum(-1) * sel
                if cw:                       # --rag_copy_unit_w (idea B): readable clips are copied more
                    err = err * cw[0]
                copy = err.sum() / n_masked
                loss = loss + self.copy_weight * copy
                terms["t2p_copy_loss"] = copy.detach()

        if use_repa:
            repa, repa_cos = self._repa_loss(src_input, (non_pad & mask) if self.repa_mask_only else non_pad, non_pad)
            loss = loss + self.repa_weight * repa
            terms["t2p_repa_loss"] = repa.detach()
            terms["t2p_repa_cos"] = repa_cos

        if self.legib_weight > 0 and self.training and self.legib is not None:
            self._legib_nce = None
            g = self._legib_loss(tgt_input["gt_sentence"], names, latent_lens, retr)
            if g is not None:
                loss = loss + self.legib_weight * g
                terms["t2p_legib_ce"] = g.detach()
                if self._legib_nce is not None:      # then t2p_legib_ce = CE + contrast weight x NCE
                    terms["t2p_legib_nce"] = self._legib_nce
        self.last_terms = terms
        return {"loss": loss, **terms}

    def _decode_by_length(self, raw, lens):
        """Differentiable decode of raw latents (b, n, LATENT_DIM), every row from its own valid latents only (rows
        grouped by true length, as the parent's generate_pose), zero-padded to the longest row.
        12-09 fix: _legib_loss decoded the padded batch; the decoder's convolutions are not causal, so the latents
        of the padding changed the VALID frames of the shorter rows (script/checks/legib_decode_pad_check.py), and
        the reader's CE was computed on poses that inference (grouped decode) never produces."""
        lens = [int(l) for l in lens.tolist()]
        groups = {}
        for i, l in enumerate(lens):
            groups.setdefault(l, []).append(i)
        motion = None
        for l, rows in groups.items():
            dec = self.vae_decoder(raw[rows, :l])
            if motion is None:
                motion = dec.new_zeros(len(lens), max(lens) * DOWNSAMPLE_FACTOR, dec.shape[-1])
            motion[rows, :dec.shape[1]] = dec
        return motion

    def _legib_loss(self, sentences, names, latent_lens, retr):
        idx = self.legib.covered(names)
        if not idx:
            return None
        if len(idx) > self.legib_max:
            idx = sorted(np.random.choice(idx, self.legib_max, replace=False).tolist())
        device = latent_lens.device
        ml = latent_lens[idx]
        b, n = len(idx), int(ml.max())
        non_pad = lengths_to_mask(ml, n)
        sub_retr = {k: v[idx] for k, v in retr.items()}
        R = int(sub_retr["mask"].sum(1).max().clamp(min=1))
        sub_retr = {k: v[:, :R] for k, v in sub_retr.items()}
        text_embeds, text_mask = self._embed_t2p_text([sentences[i] for i in idx], device)
        valid = sub_retr["mask"]
        if self.legib_noretr_prob > 0:
            # --legib_noretr_prob (12-08, user: "鼓励模型生成样本，可以在loss上学到"): this share of the legibility
            # sentences is generated WITHOUT retrieval, so the reader's CE rewards the model's own generation, not
            # only copied clips (inference without retrieval = the same empty prefix)
            valid = valid & (torch.rand(b, 1, device=device) >= self.legib_noretr_prob)
        cond = self._encoder_cond(text_embeds, text_mask, torch.zeros(b, n, LATENT_DIM, device=device),
                                  non_pad.clone(), non_pad, sub_retr, valid).reshape(-1, LATENT_DIM)
        ac = torch.as_tensor(self.train_diffusion.alphas_cumprod, dtype=torch.float32, device=device)
        ts = torch.linspace(len(ac) - 1, 0, self.legib_steps, device=device).round().long()
        head = self.train_diffusion._wrap_model(self.diff_head)
        x = torch.randn(b * n, LATENT_DIM, device=device)
        for i, t in enumerate(ts):
            x0 = head(x, t.expand(b * n), y={"mask": torch.ones(1, 1, device=device), "text_embed": cond})
            if i + 1 < len(ts):
                a, a_next = ac[t], ac[ts[i + 1]]
                x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * (x - a.sqrt() * x0) / (1 - a).sqrt()
        raw = x0.reshape(b, n, LATENT_DIM) * self.latent_std + self.latent_mean
        motion = self._decode_by_length(raw, ml)             # NOT the padded batch: see _decode_by_length
        motion = motion * self.motion_std + self.motion_mean
        parts = self.motion_to_parts(motion, clip_coordinates=False)
        if self.legib_contrast > 0 and b >= 2:
            # --legib_contrast (idea A, 12-09): + weight x InfoNCE of each sentence over the generated poses of this
            # call (LegibSelfReader._contrast); the CE part is the same token-mean CE as the plain path
            ce, nce = self.legib.loss(parts, (ml * DOWNSAMPLE_FACTOR).tolist(), [names[i] for i in idx],
                                      sentences=[sentences[i] for i in idx], contrast=True)
            self._legib_nce = nce.detach()
            return ce + self.legib_contrast * nce
        return self.legib.loss(parts, (ml * DOWNSAMPLE_FACTOR).tolist(), [names[i] for i in idx],
                               sentences=[sentences[i] for i in idx])

    @torch.no_grad()
    def generate_pose(self, sentences, frame_lens, timesteps=9, cond_scale=3.0, clip_coordinates=True, names=None):
        """Parent's MAR + DDIM generation with the retrieved tokens in both CFG branches (retrieval is kept in the
        unconditional branch, so guidance acts on the text only, as RAGs)."""
        if self.rag_bank is None or names is None:
            return super().generate_pose(sentences, frame_lens, timesteps, cond_scale, clip_coordinates)
        device = self.motion_mean.device
        retr = self.rag_bank.batch(list(names), False, device)
        orig = self._encoder_cond
        self._encoder_cond = lambda te, tm, la, ma, npad: orig(te, tm, la, ma, npad, retr, retr["mask"])
        try:
            return super().generate_pose(sentences, frame_lens, timesteps, cond_scale, clip_coordinates)
        finally:
            del self._encoder_cond

    # ------------------------------------------------------------ dispatch
    def forward(self, src_input, tgt_input, task=None, t2p_src_input=None, t2p_tgt_input=None,
                slt_weight=1.0, t2p_weight=1.0):
        task = task or self.default_task
        if task == "slt":
            return self.slt_forward(src_input, tgt_input)
        if task == "t2p":
            return self.forward_t2p(src_input, tgt_input)
        if task == "joint":
            slt_out = self.slt_forward(src_input, tgt_input)
            t2p_out = self.forward_t2p(t2p_src_input, t2p_tgt_input)
            out = {"loss": slt_weight * slt_out["loss"] + t2p_weight * t2p_out["loss"],
                   "slt_loss": slt_out["loss"].detach(), "t2p_loss": t2p_out["loss"].detach()}
            out.update({k: v for k, v in t2p_out.items() if k.startswith("t2p_")})
            return out
        raise ValueError(f"unknown task {task!r} (expected 'slt', 't2p' or 'joint')")
