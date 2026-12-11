"""Unified bidirectional model with the pose-only SHuBERT encoder as the SLT pose branch (doc/signrag_progress.md
11-18; user: "从rl之后的这个checkpoint开始训", "一起加就行了" = REPA + legibility in stage 2).

SLT:   [translate prompt][SHuBERT(body, left hand, right hand) -> Linear(768, 768)] -> shared mT5 -> text
       (the input contract of SHuBERT's PoseMT5; the prompt string is the same as Uni-Sign's).
SLG:   unchanged Uni_Sign_Unified_RAG (shared mT5 encoder over [caption][retrieved latents][latent slots]).
REPA:  --repa_target shubert: teacher = the SHuBERT encoder's final per-frame output (768-D, before the projection)
       of the ground-truth pose, mean over each latent step's 4 frames.
Legibility: LegibReaderSHuBERT = a frozen copy of a full SHuBERT translator (encoder + projection + mT5) reads the
       generator's few-step output (VAE-decoded pose -> shubert_port.parts_to_streams, differentiable).

The inherited ST-GCN modules stay in the module tree (unused, never run) so the stage / checkpoint plumbing of
train_unified.py keeps working; `shubert`, `shubert_proj` are the live SLT-side modules.
"""
import torch
from torch import nn

from models import Uni_Sign
from models_unified import POSE2D_PART_ORDER
from models_signsmd import Uni_Sign_SignSMD
from models_unified_rag import Uni_Sign_Unified_RAG
from shubert_port import MAX_FRAMES, SRC_KEYS, STREAMS, PoseSHuBERTEncoder, parts_to_streams

SHUBERT_PREFIXES = ("shubert.", "shubert_proj.")
STGCN_PREFIXES = ("proj_linear.", "gcn_modules.", "fusion_gcn_modules.", "pose_proj.", "part_para")
# SHuBERT pretraining-only parameters (requires_grad False, unused by the SLT forward): absent from checkpoints saved
# with get_requires_grad_dict (e.g. rft_grpo.py RL runs), so loading may skip them
UNUSED_PREFIXES = STGCN_PREFIXES + ("shubert.mask_embedding", "shubert.heads.")


def convert_shubert_state(state):
    """SHuBERT translation checkpoint keys (encoder.*, projection.*, mt5_model.*) -> this model's names."""
    out = {}
    for k, v in state.items():
        if k.startswith("encoder."):
            out["shubert." + k[len("encoder."):]] = v
        elif k.startswith("projection."):
            out["shubert_proj." + k[len("projection."):]] = v
        else:
            out[k] = v
    return out


class SHuBERTPoseMixin:
    def _init_shubert(self):
        self.shubert = PoseSHuBERTEncoder()
        self.shubert_proj = nn.Linear(768, self.get_llm_hidden_size())

    def encode_pose(self, src_input, part_text_features=None, return_pre_proj=False):
        padding = ~src_input["attention_mask"].bool()
        source = {s: src_input[SRC_KEYS[s]].flatten(2).to(self.shubert_proj.weight.dtype) for s in STREAMS}
        feats = self.shubert(source, padding)
        embeds = self.shubert_proj(feats).masked_fill(padding[..., None], 0)
        return (embeds, feats) if return_pre_proj else embeds


class Uni_Sign_SHuBERT(SHuBERTPoseMixin, Uni_Sign):
    """SLT only: for the grafting check (reproduce the SHuBERT checkpoint's How2Sign BLEU-4 inside Uni-Sign)."""

    def __init__(self, args):
        super().__init__(args)
        self._init_shubert()


class Uni_Sign_SignSMD_SHuBERT(SHuBERTPoseMixin, Uni_Sign_SignSMD):
    """SLT policy for rft_grpo.py --pose_encoder shubert (11-20, user: "你能在154上面做一个rl吗"). Input contract of
    SHuBERT's PoseMT5: [translate prompt][SHuBERT -> Linear] with NO hint segment, so an all-empty hint batch goes
    through Uni_Sign.forward (rft_grpo.encoder_inputs skips the segment via `skip_empty_desc`). The unused ST-GCN
    modules are frozen (not optimised, not saved)."""
    skip_empty_desc = True

    def __init__(self, args):
        super().__init__(args)
        self._init_shubert()
        for n, p in self.named_parameters():
            if n.startswith(STGCN_PREFIXES):
                p.requires_grad_(False)

    def forward(self, src_input, tgt_input):
        if not any(src_input.get("signsmd_text") or [""]):
            return Uni_Sign.forward(self, src_input, tgt_input)
        return Uni_Sign_SignSMD.forward(self, src_input, tgt_input)


class Uni_Sign_Unified_SHuBERT(SHuBERTPoseMixin, Uni_Sign_Unified_RAG):
    def __init__(self, args):
        super().__init__(args)
        self._init_shubert()


class LegibReaderSHuBERT:
    """One frozen SHuBERT translator reads every sentence (a plain object: not a submodule, never saved)."""

    def __init__(self, checkpoint, args, device, max_frames=MAX_FRAMES):
        import argparse
        rargs = argparse.Namespace(**vars(args))
        rargs.label_smoothing, rargs.rgb_support = 0.0, False
        m = Uni_Sign_SHuBERT(rargs)
        state = torch.load(checkpoint, map_location="cpu")
        ret = m.load_state_dict(convert_shubert_state(state.get("model", state)), strict=False)
        bad = [k for k in ret.missing_keys if not k.startswith(STGCN_PREFIXES)]
        assert not bad and not ret.unexpected_keys, (bad[:5], ret.unexpected_keys[:5])
        m.to(device).eval()
        m.requires_grad_(False)
        self.reader, self.max_frames = m, max_frames

    def covered(self, names):
        return list(range(len(names)))

    def loss(self, parts, lengths, names, sentences=None):
        """parts: Uni-Sign part dict (B, T, V, 3) of de-normalized generated pose; lengths in frames."""
        device = parts["body"].device
        new = [min(int(l), self.max_frames) for l in lengths]
        n_max = max(new)
        picked = {}
        for part in POSE2D_PART_ORDER[:3]:
            rows = []
            for i, nl in enumerate(new):
                l = int(lengths[i])
                t = (torch.arange(l, device=device) if l <= nl else
                     torch.linspace(0, l - 1, nl, device=device).long())
                rows.append(parts[part][i, torch.cat([t, t[-1:].expand(n_max - len(t))])])
            picked[part] = torch.stack(rows)
        streams = parts_to_streams(picked)
        lt = torch.tensor(new, device=device)
        src = {SRC_KEYS[s]: v for s, v in streams.items()}
        src["attention_mask"] = (torch.arange(n_max, device=device)[None] < lt[:, None]).long()
        out = self.reader(src, {"gt_sentence": list(sentences), "gt_gloss": [""] * len(new)})
        return out["loss"].float()
