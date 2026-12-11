"""Pose-only SHuBERT (~/Workplace/SHuBERT, shubert_pose/) as the SLT pose encoder of the unified model
(doc/signrag_progress.md 11-18; user: "pose版本的shubert ... 比stgcn效果更好", "从rl之后的这个checkpoint开始训").

Dependency-free port (the Uni-Sign environment has no fairseq): parameter names equal the `encoder.*` keys of the
translation checkpoints (/data/hwu/shubert_repo/3stream/checkpoint_best_{sft,rl}.pth), whose layers are wrapped as
`encoder.layers.N.layer.*` (shubert_pose.wlasl.CheckpointLayer). The forward follows fairseq wav2vec2
TransformerEncoder with layer_norm_first=False, conv_pos 128 / 16 groups, required_seq_len_multiple 2, post-norm
layers, GELU. Correctness is checked end to end: How2Sign test BLEU-4 of the RL checkpoint must come out at 15.95.

Input contract `sign69-nose-centered-v1` (SHuBERT scripts/prepare_youtubeasl_pack.convert_sign69): three streams per
frame, body 14 = 7 joints (nose, shoulders, elbows, wrists) relative to the nose in units of (6, 7) half shoulder
widths; each hand 42 = 21 joints relative to its wrist in half shoulder widths, a missing hand is all zeros.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

STREAMS = ("body", "left_hand", "right_hand")
STREAM_DIMS = {"body": 14, "left_hand": 42, "right_hand": 42}
SRC_KEYS = {"body": "shubert_body", "left_hand": "shubert_left", "right_hand": "shubert_right"}
# COCO-WholeBody-133 -> the 69 joints (same set and order as Uni-Sign's body / left / right / face_all parts)
INDICES = ([0] + list(range(3, 11)) + list(range(91, 133)) + list(range(23, 40, 2)) + list(range(83, 91)) + [53])
BODY = [0, 3, 4, 5, 6, 7, 8]
HANDS = {"left_hand": slice(9, 30), "right_hand": slice(30, 51)}
MAX_FRAMES = 256


# ------------------------------------------------------------------ input normalization (numpy, exact copy)
def fill_missing(values, valid):
    """Hold the last valid row; rows before the first valid one take its value; no valid row gives zeros."""
    if not valid.any():
        return np.zeros_like(values)
    index = np.where(valid, np.arange(len(valid)), -1)
    index = np.maximum.accumulate(index)
    index[index < 0] = np.argmax(valid)
    return values[index]


def convert_sign69(raw, threshold=0.3):
    """[T, 69, 3] pixel xy + confidence -> {stream: [T, D] float32} (SHuBERT convert_sign69 without the face)."""
    valid = np.isfinite(raw).all(-1) & (raw[..., 2] > threshold)
    xy = np.where(valid[..., None], raw[..., :2], 0).astype(np.float32)
    nose, left, right = [fill_missing(xy[:, j], valid[:, j]) for j in (0, 3, 4)]
    unit = np.linalg.norm(right - left, axis=-1) / 2
    if not valid[:, [0, 3, 4]].any(0).all() or not (unit > 1e-6).any():
        return {s: np.zeros((len(raw), d), np.float32) for s, d in STREAM_DIMS.items()}
    unit = fill_missing(unit, unit > 1e-6)[:, None]
    body = np.stack([fill_missing(xy[:, j], valid[:, j]) for j in BODY], axis=1)
    body = (body - nose[:, None]) / (unit[:, None] * np.array([6, 7], np.float32))
    body *= valid[:, BODY].any(0)[None, :, None]
    streams = {"body": body.reshape(len(raw), 14)}
    for stream, joints in HANDS.items():
        hand, seen = xy[:, joints], valid[:, joints]
        detected = seen[:, 0] & (seen.mean(-1) >= 0.5)
        hand = (hand - hand[:, :1]) / unit[:, None]
        streams[stream] = np.where((seen & detected[:, None])[..., None], hand, 0).reshape(len(raw), 42)
    return {s: np.ascontiguousarray(v, dtype=np.float32) for s, v in streams.items()}


def streams_from_pickle(pose, frame_index):
    """Streams of a Uni-Sign RTMPose pickle at absolute frame indices `frame_index`. As in SHuBERT's
    prepare_openasl_translation.convert_record, the whole [start, end) clip is normalized first (hold-last filling
    runs over the full clip) and frames are picked afterwards. Returns {shubert_*: FloatTensor [T, J, 2]}."""
    xy, score = np.asarray(pose["keypoints"]), np.asarray(pose["scores"])
    if xy.ndim == 4:
        xy, score = xy[:, 0], score[:, 0]
    begin, end = int(pose.get("start", 0)), int(pose.get("end", len(score)))
    raw = np.concatenate((xy[begin:end, INDICES], score[begin:end, INDICES, None]), axis=-1)
    streams = convert_sign69(raw)
    pick = np.asarray(frame_index) - begin
    return {SRC_KEYS[s]: torch.from_numpy(v[pick]).reshape(len(pick), -1, 2) for s, v in streams.items()}


def shubert_frame_indices(length, maximum, training):
    """SHuBERT translation_data.frame_indices: all frames up to `maximum`; else one random frame per bin (train) or
    a linspace (eval)."""
    if length <= maximum:
        return np.arange(length)
    if not training:
        return np.linspace(0, length - 1, maximum, dtype=np.int64)
    edges = np.linspace(0, length, maximum + 1, dtype=np.int64)
    return np.array([np.random.randint(b, e) for b, e in zip(edges[:-1], edges[1:])])


# ------------------------------------------------------------------ differentiable: Uni-Sign parts -> streams
def parts_to_streams(parts):
    """Uni-Sign part dict (crop_scale-normalized body, wrist-relative hands / scale; [B, T, V, >=2]) -> SHuBERT
    streams {name: [B, T, D]}, differentiable; for generated pose (every joint present, no confidence gating).
    With s the clip's crop scale in pixels, body_n = 2 (p - o) / s - 1 and hand_n = (h - wrist) / s, so the half
    shoulder width is u_n = 2 u_px / s in body_n units and (h - wrist) / u_px = 2 hand_n / u_n."""
    body = parts["body"][..., :2].float()
    nose = body[:, :, 0:1]
    unit = ((body[:, :, 4] - body[:, :, 3]).norm(dim=-1) / 2).clamp(min=1e-3)[..., None, None]     # [B, T, 1, 1]
    b = (body[:, :, BODY] - nose) / (unit * body.new_tensor([6.0, 7.0]))
    out = {"body": b.flatten(2)}
    for stream, part in (("left_hand", "left"), ("right_hand", "right")):
        out[stream] = (parts[part][..., :2].float() * 2 / unit).flatten(2)
    return out


# ------------------------------------------------------------------ encoder
class _Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.k_proj, self.v_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.q_proj, self.out_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)

    def forward(self, x, padding_mask):
        B, T, C = x.shape
        split = lambda t: t.view(B, T, self.heads, C // self.heads).transpose(1, 2)
        mask = None if padding_mask is None else ~padding_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x)),
                                           attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(y.transpose(1, 2).reshape(B, T, C))


class _Layer(nn.Module):
    def __init__(self, dim, ffn, heads, dropout, attention_dropout):
        super().__init__()
        self.self_attn = _Attention(dim, heads, attention_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1, self.fc2 = nn.Linear(dim, ffn), nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, padding_mask):
        x = self.self_attn_layer_norm(x + self.drop(self.self_attn(x, padding_mask)))
        return self.final_layer_norm(x + self.drop(self.fc2(F.gelu(self.fc1(x)))))


class _Wrapped(nn.Module):
    """Keeps the checkpoints' `layers.N.layer.*` names; activation checkpointing when training."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x, padding_mask):
        if self.training and torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(self.layer, x, padding_mask, use_reentrant=False)
        return self.layer(x, padding_mask)


class _Transformer(nn.Module):
    def __init__(self, dim=768, ffn=3072, heads=12, layers=12, conv_pos=128, conv_groups=16, dropout=0.1):
        super().__init__()
        conv = nn.Conv1d(dim, dim, conv_pos, padding=conv_pos // 2, groups=conv_groups)
        self.pos_conv = nn.Sequential(nn.utils.weight_norm(conv, name="weight", dim=2))
        self.layers = nn.ModuleList([_Wrapped(_Layer(dim, ffn, heads, dropout, dropout)) for _ in range(layers)])
        self.layer_norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, padding_mask):
        x = x.masked_fill(padding_mask[..., None], 0)
        pos = F.gelu(self.pos_conv(x.transpose(1, 2))[..., :-1]).transpose(1, 2)      # SamePad for the even kernel
        x = self.layer_norm(x + pos)
        frames = x.shape[1]
        if frames % 2:                                                                 # required_seq_len_multiple 2
            x = F.pad(x, (0, 0, 0, 1))
            padding_mask = F.pad(padding_mask, (0, 1), value=True)
        x = self.drop(x)
        for layer in self.layers:
            x = layer(x, padding_mask)
        return x[:, :frames]


class PoseSHuBERTEncoder(nn.Module):
    def __init__(self, embed=256, dim=768, codebook=256):
        super().__init__()
        self.input_norms = nn.ModuleDict({s: nn.LayerNorm(d) for s, d in STREAM_DIMS.items()})
        self.projections = nn.ModuleDict({s: nn.Linear(d, embed) for s, d in STREAM_DIMS.items()})
        self.mask_embedding = nn.Parameter(torch.zeros(len(STREAMS), embed), requires_grad=False)    # pretraining only
        self.post_extract_proj = nn.Linear(len(STREAMS) * embed, dim)
        self.encoder = _Transformer(dim=dim)
        self.heads = nn.ModuleDict({s: nn.Linear(dim, codebook) for s in STREAMS})                   # pretraining only
        self.heads.requires_grad_(False)

    def forward(self, source, padding_mask):
        """source {stream: [B, T, D]}, padding_mask bool [B, T] (True = padding) -> [B, T, 768]."""
        x = torch.cat([self.projections[s](self.input_norms[s](source[s])) for s in STREAMS], dim=-1)
        return self.encoder(self.post_extract_proj(x), padding_mask)
