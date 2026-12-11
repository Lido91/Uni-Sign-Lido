"""Discrete pose tokenizer for the token-based SLG path (12-07; user: "可以不使用diffusion 转而使用tokenizer",
"你去看一下madis或者soke本机上面的，应该有tokenzier的仓库", "实现").

This is SOKE's 2D-pose tokenizer, ported so that its checkpoint runs here without the SOKE code or environment:
    SOKE/configs/deto_pose2d_3part.yaml, checkpoint DETO_POSE2D epoch 89 (trained 08-13 on the same How2Sign + OpenASL
    2D pose set as our KL-VAE, MoMADiff/datasets/How2SignOpenASLPose2D).
Three independent VQ-VAEs (SOKE/mGPT/archs/mgpt_vq.py, T2M-GPT style: conv encoder, EMA codebook, conv decoder), one
per part of the 138-D layout, in the NATIVE [-1, 1] coordinate space (no mean / std):
    body  dims   0:18   96 codes        lhand dims 18:60  192 codes        rhand dims 60:102  192 codes
The FACE (dims 102:138) has no tokenizer. One token = 4 frames (two stride-2 convolutions).

    export (needs SOKE's environment for the Lightning checkpoint):
        /home/student/hwu/miniconda3/envs/soke/bin/python pose_tokenizer.py export
    check against SOKE's own cached tokens and reconstructions:
        python pose_tokenizer.py check
"""
import sys

import torch
import torch.nn.functional as F
from torch import nn

SOKE_CKPT = "/data/hwu/soke_checkpoints/experiments/mgpt/DETO_POSE2D/checkpoints/min-how2sign_MPJPE2D_handepoch=89.ckpt"
DEFAULT_PATH = "/data/hwu/Uni_sign_repo/out/pose_tok/soke_pose2d_3part_epoch89.pth"
PARTS = (("body", 0, 18, 96), ("lhand", 18, 60, 192), ("rhand", 60, 102, 192))     # name, dim start, dim end, codes
TOKEN_DIMS = 102
UNIT = 4                                                                           # frames per token


class _ResBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(width, width, 3, 1, dilation, dilation)
        self.conv2 = nn.Conv1d(width, width, 1, 1, 0)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class _Resnet1D(nn.Module):
    def __init__(self, width, depth, growth, reverse=True):
        super().__init__()
        blocks = [_ResBlock(width, growth ** d) for d in range(depth)]
        self.model = nn.Sequential(*(blocks[::-1] if reverse else blocks))

    def forward(self, x):
        return self.model(x)


class _Quantizer(nn.Module):
    def __init__(self, codes, dim):
        super().__init__()
        self.register_buffer("codebook", torch.zeros(codes, dim))


class _VQVae(nn.Module):
    """Same module tree (hence the same state-dict keys) as SOKE's VQVae with down_t 2, stride 2, width 512, depth 3,
    dilation growth 3, relu, no norm."""

    def __init__(self, nfeats, codes, width=512, down_t=2, depth=3, growth=3):
        super().__init__()
        enc = [nn.Conv1d(nfeats, width, 3, 1, 1), nn.ReLU()]
        for _ in range(down_t):
            enc.append(nn.Sequential(nn.Conv1d(width, width, 4, 2, 1), _Resnet1D(width, depth, growth)))
        enc.append(nn.Conv1d(width, width, 3, 1, 1))
        dec = [nn.Conv1d(width, width, 3, 1, 1), nn.ReLU()]
        for _ in range(down_t):
            dec.append(nn.Sequential(_Resnet1D(width, depth, growth), nn.Upsample(scale_factor=2, mode="nearest"),
                                     nn.Conv1d(width, width, 3, 1, 1)))
        dec += [nn.Conv1d(width, width, 3, 1, 1), nn.ReLU(), nn.Conv1d(width, nfeats, 3, 1, 1)]
        self.encoder, self.decoder = nn.Module(), nn.Module()
        self.encoder.model, self.decoder.model = nn.Sequential(*enc), nn.Sequential(*dec)
        self.quantizer = _Quantizer(codes, width)

    def encode(self, x):                                    # [B, T, nfeats] -> [B, T / 4] code indices
        z = self.encoder.model(x.permute(0, 2, 1)).permute(0, 2, 1)
        book = self.quantizer.codebook
        dist = (z ** 2).sum(-1, keepdim=True) - 2 * z @ book.t() + (book ** 2).sum(-1)
        return dist.argmin(-1)

    def decode(self, idx):                                  # [B, L] -> [B, 4 L, nfeats]
        return self.decoder.model(F.embedding(idx, self.quantizer.codebook).permute(0, 2, 1)).permute(0, 2, 1)


class PoseTokenizer(nn.Module):
    """Frozen. tokens: LongTensor [B, L, 3] (body, lhand, rhand); motion: [B, T, 102] native coordinates."""

    def __init__(self, path=DEFAULT_PATH):
        super().__init__()
        self.vq = nn.ModuleDict({name: _VQVae(e - s, codes) for name, s, e, codes in PARTS})
        self.load_state_dict(torch.load(path, map_location="cpu")["state_dict"], strict=True)
        self.eval().requires_grad_(False)
        self.sizes = tuple(codes for *_, codes in PARTS)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def encode(self, motion, frame_lens):
        """Each sample is encoded at its own length, cut to a multiple of 4 frames (padding would leak into the
        non-causal convolutions). Returns tokens [B, max L, 3] (0 where padded) and token lengths [B]."""
        lens = [max(int(l) // UNIT * UNIT, UNIT) for l in frame_lens.tolist()]
        groups = {}
        for i, l in enumerate(lens):
            groups.setdefault(l, []).append(i)
        out = torch.zeros(len(lens), max(lens) // UNIT, len(PARTS), dtype=torch.long, device=motion.device)
        for l, idx in groups.items():
            chunk = motion[idx, :l].float()
            if chunk.shape[1] < l:
                chunk = torch.cat([chunk, chunk[:, -1:].expand(-1, l - chunk.shape[1], -1)], 1)
            for p, (name, s, e, _) in enumerate(PARTS):
                out[idx, :l // UNIT, p] = self.vq[name].encode(chunk[..., s:e])
        return out, torch.tensor([l // UNIT for l in lens], device=motion.device)

    @torch.no_grad()
    def decode(self, tokens, token_lens):
        """tokens [B, L, 3] -> motion [B, 4 max L, 102] (zeros beyond a sample's length), decoded per length."""
        lens = [max(int(l), 1) for l in token_lens.tolist()]
        groups = {}
        for i, l in enumerate(lens):
            groups.setdefault(l, []).append(i)
        out = torch.zeros(len(lens), max(lens) * UNIT, TOKEN_DIMS, device=tokens.device)
        for l, idx in groups.items():
            for p, (name, s, e, _) in enumerate(PARTS):
                out[idx, :l * UNIT, s:e] = self.vq[name].decode(tokens[idx, :l, p])
        return out


def export(path=DEFAULT_PATH):
    import os
    sd = torch.load(SOKE_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    pre = "vq_manager.vae_modules."
    keep = {"vq." + k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    model = nn.Module()
    model.vq = nn.ModuleDict({name: _VQVae(e - s, codes) for name, s, e, codes in PARTS})
    missing, unexpected = model.load_state_dict(keep, strict=False)
    assert not missing, missing
    print("keys of the checkpoint that the port does not hold (training-only EMA statistics):", unexpected)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "source": SOKE_CKPT, "parts": PARTS}, path)
    print(f"wrote {path}: {sum(v.numel() for v in model.state_dict().values()) / 1e6:.1f} M values")


def check(n=200):
    """The port against SOKE's own outputs on How2Sign test: cached token ids and saved reconstructions."""
    import glob
    import os
    import pickle

    import numpy as np
    root = "/home/student/hwu/Workplace/MoMADiff/datasets/How2SignOpenASLPose2D"
    recon = "/home/student/hwu/Workplace/SOKE/results/mgpt/DETO_POSE2D/test_rank_0"
    tok = PoseTokenizer()
    same = total = 0
    err_port, err_soke, diff = [], [], []
    for f in sorted(glob.glob(f"{recon}/how2sign__*.pkl"))[:n]:
        name = os.path.basename(f)[:-4]
        raw = np.load(f"{root}/new_joint_vecs/{name}.npy")               # [T, 207] = 69 joints x (x, y, conf)
        x = torch.from_numpy(raw.reshape(len(raw), 69, 3)[..., :2].reshape(len(raw), 138)[:, :TOKEN_DIMS])
        x = x.float()[None]
        ids, lens = tok.encode(x, torch.tensor([x.shape[1]]))
        cached = torch.from_numpy(np.load(f"{root}/TOKENS_h2s_openasl_pose2d_3part_epoch89/how2sign/{name}.npy"))
        if cached.shape == ids.shape:
            same += int((cached == ids).sum())
            total += ids.numel()
        rec = tok.decode(ids, lens)[0].numpy()
        soke = pickle.load(open(f, "rb"))
        T = min(len(rec), len(soke["feats_rst"]))
        err_port.append(np.abs(rec[:T] - x[0, :T].numpy()).mean())
        err_soke.append(np.abs(soke["feats_rst"][:T] - soke["feats_ref"][:T]).mean())
        diff.append(np.abs(rec[:T] - soke["feats_rst"][:T]).max())
    print(f"{n} How2Sign test sentences: token ids equal to SOKE's cache {same}/{total}; mean |recon - GT| port "
          f"{np.mean(err_port):.5f}, SOKE {np.mean(err_soke):.5f}; max |port recon - SOKE recon| {np.max(diff):.2e}")


if __name__ == "__main__":
    {"export": export, "check": check}[sys.argv[1]]()
