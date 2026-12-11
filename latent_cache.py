"""Pre-computed KL-VAE posterior moments of the ground-truth pose of every TRAIN sentence (user 11-24: "应该把答案也
存起来确实"). The frozen encoder gives the same moments every time a sentence is used, and encoding them online (one
call per unique length in the batch) was ~0.19 s of a 0.65 s training step.

What is stored is the encoder output itself, [tokens, 2 * 512] = (mean, logvar), float32, so training still draws a
fresh posterior sample per step (mean + exp(0.5 logvar) eps), exactly as the online path and as MoMADiff.

Layout of a cache directory (built by build_latent_cache.py):
    moments.f32   raw float32, [total_tokens, 1024], sentences concatenated
    offsets.npy   int64 [n + 1]
    names.json    sentence names, the order of offsets
    meta.json     dataset, split, max_length, frame_sampling, vae_checkpoint, n, tokens; written LAST (= complete)
Used by Uni_Sign_Unified_MoMA.encode_gt_latents; a batch with any unknown name or any length mismatch falls back to
the online encoder (e.g. the test split of the per-epoch loss).
"""
import json
import os

import numpy as np
import torch

ROOT = "/data/hwu/Uni_sign_repo/out/latent_cache"
MOMENT_DIM = 1024


def cache_dir(dataset, max_length, frame_sampling, split="train", root=ROOT):
    return f"{root}/{dataset}_{split}_len{max_length}_{frame_sampling}"


class LatentCache:
    def __init__(self, path):
        self.path = path
        self.meta = json.load(open(f"{path}/meta.json"))
        names = json.load(open(f"{path}/names.json"))
        self.offsets = np.load(f"{path}/offsets.npy")
        assert len(names) + 1 == len(self.offsets) == self.meta["n"] + 1
        self.index = {n: i for i, n in enumerate(names)}
        self.moments = np.memmap(f"{path}/moments.f32", dtype=np.float32, mode="r",
                                 shape=(int(self.meta["tokens"]), MOMENT_DIM))
        self.hits = self.misses = 0
        # The file lives on a spinning disk: with a cold page cache every step made ~64 random reads and a training
        # step took 0.90 s instead of 0.25 s (12-01). Read the file once, sequentially, in the background, so the
        # kernel keeps it in memory (20 GB for OpenASL; shared by all processes).
        import threading
        threading.Thread(target=self._warm, args=(f"{path}/moments.f32",), daemon=True).start()

    @staticmethod
    def _warm(path, chunk=64 << 20):
        try:
            with open(path, "rb", buffering=0) as f:
                while f.read(chunk):
                    pass
        except OSError:
            pass

    @classmethod
    def open_if_valid(cls, path, vae_checkpoint, max_length, frame_sampling):
        """The cache at `path`, or (None, reason) when it is absent, incomplete or made with other settings."""
        if not os.path.exists(f"{path}/meta.json"):
            return None, "no complete cache"
        meta = json.load(open(f"{path}/meta.json"))
        want = dict(vae_checkpoint=os.path.realpath(vae_checkpoint), max_length=int(max_length),
                    frame_sampling=frame_sampling)
        bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
        if bad:
            return None, f"settings differ (cache, run): {bad}"
        return cls(path), "ok"

    def entry(self, name):
        i = self.index.get(name)
        return None if i is None else (self.moments, int(self.offsets[i]), int(self.offsets[i + 1]))

    def lookup(self, names, token_lens):
        """names: list[str]; token_lens: list[int], the latent length the online encoder would give.
        Returns float32 moments [B, max(token_lens), 1024] (zero padded), or None when the batch is not fully cached."""
        idx = [self.index.get(n) for n in names]
        if any(i is None for i in idx) or any(
                int(self.offsets[i + 1] - self.offsets[i]) != int(t) for i, t in zip(idx, token_lens)):
            self.misses += 1
            return None
        self.hits += 1
        out = np.zeros((len(names), max(token_lens), MOMENT_DIM), dtype=np.float32)
        for b, (i, t) in enumerate(zip(idx, token_lens)):
            out[b, :t] = self.moments[self.offsets[i]:self.offsets[i + 1]]
        return torch.from_numpy(out)


class MergedLatentCache:
    """One LatentCache per dataset of a MergedSignDataset (merged Stage 1, 12-09); names are '<dataset>/<clip>'."""

    def __init__(self, caches):
        self.caches = caches
        self.meta = {"n": sum(c.meta["n"] for c in caches.values())}
        self.hits = self.misses = 0

    @classmethod
    def open_if_valid(cls, paths, vae_checkpoint, max_length, frame_sampling):
        caches = {}
        for ds, path in paths.items():
            c, why = LatentCache.open_if_valid(path, vae_checkpoint, max_length, frame_sampling)
            if c is None:
                return None, f"{ds}: {why}"
            caches[ds] = c
        return cls(caches), "ok"

    def lookup(self, names, token_lens):
        ents = []
        for n, t in zip(names, token_lens):
            ds, _, clip = n.partition("/")
            e = self.caches[ds].entry(clip) if ds in self.caches else None
            if e is None or e[2] - e[1] != int(t):
                self.misses += 1
                return None
            ents.append(e)
        self.hits += 1
        out = np.zeros((len(names), max(token_lens), MOMENT_DIM), dtype=np.float32)
        for b, (mm, a, z) in enumerate(ents):
            out[b, :z - a] = mm[a:z]
        return torch.from_numpy(out)
