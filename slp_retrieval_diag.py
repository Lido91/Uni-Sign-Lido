"""Retrieval-only sign production on How2Sign test (Stage 0 of RAG-MoMADiff).
No generator is trained: each test sentence's output pose is built only from retrieved training poses,
then judged like a generated one (back_translation_eval.py --mode pred_dir: back-translation BLEU with the
frozen How2Sign SLT judge, conf-masked DTW-MPJPE2D). It answers whether retrieved motion carries the
sentence's content before any model is asked to use it.
GT, sentence list (2,346) and lengths are those of the MoMADiff test dump, so the MoMADiff row is directly
comparable. The output length is the GT length (the same oracle MoMADiff gets).
Variants:
  mean        the corpus mean frame (KL-VAE meta mean), repeated
  random      a random How2Sign train clip
  sent        top-1 train sentence by CLIP ViT-B/32 cosine x exp(-0.1 * length gap) (ReMoDiffuse Eq. 4)
  word_h2s    content words of the sentence -> one mined How2Sign train word segment each, stitched in
              English order with 4-frame linear transitions
  word_dict   the same from the merged dictionary only (ASLLVD > WLASL > ASL Citizen)
  word_all    How2Sign segments, the dictionary for words without one
  oracle_own  the test clip's own mined word segments in their true order (upper bound of word stitching;
              uses the test video, not a valid system)
Dictionary clips are trimmed to the frames where a hand is up, then their body is moved and scaled so that
shoulder width and shoulder centre match the How2Sign train mean (dict_vae_recon.py: rest pose makes a WLASL
signer 28% smaller). Of 5 candidates per word, the one with the least hand jitter is used.
    $ENV_SOKE/bin/python slp_retrieval_diag.py clip --out_dir $OUT/slp_diag      # CLIP text features
    python slp_retrieval_diag.py build --variant word_all --out_dir $OUT/slp_diag
    bash script/slp_retrieval_diag.sh                                             # build + judge + summary
"""
import argparse
import glob
import gzip
import json
import os
import pickle
import random
from collections import defaultdict

import numpy as np

H2S_POSE = "./data/How2Sign/{}-pose-rtmpose-192"
H2S_LABELS = "./data/How2Sign/labels.{}"
MOMADIFF_DATA = "/home/student/hwu/Workplace/MoMADiff/datasets/How2SignOpenASLPose2D"
MOMADIFF_DUMP = ("/data/hwu/momadiff_repo/checkpoints/how2sign_openasl_pose2d/"
                 "Trans-B_EMA_h2s_openasl_pose2d_masked-only_diff1000/eval_default_ddim100/latest_ema/test_predictions")
VAE_META = "/data/hwu/momadiff_repo/checkpoints/how2sign/kl_vae_h2s_openasl_pose2d/meta"
DICT_INDEX = "/data/hwu/Uni_sign_repo/data/sign_dict/dict_index.csv"
SEGMENTS = "/data/hwu/Uni_sign_repo/out/signrag_retrieval/word_mining/h2s_mc1/segments.jsonl"
VARIANTS = ("gt", "mean", "random", "sent", "word_h2s", "word_dict", "word_all", "oracle_own")
DICT_PRIORITY = ("asllvd", "wlasl", "aslcitizen")
TRANSITION, FPS, LAMBDA = 4, 25.0, 0.1


def load_labels(split):
    return pickle.load(gzip.open(H2S_LABELS.format(split), "rb"))


# ------------------------------------------------------------------ CLIP (soke env)
def cmd_clip(args):
    import clip
    import torch
    model, _ = clip.load("ViT-B/32", device="cuda", jit=False)
    model.eval()
    out = {}
    for split in ("train", "test"):
        labels = load_labels(split)
        names = sorted(labels)
        feats = []
        with torch.no_grad():
            for i in range(0, len(names), 512):
                tok = clip.tokenize([labels[n]["text"] for n in names[i:i + 512]], truncate=True).cuda()
                f = model.encode_text(tok).float()
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        out[f"{split}_names"], out[f"{split}_feats"] = np.array(names), np.concatenate(feats).astype(np.float16)
        print(split, len(names))
    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(os.path.join(args.out_dir, "clip_text.npz"), **out)


# ------------------------------------------------------------------ pose helpers
def to_xy_conf(parts):
    """load_part_kp parts -> xy [T,69,2], conf [T,69] (body, left, right, face_all)."""
    packed = np.concatenate([parts[p].numpy() for p in ("body", "left", "right", "face_all")], axis=1)
    return packed[..., :2].astype(np.float32), packed[..., 2].astype(np.float32)


def resample(xy, L):
    """Linear resampling of [T,69,2] to L frames."""
    T = len(xy)
    if T == L:
        return xy
    pos = np.linspace(0, T - 1, L)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo)[:, None, None]
    return xy[lo] * (1 - w) + xy[hi] * w


def stitch(units, L):
    """Concatenate [T_i,69,2] units with linear transitions, then resample to L."""
    seq = []
    for i, u in enumerate(units):
        if i:
            a, b = seq[-1][-1], u[0]
            w = np.linspace(0, 1, TRANSITION + 2)[1:-1, None, None]
            seq.append(a[None] * (1 - w) + b[None] * w)
        seq.append(u)
    return resample(np.concatenate(seq), L)


def hand_jitter(xy, conf):
    """Mean second difference of the hands (body-relative joints 9..50) where 3 frames are confident."""
    h, m = xy[:, 9:51], conf[:, 9:51] > 0
    if len(h) < 3:
        return np.inf
    m3 = m[2:] & m[1:-1] & m[:-2]
    if not m3.any():
        return np.inf
    a = np.linalg.norm(h[2:] - 2 * h[1:-1] + h[:-2], axis=-1)
    return float(a[m3].mean())


def body_stats(xy, conf):
    """Mean shoulder width and shoulder centre (body joints 3, 4) over frames where both are confident."""
    ok = (conf[:, 3] > 0) & (conf[:, 4] > 0)
    if not ok.any():
        return None, None
    sh = xy[ok][:, [3, 4]]
    return float(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1).mean()), sh.mean(axis=(0, 1))


def match_body(xy, conf, target_width, target_centre):
    """Move/scale the body to the target shoulder width and centre; scale hand/face offsets by the same factor."""
    width, centre = body_stats(xy, conf)
    if not width:
        return xy
    k = target_width / width
    out = xy.copy()
    out[:, :9] = target_centre + k * (xy[:, :9] - centre)
    # hands and face are stored relative to their anchor, so they only scale
    out[:, 9:] = xy[:, 9:] * k
    return np.clip(out, -1, 1)


def active_span(pose):
    """Frames where a hand is up: a confident hand whose wrist is above shoulder line + 3 neck heights.
    The neck height (nose to shoulder line) is vertical, so the rule does not depend on the video's
    aspect ratio (keypoints are x/w, y/h)."""
    kp, sc = np.asarray(pose["keypoints"])[:, 0], np.asarray(pose["scores"])[:, 0]
    sh_y = kp[:, [5, 6], 1].mean(1)
    neck = float(np.median(sh_y - kp[:, 0, 1]))
    if neck <= 0:
        return 0, len(kp)
    active = np.zeros(len(kp), bool)
    for wrist, hand in ((9, slice(91, 112)), (10, slice(112, 133))):
        active |= (sc[:, hand].mean(1) > 0.4) & (kp[:, wrist, 1] < sh_y + 3 * neck)
    idx = np.nonzero(active)[0]
    if len(idx) < 4:
        return 0, len(kp)
    return max(0, idx[0] - 2), min(len(kp), idx[-1] + 3)


# ------------------------------------------------------------------ retrieval bank
class Bank:
    def __init__(self, args):
        import pandas as pd
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        from word_retrieval_h2s import GlossMatcher
        from signrag_common import norm_text
        self.norm_text, self.stop = norm_text, ENGLISH_STOP_WORDS
        segs = [json.loads(l) for l in open(SEGMENTS)]
        self.h2s = {}
        self.own = defaultdict(list)
        for s in segs:
            w = norm_text(s["word"])
            if s["subset"] == "train":
                if w not in self.h2s or s["p"] > self.h2s[w]["p"]:
                    self.h2s[w] = s
            elif s["subset"] == "test":
                self.own[s["clip"]].append(s)
        idx = pd.read_csv(DICT_INDEX)
        idx = idx[idx.pose_exists]
        self.dict_rows = defaultdict(list)
        for r in idx.itertuples():
            for a in str(r.aliases).split("|"):
                self.dict_rows[norm_text(a)].append(r)
        self.matcher = GlossMatcher(sorted(set(self.h2s) | set(self.dict_rows)))
        self.cache = {}
        self.target_width, self.target_centre = self._h2s_body_stats(args.seed)
        print(f"bank: {len(self.h2s)} words with H2S segments, {len(self.dict_rows)} dictionary words; "
              f"H2S train shoulder width {self.target_width:.3f}, centre {np.round(self.target_centre, 3)}")

    def _h2s_body_stats(self, seed):
        names = [n for n in open(f"{MOMADIFF_DATA}/train.txt").read().split() if n.startswith("how2sign__")]
        widths, centres = [], []
        for n in random.Random(seed).sample(names, 300):
            xy, conf = load_vec(n)
            w, c = body_stats(xy, conf)
            if w:
                widths.append(w)
                centres.append(c)
        return float(np.mean(widths)), np.mean(centres, axis=0)

    def words(self, text):
        """Bank words of a sentence in English order; a matched phrase claims its words."""
        toks = self.norm_text(text).split()
        claimed, hits = set(), []
        norm = " " + " ".join(toks) + " "
        for g, k in self.matcher.phrases.items():
            pos = norm.find(f" {k} ")
            if pos >= 0:
                i = norm[:pos].count(" ")
                span = set(range(i, i + len(k.split())))
                if not span & claimed:
                    claimed |= span
                    hits.append((i, g))
        for i, w in enumerate(toks):
            if i in claimed or w in self.stop or len(w) <= 1:
                continue
            gs = self.matcher.glosses_of_word(w)
            if gs:
                hits.append((i, w if w in gs else sorted(gs)[0]))
        n_content = sum(1 for w in toks if w not in self.stop and len(w) > 1)
        return [g for _, g in sorted(hits)], n_content

    def h2s_unit(self, word):
        s = self.h2s.get(word)
        if s is None:
            return None
        key = ("h2s", s["clip"], tuple(s["frames"]))
        if key not in self.cache:
            self.cache[key] = h2s_clip_slice(s["clip"], *s["frames"], split="train")
        return self.cache[key]

    def dict_unit(self, word):
        key = ("dict", word)
        if key in self.cache:
            return self.cache[key]
        unit = None
        for src in DICT_PRIORITY:
            rows = [r for r in self.dict_rows.get(word, ()) if r.source == src]
            if not rows:
                continue
            med = np.median([r.n_frames for r in rows])
            best = None
            for r in sorted(rows, key=lambda r: abs(r.n_frames - med))[:5]:
                xy, conf = dict_clip(r.pose_path, float(r.fps))
                if xy is None:
                    continue
                j = hand_jitter(xy, conf)
                if best is None or j < best[0]:
                    best = (j, xy, conf)
            if best is not None:
                unit = match_body(best[1], best[2], self.target_width, self.target_centre)
                break
        self.cache[key] = unit
        return unit


def load_vec(name):
    a = np.load(f"{MOMADIFF_DATA}/new_joint_vecs/{name}.npy").reshape(-1, 69, 3)
    return a[..., :2].astype(np.float32), a[..., 2].astype(np.float32)


def h2s_clip_slice(clip, a, b, split):
    """Whole clip normalized once (as the corpus is), then frames [a, b)."""
    from datasets import load_part_kp
    pose = pickle.load(open(os.path.join(H2S_POSE.format(split), clip.replace(".mp4", ".pkl")), "rb"))
    xy, _ = to_xy_conf(load_part_kp(pose["keypoints"], pose["scores"], force_ok=True))
    return xy[a:b]


def dict_clip(path, fps):
    """Isolated sign: resample to 25 fps, trim rest pose, normalize the trimmed frames."""
    from datasets import load_part_kp
    pose = pickle.load(open(path, "rb"))
    s, e = active_span(pose)
    idx = np.arange(s, e, fps / FPS).round().astype(int)
    idx = idx[idx < e]
    if len(idx) < 4:
        return None, None
    parts = load_part_kp([pose["keypoints"][i] for i in idx], [pose["scores"][i] for i in idx], force_ok=True)
    xy, conf = to_xy_conf(parts)
    if not conf[:, :9].any():
        return None, None
    return xy, conf


# ------------------------------------------------------------------ build
def cmd_build(args):
    vdir = os.path.join(args.out_dir, args.variant)
    pred_dir = os.path.join(vdir, "pred")
    os.makedirs(pred_dir, exist_ok=True)
    for f, v in (("zeros.npy", 0.0), ("ones.npy", 1.0)):
        np.save(os.path.join(args.out_dir, f), np.full(138, v, np.float32))
    mean = np.load(f"{VAE_META}/mean.npy").astype(np.float32).reshape(-1)
    std = np.load(f"{VAE_META}/std.npy").astype(np.float32).reshape(-1)
    files = sorted(glob.glob(f"{MOMADIFF_DUMP}/*.pkl"))
    if args.limit:
        files = files[:args.limit]
    rng = random.Random(args.seed)

    bank = Bank(args) if args.variant.startswith("word") else None
    train_names = [n for n in open(f"{MOMADIFF_DATA}/train.txt").read().split() if n.startswith("how2sign__")]
    if args.variant == "sent":
        z = np.load(os.path.join(args.out_dir, "clip_text.npz"))
        lab_names = [f"how2sign__{n.replace('.mp4', '')}" for n in z["train_names"]]
        keep = [i for i, n in enumerate(lab_names) if os.path.exists(f"{MOMADIFF_DATA}/new_joint_vecs/{n}.npy")]
        db_names = [lab_names[i] for i in keep]
        db_feats = z["train_feats"][keep].astype(np.float32)
        db_len = np.array([np.load(f"{MOMADIFF_DATA}/new_joint_vecs/{n}.npy", mmap_mode="r").shape[0] for n in db_names])
        q = {f"how2sign__{n.replace('.mp4', '')}": f for n, f in zip(z["test_names"], z["test_feats"].astype(np.float32))}
    own_bank = Bank(args) if args.variant == "oracle_own" else None

    stats = defaultdict(list)
    for path in files:
        name = os.path.basename(path)[:-4]
        d = pickle.load(open(path, "rb"))
        ref = np.asarray(d["feats_ref"], np.float32) * std + mean
        L = len(ref)
        units, info = [], {}
        if args.variant == "gt":
            out = ref.reshape(L, 69, 2)
        elif args.variant == "mean":
            out = np.repeat(mean.reshape(1, 69, 2), L, axis=0)
        elif args.variant == "random":
            out = resample(load_vec(rng.choice(train_names))[0], L)
        elif args.variant == "sent":
            gap = np.abs(db_len - L) / np.maximum(db_len, L)
            score = (db_feats @ q[name]) * np.exp(-LAMBDA * gap)
            best = int(np.argmax(score))
            out = resample(load_vec(db_names[best])[0], L)
            info = {"retrieved": db_names[best], "score": float(score[best])}
        elif args.variant == "oracle_own":
            clip = name.replace("how2sign__", "") + ".mp4"
            segs = sorted(own_bank.own.get(clip, []), key=lambda s: s["frames"][0])
            units = [u for s in segs for u in [h2s_clip_slice(clip, *s["frames"], split="test")] if len(u)]
            info = {"n_units": len(units)}
            out = stitch(units, L) if units else np.repeat(mean.reshape(1, 69, 2), L, axis=0)
        else:
            words, n_content = bank.words(d["text"])
            used = []
            for w in words:
                u = None
                if args.variant in ("word_h2s", "word_all"):
                    u = bank.h2s_unit(w)
                if u is None and args.variant in ("word_dict", "word_all"):
                    u = bank.dict_unit(w)
                if u is not None and len(u):
                    units.append(u)
                    used.append(w)
            info = {"n_content": n_content, "n_matched": len(words), "n_units": len(units), "used": used}
            out = stitch(units, L) if units else np.repeat(mean.reshape(1, 69, 2), L, axis=0)
        stats["n_units"].append(info.get("n_units", 1))
        if "n_content" in info:
            stats["n_content"].append(info["n_content"])
            stats["n_matched"].append(info["n_matched"])
        stats["fallback_mean"].append(int(args.variant not in ("gt", "mean", "random", "sent") and not units))
        with open(os.path.join(pred_dir, f"{name}.pkl"), "wb") as f:
            pickle.dump({"feats_rst": out.reshape(L, 138).astype(np.float32), "feats_ref": ref,
                         "conf_ref": np.asarray(d["conf_ref"], np.float32), "text": d["text"], "name": name,
                         "retrieval": info}, f)
    summary = {k: float(np.mean(v)) for k, v in stats.items()}
    if stats["n_content"]:
        summary["unit_per_content_word"] = float(np.sum(stats["n_units"]) / max(np.sum(stats["n_content"]), 1))
    summary["n"] = len(files)
    json.dump(summary, open(os.path.join(vdir, "build_summary.json"), "w"), indent=1)
    print(args.variant, summary)


def cmd_summary(args):
    sub = "" if args.judge == "h2s" else f"judge_{args.judge}"
    print(f"judge: {args.judge}")
    rows = [(v, os.path.join(args.out_dir, v, sub)) for v in ("momadiff",) + VARIANTS]
    keys = ["bleu1", "bleu4", "rouge", "how2sign_DTW_MPJPE2D_all", "how2sign_DTW_MPJPE2D_hand",
            "how2sign_DTW_MPJPE2D_body", "mpjpe2d_hand"]
    print(f"{'variant':12s} " + " ".join(f"{k.replace('how2sign_DTW_MPJPE2D_', 'dtw_'):>10s}" for k in keys)
          + f" {'units/word':>10s} {'fallback':>8s}")
    for v, d in rows:
        p = os.path.join(d, "pred_dir_How2Sign_test_results.json")
        if not os.path.exists(p):
            print(f"{v:12s} (missing)")
            continue
        r = json.load(open(p))
        b = os.path.join(args.out_dir, v, "build_summary.json")
        b = json.load(open(b)) if os.path.exists(b) else {}
        print(f"{v:12s} " + " ".join(f"{r.get(k, float('nan')):10.3f}" for k in keys)
              + f" {b.get('unit_per_content_word', float('nan')):10.3f} {b.get('fallback_mean', float('nan')):8.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("clip", "build", "summary"):
        s = sub.add_parser(name)
        s.add_argument("--out_dir", required=True)
        if name == "summary":
            s.add_argument("--judge", default="h2s", choices=("h2s", "openasl"))
        if name == "build":
            s.add_argument("--variant", required=True, choices=VARIANTS)
            s.add_argument("--limit", type=int, default=0)
            s.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"clip": cmd_clip, "build": cmd_build, "summary": cmd_summary}[a.cmd](a)
