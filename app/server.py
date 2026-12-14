"""Two-way sign language web app on the best bidirectional model (2026-12-10; user: "给我做一个手语双向翻译的APP",
"就用我们现在这个最好的双向模型", "app 部署在网页上就行，我需要的就是 检测手语 和 生成手语").

One unified checkpoint serves both directions (default: slt2slg_moma_abl/upprefixslot/B/checkpoint_24.pth, How2Sign
back-translation B-4 4.73; its frozen SLT side is the SHuBERT + RL translator, How2Sign B-4 16.26):
  sign -> text   browser video -> RTMPose whole-body keypoints (the extractor of demo/pose_extraction_batched.py)
                 -> resampled to 24 fps (86% of How2Sign train) -> SHuBERT streams -> shared mT5 -> English
  text -> sign   English -> word clips retrieved from the training bank (rag_bank, the slot layout of
                 rag_bank_slots.py computed for the new sentence) -> MoMADiff head + diffusion head (EMA, MAR 9
                 rounds, 100-step ancestral sampling, CFG 3: the settings of slt2slg_moma_abl/eval.sh) -> KL-VAE
                 decoder -> pose sequence, drawn as a character (or a skeleton) in the browser
Voice input and reading the translation aloud are done by the browser (Web Speech API), not here.

Standard library HTTP server only: nothing is installed into the research environment.
    bash app/run.sh            # GPU 2, http://127.0.0.1:7860
"""
import argparse
import gzip
import json
import os
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
APP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
os.chdir(ROOT)          # config.py and the mT5 path are relative to the repository root
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# where the model files live: the sign_app_models folder of README.md, section 1.3
MODELS = os.environ.get("SIGN_APP_MODELS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "sign_app_models"))
O = os.environ.get("SIGN_APP_OUT", f"{MODELS}/out")
VAE = os.environ.get("SIGN_APP_VAE", f"{MODELS}/pose_vae")
MT5 = f"{MODELS}/mt5-base"      # else ./pretrained_weight/mt5-base (config.py)
CKPT = f"{O}/slt2slg_moma_abl/upprefixslot/B/checkpoint_24.pth"
BANK = f"{O}/signrag_retrieval/rag_bank"
SLOTS = f"{O}/signrag_retrieval/rag_bank_slots/slots_h2s.pkl"

FPS = 24                    # 26.6K of 31K How2Sign train clips are 24 fps (how2sign_realigned_train_preprocessed_fps.csv)
ASPECT = 0.85               # median width / height of the How2Sign pose crops; their keypoints are x / W, y / H
SEC_PER_WORD, SEC_BASE = 0.367, 0.363      # least squares of How2Sign train duration on the caption's word count
MIN_FRAMES, MAX_FRAMES_GEN = 16, 400
MAX_SECONDS, MAX_UPLOAD = 60.0, 300 << 20
MAX_WORDS = 60
SOURCES = {0: "How2Sign", 1: "ASLLVD", 2: "WLASL", 3: "ASL Citizen", 4: "OpenASL", 5: "YouTube-ASL"}

STATE = {"ready": False, "stage": "starting", "error": None}
GPU_LOCK = threading.Lock()


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------------------------------------- pose extraction
class PoseExtractor:
    """RTMPose whole-body on the frames the model will read; same models and pre / post-processing as the corpus."""

    def __init__(self):
        from pose_extraction_batched import build_models
        self.det, self.pose = build_models("lightweight", "cuda", 2)
        self.providers = self.pose.session.get_providers()
        self.out_names = [o.name for o in self.pose.session.get_outputs()]
        self.in_name = self.pose.session.get_inputs()[0].name
        self.batch = 32

    def _flush(self, buf, kpts, scores):
        x = np.ascontiguousarray(np.stack([b[0] for b in buf]), dtype=np.float32)
        n = len(x)
        if n < self.batch:      # one fixed shape, so cuDNN tunes once
            x = np.concatenate([x, np.zeros((self.batch - n,) + x.shape[1:], np.float32)])
        ox, oy = self.pose.session.run(self.out_names, {self.in_name: x})
        for t, (_, center, scale) in enumerate(buf):
            k, s = self.pose.postprocess([ox[t:t + 1], oy[t:t + 1]], center, scale)
            kpts.append(k[0])
            scores.append(s[0])
        buf.clear()

    def video(self, path, client_seconds=0.0):
        """-> keypoints [T, 133, 2] in pixels, scores [T, 133], (W, H), source seconds; T frames at 24 fps."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("cannot open the video (unsupported format?)")
        stamps = []
        while cap.grab():       # pass 1: frame count and timestamps, no decoding to images
            stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            if len(stamps) > 20000:
                break
        fps_prop = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        n = len(stamps)
        if n < 4:
            raise ValueError("the video has fewer than 4 frames")
        ts = np.asarray(stamps) - stamps[0]
        ok = bool(np.all(np.diff(ts) >= 0) and ts[-1] > 0.2 and 3 <= (n - 1) / ts[-1] <= 240)
        if ok:
            how = "timestamps"
        elif client_seconds > 0.2 and 3 <= n / client_seconds <= 240:     # MediaRecorder files may lack timing
            ts, how = np.arange(n) * (client_seconds / n), "recorder duration"
        elif 3 <= fps_prop <= 240:
            ts, how = np.arange(n) / fps_prop, "container fps"
        else:
            ts, how = np.arange(n) / 30.0, "assumed 30 fps"
        seconds = float(min(ts[-1], MAX_SECONDS))
        target = np.arange(0.0, seconds + 1e-6, 1.0 / FPS)
        pick = np.abs(ts[None, :] - target[:, None]).argmin(1)            # nearest source frame per 24-fps step
        need = set(pick.tolist())
        log(f"video: {n} frames, {ts[-1]:.2f} s ({how}; native {(n - 1) / max(ts[-1], 1e-6):.1f} fps) -> "
            f"{len(pick)} frames at {FPS} fps")

        cap = cv2.VideoCapture(path)
        kpts, scores, order, buf, size = [], [], {}, [], None
        last = max(need)
        for i in range(last + 1):
            ret, frame = cap.read()
            if not ret:
                break
            if i not in need:
                continue
            frame = np.uint8(frame)
            H, W = frame.shape[:2]
            size = (W, H)
            boxes = self.det(frame)
            box = boxes[0] if len(boxes) else [0, 0, W, H]
            img, center, scale = self.pose.preprocess(frame, box)
            order[i] = len(order)
            buf.append((img.transpose(2, 0, 1), center, scale))
            if len(buf) == self.batch:
                self._flush(buf, kpts, scores)
        cap.release()
        if buf:
            self._flush(buf, kpts, scores)
        if not order:
            raise ValueError("no frame could be decoded")
        rows = [order[i] for i in pick.tolist() if i in order]
        return np.stack(kpts)[rows], np.stack(scores)[rows], size, seconds


# ---------------------------------------------------------------------------------------------- animation
# Presentation layer for the character only (the skeleton view shows the model's raw keypoints). Measured on six
# How2Sign test sentences, generated against real pose: joint acceleration is at the level of the RTMPose data, but
# the shoulder width varies by 6% of its mean (real 2%) and the head width by 5% (real 1%), and a clip starts and
# ends mid-sign. So: fixed shoulder width and head size, smoothing that is strong only where a joint is nearly
# still, and a rest pose (arms down) blended in before the first and after the last frame.
LEAD_HOLD, LEAD, TAIL, TAIL_HOLD = 5, 14, 16, 8
REST_HAND = np.array([[0, 0], [.30, .38], [.55, .60], [.78, .70], [.98, .74], [1.0, .30], [1.40, .34], [1.65, .34],
                      [1.85, .32], [1.05, .05], [1.50, .05], [1.78, .05], [2.0, .04], [.98, -.18], [1.38, -.20],
                      [1.64, -.21], [1.84, -.21], [.88, -.38], [1.18, -.43], [1.38, -.46], [1.55, -.47]], np.float32)


def _gauss(x, sigma):
    r = int(3 * sigma + 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)], 0)
    return np.stack([np.tensordot(k, pad[t:t + 2 * r + 1], axes=(0, 0)) for t in range(len(x))], 0)


def _adaptive(x, unit, lo, hi, v0, v1):
    """[T, J, 2]: light smoothing where a joint moves, heavy where it is nearly still (holds stop trembling)."""
    a, b = _gauss(x, lo), _gauss(x, hi)
    v = np.linalg.norm(np.diff(a, axis=0, prepend=a[:1]), axis=-1) / unit
    w = np.clip((_gauss(v, 1.0) - v0) / (v1 - v0), 0, 1)[..., None]
    return w * a + (1 - w) * b


def _smoothstep(n):
    t = (np.arange(n) + 1) / (n + 1)
    return t * t * (3 - 2 * t)


def polish_motion(J):
    """raw joints [T, 69, 2] -> character animation: joints [T', 51, 2] (body 9, hands 42), head [T', 7] =
    centre x, y, roll, yaw, pitch, mouth opening, mouth half-width (the last four in head half-widths), and the
    constants S (shoulder width), r (head half-width), palm."""
    J = J.astype(np.float64)
    T = len(J)
    sv = J[:, 3] - J[:, 4]                                   # signer's right shoulder -> left shoulder (image left -> right)
    S = float(np.median(np.linalg.norm(sv, axis=-1)))
    mid = _gauss((J[:, 3] + J[:, 4]) / 2, 3.0)
    ang = _gauss(np.unwrap(np.arctan2(sv[:, 1], sv[:, 0]))[:, None], 3.0)[:, 0]
    half = np.stack([np.cos(ang), np.sin(ang)], -1) * S / 2
    body = J[:, :9].copy()
    new3, new4 = mid + half, mid - half
    d3, d4 = new3 - body[:, 3], new4 - body[:, 4]
    body[:, 3], body[:, 4] = new3, new4
    body[:, 5] += 0.5 * d3                                   # the elbow follows half way; wrists stay where generated
    body[:, 6] += 0.5 * d4
    body[:, 5:7] = _adaptive(body[:, 5:7], S, 1.0, 2.5, 0.006, 0.025)
    body[:, 7:9] = _adaptive(body[:, 7:9], S, 0.8, 2.5, 0.008, 0.03)
    hands = []
    for wrist, o in ((7, 9), (8, 30)):
        rel = _adaptive(J[:, o:o + 21] - J[:, wrist:wrist + 1], S, 0.8, 2.0, 0.008, 0.03)
        rel[:, 0] = 0
        hands.append(rel)
    palm = float(np.median([np.linalg.norm(h[:, 9], axis=-1) for h in hands]))
    palm = float(np.clip(palm, 0.16 * S, 0.26 * S))

    # head: a rigid rig read from the face keypoints
    A, B, nose = J[:, 51], J[:, 59], J[:, 68]
    ear = B - A
    r0 = float(np.clip(np.median(np.linalg.norm(ear, axis=-1)) / 2, 0.19 * S, 0.25 * S))
    r = 1.15 * r0        # drawn half-width: the page's head has its chin 1.45 r below the ear line (real: 0.33-0.41 S)
    roll = np.unwrap(np.arctan2(ear[:, 1], ear[:, 0]))
    roll = roll - np.round(np.median(roll) / np.pi) * np.pi          # the ear line may be stored right-to-left
    ax = np.stack([np.cos(roll), np.sin(roll)], -1)
    nrm = np.stack([-ax[:, 1], ax[:, 0]], -1)
    C = (A + B) / 2
    yaw = np.einsum("td,td->t", nose - C, ax) / r0
    pitch = np.einsum("td,td->t", nose - C, nrm) / r0
    lips = J[:, 60:68]
    opening = np.mean([np.linalg.norm(lips[:, a] - lips[:, b], axis=-1) for a, b in ((1, 7), (2, 6), (3, 5))], 0) / r0
    width = np.linalg.norm(lips[:, 0] - lips[:, 4], axis=-1) / (2 * r0)
    # head relative to the shoulders, put on the smoothed ones; its vertical travel is 5x the real one in generated
    # pose (std 0.073 S against 0.013 S), so the deviation from the clip median is damped
    head_off = _gauss(C - (J[:, 3] + J[:, 4]) / 2, 2.5)
    head_off = np.median(head_off, 0) + (head_off - np.median(head_off, 0)) * [0.6, 0.35]
    head = np.concatenate([
        mid + head_off, _gauss(roll[:, None], 2.0),
        _gauss(np.clip(yaw - np.median(yaw), -0.6, 0.6)[:, None], 2.0),
        _gauss(np.clip(pitch - np.median(pitch), -0.5, 0.5)[:, None], 2.0),
        _gauss(np.clip(opening - np.percentile(opening, 10), 0, 0.6)[:, None], 1.0),
        _gauss(np.clip(width, 0.25, 0.6)[:, None], 1.5)], -1)

    # rest pose: arms down, relaxed hands, head upright over the first / last frame's shoulders
    def rest(t):
        m = mid[t]
        b = body[t].copy()
        b[3], b[4] = m + [S / 2, 0], m - [S / 2, 0]
        for sh, el, wr, sign in ((3, 5, 7, 1.0), (4, 6, 8, -1.0)):
            b[el] = b[sh] + [sign * 0.07 * S, 0.62 * S]
            b[wr] = b[el] + [-sign * 0.08 * S, 0.47 * S]
        hs = []
        for sign in (1.0, -1.0):                             # image-right hand (signer's left) first, as body 7 / 8
            u = np.array([-sign * 0.12, 1.0]); u /= np.linalg.norm(u)
            v = np.array([-sign, -0.12]); v /= np.linalg.norm(v)
            hs.append((REST_HAND[:, :1] * u + REST_HAND[:, 1:] * v) * palm * 0.82)
        off = np.median(head_off, 0)
        h = np.array([m[0], m[1] + off[1], 0.0, 0.0, 0.0, 0.0, float(np.median(head[:, 6]))])
        return b, hs, h

    def bone_lerp(p0, c0, p1, c1, w):                        # child around its parent: angle and length, not a chord
        v0, v1 = c0 - p0, c1 - p1
        a0, a1 = np.arctan2(v0[1], v0[0]), np.arctan2(v1[1], v1[0])
        da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        a, l = a0 + w * da, (1 - w) * np.linalg.norm(v0) + w * np.linalg.norm(v1)
        return np.array([np.cos(a), np.sin(a)]) * l

    def blend(t, w):                                         # w = 0: rest, 1: frame t
        rb, rh, rhead = rest(t)
        b = (1 - w) * rb + w * body[t]
        for sh, el, wr in ((3, 5, 7), (4, 6, 8)):
            b[el] = b[sh] + bone_lerp(rb[sh], rb[el], body[t][sh], body[t][el], w)
            b[wr] = b[el] + bone_lerp(rb[el], rb[wr], body[t][el], body[t][wr], w)
        hh = [(1 - w) * rh[i] + w * hands[i][t] for i in range(2)]
        return b, hh, (1 - w) * rhead + w * head[t]

    seq = [blend(0, 0.0)] * LEAD_HOLD + [blend(0, w) for w in _smoothstep(LEAD)]
    seq += [(body[t], [hands[0][t], hands[1][t]], head[t]) for t in range(T)]
    seq += [blend(T - 1, 1 - w) for w in _smoothstep(TAIL)] + [blend(T - 1, 0.0)] * TAIL_HOLD
    joints = np.stack([np.concatenate([b, b[7:8] + h[0], b[8:9] + h[1]], 0) for b, h, _ in seq])
    heads = np.stack([h for _, _, h in seq])
    return {"joints": np.round(joints, 4).tolist(), "head": np.round(heads, 4).tolist(), "S": round(S, 4),
            "r": round(r, 4), "palm": round(palm, 4), "lead": LEAD_HOLD + LEAD, "tail": TAIL + TAIL_HOLD}


# ---------------------------------------------------------------------------------------------- the model
class Engine:
    def __init__(self, ckpt, bank_dir, slots_path):
        from back_translation_eval import get_backtrans_args_parser
        from diffusion_gen.factory import create_gaussian_diffusion, create_gaussian_diffusion_ddim
        from diffusion_gen.resample import UniformSampler
        from models_unified_moma import moma_class
        from models_unified_rag import RagBankUnified

        # the flags of slt2slg_moma_abl/eval.sh for an upprefixslot checkpoint
        args = get_backtrans_args_parser().parse_args([
            "--mode", "gen", "--slt_checkpoint", "unused", "--dtype", "fp32", "--dataset", "How2Sign",
            "--task", "SLT", "--split", "test", "--batch-size", "1", "--max_length", "400",
            "--gen_head", "momadiff", "--gen_pose_encoder", "shubert", "--use_ema", "--gen_sampler", "ancestral",
            "--diff_adaln", "upstream", "--rag_bank_dir", bank_dir, "--gen_rag_mode", "prefix",
            "--rag_slots", slots_path, "--vae_checkpoint", f"{VAE}/net_best_hand.pth",
            "--vae_mean_path", f"{VAE}/meta/mean.npy", "--vae_std_path", f"{VAE}/meta/std.npy",
            "--unified_checkpoint", ckpt])
        args.distributed, args.default_task = False, "t2p"
        if os.path.isfile(f"{MT5}/pytorch_model.bin"):
            args.llm_path = MT5
        self.args, self.device = args, torch.device("cuda")

        STATE["stage"] = "building the model"
        model = moma_class("shubert")(args=args)
        model.attach_diffusion(create_gaussian_diffusion(args.diffusion_steps, args.noise_schedule),
                               create_gaussian_diffusion_ddim(args.diffusion_steps, args.ddim_steps,
                                                              args.noise_schedule), None)
        model.schedule_sampler = UniformSampler(model.train_diffusion)
        STATE["stage"] = "loading the checkpoint"
        state = torch.load(ckpt, map_location="cpu")
        ret = model.load_state_dict(state.get("model", state), strict=False)
        allowed = ("vae_encoder.", "vae_decoder.", "motion_mean", "motion_std", "latent_mean", "latent_std")
        bad = [k for k in ret.missing_keys if not k.startswith(allowed)]
        if bad:
            raise ValueError(f"{ckpt} is not a unified SLT + SLG checkpoint; missing e.g. {bad[:5]}")
        log(f"checkpoint: missing {len(ret.missing_keys)} (VAE-owned), unexpected {len(ret.unexpected_keys)}")
        del state
        model.to(self.device).eval().requires_grad_(False)
        model.moma, model.diff_head = model.moma_ema, model.diff_head_ema          # --use_ema
        model.rag_bank = RagBankUnified(bank_dir, model.latent_mean, model.latent_std, dataset="How2Sign",
                                        slots_path=slots_path)
        self.model, self.bank = model, model.rag_bank
        self.tokenizer = model.mt5_tokenizer

        STATE["stage"] = "indexing the retrieval bank"
        self._index_bank(bank_dir)
        STATE["stage"] = "loading RTMPose"
        self.extractor = PoseExtractor()
        log("RTMPose providers:", self.extractor.providers)

    # ------------------------------------------------------------------ retrieval for a new sentence
    def _index_bank(self, bank_dir):
        """word id -> its units, best first, from the per-sentence tables (unit ids of a word were given out best
        first by rag_bank_build.py, and a table row lists a subset in that order), and the matcher of
        rag_bank_build.main (mined How2Sign train words + dictionary aliases)."""
        import pandas as pd
        from signrag_common import norm_text
        from slp_retrieval_diag import DICT_INDEX, SEGMENTS
        from word_retrieval_h2s import GlossMatcher
        import pickle

        with open(f"{bank_dir}/bank.pkl", "rb") as f:
            vocab = pickle.load(f)["vocab"]
        self.vocab_id = {w: i for i, w in enumerate(vocab)}
        h2s, dic = {}, {}
        for rows in self.bank.tables.values():
            for wid, h, d in rows:
                if h:
                    h2s.setdefault(int(wid), set()).update(h)
                if d and int(wid) not in dic:
                    dic[int(wid)] = [int(u) for u in d]
        self.h2s = {w: sorted(int(u) for u in us) for w, us in h2s.items()}
        self.dic = dic
        self.unit_source = np.load(f"{bank_dir}/units.npz")["source"]
        segs = set()
        with open(SEGMENTS) as f:
            for line in f:
                s = json.loads(line)
                if s["subset"] == "train":
                    segs.add(norm_text(s["word"]))
        idx = pd.read_csv(DICT_INDEX)
        idx = idx[idx.pose_exists]
        dict_words = {norm_text(a) for r in idx.itertuples() for a in str(r.aliases).split("|")}
        self.matcher = GlossMatcher(sorted(segs | dict_words))
        log(f"bank: {len(vocab)} words, {len(self.h2s)} with How2Sign clips, {len(self.dic)} with dictionary clips")

    def retrieval(self, text):
        """Table rows and the slot row of every content word of `text` (rag_bank_build.ordered_words +
        rag_bank_slots.content_slots, for a sentence that is not in the bank)."""
        from rag_bank_build import MAX_POS
        from rag_bank_slots import content_slots
        from signrag_common import norm_text
        toks = norm_text(text).split()
        rows, slots, words, matched = [], [], [], 0
        for i, g in content_slots(text, self.matcher):
            row, src = -1, None
            if g is not None and matched < MAX_POS:
                matched += 1
                wid = self.vocab_id.get(g)
                h, d = self.h2s.get(wid, []), self.dic.get(wid, [])
                if wid is not None and (h or d):
                    row = len(rows)
                    rows.append((wid, h, d))
                    src = SOURCES.get(int(self.unit_source[h[0] if h else d[0]]), "?")
            slots.append(row)
            shown = g if (g is not None and " " in self.matcher.key.get(g, "")) else toks[i]
            words.append({"word": shown, "clip": row >= 0, "source": src})
        return rows, np.asarray(slots, dtype=np.int16), words

    # ------------------------------------------------------------------ text -> sign
    @torch.no_grad()
    def text2sign(self, text, speed=1.0, seed=None):
        text = " ".join(text.split())
        if not text:
            raise ValueError("empty text")
        n_words = len(text.split())
        if n_words > MAX_WORDS:
            raise ValueError(f"the sentence is too long ({n_words} words; at most {MAX_WORDS})")
        seconds = (SEC_PER_WORD * n_words + SEC_BASE) / max(0.25, min(float(speed), 4.0))
        frames = int(round(seconds * FPS / 4)) * 4
        frames = max(MIN_FRAMES, min(MAX_FRAMES_GEN, frames))
        rows, slots, words = self.retrieval(text)
        key = f"how2sign__app_{uuid.uuid4().hex}"
        t0 = time.time()
        with GPU_LOCK:
            if seed is not None:
                torch.manual_seed(int(seed))
            self.bank.tables[key], self.bank.slots[key] = rows, slots
            try:
                parts, lens = self.model.generate_pose(
                    [text], torch.tensor([frames]), timesteps=self.args.trans_infer_timesteps,
                    cond_scale=self.args.guidance_param, clip_coordinates=False, names=[key])
            finally:
                self.bank.tables.pop(key, None)
                self.bank.slots.pop(key, None)
        T = int(lens[0])
        joints = self.parts_to_joints({p: v[0, :T].float().cpu().numpy() for p, v in parts.items()})
        lo, hi = np.percentile(joints.reshape(-1, 2), [0.5, 99.5], axis=0)
        return {"text": text, "fps": FPS, "frames": T, "joints": np.round(joints, 4).tolist(),
                "bbox": [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])], "words": words,
                "anim": polish_motion(joints), "seconds": round(time.time() - t0, 2)}

    @staticmethod
    def parts_to_joints(parts):
        """Uni-Sign parts -> [T, 69, 2] in one frame for drawing (body 9, left hand 21, right hand 21, face 18).
        body_n = 2 (p - o) / s - 1 and hand_n = (h - wrist) / s (datasets.load_part_kp), so a hand joint sits at
        wrist_n + 2 hand_n; the face is relative to its nose tip, put on the body's nose. x is scaled by the
        crops' width / height because the corpus keypoints are x / W, y / H."""
        body = parts["body"][..., :2]
        left = body[:, 7:8] + 2 * parts["left"][..., :2]
        right = body[:, 8:9] + 2 * parts["right"][..., :2]
        face = body[:, 0:1] + 2 * parts["face_all"][..., :2]
        joints = np.concatenate([body, left, right, face], axis=1).astype(np.float32)
        joints[..., 0] *= ASPECT
        return joints

    # ------------------------------------------------------------------ sign -> text
    @torch.no_grad()
    def translate_keypoints(self, keypoints, scores):
        """keypoints [T, 133, 2] in the corpus convention (x / W, y / H of the signer crop), scores [T, 133]."""
        from shubert_port import MAX_FRAMES, shubert_frame_indices, streams_from_pickle
        pose = {"keypoints": keypoints[:, None], "scores": scores[:, None]}
        index = shubert_frame_indices(len(scores), MAX_FRAMES, False)
        streams = streams_from_pickle(pose, index)
        hands = {k: float((v.abs().sum((1, 2)) > 0).float().mean()) for k, v in streams.items()}
        src = {k: v[None].float().to(self.device) for k, v in streams.items()}
        src["attention_mask"] = torch.ones(1, len(index), dtype=torch.long, device=self.device)
        with GPU_LOCK:
            out = self.model.slt_forward(src, {"gt_sentence": [""], "gt_gloss": [""]})
            ids = self.model.generate(out, max_new_tokens=100, num_beams=4)
        text = self.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return text, {"left_hand": round(hands["shubert_left"], 3), "right_hand": round(hands["shubert_right"], 3),
                      "body": round(hands["shubert_body"], 3), "model_frames": int(len(index))}

    def sign2text(self, path, client_seconds=0.0):
        from shubert_port import INDICES
        t0 = time.time()
        with GPU_LOCK:
            kpx, scores, (W, H), seconds = self.extractor.video(path, client_seconds)
        t1 = time.time()
        # the corpus crops are about 0.85 wide per unit of height and their keypoints are x / W, y / H; only this
        # ratio matters to the SHuBERT streams (nose-centred, in shoulder widths), so a frame of any shape is read
        # as if it were such a crop
        kn = kpx / np.array([ASPECT * H, H], dtype=np.float64)
        text, info = self.translate_keypoints(kn, scores)
        T = len(scores)
        stride = 1 if T <= 480 else 2
        overlay = np.concatenate([kpx[::stride][:, INDICES] / np.array([W, H]), scores[::stride][:, INDICES, None]],
                                 axis=-1)
        info.update({"text": text, "frames": T, "video_seconds": round(seconds, 2), "size": [W, H],
                     "pose_seconds": round(t1 - t0, 2), "translate_seconds": round(time.time() - t1, 2),
                     "overlay_fps": FPS / stride, "overlay": np.round(overlay, 4).tolist()})
        return info


ENGINE = None


def load_engine(a):
    global ENGINE
    try:
        t0 = time.time()
        ENGINE = Engine(a.checkpoint, a.bank_dir, a.slots)
        STATE.update(ready=True, stage="ready")
        log(f"ready in {time.time() - t0:.0f} s")
    except Exception as e:      # shown on the page; the server keeps answering /api/health
        STATE.update(error=f"{type(e).__name__}: {e}", stage="failed")
        traceback.print_exc()


# ---------------------------------------------------------------------------------------------- HTTP
# what a browser needs to install the page as an app: a fixed list, so no path from a request reaches the disk
STATIC_FILES = {"/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
                "/sw.js": ("sw.js", "text/javascript; charset=utf-8"),
                "/static/icon-192.png": ("icon-192.png", "image/png"), "/static/icon-512.png": ("icon-512.png", "image/png")}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "SignApp/1.0"

    def log_message(self, fmt, *a):
        pass

    def _send(self, code, body, ctype):
        if len(body) > 4096 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, 5)
            enc = "gzip"
        else:
            enc = None
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if enc:
            self.send_header("Content-Encoding", enc)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, (APP / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path in STATIC_FILES:
            name, ctype = STATIC_FILES[path]
            self._send(200, (APP / "static" / name).read_bytes(), ctype)
        elif path == "/api/health":
            self._json(200, {**STATE, "checkpoint": self.server.args.checkpoint, "fps": FPS})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_UPLOAD:
            self.close_connection = True
            return self._json(413 if length > MAX_UPLOAD else 400, {"error": "empty or too large request body"})
        body = self.rfile.read(length)
        if not STATE["ready"]:
            return self._json(503, {"error": STATE["error"] or f"the model is still loading ({STATE['stage']})"})
        t0 = time.time()
        try:
            if url.path == "/api/text2sign":
                req = json.loads(body)
                out = ENGINE.text2sign(str(req.get("text", "")), float(req.get("speed", 1.0)), req.get("seed"))
                log(f"text2sign {out['frames']} frames in {out['seconds']} s: {out['text']!r}")
            elif url.path == "/api/sign2text":
                ctype = self.headers.get("Content-Type", "")
                suffix = ".mp4" if ("mp4" in ctype or "quicktime" in ctype) else ".webm"
                with tempfile.NamedTemporaryFile(suffix=suffix, dir=self.server.args.tmp_dir, delete=False) as f:
                    f.write(body)
                try:
                    out = ENGINE.sign2text(f.name, float(query.get("dur", ["0"])[0] or 0))
                finally:
                    os.unlink(f.name)
                log(f"sign2text {out['frames']} frames, {time.time() - t0:.1f} s: {out['text']!r}")
            else:
                return self._json(404, {"error": "not found"})
            self._json(200, out)
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = reachable only through an SSH / VS Code tunnel")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--checkpoint", default=CKPT)
    p.add_argument("--bank_dir", default=BANK)
    p.add_argument("--slots", default=SLOTS)
    p.add_argument("--tmp_dir", default=tempfile.gettempdir())
    a = p.parse_args()
    os.makedirs(a.tmp_dir, exist_ok=True)
    # external_metrics/sacrebleu.py (imported by back_translation_eval) sets SIGPIPE to SIG_DFL at import: it must
    # be imported in the main thread, and SIGPIPE ignored again, or a browser that closes a connection mid-answer
    # would kill the server
    import signal
    import back_translation_eval  # noqa: F401
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    server.daemon_threads = True
    server.args = a
    threading.Thread(target=load_engine, args=(a,), daemon=True).start()
    log(f"serving on http://{a.host}:{a.port}  (model loading in the background)")
    server.serve_forever()


if __name__ == "__main__":
    main()
