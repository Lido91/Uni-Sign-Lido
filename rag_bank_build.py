"""Retrieval bank and per-sentence retrieval tables for RAG-MoMADiff (training the Stage 0 idea).
Units are 2D pose clips in the MoMADiff 138D normalized space, one per (word, instance):
  - mined How2Sign train word segments (wlasl_word_mining.py): the top 8 by spotter probability per word,
    sliced from their whole-clip normalization;
  - dictionary clips (WLASL / ASL Citizen / ASLLVD): up to 3 per word, rest-trimmed and moved to the How2Sign
    shoulder width and centre (slp_retrieval_diag.py), the least jittery first, ASLLVD > WLASL > ASL Citizen.
Every sentence of the MoMADiff train / val / test splits (How2Sign + OpenASL) gets, per bank word of its text in
English order (at most 12), the candidate units: How2Sign units from OTHER videos (at most 5) and dictionary units.
Only articles, auxiliaries, prepositions and similar function words are dropped; numbers, negations and modals
are kept (sklearn's stop list, used in Stage 0, drops "three", "not", "never").
Outputs (VAE encoding is done next by MoMADiff prepare/encode_rag_bank.py):
  units.npz   xy [frames, 69, 2] float16, offsets [U+1], word [U], source [U] (0 H2S, 1 ASLLVD, 2 WLASL, 3 ASL Citizen)
  bank.pkl    vocab, unit_video, tables {name: [(word_id, h2s_units, dict_units), ...]}, captions {name: text}
    python rag_bank_build.py --out_dir $OUT/rag_bank --workers 24

--openasl_segments (12-03, user: "我就是需要字典里有openasl的片段"): segments.jsonl of openasl_word_mining.py. Adds, per
bank word, the top 8 mined OpenASL train segments (source 4), sliced from their own whole-clip normalization. An
OpenASL sentence then lists, as its first candidates, OpenASL units from OTHER videos (at most 5) and falls back to
the How2Sign units only when the word has none; How2Sign sentences are built exactly as before.
    python rag_bank_build.py --out_dir $OUT/rag_bank_oasl --openasl_segments $OUT/word_mining/openasl_matcher/segments.jsonl
"""
import argparse
import json
import os
import pickle
import random
import re
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from slp_retrieval_diag import (DICT_INDEX, MOMADIFF_DATA, SEGMENTS, body_stats, dict_clip, h2s_clip_slice,
                                hand_jitter, load_vec, match_body, resample)

FUNCTION_WORDS = set("""
a an the is are was were be been being am of to and or but nor as at by for from in into on onto with within
than that which who whom whose its it's it this these those there their theirs they them then so if do does did
doing done has have had having just also very s t re ll ve d m o y ain about such own same too via per
""".split())
MAX_POS, H2S_TOP, H2S_PER_SENT, DICT_PER_WORD, DICT_TRY, MAX_UNIT_FRAMES = 12, 8, 5, 3, 6, 48
SOURCE_ID = {"h2s": 0, "asllvd": 1, "wlasl": 2, "aslcitizen": 3, "openasl": 4, "youtube": 5}
YT_POSE_DIR = "/data/hwu/youtube_dataset/youtube_asl_rtmpose_all"


def video_of(name):
    """How2Sign video id of a sentence name or clip file ('<video>_<i>-<j>-rgb_front')."""
    s = name.replace("how2sign__", "").replace(".mp4", "")
    m = re.match(r"^(.*)_\d+-\d+-rgb_front$", s)
    return m.group(1) if m else s


def cap_len(xy):
    return resample(xy, MAX_UNIT_FRAMES) if len(xy) > MAX_UNIT_FRAMES else xy


def ordered_words(text, matcher, norm_text):
    """Bank words of a sentence in English order; a matched phrase claims its words."""
    toks = norm_text(text).split()
    claimed, hits = set(), []
    norm = " " + " ".join(toks) + " "
    for g, k in matcher.phrases.items():
        pos = norm.find(f" {k} ")
        if pos >= 0:
            i = norm[:pos].count(" ")
            span = set(range(i, i + len(k.split())))
            if not span & claimed:
                claimed |= span
                hits.append((i, g))
    for i, w in enumerate(toks):
        if i in claimed or w in FUNCTION_WORDS or len(w) <= 1:
            continue
        gs = matcher.glosses_of_word(w)
        if gs:
            hits.append((i, w if w in gs else sorted(gs)[0]))
    return [g for _, g in sorted(hits)][:MAX_POS]


def _h2s_clip_units(task):
    clip, cuts = task
    out = []
    for uid, a, b in cuts:
        xy = h2s_clip_slice(clip, a, b, split="train")
        if len(xy) >= 4:
            out.append((uid, cap_len(xy).astype(np.float16)))
    return out


def oasl_video_of(name):
    """OpenASL video id of a sentence name ('<video>-HH:MM:SS.mmm-HH:MM:SS.mmm')."""
    s = name.replace("openasl__", "").replace(".mp4", "")
    m = re.match(r"^(.*)-\d+:\d+:\d+\.\d+-\d+:\d+:\d+\.\d+$", s)
    return m.group(1) if m else s


def _oasl_clip_units(task):
    """OpenASL train clip normalized once over its own frames (as the corpus is), then the cuts [a, b)."""
    from config import pose_dirs
    from datasets import load_part_kp
    from slp_retrieval_diag import to_xy_conf
    clip, cuts = task
    pose = pickle.load(open(os.path.join(pose_dirs["OpenASL"].format("train"), clip.replace(".mp4", ".pkl")), "rb"))
    s, e = (pose["start"], pose["end"]) if "start" in pose else (0, len(pose["scores"]))
    xy, _ = to_xy_conf(load_part_kp(pose["keypoints"][s:e], pose["scores"][s:e], force_ok=True))
    return [(uid, cap_len(xy[a:b]).astype(np.float16)) for uid, a, b in cuts if len(xy[a:b]) >= 4]


def _yt_clip_units(task):
    """YouTube-ASL clip (youtube_asl_word_mining.py) normalized once over its own frames, then the cuts [a, b)."""
    from datasets import load_part_kp
    from slp_retrieval_diag import to_xy_conf
    clip, cuts = task
    pose = pickle.load(open(os.path.join(YT_POSE_DIR, clip + ".pkl"), "rb"))
    xy, _ = to_xy_conf(load_part_kp(pose["keypoints"], pose["scores"], force_ok=True))
    return [(uid, cap_len(xy[a:b]).astype(np.float16)) for uid, a, b in cuts if len(xy[a:b]) >= 4]


def _dict_word_units(task):
    word, rows, target_width, target_centre = task
    loaded = []
    for rank, src in enumerate(("asllvd", "wlasl", "aslcitizen")):
        rs = [r for r in rows if r[0] == src]
        if not rs:
            continue
        med = np.median([r[3] for r in rs])
        for r in sorted(rs, key=lambda r: abs(r[3] - med))[:DICT_TRY]:
            xy, conf = dict_clip(r[1], float(r[2]))
            if xy is not None:
                loaded.append((rank, hand_jitter(xy, conf), src, xy, conf))
    loaded.sort(key=lambda t: (t[0], t[1]))
    return word, [(src, cap_len(match_body(xy, conf, target_width, target_centre)).astype(np.float16))
                  for _, _, src, xy, conf in loaded[:DICT_PER_WORD]]


def main(args):
    import pandas as pd
    from signrag_common import norm_text
    from word_retrieval_h2s import GlossMatcher

    # ---- sentences of the MoMADiff splits
    captions, splits = {}, {}
    for split in ("train", "val", "test"):
        names = open(f"{MOMADIFF_DATA}/{split}.txt").read().split()
        splits[split] = names
        for n in names:
            with open(f"{MOMADIFF_DATA}/texts/{n}.txt") as f:
                captions[n] = f.readline().split("#")[0].strip()
    print({k: len(v) for k, v in splits.items()})

    # ---- vocabulary: mined How2Sign words + dictionary words
    segs = defaultdict(list)
    for l in open(SEGMENTS):
        s = json.loads(l)
        if s["subset"] == "train":
            segs[norm_text(s["word"])].append(s)
    osegs = defaultdict(list)                     # mined OpenASL train segments (openasl_word_mining.py)
    if args.openasl_segments:
        for l in open(args.openasl_segments):
            s = json.loads(l)
            osegs[norm_text(s["word"])].append(s)
    ysegs = defaultdict(list)                     # mined YouTube-ASL segments (youtube_asl_word_mining.py)
    if args.youtube_segments:
        for l in open(args.youtube_segments):
            s = json.loads(l)
            ysegs[norm_text(s["word"])].append(s)
    idx = pd.read_csv(DICT_INDEX)
    idx = idx[idx.pose_exists]
    dict_rows = defaultdict(list)
    for r in idx.itertuples():
        for a in str(r.aliases).split("|"):
            dict_rows[norm_text(a)].append((r.source, r.pose_path, float(r.fps), int(r.n_frames)))
    matcher = GlossMatcher(sorted(set(segs) | set(dict_rows)))
    words = {n: ordered_words(t, matcher, norm_text) for n, t in captions.items()}
    needed = sorted({w for ws in words.values() for w in ws})
    vocab = {w: i for i, w in enumerate(needed)}
    print(f"{len(needed)} bank words used by the splits; "
          f"{sum(w in segs for w in needed)} with mined How2Sign segments, {sum(w in dict_rows for w in needed)} in the dictionary")

    # ---- target body frame for dictionary clips: How2Sign train mean
    h2s_train = [n for n in splits["train"] if n.startswith("how2sign__")]
    widths, centres = [], []
    for n in random.Random(0).sample(h2s_train, 300):
        w, c = body_stats(*load_vec(n))
        if w:
            widths.append(w)
            centres.append(c)
    target_width, target_centre = float(np.mean(widths)), np.mean(centres, axis=0)

    # ---- units
    units, unit_word, unit_src, unit_video = [], [], [], []
    h2s_units = defaultdict(list)       # word -> [(unit id, video)] best first
    cuts = defaultdict(list)
    for w in needed:
        for s in sorted(segs.get(w, []), key=lambda s: -s["p"])[:H2S_TOP]:
            uid = len(unit_word)
            units.append(None)
            unit_word.append(vocab[w])
            unit_src.append(SOURCE_ID["h2s"])
            unit_video.append(video_of(s["clip"]))
            cuts[s["clip"]].append((uid, *s["frames"]))
            h2s_units[w].append(uid)
    oasl_units, ocuts = defaultdict(list), defaultdict(list)
    for w in needed:
        for s in sorted(osegs.get(w, []), key=lambda s: -s["p"])[:H2S_TOP]:
            uid = len(unit_word)
            units.append(None)
            unit_word.append(vocab[w])
            unit_src.append(SOURCE_ID["openasl"])
            unit_video.append("openasl:" + s["video"])
            c0 = s.get("clip_start", 0)
            ocuts[s["clip"]].append((uid, s["frames"][0] - c0, s["frames"][1] - c0))
            oasl_units[w].append(uid)
    if osegs:
        print(f"OpenASL segments: {sum(len(v) for v in osegs.values())} of {len(osegs)} words; "
              f"{sum(w in osegs for w in needed)} bank words get OpenASL units ({sum(len(v) for v in oasl_units.values())} units)")
    yt_units, ycuts = defaultdict(list), defaultdict(list)
    for w in needed:
        for s in sorted(ysegs.get(w, []), key=lambda s: -s["p"])[:H2S_TOP]:
            uid = len(unit_word)
            units.append(None)
            unit_word.append(vocab[w])
            unit_src.append(SOURCE_ID["youtube"])
            unit_video.append("yt:" + s["video"])
            ycuts[s["clip"]].append((uid, *s["frames"]))
            yt_units[w].append(uid)
    if ysegs:
        print(f"YouTube-ASL segments: {sum(len(v) for v in ysegs.values())} of {len(ysegs)} words; "
              f"{sum(w in ysegs for w in needed)} bank words get YouTube units ({sum(len(v) for v in yt_units.values())} units)")
    with Pool(args.workers) as pool:
        for k, out in enumerate(pool.imap_unordered(_yt_clip_units, list(ycuts.items()), chunksize=8)):
            for uid, xy in out:
                units[uid] = xy
            if k % 5000 == 0:
                print(f"YouTube clips {k}/{len(ycuts)}", flush=True)
        for k, out in enumerate(pool.imap_unordered(_oasl_clip_units, list(ocuts.items()), chunksize=8)):
            for uid, xy in out:
                units[uid] = xy
            if k % 2000 == 0:
                print(f"OpenASL clips {k}/{len(ocuts)}", flush=True)
        for k, out in enumerate(pool.imap_unordered(_h2s_clip_units, list(cuts.items()), chunksize=8)):
            for uid, xy in out:
                units[uid] = xy
            if k % 2000 == 0:
                print(f"H2S clips {k}/{len(cuts)}", flush=True)
        dict_units = defaultdict(list)
        tasks = [(w, dict_rows[w], target_width, target_centre) for w in needed if w in dict_rows]
        for k, (w, got) in enumerate(pool.imap_unordered(_dict_word_units, tasks, chunksize=4)):
            for src, xy in got:
                dict_units[w].append(len(unit_word))
                units.append(xy)
                unit_word.append(vocab[w])
                unit_src.append(SOURCE_ID[src])
                unit_video.append("")
            if k % 500 == 0:
                print(f"dictionary words {k}/{len(tasks)}", flush=True)
    for w in list(h2s_units):
        h2s_units[w] = [u for u in h2s_units[w] if units[u] is not None]
    for w in list(oasl_units):
        oasl_units[w] = [u for u in oasl_units[w] if units[u] is not None]
    for w in list(yt_units):
        yt_units[w] = [u for u in yt_units[w] if units[u] is not None]

    # ---- per-sentence tables
    tables, n_pos, n_h2s, n_oasl, n_yt = {}, [], [], [], 0
    yt_set = {u for v in yt_units.values() for u in v}
    for n, ws in words.items():
        is_oasl = n.startswith("openasl__")
        vid = video_of(n) if n.startswith("how2sign__") else ("openasl:" + oasl_video_of(n) if is_oasl else None)
        rows, own = [], 0
        for w in ws:
            h = [u for u in h2s_units.get(w, []) if unit_video[u] != vid][:H2S_PER_SENT]
            o = [u for u in oasl_units.get(w, []) if unit_video[u] != vid][:H2S_PER_SENT] if is_oasl else []
            if is_oasl:                                # OpenASL sentence: its own dataset's mined clips first
                own += bool(o)
                h = o or h
            if ysegs:                                  # --youtube_segments only fills positions without a mined clip:
                y = yt_units.get(w, [])[:H2S_PER_SENT]    # H2S -> YouTube -> OpenASL; OpenASL -> H2S -> YouTube
                if not h:
                    h = y
                if not h and not is_oasl:
                    h = oasl_units.get(w, [])[:H2S_PER_SENT]
                n_yt += bool(h) and h[0] in yt_set
            d = dict_units.get(w, [])
            if h or d:
                rows.append((vocab[w], h, d))
        tables[n] = rows
        n_pos.append(len(rows))
        n_h2s.append(sum(1 for r in rows if r[1]))
        if is_oasl:
            n_oasl.append(own)

    # segments shorter than 4 frames were dropped from every table; keep their ids with a still placeholder
    n_empty = sum(u is None for u in units)
    units = [np.zeros((4, 69, 2), np.float16) if u is None else u for u in units]
    lengths = np.array([len(u) for u in units])
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(os.path.join(args.out_dir, "units.npz"), xy=np.concatenate(units), offsets=offsets,
             word=np.array(unit_word, np.int32), source=np.array(unit_src, np.int8))
    with open(os.path.join(args.out_dir, "bank.pkl"), "wb") as f:
        pickle.dump({"vocab": needed, "unit_video": unit_video, "tables": tables, "captions": captions,
                     "target_width": target_width, "target_centre": target_centre}, f)
    summary = {"units": len(units), "unused_short_units": n_empty, "h2s_units": int(np.sum(np.array(unit_src) == 0)),
               "frames": int(offsets[-1]), "mean_unit_frames": float(lengths.mean()), "vocab": len(needed),
               "sentences": len(tables), "positions_per_sentence": float(np.mean(n_pos)),
               "positions_with_h2s": float(np.mean(n_h2s)), "empty_sentences": float(np.mean(np.array(n_pos) == 0)),
               "openasl_units": int(np.sum(np.array(unit_src) == 4)),
               "openasl_sentence_positions_with_openasl_units": float(np.mean(n_oasl)) if n_oasl else 0.0,
               "youtube_units": int(np.sum(np.array(unit_src) == 5)), "positions_first_youtube": int(n_yt),
               "h2s_test_positions_with_mined_clip": float(np.mean([bool(r[1]) for n in splits["test"]
                                                                    if n.startswith("how2sign__") for r in tables[n]]))}
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--openasl_segments", default="", help="segments.jsonl of openasl_word_mining.py")
    p.add_argument("--youtube_segments", default="", help="segments.jsonl of youtube_asl_word_mining.py (12-09)")
    main(p.parse_args())
