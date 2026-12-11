"""Word slots for the retrieval time layout (12-08, user: "如果有就抄，如果没有的片段不要硬抄").

RagBankUnified lays the retrieved word clips out in word order (1-token gap) and scales that timeline to the motion
length. Only words WITH a clip are on that timeline, so the clips are stretched over the time where the words without
a clip are signed, and the copy loss pulls those positions to another word's clip ("hard copying").

This script gives, for every How2Sign sentence of a rag_bank, ALL its content words in English order (the tokens
rag_bank_build.ordered_words looks at: not a function word, longer than one character, phrases claim their tokens),
each marked with the bank-table row that retrieves it (-1 = no clip: not a bank word, beyond the 12-word cut, or no
unit). With --rag_slots, RagBankUnified gives a clip-less word its own span (median unit length) on the timeline, so
nothing is copied there and that span is left to the generator.

Exactness check: the matched words (first 12) must reproduce the table rows in order; sentences that do not are left
out of the output (RagBankUnified then keeps the old layout for them) and counted.
    python rag_bank_slots.py --bank_dir $R/rag_bank --out $R/rag_bank_slots/slots_h2s.pkl
"""
import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

from rag_bank_build import FUNCTION_WORDS, MAX_POS
from signrag_common import norm_text
from slp_retrieval_diag import DICT_INDEX, SEGMENTS
from word_retrieval_h2s import GlossMatcher


def content_slots(text, matcher):
    """[(token index, gloss or None)] of every content word, in English order (ordered_words without the cut and
    without dropping words that have no gloss)."""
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
        hits.append((i, (w if w in gs else sorted(gs)[0]) if gs else None))
    return sorted(hits, key=lambda h: h[0])


def main(args):
    with open(f"{args.bank_dir}/bank.pkl", "rb") as f:
        bank = pickle.load(f)
    vocab_id = {w: i for i, w in enumerate(bank["vocab"])}
    tok_off = np.load(f"{args.bank_dir}/latents.npz")["tok_offsets"]

    # the matcher of rag_bank_build.main: mined How2Sign train words + dictionary aliases
    segs = set()
    for l in open(SEGMENTS):
        s = json.loads(l)
        if s["subset"] == "train":
            segs.add(norm_text(s["word"]))
    idx = pd.read_csv(DICT_INDEX)
    idx = idx[idx.pose_exists]
    dict_words = {norm_text(a) for r in idx.itertuples() for a in str(r.aliases).split("|")}
    matcher = GlossMatcher(sorted(segs | dict_words))

    slots, bad, n_words, n_clip = {}, [], 0, 0
    names = [n for n in bank["tables"] if n.startswith(args.prefix)]
    for j, n in enumerate(names):
        rows = bank["tables"][n]
        hits = content_slots(bank["captions"][n], matcher)
        out, r, matched = [], 0, 0
        for _, g in hits:
            row = -1
            if g is not None and matched < MAX_POS:
                matched += 1
                if r < len(rows) and rows[r][0] == vocab_id.get(g, -2):
                    row, r = r, r + 1
            out.append(row)
        if r != len(rows):
            bad.append(n)
            continue
        slots[n] = np.asarray(out, dtype=np.int16)
        n_words += len(out)
        n_clip += sum(x >= 0 for x in out)
        if j % 5000 == 0:
            print(f"{j}/{len(names)}", flush=True)

    unit_len = np.diff(tok_off)
    miss_len = int(round(float(np.median(unit_len))))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"slots": slots, "miss_len": miss_len, "bank_dir": args.bank_dir}, f)
    print(f"{len(slots)} / {len(names)} sentences ({len(bad)} do not reproduce their table rows, e.g. {bad[:3]})")
    print(f"content words {n_words}, with a retrieved clip {n_clip} ({n_clip / max(1, n_words):.1%}); "
          f"words per sentence {n_words / max(1, len(slots)):.2f}; clip-less span = median unit length "
          f"{miss_len} latent tokens (mean {unit_len.mean():.2f})")
    test = set(open("/home/student/hwu/Workplace/MoMADiff/datasets/How2SignOpenASLPose2D/test.txt").read().split())
    tw = [s for n, s in slots.items() if n in test]
    if tw:
        a = np.concatenate(tw)
        print(f"test: {len(tw)} sentences, content words {len(a)}, with a clip {(a >= 0).mean():.1%}, "
              f"sentences with every content word clipped {np.mean([bool((s >= 0).all()) for s in tw]):.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bank_dir", default="/data/hwu/Uni_sign_repo/out/signrag_retrieval/rag_bank")
    p.add_argument("--out", default="/data/hwu/Uni_sign_repo/out/signrag_retrieval/rag_bank_slots/slots_h2s.pkl")
    p.add_argument("--prefix", default="how2sign__")
    main(p.parse_args())
