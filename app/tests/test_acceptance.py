"""Acceptance tests of the two use cases, run against a live server (the model must be loaded).
    bash app/run.sh &                                   # wait for "ready"
    python -m unittest app/tests/test_acceptance.py -v
    SIGN_APP_URL=http://127.0.0.1:7861 python -m unittest app/tests/test_acceptance.py -v
They are skipped when no server answers. The sign -> text tests also need the sample clips in app/demo_videos/
(training clips of How2Sign and OpenASL, see app/README.md); without them those tests are skipped.
"""
import csv
import json
import os
import re
import unittest
import urllib.error
import urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
URL = os.environ.get("SIGN_APP_URL", "http://127.0.0.1:7860").rstrip("/")
CLIPS = APP / "demo_videos"


def call(path, data=None, ctype="application/json", timeout=180):
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": ctype} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def server_ready():
    try:
        return json.loads(call("/api/health", timeout=5)[1]).get("ready", False)
    except Exception:
        return False


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower().replace("’", "'"))


def exact_clips():
    if not (CLIPS / "list.csv").exists():
        return []
    with open(CLIPS / "list.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r["match"] == "exact" and (CLIPS / r["file"]).exists()]


@unittest.skipUnless(server_ready(), f"no ready server at {URL}")
class Acceptance(unittest.TestCase):
    def text2sign(self, **req):
        code, body = call("/api/text2sign", json.dumps(req).encode())
        return code, json.loads(body)

    # ------------------------------------------------------------ shared
    def test_AT01_page_and_health(self):
        code, page = call("/")
        self.assertEqual(code, 200)
        for s in (b'id="screen-home"', b'id="screen-s2t"', b'id="screen-t2s"'):
            self.assertIn(s, page)
        h = json.loads(call("/api/health")[1])
        self.assertTrue(h["ready"])
        self.assertIsNone(h["error"])

    # ------------------------------------------------------------ UC2: text -> sign
    def test_AT02_sentence_becomes_a_signing_animation(self):
        code, out = self.text2sign(text="Thank you for watching.", seed=0)
        self.assertEqual(code, 200)
        self.assertEqual(out["fps"], 24)
        self.assertGreaterEqual(out["frames"], 16)
        self.assertEqual(len(out["joints"]), out["frames"])
        self.assertEqual((len(out["joints"][0]), len(out["joints"][0][0])), (69, 2))          # skeleton view
        anim = out["anim"]                                                                     # character view
        self.assertEqual(len(anim["joints"]), out["frames"] + anim["lead"] + anim["tail"])
        self.assertEqual((len(anim["joints"][0]), len(anim["head"][0])), (51, 7))
        shown = " ".join(w["word"].lower() for w in out["words"])               # the chips under the character
        self.assertIn("thank you", shown)
        self.assertIn("watching", shown)

    def test_AT03_pace_changes_the_length(self):
        text = "I want to learn sign language with my friends."
        n = {s: self.text2sign(text=text, speed=s, seed=0)[1]["frames"] for s in (0.75, 1.0, 1.3)}
        self.assertGreater(n[0.75], n[1.0])
        self.assertGreater(n[1.0], n[1.3])

    def test_AT04_longer_sentences_take_longer_to_sign(self):
        short = self.text2sign(text="Hello.", seed=0)[1]["frames"]
        long_ = self.text2sign(text="Today we are going to talk about how to cook dinner for your family.", seed=0)[1]["frames"]
        self.assertGreater(long_, short)

    def test_AT05_bad_text_is_refused_with_a_message(self):
        for text in ("", "   ", "word " * 61):
            code, out = self.text2sign(text=text)
            self.assertEqual(code, 400, repr(text[:20]))
            self.assertTrue(out["error"])
        code, _ = call("/api/text2sign", b"this is not json")
        self.assertEqual(code, 400)

    # ------------------------------------------------------------ UC1: sign -> text
    @unittest.skipUnless(exact_clips(), "no sample clips in app/demo_videos")
    def test_AT06_sample_clips_are_translated_word_for_word(self):
        wrong = []
        for r in exact_clips():
            code, body = call("/api/sign2text", (CLIPS / r["file"]).read_bytes(), "video/mp4")
            out = json.loads(body)
            if code != 200 or words(out.get("text", "")) != words(r["reference"]):
                wrong.append((r["file"], r["reference"], out.get("text", out.get("error"))))
        self.assertEqual(wrong, [])

    @unittest.skipUnless(exact_clips(), "no sample clips in app/demo_videos")
    def test_AT07_answer_carries_what_the_page_draws(self):
        r = exact_clips()[0]
        code, body = call("/api/sign2text", (CLIPS / r["file"]).read_bytes(), "video/mp4")
        out = json.loads(body)
        self.assertEqual(code, 200)
        self.assertGreater(out["frames"], 4)
        self.assertEqual(len(out["overlay"][0][0]), 3)                       # x, y, confidence for the keypoint overlay
        for k in ("left_hand", "right_hand", "video_seconds", "pose_seconds", "translate_seconds"):
            self.assertIn(k, out)

    def test_AT08_a_file_that_is_not_a_video_is_refused_and_the_server_survives(self):
        code, body = call("/api/sign2text", b"this is not a video" * 50, "video/mp4")
        self.assertEqual(code, 400)
        self.assertIn("video", json.loads(body)["error"])
        self.assertTrue(server_ready())

    def test_AT09_unknown_api_path(self):
        self.assertEqual(call("/api/nothing", b"{}")[0], 404)


if __name__ == "__main__":
    unittest.main()
