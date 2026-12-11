"""Unit tests of app/server.py that need no model and no GPU: the motion clean-up and the HTTP layer
(routes, limits, error codes) while the model is "still loading".
    python -m unittest discover -s app/tests -v
"""
import gzip
import http.client
import json
import sys
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))
import server  # noqa: E402


def fake_clip(T=40):
    """[T, 69, 2] joints of a still signer whose right wrist moves on a small circle."""
    rng = np.random.default_rng(0)
    J = np.zeros((T, 69, 2))
    # corpus convention: joint 3 (the signer's left shoulder) is on the right of the image
    body = np.array([[0, -0.55], [0.05, -0.6], [-0.05, -0.6], [0.2, -0.3], [-0.2, -0.3], [0.25, 0.0], [-0.25, 0.0],
                     [0.2, 0.2], [-0.2, 0.2]])
    J[:, :9] = body
    t = np.linspace(0, 2 * np.pi, T)
    J[:, 7] += 0.1 * np.stack([np.cos(t), np.sin(t)], -1)
    for h, w in ((9, 7), (30, 8)):
        J[:, h:h + 21] = J[:, w:w + 1] + rng.normal(0, 0.02, (1, 21, 2))
    J[:, 51:] = J[:, 0:1] + rng.normal(0, 0.04, (1, 18, 2))
    return J + rng.normal(0, 0.002, J.shape)


class MotionTest(unittest.TestCase):
    def test_gauss_keeps_a_constant_signal(self):
        x = np.full((20, 3), 2.5)
        np.testing.assert_allclose(server._gauss(x, 2.0), x, atol=1e-9)

    def test_gauss_reduces_noise(self):
        x = np.random.default_rng(1).normal(0, 1, (200, 1))
        self.assertLess(server._gauss(x, 2.0).std(), 0.6 * x.std())

    def test_polish_motion_shapes_and_rest_pose(self):
        J = fake_clip(40)
        a = server.polish_motion(J)
        joints, head = np.array(a["joints"]), np.array(a["head"])
        self.assertEqual(joints.shape[1:], (51, 2))
        self.assertEqual(head.shape, (len(joints), 7))
        self.assertEqual(len(joints), 40 + a["lead"] + a["tail"])          # rest pose added before and after
        self.assertTrue(np.isfinite(joints).all() and np.isfinite(head).all())
        self.assertGreater(a["S"], 0)
        self.assertGreater(a["r"], 0)
        np.testing.assert_allclose(joints[0], joints[-1], atol=0.05)       # starts and ends in the same rest pose

    def test_polish_motion_keeps_the_shoulder_width_fixed(self):
        a = server.polish_motion(fake_clip(40))
        j = np.array(a["joints"])
        w = np.linalg.norm(j[:, 3] - j[:, 4], axis=-1)
        self.assertLess(w.std() / w.mean(), 0.01)

    def test_parts_to_joints_layout(self):
        T = 5
        parts = {"body": np.zeros((T, 9, 3)), "left": np.ones((T, 21, 3)), "right": np.ones((T, 21, 3)),
                 "face_all": np.zeros((T, 18, 3))}
        j = server.Engine.parts_to_joints(parts)
        self.assertEqual(j.shape, (T, 69, 2))
        np.testing.assert_allclose(j[0, 9], [2 * server.ASPECT, 2])        # a hand joint = wrist + 2 * offset, x scaled


class HttpTest(unittest.TestCase):
    """The handler with the model not loaded (STATE['ready'] is False): what a user meets in the first 25 s."""

    @classmethod
    def setUpClass(cls):
        cls.saved = dict(server.STATE)
        server.STATE.update(ready=False, stage="building the model", error=None)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.httpd.daemon_threads = True
        cls.httpd.args = types.SimpleNamespace(checkpoint="none", tmp_dir="/tmp")
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        server.STATE.clear()
        server.STATE.update(cls.saved)

    def request(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        data = r.read()
        if r.getheader("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
        c.close()
        return r, data

    def test_index_is_served_and_never_cached(self):
        for path in ("/", "/index.html"):
            r, data = self.request("GET", path)
            self.assertEqual(r.status, 200)
            self.assertIn("text/html", r.getheader("Content-Type"))
            self.assertEqual(r.getheader("Cache-Control"), "no-store")
            self.assertIn(b'id="screen-home"', data)

    def test_index_is_compressed_when_the_browser_accepts_gzip(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/", headers={"Accept-Encoding": "gzip"})
        r = c.getresponse()
        raw = r.read()
        c.close()
        self.assertEqual(r.getheader("Content-Encoding"), "gzip")
        self.assertLess(len(raw), 0.5 * (APP / "index.html").stat().st_size)

    def test_health_reports_loading(self):
        r, data = self.request("GET", "/api/health")
        h = json.loads(data)
        self.assertEqual(r.status, 200)
        self.assertFalse(h["ready"])
        self.assertEqual(h["stage"], "building the model")
        self.assertEqual(h["fps"], 24)

    def test_install_files_are_served(self):
        for path, ctype in (("/manifest.webmanifest", "application/manifest+json"), ("/sw.js", "text/javascript"),
                            ("/static/icon-192.png", "image/png"), ("/static/icon-512.png", "image/png")):
            r, data = self.request("GET", path)
            self.assertEqual(r.status, 200, path)
            self.assertIn(ctype, r.getheader("Content-Type"))
            self.assertGreater(len(data), 100)
        self.assertEqual(json.loads(self.request("GET", "/manifest.webmanifest")[1])["display"], "standalone")

    def test_unknown_paths_and_path_traversal_give_404(self):
        for path in ("/nope", "/server.py", "/static/../server.py", "/static/%2e%2e/server.py", "/api/unknown"):
            r, data = self.request("GET", path)
            self.assertEqual(r.status, 404, path)
            self.assertEqual(json.loads(data), {"error": "not found"})

    def test_post_without_body_is_rejected(self):
        r, data = self.request("POST", "/api/text2sign", body=b"")
        self.assertEqual(r.status, 400)
        self.assertIn("error", json.loads(data))

    def test_post_larger_than_the_limit_is_rejected_before_it_is_read(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.putrequest("POST", "/api/sign2text")
        c.putheader("Content-Type", "video/mp4")
        c.putheader("Content-Length", str(server.MAX_UPLOAD + 1))
        c.endheaders()
        r = c.getresponse()
        self.assertEqual(r.status, 413)
        c.close()

    def test_requests_during_loading_get_503_with_the_stage(self):
        for path, body in (("/api/text2sign", json.dumps({"text": "Hello."}).encode()), ("/api/sign2text", b"x" * 10)):
            r, data = self.request("POST", path, body=body)
            self.assertEqual(r.status, 503, path)
            self.assertIn("still loading", json.loads(data)["error"])


if __name__ == "__main__":
    unittest.main()
