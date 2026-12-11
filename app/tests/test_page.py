"""Static checks of the single-page front end (app/index.html). No server, no GPU.
    python -m unittest discover -s app/tests -v
"""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
HTML = (APP / "index.html").read_text(encoding="utf-8")
JS = HTML[HTML.index("<script>") + len("<script>"):HTML.rindex("</script>")]


def lang_block(lang):
    a = JS.index(f"  {lang}: {{")
    return JS[a:JS.index("\n  }", a)]


class PageTest(unittest.TestCase):
    def test_every_element_the_script_uses_exists(self):
        ids = set(re.findall(r'\bid="([^"]+)"', HTML))
        used = set(re.findall(r'\$\("([^"]+)"\)', JS))
        self.assertGreater(len(used), 30)
        self.assertEqual(sorted(used - ids), [])

    def test_element_ids_are_unique(self):
        ids = re.findall(r'\bid="([^"]+)"', HTML)
        self.assertEqual(sorted(i for i in set(ids) if ids.count(i) > 1), [])

    def test_every_label_is_translated_in_both_languages(self):
        keys = set(re.findall(r'data-i18n="([^"]+)"', HTML)) | set(re.findall(r'\bt\("([a-zA-Z0-9]+)"', JS))
        self.assertGreater(len(keys), 40)
        for lang in ("zh", "en"):
            block = lang_block(lang)
            self.assertEqual(sorted(k for k in keys if not re.search(r"\b%s: " % k, block)), [], lang)

    def test_three_screens_and_their_tabs(self):
        for s in ("home", "s2t", "t2s"):
            self.assertIn(f'id="screen-{s}"', HTML)
            self.assertIn(f'class="tab" data-go="{s}"', HTML)
        self.assertEqual(re.search(r'const SCREENS = \[(.*?)\]', JS).group(1), '"home", "s2t", "t2s"')

    def test_each_use_case_has_its_controls(self):
        s2t = HTML[HTML.index('id="screen-s2t"'):HTML.index('id="screen-t2s"')]
        t2s = HTML[HTML.index('id="screen-t2s"'):HTML.index('<nav class="tabs"')]
        for i in ("video", "overlay", "camBtn", "recBtn", "file", "s2tText", "speakBtn", "autoSpeak"):
            self.assertIn(f'id="{i}"', s2t, i)
        for i in ("text", "micBtn", "genBtn", "pace", "avatar", "playBtn", "againBtn", "speed", "viewChar", "viewSkel"):
            self.assertIn(f'id="{i}"', t2s, i)

    def test_page_loads_nothing_from_other_sites(self):
        # the page must work on a network that only reaches the server: no CDN scripts, styles, fonts or images
        external = re.findall(r'(?:src|href)="(https?://[^"]+)"', HTML)
        self.assertEqual(external, [])

    def test_page_calls_only_the_documented_endpoints(self):
        self.assertEqual(sorted(set(re.findall(r'"(api/[a-z0-9]+)', JS))), ["api/health", "api/sign2text", "api/text2sign"])

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_script_parses(self):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(JS)
        r = subprocess.run(["node", "--check", f.name], capture_output=True, text=True)
        Path(f.name).unlink()
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
