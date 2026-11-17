import contextlib
import io
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_requests as b  # noqa: E402
import metrics as m  # noqa: E402


class TextRules(unittest.TestCase):
    def test_rejects_call_words_digits_and_tag_words(self):
        for text in ("I will roar at you. [roar-lion] Go.", "The lions sleep. [roar-lion] Go.",
                     "Wait 5 minutes. [growl-lion] Go.", "Oh no. [growl-lion] Go.",
                     "What a laughter. [sigh] Go."):
            with self.assertRaises(ValueError, msg=text):
                b.check_text("x", text)
        b.check_text("x", "You stay behind me. [roar-lion] I will keep you safe.")


class FrozenFiles(unittest.TestCase):
    def test_files_match_spec_and_manifest(self):
        with contextlib.redirect_stdout(io.StringIO()):
            b.main(["--check"])

    def test_every_file_parses_and_is_balanced(self):
        manifest = json.loads(b.MANIFEST.read_text())
        for name in manifest["files"]:
            rows = m.load_requests(b.REQUESTS / name)
            for r in rows:
                if r["tag"] and "lion" in r["tag"] and r["position"] == "middle" and r["plain_id"]:
                    plain = next(x for x in rows if x["id"] == r["plain_id"])
                    self.assertEqual(plain["reference"], r["reference"])
                    self.assertEqual(plain["tag_at"], r["tag_at"])
            if name.startswith(("dev", "confirm")):
                items = {r["item"]: r for r in rows if r["tag"]}
                cells = Counter((r["tag"], r["position"]) for r in items.values())
                self.assertEqual(set(cells.values()) - {2, 4}, set())
                self.assertEqual(len(cells), 9)
                raw = [json.loads(l) for l in (b.REQUESTS / name).read_text().splitlines()]
                self.assertEqual({r["voice_mode"] for r in raw}, {manifest["voice"]["mode"]})


if __name__ == "__main__":
    unittest.main()
