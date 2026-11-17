import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as m  # noqa: E402


def req(ident, text, **extra):
    return m.parse_request({"id": ident, "text": text, **extra})


class Normalization(unittest.TestCase):
    def test_tags_removed_from_reference_only(self):
        self.assertEqual(m.reference_words("Stay. [roar-lion] I'm here!"), ["stay", "i'm", "here"])
        self.assertEqual(m.words("[roar-lion] stay"), ["roar", "lion", "stay"])

    def test_case_punctuation_apostrophes(self):
        self.assertEqual(m.words("Don’t   STOP, ok?!"), ["don't", "stop", "ok"])

    def test_numbers_same_on_both_sides(self):
        self.assertEqual(m.words("I ate 21 figs and 100 dates"), m.words("I ate twenty one figs and one hundred dates"))
        self.assertEqual(m.words("0 7 19 40 305"), "zero seven nineteen forty three hundred five".split())
        self.assertEqual(m.words("1234 007"), ["1234", "007"])

    def test_hyphen_splits(self):
        self.assertEqual(m.words("well-known"), ["well", "known"])


class Alignment(unittest.TestCase):
    def test_counts(self):
        c = m.counts(m.align("a b c d".split(), "a x c d e".split()))
        self.assertEqual((c["ref"], c["sub"], c["del"], c["ins"]), (4, 1, 0, 1))
        self.assertAlmostEqual(c["rate"], 0.5)

    def test_repeated_words(self):
        c = m.counts(m.align("no no no".split(), "no no".split()))
        self.assertEqual((c["sub"], c["del"], c["ins"]), (0, 1, 0))
        c = m.counts(m.align("go now".split(), "go go go now".split()))
        self.assertEqual((c["sub"], c["del"], c["ins"]), (0, 0, 2))

    def test_empty_sides(self):
        self.assertEqual(m.counts(m.align(["a"], []))["del"], 1)
        self.assertEqual(m.counts(m.align([], ["a"]))["rate"], None)


class Requests(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(req("a", "[growl-lion] Back off now.")["position"], "start")
        self.assertEqual(req("b", "Back off now. [growl-lion]")["position"], "end")
        r = req("c", "You stay behind me. [roar-lion] I will keep you safe.")
        self.assertEqual((r["position"], r["tag_at"]), ("middle", 4))

    def test_rejects_bad_rows(self):
        with self.assertRaises(ValueError):
            req("a", "[roar-lion] one [growl-lion] two")
        with self.assertRaises(ValueError):
            req("a", "[roar-lion]")
        with self.assertRaises(ValueError):
            req("a", "Stay here. [roar-lion] Now.", position="start")
        with self.assertRaises(ValueError):
            req("a", "Stay here now.", prefix="Stay", suffix="now")

    def test_plain_twin_split(self):
        r = req("p", "You stay behind me. I will keep you safe.", prefix="You stay behind me.", suffix="I will keep you safe.")
        self.assertEqual(r["tag_at"], 4)


MIDDLE = "You stay behind me. [roar-lion] I will keep you safe."


class Scoring(unittest.TestCase):
    def test_perfect(self):
        row = m.score_item(req("a", MIDDLE), "You stay behind me. I will keep you safe.")
        self.assertTrue(row["exact"])
        self.assertTrue(row["suffix_retention"]["retained"])
        self.assertEqual(row["proposed_tag_outcome"], "unknown")
        self.assertEqual(row["possible_call_transcriptions"], [])

    def test_call_transcribed_as_word_is_kept_and_listed(self):
        row = m.score_item(req("a", MIDDLE), "You stay behind me. Roar! I will keep you safe.")
        self.assertEqual(row["words"]["ins"], 1)
        self.assertAlmostEqual(row["words"]["rate"], 1 / 9)
        self.assertEqual(row["possible_call_transcriptions"], [{"op": "I", "hyp": "roar"}])
        self.assertIn("roar", row["hypothesis"])
        self.assertEqual(row["proposed_tag_outcome"], "unknown")  # a call word alone is not "spoken aloud"
        self.assertTrue(row["suffix_retention"]["retained"])

    def test_grr_and_ah_listed(self):
        row = m.score_item(req("a", MIDDLE), "You stay behind me grr ah I will keep you safe")
        self.assertEqual([z["hyp"] for z in row["possible_call_transcriptions"]], ["grr", "ah"])
        self.assertEqual(row["other_insertions"], [])

    def test_tag_read_aloud(self):
        row = m.score_item(req("a", MIDDLE), "You stay behind me roar lion I will keep you safe")
        self.assertTrue(row["tag_words_heard"])
        self.assertEqual(row["proposed_tag_outcome"], "spoken_aloud")

    def test_substitution_at_boundary_listed(self):
        row = m.score_item(req("a", MIDDLE), "You stay behind me. Rawr will keep you safe.")
        self.assertIn({"op": "S", "ref": "i", "hyp": "rawr"}, row["possible_call_transcriptions"])

    def test_insertion_elsewhere_not_attributed_to_call(self):
        row = m.score_item(req("a", MIDDLE), "Well you stay behind me. I will keep you safe.")
        self.assertEqual(row["possible_call_transcriptions"], [])
        self.assertEqual(row["other_insertions"], [{"after_ref_words": 0, "hyp": "well"}])

    def test_omitted_suffix(self):
        row = m.score_item(req("a", MIDDLE), "You stay behind me.")
        s = row["suffix_retention"]
        self.assertFalse(s["retained"])
        self.assertEqual((s["words"], s["deleted"]), (5, 5))
        self.assertTrue(row["prefix_retention"]["retained"])
        self.assertEqual(row["trailing_deleted_words"], 5)
        self.assertAlmostEqual(row["words"]["rate"], 5 / 9)

    def test_partial_suffix(self):
        row = m.score_item(req("a", MIDDLE), "You stay behind me. I will keep")
        self.assertFalse(row["suffix_retention"]["retained"])
        self.assertEqual(row["suffix_retention"]["matched"], 3)
        self.assertEqual(row["trailing_deleted_words"], 2)

    def test_start_and_end_tags(self):
        start = m.score_item(req("s", "[snarl-lion] Back away from the water."), "Back away from the water.")
        self.assertIsNone(start["prefix_retention"])
        self.assertTrue(start["suffix_retention"]["retained"])
        end = m.score_item(req("e", "Back away from the water. [snarl-lion]"), "Back away from the water. Snarl.")
        self.assertIsNone(end["suffix_retention"])
        self.assertEqual(end["possible_call_transcriptions"], [{"op": "I", "hyp": "snarl"}])
        start_call = m.score_item(req("s", "[snarl-lion] Back away."), "Hah back away")
        self.assertEqual(start_call["possible_call_transcriptions"], [{"op": "I", "hyp": "hah"}])

    def test_empty_hypothesis(self):
        row = m.score_item(req("a", MIDDLE), "")
        self.assertEqual(row["words"]["del"], 9)
        self.assertEqual(row["words"]["rate"], 1.0)
        self.assertFalse(row["prefix_retention"]["retained"])
        self.assertEqual(row["proposed_tag_outcome"], "unknown")

    def test_numbers_and_punctuation(self):
        row = m.score_item(req("a", "Wait here for ten minutes. [growl-lion] Then come back!"),
                           "wait here, for 10 minutes... then come back")
        self.assertTrue(row["exact"])

    def test_plain_has_no_call_fields(self):
        r = req("p", "You stay behind me. I will keep you safe.", prefix="You stay behind me.", suffix="I will keep you safe.")
        row = m.score_item(r, "You stay behind me. I will keep you safe.")
        self.assertIsNone(row["proposed_tag_outcome"])
        self.assertTrue(row["suffix_retention"]["retained"])


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        sr = 24000
        t = np.arange(sr * 2) / sr
        tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        sf.write(self.d / "tag__s1.wav", tone, sr, subtype="FLOAT")
        sf.write(self.d / "plain__s1.wav", tone[: sr], sr, subtype="FLOAT")
        clipped = tone.copy()
        clipped[:10] = 1.0
        sf.write(self.d / "clip__s1.wav", clipped, sr, subtype="FLOAT")
        sf.write(self.d / "silent__s1.wav", np.zeros(sr, np.float32), sr, subtype="FLOAT")
        rows = [
            {"id": "tag__s1", "item": "tag", "kind": "animal", "seed": 1, "text": MIDDLE, "plain_id": "plain__s1"},
            {"id": "plain__s1", "item": "plain", "kind": "plain", "seed": 1, "text": "You stay behind me. I will keep you safe.",
             "prefix": "You stay behind me.", "suffix": "I will keep you safe."},
            {"id": "clip__s1", "kind": "animal", "text": "[growl-lion] Go away now."},
            {"id": "silent__s1", "kind": "animal", "text": "Go away now. [snarl-lion]"},
            {"id": "missing__s1", "kind": "animal", "text": "Go away now. [snarl-lion]"},
        ]
        (self.d / "req.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (self.d / "results.jsonl").write_text(json.dumps({"id": "missing__s1", "status": "error"}) + "\n")
        asr = [
            {"id": "tag__s1", "status": "ok", "results": [{"text": "You stay behind me. Roar. I will keep you safe.", "language": "English"}]},
            {"id": "plain__s1", "text": "You stay behind me. I will keep you safe."},
            {"id": "clip__s1", "text": "Go away now."},
            {"id": "silent__s1", "text": ""},
        ]
        (self.d / "asr.jsonl").write_text("".join(json.dumps(r) + "\n" for r in asr))

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli(self):
        out = self.d / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            m.main(["score", "--requests", str(self.d / "req.jsonl"), "--asr", str(self.d / "asr.jsonl"),
                    "--audio-dir", str(self.d), "--out-dir", str(out)])
        items = {r["id"]: r for r in json.loads((out / "items.json").read_text())["items"]}
        self.assertAlmostEqual(items["tag__s1"]["duration_ratio_to_plain"], 2.0)
        self.assertEqual(items["clip__s1"]["audio"]["clipped_samples"], 10)
        self.assertFalse(items["silent__s1"]["audio"]["completed"])
        self.assertFalse(items["missing__s1"]["audio"]["completed"])
        self.assertEqual(items["missing__s1"]["hypothesis"], [])
        self.assertTrue(items["tag__s1"]["audio"]["completed"])
        summary = json.loads((out / "summary.json").read_text())["groups"]
        self.assertEqual(summary["tagged"]["by_listener_tag_outcome"], {"unreviewed": {"takes": 4, "wer": summary["tagged"]["words"]["wer"]}})
        self.assertEqual(summary["all"]["audio"]["takes_with_clipping"], 1)
        template = [json.loads(l) for l in (out / "listener-template.jsonl").read_text().splitlines()]
        self.assertEqual(len(template), 5)
        self.assertTrue(all(t["tag_outcome"] is None and t["listener"] is None for t in template))
        for row in items.values():
            self.assertNotIn("tag_outcome", row)  # automatic output never carries listener fields

    def test_listener_splits_wer_by_call_status(self):
        rows = m.load_requests(self.d / "req.jsonl")
        asr = m.load_asr(self.d / "asr.jsonl")
        listener = {
            "tag__s1": {"id": "tag__s1", "listener": "L", "tag_outcome": "call_confirmed_by_listener"},
            "clip__s1": {"id": "clip__s1", "listener": "L", "tag_outcome": "omitted"},
        }
        _, summary = m.score(rows, asr, self.d, listener)
        outcomes = summary["tagged"]["by_listener_tag_outcome"]
        self.assertEqual(outcomes["omitted"], {"takes": 1, "wer": 0.0})
        self.assertEqual(outcomes["call_confirmed_by_listener"]["takes"], 1)
        self.assertEqual(outcomes["unreviewed"]["takes"], 2)

    def test_listener_validation(self):
        bad = self.d / "l.jsonl"
        bad.write_text(json.dumps({"id": "x", "listener": "L", "tag_outcome": "probably_call"}) + "\n")
        with self.assertRaises(ValueError):
            m.load_listener(bad)
        bad.write_text(json.dumps({"id": "x", "tag_outcome": "omitted"}) + "\n")
        with self.assertRaises(ValueError):
            m.load_listener(bad)

    def test_asr_mismatch_raises(self):
        rows = m.load_requests(self.d / "req.jsonl")
        with self.assertRaises(ValueError):
            m.score(rows, {"tag__s1": "x"}, self.d)

    def test_asr_input(self):
        out = self.d / "asr-in.jsonl"
        n = m.write_asr_input(m.load_requests(self.d / "req.jsonl"), self.d, out)
        self.assertEqual(n, 4)
        first = json.loads(out.read_text().splitlines()[0])
        self.assertEqual((first["id"], first["op"], len(first["items"])), ("tag__s1", "transcribe", 1))


if __name__ == "__main__":
    unittest.main()
