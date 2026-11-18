import random
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_layout  # noqa: E402
import preserve  # noqa: E402

from omnivoice.data.processor import OmniVoiceSampleProcessor  # noqa: E402

FRAMES = 100
MASK_ID = 1024


class FakeTokenizer:
    def __call__(self, text, return_tensors):
        class Out:
            input_ids = torch.zeros(1, 4, dtype=torch.long)

        return Out()


def processor():
    # Every cell outside the prompt is masked, so the prompt is exactly the
    # leading run of unmasked frames.
    return OmniVoiceSampleProcessor(
        text_tokenizer=FakeTokenizer(),
        num_channels=8,
        audio_mask_id=MASK_ID,
        prompt_ratio_range=(0.0, 0.3),
        mask_ratio_range=(1.0, 1.0),
        drop_cond_ratio=0.0,
        language_ratio=0.8,
        use_pinyin_ratio=0.0,
        instruct_ratio=0.0,
        only_instruct_ratio=0.0,
    )


def prompt_lengths(draws, **label):
    proc = processor()
    random.seed(0)
    lengths = []
    for _ in range(draws):
        sample = {"audio_tokens": torch.randint(0, 1024, (8, FRAMES)), "label": {"text": "a [roar-lion] b", **label}}
        out = proc(sample)
        audio_inputs = out["input_ids"][:, out["audio_mask"]]
        audio_labels = out["labels"][:, out["audio_mask"]]
        length = int((audio_inputs[0] != MASK_ID).sum())
        assert (audio_labels[:, :length] == -100).all() and (audio_labels[:, length:] != -100).all()
        lengths.append(length)
    return lengths


class PromptCap(unittest.TestCase):
    def test_prompt_never_passes_the_cap(self):
        lengths = prompt_lengths(300, prompt_max_tokens=5)
        self.assertEqual(max(lengths), 5)
        self.assertEqual(min(lengths), 0)

    def test_cap_of_zero_means_no_prompt(self):
        self.assertEqual(set(prompt_lengths(50, prompt_max_tokens=0)), {0})

    def test_without_the_field_the_prompt_is_the_upstream_draw(self):
        lengths = prompt_lengths(300)
        self.assertGreater(max(lengths), 20)
        self.assertEqual(lengths, prompt_lengths(300, prompt_max_tokens=FRAMES))


class Kl(unittest.TestCase):
    def test_zero_for_identical_logits_and_positive_otherwise(self):
        torch.manual_seed(0)
        base = torch.randn(2, 8, 6, 1025)
        cells = torch.ones(2, 8, 6, dtype=torch.bool)
        w = torch.full((8,), 1 / 8)
        self.assertAlmostEqual(preserve.kl_to_base(base, base.clone(), cells, w).item(), 0.0, places=6)
        self.assertGreater(preserve.kl_to_base(base, torch.randn_like(base), cells, w).item(), 0.1)

    def test_only_selected_cells_count(self):
        torch.manual_seed(0)
        base = torch.randn(2, 8, 6, 1025)
        other = base.clone()
        other[1] = torch.randn(8, 6, 1025)
        cells = torch.zeros(2, 8, 6, dtype=torch.bool)
        cells[0] = True
        w = torch.full((8,), 1 / 8)
        self.assertAlmostEqual(preserve.kl_to_base(base, other, cells, w).item(), 0.0, places=6)

    def test_plain_rule(self):
        self.assertTrue(preserve.is_plain("Stay behind me."))
        self.assertFalse(preserve.is_plain("Stay. [roar-lion] I am here."))


class Layout(unittest.TestCase):
    def rows(self):
        return [
            {"id": "t", "text": "Stay. [roar-lion] I am here.", "num_tokens": 90, "prompt_max_tokens": 30},
            {"id": "p", "text": "Stay. I am here.", "num_tokens": 60},
        ]

    def test_valid_set_passes(self):
        self.assertEqual(check_layout.violations(self.rows()), [])

    def test_missing_cap_twin_and_range(self):
        rows = self.rows()
        del rows[0]["prompt_max_tokens"]
        self.assertEqual(check_layout.violations(rows), [("t", "tagged row lacks prompt_max_tokens")])
        rows = self.rows()[:1]
        self.assertEqual(check_layout.violations(rows), [("t", "no plain twin")])
        rows = self.rows()
        rows[0]["prompt_max_tokens"] = 90
        self.assertEqual(len(check_layout.violations(rows)), 1)
        rows = self.rows()
        rows[1]["prompt_max_tokens"] = 3
        self.assertEqual(check_layout.violations(rows), [("p", "plain row has prompt_max_tokens")])


if __name__ == "__main__":
    unittest.main()
