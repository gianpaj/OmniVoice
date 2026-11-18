# Agent Note: Plain speech held at the base model by a KL term

Status: implemented — the trainer and its engineering check exist; no animal training has used it

## Problem

A LoRA trained on a handful of tagged performances can damage ordinary speech.
Cross-entropy on plain lines does not prevent it: the earlier project's
teacher-forced loss looked normal while generated speech lost words, and the
Inworld TTS-2 report (§6) describes the same failure in cross-entropy-only
follow-up training, fixed there by distilling from the frozen parent model.

## Decision

`research/animal_tts/train/preserve.py` provides `PreservingTrainer`, a
subclass of the upstream `OmniTrainer`. On the masked audio cells of plain
lines it adds `kl_weight * KL(base || adapted)` to the upstream loss, averaged
per codebook with the upstream codebook weights.

- A plain line is a training line whose text has no bracket tag. Tagged lines
  get the upstream loss only.
- The base distribution comes from the same model inside PEFT's
  `disable_adapter()`, which bypasses the LoRA layers and the trained copies of
  `audio_embeddings` and `audio_heads`.
- `flag_plain_lines(loader)` wraps the loader's processor and collator so each
  batch carries `preserve` [B]. It supports the padding collator only.
- Upstream `OmniTrainer.train()` calls `self.compute_loss(batch)`, the one
  upstream change this needs.
- `heldout_kl()` reports the same KL on held-out lines, plain and tagged apart,
  with seeded masks so runs are comparable.

`research/animal_tts/smoke/train_smoke.py` takes `--preserve-kl-weight` and
`--heldout-kl-passes`.

## Engineering check

Smoke corpus (56 lines of base-model speech, 24 of them with `[laughter]` or
`[sigh]`), 300 steps at batch budget 1,024, learning rate 1e-4, same seed.
Held-out KL is measured on the 8 dev lines over 20 mask passes. Data:
`omnivoice-v1/preserve-kl-smoke-v1/`.

| KL weight | Held-out KL, plain | Held-out KL, tagged | Training time | Peak allocated |
|---|---:|---:|---:|---:|
| none (upstream) | 0.786 | 0.640 | 56.9 s | 6,902 MiB |
| 1 | 0.083 | 0.505 | 79.3 s | 6,933 MiB |
| 4 | 0.025 | 0.432 | 75.4 s | 6,933 MiB |

The base logits on a fixed batch are identical before and after every run, so
the teacher does not move. Held-out KL is 0 before training.

This shows the term keeps the output distribution on unseen plain lines close
to the base while tagged lines stay free to move. It is a distribution
distance. Nobody listened, no word error rate was measured, and the tagged
targets are base-model output, so it does not show that a call can be learned
alongside the term.

## Alternatives considered

- Plain lines with cross-entropy only. This is the "none" row: held-out plain
  lines drift 0.786 nats.
- A second frozen copy of the base as teacher. It costs about 2.4 GB of VRAM
  in fp32; disabling adapters on the one model costs none.
- A per-line `preserve` label field. The text already says which lines are
  plain, and a field can be forgotten.
- The KL term on speech frames inside tagged lines as well. It needs call
  boundaries per line, which no approved data provides yet.
- Forward hooks on the model in place of `compute_loss`. They avoid the
  upstream change but hide the loss in a hook.

## Consequences

- Training is about 1.4 times slower (5.7 to 3.9 steps per second). Peak
  memory rises 31 MiB.
- The weight is a free parameter. Weight 1 is the default to try first;
  the animal runs choose it on `dev-v1` by listening and word error rate.
- Held-out KL on tagged lines also falls (0.640 to 0.505 at weight 1), so the
  term restrains tagged lines indirectly. Whether that slows learning a call is
  unknown until a gated run exists.
