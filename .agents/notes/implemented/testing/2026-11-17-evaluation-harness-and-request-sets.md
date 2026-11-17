# Agent Note: Evaluation harness and frozen request sets

Status: implemented — scoring, ASR and request sets exist; the confirmation set is untouched

## Problem

The earlier project selected a checkpoint on development words that then
failed its final test. Word error rate alone rewarded checkpoints that dropped
the call, teacher-forced loss did not predict generated retention, and an
automatic call detector found only 2 of 6 approved calls. A new model needs
measures that separate speech preservation from call quality, and test text
that no earlier experiment has seen.

## Decision

`research/animal_tts/eval/metrics.py` scores a generation run from its request
file, ASR output and audio. Its docstring is the canonical definition.

- WER = (substitutions + deletions + insertions) / reference words, with raw
  counts and CER, per take and pooled. Tags are removed from the reference
  only. Hypothesis words are never removed.
- Words the ASR places at the tag position are listed as possible call
  transcriptions and still count as errors.
- Prefix and suffix retention use the earlier project's "suffix present" rule.
- Audio checks cover completion, silence, clipping, duration, trailing deleted
  words, and duration against the untagged twin with the same seed.
- The only automatic tag outcome is `spoken_aloud`, proposed when the tag's
  own words appear in the transcript. Every other outcome stays `unknown`.
- Listener fields live in a separate `listener-template.jsonl`: tag outcome,
  words lost, and separate 0–100 ratings for call presence and type, character
  identity, naturalness, transitions and speech recovery. Pooled WER is split
  by the listener's tag outcome, so low WER without a call stays visible.
- No automatic judge gates anything. Before one is relied on it must be
  calibrated on listener-approved calls and plain-speech negatives.

ASR is Qwen3-ASR-1.7B in the earlier project's ASR environment, run by
`research/animal_tts/eval/run_asr.sh` under the GPU lock with a 5,000 MiB
floor. It keeps numbers comparable with the earlier results.

Request sets are generated from `requests/spec.json`; `manifest.json` holds
their hashes. A file is immutable once any take is generated.

| File | Takes | State |
|---|---:|---|
| `baseline-audition-v1.jsonl` | 38 | frozen, used once on the base model |
| `dev-v1.jsonl` | 72 | not yet generated |
| `confirm-v1.jsonl` | 72 | untouched until a final claim, then run once |

Dev and confirm each hold 24 tagged lines (per tag: 4 middle, 2 start, 2 end)
and 12 untagged twins. `check_overlap.py` compared them with 144,824
sentences from 5,964 earlier files: no exact match, no contained match, no
shared 5-gram. Dev and confirm share no sentence and no content word.

The voice is voice design with `male, middle-aged, very low pitch`. `instruct`
accepts only the documented attribute list, so a free-text character
description is not available without a code change.

## Alternatives considered

- `jiwer` for WER. A small in-repo aligner exposes the per-position
  operations needed to list call transcriptions, with no new dependency.
- Whisper through OmniVoice's own ASR hook. The earlier ASR keeps old and new
  numbers comparable.
- Auto voice. It gives a different speaker per seed, which confounds seeds
  with speakers.
- Voice cloning from a reference clip. The only permitted speech clips are
  human audiobook readers, not the character.

## Consequences

- 30 unit tests pass. The ASR path ran on OmniVoice's 24 kHz float WAVs in the
  baseline audition.
- Clipping counts read zero without reference audio, because output is scaled
  to a 0.5 peak. Post-processing removes pauses over 500 ms, which shifts the
  duration ratio to the untagged twin.
- The earlier final test stays closed. The audition shares 14 content words
  with dev, which matters only if audition takes ever become training data.
- Prior data inventory, permissions and listener status are in
  `omnivoice-v1/reports/eval-data-audit.md`.
