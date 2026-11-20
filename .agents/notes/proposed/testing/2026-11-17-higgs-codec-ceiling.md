# Agent Note: Higgs codec ceiling for lion calls

Status: proposed — reconstructions and both listening pages exist; the pass/fail verdict is pending

## Problem

OmniVoice predicts tokens of the Higgs audio tokenizer, so no finetune can
sound better than a Higgs reconstruction of its target. The tokenizer is a
2 kbit/s speech codec at 24 kHz. Its fidelity on growls, snarls and roars, and
on the transition between speech and a call, is unknown. An earlier one-listener
comparison of other codecs on the same six calls says nothing about Higgs.

## Proposal

Judge Higgs by ear on a frozen 12-item protocol
(`research/animal_tts/codec/protocol.json`, sha256 `3271e96a…`) before any
animal-quality finetuning:

- six user-approved isolated ElevenLabs calls (`lion-designed-v1/gate/*.input.wav`);
- two speech controls (an ElevenLabs v3 plain take and one LibriTTS-R row);
- four unapproved diagnostics: the `directed` roar, growl and snarl takes from
  `continuous-performances-v1`, and the 104–124 s cat passage from Expresso
  (non-lion, CC BY-NC 4.0, the listener's weak "kind of ok" reference).

Each item has three versions: the source, the source resampled to 24 kHz mono
with no codec, and the Higgs reconstruction. The page presents them blinded as
letters with the source also shown as a labelled reference:
`http://gianrtx.tail8e80d.ts.net:8766/omnivoice-higgs-codec.html`. Ratings
export as JSON from the page. The letter key lives only in
`higgs-codec-v1/blind-map.json`.

The encode calls the training extraction code
(`extract_audio_tokens.process_single_sample`): channels averaged to mono,
resampled to 24 kHz, each clip scaled to a 0.9 peak, zero-padded to a multiple
of 960 samples. The decode is the tokenizer call `generate()` uses, without its
silence removal, level rescale, fade or padding.

Data: `/home/gianpaj/datasets/zonos3-animals/omnivoice-v1/higgs-codec-v1/`.
Full protocol and tables: `reports/higgs-codec.md` beside it.

## Facts established

- The `audio_tokenizer/` folder shipped in `k2-fsa/OmniVoice@c5fdb5c` is
  byte-identical to `eustlb/higgs-audio-v2-tokenizer@0e3a917` (weights
  `fe7c5e87…`, config and preprocessor config). Training extraction and
  inference decode use the same codec.
- 24 kHz, 25 frames per second, 8 codebooks of 1,024 entries, 2.0 kbit/s.
  OmniVoice uses all 8. A 1 s call is 25 frames.
- CPU encoding is repeatable. GPU encoding is repeatable. They disagree with
  each other on 3–17% of tokens per item (first codebook 96–100% agreement,
  last two 70–94%). Decoding the GPU tokens gives audio 0.01–0.05 log-mel from
  the CPU-token decode, while both sit 0.14–0.17 from the resampled source
  (`higgs-codec-v1/gpu-device-check/device-check.json`). The page plays
  CPU-token decodes; training extraction runs on GPU. By this measure the two
  are equivalent reconstructions, which is a signal statistic and not a
  listening result.
- Every source has at most 2.4% of its energy above 8 kHz and 0.32% above
  12 kHz, so the 24 kHz rate discards little.
- Log-mel distance from Higgs to the resampled source is 0.13–0.17 on all 12
  items, calls and speech alike. This describes the signal. It does not
  establish that calls survive as well as speech perceptually.

## Listening copies

- Training scales the quiet approved calls up by 1.6–9.5 dB before encoding.
  The Higgs listening copies undo exactly that gain so loudness does not reveal
  the hidden source. Raw decodes are kept at unity gain in `raw/`.
- All three versions of the cat passage play at a common −6 dB because its
  source is near full scale. No listening copy clips.

## Listener ratings, 2026-11-18

The user rated the six calls and two speech controls, 0–100 against the
reference. The four diagnostics, including the three complete performances,
are unrated and no notes were entered. Raw and decoded ratings:
`higgs-codec-v1/listening/`.

| Item | Source | 24 kHz, no codec | Higgs |
|---|---:|---:|---:|
| call-growl-annoyed | 99 | 70 | 70 |
| call-growl-playful | 99 | 70 | 70 |
| call-roar-protective | 99 | 75 | 75 |
| call-roar-proud | 99 | 85 | 85 |
| call-snarl-indignant | 80 | 90 | 80 |
| call-snarl-warning | 99 | 70 | 70 |
| speech-elevenlabs-plain | 99 | 80 | 80 |
| speech-libritts-2086 | 85 | 85 | 99 |

The ratings follow the letter more than the version. Letter A scored 90–99 on
all eight items and letters B and C tied on all eight. In the two items where
the source was not letter A, the copy bit-identical to the reference scored 80
and 85 while another version scored 90 and 99. A score of 80–85 is therefore
within this listener's range for "identical", and the 70–85 given to Higgs
cannot be read as a measured loss.

What the ratings support: Higgs tied with the uncompressed 24 kHz copy on all
six items where the two shared letters B and C, and no Higgs copy scored
below 70. What they leave open: whether a Higgs copy is a usable training
target, and every question about the complete performances.

## Pass/fail check

Scores against a reference did not separate the versions, so the verdict comes
from a second page that asks one absolute question per clip:
`http://gianrtx.tail8e80d.ts.net:8766/omnivoice-codec-passfail.html`
(`research/animal_tts/codec/build_passfail_page.py`, build record
`higgs-codec-v1/listening/passfail-v1.build.json`).

- Nine clips, each the Higgs copy at the source's loudness: the three complete
  performances and the six approved calls. Pass or fail, with an optional note.
- No letters, scores or reference. The source sits under a fold, to be played
  only after a fail, to tell a weak source from a codec loss.
- A pass on a performance's Higgs copy counts as a pass for its source (user
  ruling, 2026-11-20). The model can only produce the codec version.

Listener, 2026-11-20: the three performance clips contain speech only. They
fail as complete performances because the source takes have no call, which is
not a codec result. ElevenLabs' own character timestamps give the call tag
0.11–0.34 s in each take, inside a pause no longer than the plain control's
(`higgs-codec-v1/listening/performances-2026-11-20.json`). The earlier project's
Hume judgment had already answered "No call" for all three directed takes.

Verdicts on the six call copies are pending.

## Alternatives considered

- A blind "which is the original" test. It measures whether a difference is
  audible, not whether the copy is good enough, and says nothing about the
  performances themselves.
- Judge the codec by signal metrics. The earlier project found automatic
  judges unreliable on these calls; only listening decides.
- Skip the 24 kHz resample-only version. Without it a dull reconstruction
  could not be attributed to the codec or to the sample rate.
- Rebuild the page from GPU tokens. The device check shows the difference is
  an order of magnitude smaller than the codec error, so one page is enough.

## Acceptance criteria

- Higgs passes for isolated calls if the listener passes its copies of the
  approved calls on the pass/fail page.
- That result does not open finetuning. The gate needs a complete
  speech → call → speech performance whose Higgs copy passes on the same page.
  No such performance exists: the three directed takes have no call, and the
  cat passage is a non-lion weak reference.
- A listening pass is not training permission. The three ElevenLabs v3
  performances are recorded as "training not admitted"; the confirmed
  permission covers the six isolated calls only.

## Risks

- A single listener and 12 items give descriptive ratings, not proof of
  equivalence.
- If Higgs fails on calls, the tokenizer decoder becomes the next thing to
  investigate, which is a separate decision from LoRA training.
