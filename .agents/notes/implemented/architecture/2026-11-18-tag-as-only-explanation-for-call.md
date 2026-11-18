# Agent Note: The tag is the only explanation for a call

Status: implemented — the prompt cap and the layout check exist; no animal training set has been built

## Problem

OmniVoice training gives the first 0–30% of each clip to the model as an
unmasked, loss-free voice prompt. A call inside that region is never a
training target. A call the model can hear in its prompt can be continued or
copied without reading the tag. Either way the model need not learn that the
tag produces the call.

The Inworld TTS-2 report (§4.1, §4.4) handles the same risk in its data: it
pairs emotional targets with neutral references and drops the instruction when
reference and target come from one utterance, so the instruction is the only
source of the requested delivery.

## Decision

Two rules apply to every animal training set, enforced by
`research/animal_tts/train/check_layout.py`.

1. **The call is never in the prompt.** A tagged label row carries
   `prompt_max_tokens`, the number of audio frames before the call starts.
   `OmniVoiceSampleProcessor` caps the drawn prompt length at that value. A
   call at the start of a clip has a cap of 0 and trains with no prompt.
2. **Every tagged line has a plain twin.** The set contains a row whose text
   equals the tagged text with the tags removed: the same words and no call.
   Tagged and plain rows then differ only in the tag and the call.

A plain row carries no `prompt_max_tokens`. Without the field the processor
draws the prompt exactly as upstream does.

## Alternatives considered

- Keep every call after the 30% mark by choosing clips. It forbids calls at
  the start of a line, which `dev-v1` and `confirm-v1` both request.
- Lower `prompt_ratio_range` for the whole set. It weakens voice-prompt
  training on every line to protect a few.
- A research-side processor subclass. `__call__` is one block, so a subclass
  would copy it or mutate the ratio range per sample.

## Consequences

- The cap is a three-line change in `omnivoice/data/processor.py`.
- Data preparation must locate the call onset in frames for each tagged clip.
  No tool for that exists yet.
- The plain twin needs its own recording or generation from the same source.
- Evaluation requests use voice design with no reference audio. The stock LoRA
  config has `instruct_ratio` 0.0, so it never trains on an `instruct` line and
  seldom on a zero-length prompt. The animal runs need `instruct` labels and a
  non-zero `instruct_ratio` and `only_instruct_ratio` to match inference.
