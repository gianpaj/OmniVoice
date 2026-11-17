# Agent Note: Workspace, pinned revisions and license evidence

Status: implemented — the animal-character TTS research runs on pinned upstream OmniVoice as private non-commercial work

## Problem

The animal-character TTS research needs a base model with documented
finetuning, a reproducible environment, and a clear record of what the weights
may be used for. The earlier ZONOS3-Mini project stays a read-only reference
and its environments must not change. One 16 GB GPU is shared with Studio.

## Decision

Work in this clone of `k2-fsa/OmniVoice` on the local branch
`animal-character-tts`. `master` stays equal to the upstream pin. Nothing is
pushed.

| Item | Pin |
|---|---|
| Code | `k2-fsa/OmniVoice` commit `08be0b4ccbac3e13e374e86fbfead4b4cac343e2` |
| Model | `k2-fsa/OmniVoice` revision `c5fdb5ccb189668d56333f77ba2629f4cd7535f4` |
| Audio tokenizer | `eustlb/higgs-audio-v2-tokenizer` revision `0e3a9177c2991016b8e5e17d23aa474ee665bef2`, byte-identical to `audio_tokenizer/` in the model repo |
| Text backbone | Qwen3-0.6B, already inside the model weights |
| Environment | repo `.venv`, Python 3.13, torch 2.8.0+cu128, peft 0.21.3; full freeze in `omnivoice-v1/reports/venv-freeze.txt` |

- Research code lives in `research/animal_tts/`. Audio, tokens, checkpoints
  and reports live in `/home/gianpaj/datasets/zonos3-animals/omnivoice-v1/`,
  with hashes back to parent files. Old data is read-only.
- Every GPU job, ASR included, runs through `research/animal_tts/gpu_run.sh`,
  which takes `flock /tmp/lion-audio-experiment-gpu.lock` and refuses to start
  below a free-memory floor. The ZONOS scripts use the same lock file.
- Model downloads go to the on-disk Hugging Face cache. `/tmp` is a RAM tmpfs.
- Listening pages are added as new files under the existing server root
  `/home/gianpaj/.cache/agent-work/zonos3-listen` (port 8766).
- Paid audio work shares one ledger:
  `lion-research-v2/budget.json`, USD 10 total, 0.63470713 committed.

## License evidence

Verbatim copies with URLs, revisions, timestamps and sha256 are in
`omnivoice-v1/licenses/` (`MANIFEST.md`). This records evidence, not legal
advice.

- **Code:** Apache-2.0.
- **OmniVoice weights:** the model card states "The pre-trained model is
  licensed under the CC-BY-NC due to constraints from its training data (e.g.,
  Emilia)". No CC version is given and the card metadata has no license field.
- **Audio tokenizer:** Boson Higgs Audio 2 Community License. It requires
  attribution and a "Higgs Audio 2" name prefix on distributed models, forbids
  use to improve other LLMs, and caps free use at 100k annual users.
- **Qwen3-0.6B:** Apache-2.0.
- **ElevenLabs source calls:** the user confirmed training permission for the
  six approved isolated calls. That permission covers no other source.

Treat all outputs and adapters as private non-commercial research. An
Apache-labelled derivative of these weights does not lift the restriction.
Unverified: the CC version, how the Higgs "improve other LLMs" clause applies
to OmniVoice, and Emilia's own terms.

## Alternatives considered

- The Egyptian-specific VoiceTuT derivative. It adds a language-specific
  finetune on top of the same restricted weights and no tooling upstream lacks.
- Continuing on ZONOS3-Mini. Its generated calls were rejected by the listener
  and its best checkpoint failed the final test.
- A separate virtual environment under `~/.cache/agent-work`. The repo `.venv`
  is already isolated from the ZONOS environments, so one environment suffices.

## Consequences

- Distribution or commercial use of any resulting model needs separate rights
  to the weights and the tokenizer. None are established.
- `uv.lock` differs from upstream because a newer `uv` rewrote it. It is left
  uncommitted; `venv-freeze.txt` is the environment record.
