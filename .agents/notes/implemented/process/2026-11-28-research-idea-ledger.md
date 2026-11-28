# Agent Note: Research idea ledger

Status: implemented — the ledger below holds every idea raised so far

## Problem

Ideas arrive from papers, posts, experiments and listening sessions faster
than they can be tested. Spread across the notes that happen to mention them,
nobody can see which ideas are untested, which were tried, and what each
result was. An idea without a recorded outcome gets proposed again.

## Decision

Every research idea has one row in the ledger in this note.

- Add the row when the idea is raised, before any work on it.
- A row names the smallest check that would confirm or kill the idea.
- A status changes only with evidence, and the row says where the evidence is:
  a data path, or the listener and date.
- Rejected and failed rows stay, with the reason.
- When an idea becomes a decision, its rationale lives in the owning note and
  the row links there.
- Each source is listed once with what was read, so it is not read again.

### Statuses

| Status | Meaning |
|---|---|
| testing | An experiment exists and its verdict is pending |
| queued | Accepted; built when its precondition is met |
| built | Code or rule exists; no animal run has exercised it |
| parked | Not pursued; the row says what reopens it |
| confirmed | Evidence supports it |
| failed | Evidence is against it |
| rejected | Declined without a test; the row says why |

### Sources

| Key | Source | Read | Not examined |
|---|---|---|---|
| IW | Inworld TTS-2 report | 2026-11-18, §4.1, §4.4, §6 | — |
| FA | Facto, arXiv 2611.18898 and `ubisoft/ubisoft-laforge-facto` at `89358cd` | 2026-11-20, paper and code | Code not run; checkpoints not downloaded |
| SM | Silk-Muga-1 post-training write-up, x.com/Neuralwarlock/status/2126184819264778477 | 2026-11-28, article text | Figures and formulas (images) |
| OWN | This project's experiments and listening sessions | — | — |

### Ledger

| ID | Idea | From | Status | Evidence | Next check, or what reopens it |
|---|---|---|---|---|---|
| R1 | The tag must be the only explanation for the call: no call in the voice prompt, and a plain twin for every tagged line | IW | built | [layout rules](../architecture/2026-11-18-tag-as-only-explanation-for-call.md); no animal set built | The tiny fit: does the plain twin stay call-free? |
| R2 | Hold plain speech at the base model with a KL term | IW | built | [preservation](../architecture/2026-11-18-plain-speech-held-at-base-by-kl.md); engineering smoke only | The tiny fit: WER of plain lines against the base model |
| R3 | Encode each training clip several times with inaudible shifts, so the model sees the codec's token jitter | FA | queued | CPU and GPU encodes of one clip differ in 3–17% of tokens | Build with the first training set; compare a fit with and without it |
| R4 | Finetune only the Higgs decoder on calls | FA | parked | Listener ratings followed the clip, not the codec version ([codec note](../../proposed/testing/2026-11-17-higgs-codec-ceiling.md)) | A call whose source passes and whose codec copy fails |
| R5 | Map a human growl inside a continuous take onto frames of approved calls by nearest-neighbour voice conversion | FA | parked | None; the pool is six short calls and no available decoder was trained on roars | Every infill take fails |
| R6 | Replace Higgs with a factorized speech tokenizer | FA | rejected | Facto drops non-speech content, holds the voice in one vector per clip, and excludes animal noises from its evaluation; a new tokenizer means retraining OmniVoice | — |
| R7 | Cross sentences with tags: each sentence appears plain and with each tag, so the words never predict the call | SM | queued | `call-infill-v1` pairs each sentence with one call | Generate the missing sentence × call takes before any fit |
| R8 | Mask the whole call span in a share of tagged samples, so visible call cells cannot explain the masked ones | SM | queued | None; the source tested an autoregressive model, not a masked one | Compare a fit with and without it on tag adherence |
| R9 | Preference training on the model's own takes: one sentence under switched tags, both sides verified, bounded objective, KL anchor | SM | parked | The base model produces no call, so there are no takes to select | A fit that produces the call on some requests but not reliably |
| R10 | Train a call judge as a probe over the middle layers of a frozen audio encoder, checked on same-text clips | SM | parked | AST detector found 2 of 6 approved calls; the source reports the same failure of stock judges for emotion | More takes to filter than the listener can hear |
| R11 | Fix an approved call's tokens in the frame grid and let one OmniVoice pass generate the speech around it | OWN | testing | Six takes; ASR hears every word; nobody has listened ([infill diagnostic](../../proposed/testing/2026-11-20-call-infill-diagnostic.md)) | Listener pass/fail on the six takes |
| R12 | Retry ElevenLabs v3 with a "creative" stability setting for a continuous performance | OWN | parked | The 2026-11-15 `[growls]` takes drew "human vocalization" from the automatic judge; the listener hears speech only in the directed takes | Every infill take fails; about USD 0.10 from the shared budget |

## Alternatives considered

- Keep each idea only in the note that owns its decision. Untested and parked
  ideas have no owning decision, and their status is invisible across notes.
- A separate file under `research/animal_tts/`. It splits the record between
  the notes tree and the code tree.

## Consequences

- One more place to update when a result arrives. A status that lags the
  evidence makes the ledger misleading.
- The ledger duplicates one line of each owning note. The owning note stays
  the authority on rationale; the ledger is the authority on status.
