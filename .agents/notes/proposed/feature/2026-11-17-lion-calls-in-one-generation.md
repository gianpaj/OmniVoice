# Agent Note: Lion calls inside one OmniVoice generation

Status: proposed — baseline and engineering checks are done; finetuning waits on an approved complete performance

## Problem

The target is a small TTS model that speaks as an original lion character and
performs short calls from tags in the same generation:

`You stay behind me. [roar-lion] I will keep you safe.`

Voice, breath, call and recovery must sound like one performance. Splicing a
separately generated sound into the output does not count. The long-term
ambition is animated-film character quality, which nothing here demonstrates.
The earlier ZONOS3-Mini project produced calls the listener found unnatural,
and no complete speech → call → speech source performance is approved.

## Proposal

Finetune pinned upstream OmniVoice with its PEFT LoRA recipe on complete
performances, with tags written as plain text. Start with `[roar-lion]`,
`[growl-lion]` and `[snarl-lion]`.

Do not start animal-quality finetuning until one complete source performance
and its Higgs reconstruction both pass the user's listening. Approval of an
isolated call does not satisfy this. Diagnostic splices stay labelled and out
of accepted targets.

### How the model trains

OmniVoice is a masked audio-token model on a Qwen3-0.6B backbone, not a
next-token model. Each sample is laid out as style tokens, text, then audio
frames with 8 codebook rows.

- The first 0–30% of the audio is an unmasked voice prompt with no loss.
- In the rest, each (codebook, frame) cell is masked independently with a
  ratio drawn uniformly from 0 to 1. Cross-entropy is computed on masked cells
  only, averaged per codebook over the batch and weighted 8, 8, 6, 6, 4, 4,
  2, 2 across codebooks.
- With probability 0.1 the text and style are dropped, which trains the
  unconditional branch for classifier-free guidance.
- There is no end token. Output length is fixed before generation.

The ZONOS next-token trainer does not transfer. Source references are in
`omnivoice-v1/reports/upstream-audit.md`.

### Tag handling

- Tags are ordinary sub-word text. `[roar-lion]` mid-sentence is
  `Ġ[ ro ar -l ion ]`. Training and inference produce the same ids, and no
  code path drops or rewrites an unknown bracket tag.
- Add no vocabulary. The LoRA recipe never trains text embeddings, and adapter
  loading and merging do not resize them.
- Leave the animal tags out of `_NONVERBAL_PATTERN` in
  `omnivoice/models/omnivoice.py`. Inference tokenizes listed tags standalone,
  which would make their ids differ from the training path.
- A tag at the start of the text tokenizes differently from mid-sentence
  (`[g row l` against `Ġ[ grow l`). Training data covers every position used
  at inference.
- The length estimator counts a tag as ordinary characters, about 0.7–1.0 s
  at speaking rate. Requests pass an explicit `duration` when the call needs
  more room.

### Training data rules

- Set `min_sample_tokens` to about 10. The stock 50 silently drops clips under
  roughly 1.5 s.
- Keep clips short. The loss averages over all positions, so long speech
  dilutes a one-second call.
- The call is never in the loss-free prompt, and every tagged line has a plain
  twin ([layout rules](../../implemented/architecture/2026-11-18-tag-as-only-explanation-for-call.md)).
- Cross sentences with tags: each sentence appears plain and with each tag,
  so the words never predict which call follows. The Silk-Muga-1 post-training
  write-up (x.com/Neuralwarlock/status/2126184819264778477) traces ignored
  style tags to a corpus where each sentence had one style. Not built yet.
- Mask the whole call span in a share of tagged samples. With a low mask ratio
  the visible call cells explain the masked ones and the tag gets no gradient,
  the masked-model form of the teacher-forcing shortcut that write-up
  describes. Not built yet, and untested on a masked model.
- Plain lines are held at the base model by a KL term
  ([preservation](../../implemented/architecture/2026-11-18-plain-speech-held-at-base-by-kl.md)).
- Encode each clip several times with inaudible changes, such as a shift of a
  few milliseconds. Higgs tokens are unstable: CPU and GPU encodes of one clip
  differ in 3–17% of tokens, and the Facto paper (arXiv 2611.18898) finds
  unstable tokens harder for a TTS model to learn. Not built yet.

## Baseline result

The unmodified base model was run once on the frozen 38-take audition
(`omnivoice-v1/baseline-audition-v1/`), with ASR as the only judge so far.

| Takes | Automatic observation |
|---|---|
| 6 plain | WER 0/61 words |
| 24 of 26 animal-tag takes | words inserted at the tag position: "roar lion", "Growlion", "snarled lion", "Rory" (11 exact tag words, 13 variants) |
| 1 animal-tag take | collapsed to "Oh.", 9 of 10 words lost |
| 1 animal-tag take | no inserted word; omission or a non-speech sound, unverified |
| `[laughter]` ×2, `[sigh]` ×2 | no inserted word; whether a laugh or sigh is present is unverified |
| `[surprise-ah]`, `[dissatisfaction-hnn]` | transcribed as "Ah" and "Hmm" |

Listener verdict (user, 2026-11-17, on
`http://gianrtx.tail8e80d.ts.net:8766/omnivoice-baseline-audition.html`):
no take contains an animal or roaring sound, and the tags are pronounced as
words. This settles the two animal-tag takes ASR left open as "no call". The
verdict does not cover whether `[laughter]` and `[sigh]` produce a laugh or
sigh.

The base model reads unknown animal tags aloud. It is not a teacher for
calls, and the audition is not extended.

## Alternatives considered

- New special tokens per tag. They need embedding training and resizing that
  the LoRA path, adapter loading and merging do not support.
- Full finetuning. By estimate it needs about 10.7 GB before activations, and it risks more
  speech damage than adapters on a tiny set.
- Training now on isolated approved calls or spliced carriers. The listener
  rejected spliced joins, and an isolated call is not a complete performance.
- A larger generation campaign on the base model. The audition already shows
  it speaks the tags.
- Preference training on the model's own takes, contrasting one sentence
  under switched tags (Silk-Muga-1 write-up). It needs a base model that
  already obeys the tag some of the time and an automatic judge that can tell
  the classes apart. The base model produces no call, and no call judge works.
  It is a candidate second stage after a supervised fit, with a bounded
  objective and the KL anchor, because the unbounded one corrupted their audio.
- A factorized speech tokenizer such as Facto (arXiv 2611.18898). It keeps
  phonetic and prosodic content at about 325 bit/s, holds the voice in one
  vector per clip, was fitted on read speech only, and its evaluation excludes
  animal noises. Changing tokenizer also means retraining OmniVoice.

## Acceptance criteria

1. The listener accepts Higgs reconstructions of the approved calls
   ([codec note](../testing/2026-11-17-higgs-codec-ceiling.md)).
2. At least one complete speech → call → speech source performance passes
   listening, and so does its Higgs reconstruction.
3. A tiny fit on accepted performances with plain controls reproduces them
   as whole generations. This tests learnability, not generalization.
4. Candidates are selected on `dev-v1` with both speech preservation and
   listener-rated call quality, then confirmed once on `confirm-v1`
   ([evaluation note](../../implemented/testing/2026-11-17-evaluation-harness-and-request-sets.md)).

## Risks

- No complete performance exists. The listener hears speech only in the three
  ElevenLabs v3 directed takes
  ([codec note](../testing/2026-11-17-higgs-codec-ceiling.md)), and the earlier
  open-teacher and acted sources were rejected. The candidate source is speech
  generated around an approved call
  ([infill diagnostic](../testing/2026-11-20-call-infill-diagnostic.md)).
- Higgs is a 2 kbit/s speech codec and may not carry a convincing roar.
- A LoRA on a handful of takes may memorize them or damage ordinary speech.
- The weights are CC-BY-NC and the tokenizer has its own community license
  ([pins and licenses](../../implemented/process/2026-11-17-workspace-pins-and-licenses.md)).
- Local training fits a 1,024–1,536 token batch
  ([smoke check](../../implemented/testing/2026-11-17-lora-engineering-smoke.md));
  larger runs need Colab.
