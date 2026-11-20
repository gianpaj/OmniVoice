# Agent Note: Speech generated around a fixed call

Status: proposed — six takes and the listening page exist; the listening verdict is pending

## Problem

The finetuning gate needs a complete speech → call → speech performance, and
no source supplies one. ElevenLabs v3 speech takes contain no call
([codec note](2026-11-17-higgs-codec-ceiling.md)), the base model reads animal
tags aloud, and the listener rejected calls spliced into recorded speech. The
only calls the listener likes are six isolated ones.

## Proposal

Let the base model build the performance around an approved call
(`research/animal_tts/infill/`, protocol `call-infill-v1`).

- The frame grid is `estimate(prefix) + 4 + call + 4 + estimate(suffix)`
  frames, using the model's own duration estimator per clause.
- The call's frames are fixed to its Higgs tokens. Every other cell starts
  masked and one OmniVoice pass fills them, so the speech is generated with the
  call in view.
- The model receives the sentence without the tag.
- `infill()` mirrors `OmniVoice._generate_iterative` for one item with the
  unmasking schedule counted over masked cells only. The upstream loop cannot
  keep a cell fixed: its last step overwrites cells that already hold a token.
  With nothing fixed, `infill()` returns the upstream tokens exactly.

Six takes: the three middle-position audition sentences, one call each
(roar-protective, growl-annoyed, snarl-warning), seeds 1101 and 1102, voice
design "male, middle-aged, very low pitch". Data:
`omnivoice-v1/call-infill-v1/` with the generated tokens beside each WAV.
Page: `http://gianrtx.tail8e80d.ts.net:8766/omnivoice-call-infill.html`.

Every take is a diagnostic with a planted call. The page says so.

### Automatic observations

ASR hears every reference word in all six takes: 0 substitutions, 0 deletions
and 2 insertions over 58 words. Both insertions sit at the growl ("Run!",
"Right."). Speech is present on both sides of the call in every take. Nobody
has listened; ASR says nothing about how the call or the joins sound.

## Alternatives considered

- Retry ElevenLabs v3 with a "creative" stability setting. The earlier
  `[growls]` takes gave a sound the automatic judge called a human
  vocalization.
- Map a human growl inside a continuous take onto frames of approved lion
  calls by nearest-neighbour voice conversion. The pool is six short calls and
  no available decoder was trained on roars.
- Splice the call into a finished speech waveform. The listener rejected
  those joins; here the speech tokens are generated with the call present.

## Acceptance criteria

- The listener passes at least one take as one performance. An accepted take's
  tokens are a training target with no further codec round trip.
- A pass opens the gate for a tiny fit on accepted takes only. It does not
  show the model can produce a call from a tag.

## Risks

- The call is the same recording in every take that uses it, so a set built
  this way has little call variety.
- The speech voice and the call come from different sources and may not sound
  like one animal.
- Calls sit at the 0.9 peak used by training extraction; their level against
  the generated speech is untuned.
