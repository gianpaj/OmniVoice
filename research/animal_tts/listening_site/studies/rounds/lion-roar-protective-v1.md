# Round 1 · A protective roar

**Question.** Which take sounds like one lion character, with a convincing protective roar and clear words on both sides?

**Line.** “You stay behind me. [roar] I will keep you safe.”

**Close time.** Voting closes at 23:59 UTC on 6 December 2026.

**Results to record.** Include the vote count, each candidate's preference share, and the shares of both-good and both-bad votes. Report word errors separately. This is a comparison of two rendering methods on one line. Treat it as a pilot before testing other lines or checkpoints.

## Candidates

The two takes use the same OmniVoice base revision, voice prompt, and seed 1101. Both are matched to −23 LUFS, a measure of perceived loudness. Their timing stays intact.

- **Typed tag.** The unmodified OmniVoice model gets the roar tag in the input. Speech recognition transcribed two extra words, “roar lion,” out of nine expected words.
- **Speech around a fixed roar.** The experiment supplies the protective roar in advance and generates speech around it. The prior speech recognition pass found zero word errors for this take. The protective roar used in this take was made with [ElevenLabs Sound Effects](https://elevenlabs.io/docs/overview/capabilities/sound-effects). The project owner cleared both complete takes for public playback and redistribution for this noncommercial evaluation.

See the [comparison record](../manifest.json) for clip identifiers, model revision, source hashes, and normalization gains. The [call infill experiment](../../../../../.agents/notes/proposed/testing/2026-11-20-call-infill-diagnostic.md) documents the rendering method.
