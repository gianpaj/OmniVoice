# Add a listening comparison

Open a GitHub issue with one listening question and name both candidates. For example, compare the same line from two checkpoints to see whether either produces a natural roar while preserving every word. Choose the count or date at which you will close the comparison before opening it.

1. Export both clips as mono 16-bit PCM WAV at a matched listening level. Keep each file under 4 MB and at most 60 seconds. Use the same text, voice, and requested call when comparing checkpoints. Add separate pairs for new lines, seeds, and call types.
2. Confirm public playback rights for each clip. Record the model revision, settings, audio source, and permission in the proposed comparison. Record training permission separately when a clip might become training data.
3. Copy a pair in `studies/manifest.json`. Set `demo` to `false` and choose a neutral title and prompt. Use a new, opaque ID such as `lion-roar-line03-v1` whenever any clip or prompt changes. Keep candidate names in `clips[].label`. Put reproducibility and rights details in `clips[].provenance`.
4. Run the site and listen to both clips. Cast a practice vote against a scratch database. Open a pull request with the listening question, expected close point, and public playback provenance. If the audio needs to be committed, stage the specific cleared files with `git add -f -- <path>`. OmniVoice ignores WAV files by default.
5. After review, deploy the updated catalog to open voting. Set the comparison's `status` to `closed` and deploy again when it reaches its close point. Keep the closed entry so people can find its results.

For each closed comparison, report the vote count, the share that preferred each candidate, and the share that found both candidates unusable. A majority preference can coexist with a high both-bad rate on related pairs. For checkpoint selection, also inspect word retention and ordinary speech. Leave the held-out confirmation prompts unused until you choose a candidate.

Useful contributions include proposing evaluation questions, finding or recording playback-cleared material, building tools that render reproducible pairs, and reviewing audio. Include the pair ID when reporting a playback or ballot bug.
