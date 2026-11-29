# Animal Voice Lab plan

## Add the first version

1. Add a self-contained listening site under `research/animal_tts/listening_site/`.
2. Bundle the practice round with original synthetic audio. Keep its votes out of research reports.
3. Verify playback, random A/B ordering, vote persistence, duplicate handling, and the results export. Commit the folder on the `animal-character-tts` branch.

## Open the first public comparison

1. Clear two clips for public playback. Use the same spoken line, requested lion call, and listening level. Ask whether the call and the surrounding speech sound like one performance.
2. Give the comparison a stable ID. Record the checkpoint, prompt, generation settings, and audio provenance in the manifest.
3. Deploy the Flask app on Vercel Hobby and store production ballots in Neon Free Postgres. Keep SQLite for local development. Use a stable HTTPS URL and keep the first round open to listeners without accounts.
4. Link the listening page from the research branch and, when available, a Hugging Face Space. Publish the ballot question and an invitation to propose the next experiment.
5. Set a close date or vote-count target before the round opens. When it closes, publish the count and the share of listeners who preferred each candidate, liked both, or found both unusable. Review speech retention before selecting a checkpoint.

## Verify the hosted deployment

1. Package the Flask entry point, static assets, and sample audio for Vercel. Require the hosted database connection and a stable ballot secret.
2. Run the existing ballot checks with SQLite and Postgres. Check that duplicate submissions, A/B order, and vote exports agree.
3. Connect the Neon Free integration to the Vercel Hobby project and deploy the demo. Cast a practice vote, redeploy, and confirm the original vote still appears in the export.

## Keep the research open

- Add each new comparison through a pull request with the question, reproducibility details, and public playback permission.
- Link completed comparisons to their experiment notes. Retain closed comparison IDs and open a fresh ID for any change to the question or audio.
- Consider a standalone repository when community work starts spanning several models or needs its own release cycle.
- Consider optional Hugging Face sign-in if repeat-rater tracking or duplicate voting becomes important.
