# Animal Voice Lab

Animal Voice Lab collects blind listening votes for animal-character text-to-speech (TTS). The first research target is a lion character that can speak, roar, growl, or snarl within one performance.

Listeners compare two clips without seeing their checkpoint names. They can prefer A or B, mark both good or both bad, and add a reason. The site randomizes which side gets each candidate across browsers. Returning to a pair keeps the same order.

The included practice round uses original synthetic effects. The [parent research folder](../) contains the existing experiments and evaluation scripts. See the [project plan](PLAN.md) for the public launch and ongoing comparisons.

## Run the site

Use Python 3.12 or later. Run these commands from the repository root.

```bash
cd research/animal_tts/listening_site
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
flask --app app run
```

Open [the local listening test](http://127.0.0.1:5000). Votes go to `instance/votes.sqlite3`.

Run the tests and export a CSV with the practice votes.

```bash
python -m unittest discover -s tests -v
flask --app app export-results --include-demo
```

Leave off `--include-demo` for research results. The CSV contains aggregate counts, including the number of both-good and both-bad votes. Vote counts map back to candidate names after reversing any A/B swaps.

To run the same tests against PostgreSQL, set `BALLOT_TEST_POSTGRES_URL` to a disposable test database. The tests create and remove their own schemas.

## Prepare a public launch

- Link the site from this folder and the OmniVoice research notes. A standalone repository remains an option when the site serves several projects or needs its own release cycle.
- Open one comparison with audio cleared for public playback. Start with one question, such as whether a roar sounds believable between spoken phrases. Include matching words and loudness in both clips.
- Deploy the site on Vercel and use Neon Free Postgres for votes. Export research totals after each comparison closes.
- The production Vercel domain supplies the canonical URL and sitemap. Set `SITE_URL` if you use another HTTPS origin. Link the launch from a Hugging Face Space or model card.
- Keep voting open without accounts for the first public round. If duplicate voting, repeat-rater analysis, or contributor credit becomes important, add optional Hugging Face sign-in. A public Space can link to the same site and results without becoming a second ballot.

### Deploy to Vercel from the CLI

The production site is [Animal Voice Lab](https://animal-voice-lab.vercel.app). The Vercel project tracks the `animal-character-tts` branch and uses `research/animal_tts/listening_site` as its root directory.

To set up another instance, run these commands from the repository root. Substitute your Vercel scope and choose an unused project and database name.

```bash
vercel login
vercel link research/animal_tts/listening_site --scope YOUR_SCOPE --project YOUR_PROJECT
vercel project update YOUR_PROJECT --scope YOUR_SCOPE \
    --framework flask --root-directory research/animal_tts/listening_site \
    --git-branch animal-character-tts --no-source-files-outside-root-directory
(cd research/animal_tts/listening_site &&
    vercel integration add neon --scope YOUR_SCOPE --name YOUR_DATABASE \
        --billing-plan free_v3 --meta region=iad1 --meta auth=false \
        --environment production --no-env-pull)
python3 -c 'import secrets; print(secrets.token_hex(32), end="")' |
    vercel env add BALLOT_SECRET --scope YOUR_SCOPE --project YOUR_PROJECT \
        --environment production --sensitive
vercel deploy --prod --scope YOUR_SCOPE --project YOUR_PROJECT
```

The Neon integration supplies `DATABASE_URL`. Keep `BALLOT_SECRET` stable across deployments so returning browsers keep their existing ballots. Configure a separate Postgres database and secret before accepting preview votes.

Open the deployment URL, play both demo clips, and cast a vote. Deploy again and revisit the same production domain in the same browser to check that it advances past the completed comparison. Open the Neon SQL editor and check the demo total in `votes`. Use `flask --app app export-results` with the hosted `DATABASE_URL` and `BALLOT_SECRET` in a secure runtime when you need the research CSV.

### Run in a container

Set `BALLOT_SECRET` once using a random value, for example from `python3 -c "import secrets; print(secrets.token_hex(32))"`. Store it as a host secret and keep it stable across restarts. Configure HTTPS on the host.

```bash
docker build -t animal-voice-lab .
docker run --rm -p 127.0.0.1:7860:7860 \
    --env BALLOT_SECRET --env SITE_URL --env PROJECT_REPO_URL \
    --volume animal-voice-votes:/data animal-voice-lab
```

Route HTTPS traffic to port 7860. Use a writable volume owned by container user 1000. Set `BALLOT_DB` for a different SQLite path, `DATABASE_URL` for Postgres, or `BALLOT_MANIFEST` for a different catalog.

The site stores a derived random browser identifier, a choice, and an optional reason with each vote. Browsers can reset their identifier by clearing cookies. Treat the totals as community preference data. For a larger launch, configure rate limits at the HTTPS proxy and document its access-log retention.

## Contribute and read results

[Add a listening comparison](CONTRIBUTING.md). The source of truth for each test is its versioned manifest entry and audio. When a comparison closes, the site reveals the candidate names and totals. Keep the record of why a new checkpoint or experiment was chosen in the issue or pull request for that comparison.

The site code and demo audio are MIT-licensed. The [lion photograph](https://commons.wikimedia.org/wiki/File:Adult_Male_Lion.jpg) is by Safari Travel Plus and is CC0. Model weights, training data, and future study audio carry their own terms. The upstream OmniVoice model card lists its weights as noncommercial. [OmniVoice license](https://huggingface.co/k2-fsa/OmniVoice#license)
