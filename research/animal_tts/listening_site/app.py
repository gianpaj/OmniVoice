import csv
import hashlib
import hmac
import io
import os
from pathlib import Path
import secrets
from urllib.parse import urlsplit

import click
from flask import (
    Flask,
    abort,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from catalog import load_pairs
from vote_store import (
    initialize,
    make_engine,
    reason_totals,
    record_vote,
    tally,
    votes_for,
)


ROOT = Path(__file__).resolve().parent
CHOICES = ("a", "b", "both_good", "both_bad")
REASONS = {
    "call": "Call realism",
    "transition": "Transition",
    "voice": "Character voice",
    "words": "Clear speech",
}


def create_app(overrides=None):
    app = Flask(__name__, static_folder="public/static", static_url_path="/static")
    on_vercel = os.environ.get("VERCEL") == "1"
    site_url = os.environ.get("SITE_URL", "").rstrip("/")
    if not site_url and os.environ.get("VERCEL_ENV") == "production":
        host = os.environ.get("VERCEL_PROJECT_PRODUCTION_URL")
        if host:
            site_url = f"https://{host}"
    app.config.update(
        SECRET_KEY=os.environ.get("BALLOT_SECRET"),
        DATABASE=os.environ.get("BALLOT_DB", ROOT / "instance" / "votes.sqlite3"),
        DATABASE_URL=os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL"),
        MANIFEST=os.environ.get("BALLOT_MANIFEST", ROOT / "studies" / "manifest.json"),
        SITE_URL=site_url,
        REPO_URL=os.environ.get("PROJECT_REPO_URL", ""),
        SESSION_COOKIE_NAME="animal_voice_ballot",
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=4096,
    )
    if overrides:
        app.config.update(overrides)

    site_url = app.config["SITE_URL"]
    if site_url:
        parsed_url = urlsplit(site_url)
        if (
            parsed_url.scheme != "https"
            or not parsed_url.hostname
            or parsed_url.username
            or parsed_url.query
            or parsed_url.fragment
            or parsed_url.path
        ):
            raise ValueError("SITE_URL must be an HTTPS origin with no path.")
    if on_vercel and not app.config["DATABASE_URL"]:
        raise ValueError(
            "Connect a PostgreSQL DATABASE_URL before deploying to Vercel."
        )
    if (site_url or on_vercel or app.config["DATABASE_URL"]) and len(
        app.secret_key or ""
    ) < 32:
        raise ValueError(
            "Set BALLOT_SECRET to a stable random value of at least 32 characters."
        )
    app.config["SESSION_COOKIE_SECURE"] = bool(site_url or on_vercel)
    app.secret_key = app.secret_key or secrets.token_hex(32)
    pairs = load_pairs(app.config["MANIFEST"])
    engine = make_engine(app.config["DATABASE"], app.config["DATABASE_URL"])
    initialize(engine, pairs)
    secret = app.secret_key.encode()
    active = [pair for pair in pairs.values() if pair.status == "active"]
    closed = [
        pair for pair in pairs.values() if pair.status == "closed" and not pair.demo
    ]

    def signature(value):
        return hmac.new(secret, value.encode(), hashlib.sha256).hexdigest()

    def left_clip(pair_id):
        return int(signature(f"order:{session['voter']}:{pair_id}")[0], 16) % 2

    def voter_key():
        return signature(f"voter:{session['voter']}")

    def current_pair(pair_id):
        pair = pairs.get(pair_id)
        if not pair or pair.status != "active" or "voter" not in session:
            abort(404)
        return pair

    def ballot_token(pair_id):
        return signature(f"post:{session['voter']}:{pair_id}")

    def valid_token(pair_id):
        submitted = request.form.get("token", "").encode()
        return hmac.compare_digest(submitted, ballot_token(pair_id).encode())

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'"
        )
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "private, no-store"
        return response

    @app.get("/")
    def index():
        if "voter" not in session:
            session["voter"] = secrets.token_urlsafe(24)
        with engine.connect() as connection:
            voted = votes_for(connection, voter_key())
            archive = [(pair, tally(connection, pair.id)) for pair in closed]
        skipped = set(session.get("skipped", ()))
        pair = next((item for item in active if item.id not in voted | skipped), None)
        ballot = None
        if pair:
            left = left_clip(pair.id)
            ballot = (("A", pair.clips[left]), ("B", pair.clips[1 - left]))
        return render_template(
            "index.html",
            pair=pair,
            ballot=ballot,
            active=active,
            completed=sum(item.id in voted for item in active),
            has_skipped=any(item.id in skipped for item in active),
            token=ballot_token(pair.id) if pair else ballot_token("reset"),
            reasons=REASONS,
            archive=archive,
            site_url=site_url,
            repo_url=app.config["REPO_URL"],
        )

    @app.get("/clip/<pair_id>/<slot>")
    def clip(pair_id, slot):
        pair = current_pair(pair_id)
        if slot not in ("A", "B"):
            abort(404)
        left = left_clip(pair.id)
        audio = pair.clips[left if slot == "A" else 1 - left]
        return send_file(
            audio.path,
            mimetype="audio/wav",
            download_name="sample.wav",
            conditional=True,
            etag=False,
            last_modified=0,
        )

    @app.post("/ballot/<pair_id>")
    def vote(pair_id):
        pair = current_pair(pair_id)
        if not valid_token(pair.id):
            abort(403)
        choice = request.form.get("choice")
        reason = request.form.get("reason") or None
        if choice == "skip":
            # Bound the cookie. Old skips can be revisited when a catalog is large.
            session["skipped"] = (session.get("skipped", []) + [pair_id])[-30:]
        elif choice in CHOICES and (reason is None or reason in REASONS):
            with engine.begin() as connection:
                record_vote(
                    connection, pair_id, voter_key(), left_clip(pair_id), choice, reason
                )
        else:
            abort(400)
        return redirect(url_for("index", _anchor="listen"), code=303)

    @app.post("/revisit")
    def revisit():
        if "voter" not in session or not valid_token("reset"):
            abort(403)
        session.pop("skipped", None)
        return redirect(url_for("index", _anchor="listen"), code=303)

    @app.get("/robots.txt")
    def robots():
        if not site_url:
            return "User-agent: *\nDisallow: /\n", 200, {"Content-Type": "text/plain"}
        return (
            f"User-agent: *\nDisallow: /clip/\nSitemap: {site_url}/sitemap.xml\n",
            200,
            {"Content-Type": "text/plain"},
        )

    @app.get("/sitemap.xml")
    def sitemap():
        if not site_url:
            abort(404)
        return (
            render_template("sitemap.xml", site_url=site_url),
            200,
            {"Content-Type": "application/xml"},
        )

    @app.cli.command("export-results")
    @click.option("--include-demo", is_flag=True, help="Include demonstration ballots.")
    def export_results(include_demo):
        """Write aggregate CSV results without browser identifiers."""
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            (
                "pair_id",
                "study",
                "status",
                "clip_1",
                "clip_2",
                "prefer_1",
                "prefer_2",
                "both_good",
                "both_bad",
                "total",
                *REASONS,
            )
        )
        with engine.connect() as connection:
            for pair in pairs.values():
                if pair.demo and not include_demo:
                    continue
                counts = tally(connection, pair.id)
                reasons = reason_totals(connection, pair.id)
                writer.writerow(
                    (
                        pair.id,
                        pair.study,
                        pair.status,
                        pair.clips[0].label,
                        pair.clips[1].label,
                        *counts.values(),
                        sum(counts.values()),
                        *(reasons.get(reason, 0) for reason in REASONS),
                    )
                )
        click.echo(output.getvalue(), nl=False)

    return app
