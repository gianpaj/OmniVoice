from contextlib import contextmanager
import csv
import hashlib
import hmac
import io
import os
from pathlib import Path
import secrets
import sqlite3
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


ROOT = Path(__file__).resolve().parent
CHOICES = ("a", "b", "both_good", "both_bad")
REASONS = {
    "call": "Call realism",
    "transition": "Transition",
    "voice": "Character voice",
    "words": "Clear speech",
}


@contextmanager
def database(path):
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize(path, pairs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with database(path) as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS comparisons (
                id TEXT PRIMARY KEY,
                fingerprint TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS votes (
                pair_id TEXT NOT NULL REFERENCES comparisons(id),
                voter TEXT NOT NULL,
                left_clip INTEGER NOT NULL CHECK (left_clip IN (0, 1)),
                choice TEXT NOT NULL CHECK (choice IN ('a', 'b', 'both_good', 'both_bad')),
                reason TEXT,
                PRIMARY KEY (pair_id, voter)
            );
        """)
        connection.execute("BEGIN IMMEDIATE")
        for pair in pairs.values():
            stored = connection.execute(
                "SELECT fingerprint FROM comparisons WHERE id = ?", (pair.id,)
            ).fetchone()
            if stored and stored["fingerprint"] != pair.fingerprint:
                raise ValueError(
                    f"{pair.id} changed. Give the revised comparison a new ID."
                )
            connection.execute(
                "INSERT OR IGNORE INTO comparisons VALUES (?, ?)",
                (pair.id, pair.fingerprint),
            )


def tally(connection, pair):
    counts = {"clip_1": 0, "clip_2": 0, "both_good": 0, "both_bad": 0}
    for row in connection.execute(
        """
        SELECT left_clip, choice, count(*) AS total
        FROM votes WHERE pair_id = ? GROUP BY left_clip, choice
    """,
        (pair.id,),
    ):
        choice = row["choice"]
        if choice in ("a", "b"):
            index = row["left_clip"] if choice == "a" else 1 - row["left_clip"]
            choice = f"clip_{index + 1}"
        counts[choice] += row["total"]
    return counts


def create_app(overrides=None):
    app = Flask(__name__)
    site_url = os.environ.get("SITE_URL", "").rstrip("/")
    app.config.update(
        SECRET_KEY=os.environ.get("BALLOT_SECRET"),
        DATABASE=os.environ.get("BALLOT_DB", ROOT / "instance" / "votes.sqlite3"),
        MANIFEST=os.environ.get("BALLOT_MANIFEST", ROOT / "studies" / "manifest.json"),
        SITE_URL=site_url,
        REPO_URL=os.environ.get("PROJECT_REPO_URL", ""),
        SESSION_COOKIE_NAME="animal_voice_ballot",
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=bool(site_url),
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
        if len(app.secret_key or "") < 32:
            raise ValueError(
                "Set BALLOT_SECRET to a stable random value of at least 32 characters."
            )
    app.secret_key = app.secret_key or secrets.token_hex(32)
    pairs = load_pairs(app.config["MANIFEST"])
    db_path = app.config["DATABASE"]
    initialize(db_path, pairs)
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
        with database(db_path) as connection:
            voted = {
                row[0]
                for row in connection.execute(
                    "SELECT pair_id FROM votes WHERE voter = ?", (voter_key(),)
                )
            }
            archive = [(pair, tally(connection, pair)) for pair in closed]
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
            with database(db_path) as connection:
                connection.execute(
                    "INSERT INTO votes VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT (pair_id, voter) DO NOTHING",
                    (pair_id, voter_key(), left_clip(pair_id), choice, reason),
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
        with database(db_path) as connection:
            for pair in pairs.values():
                if pair.demo and not include_demo:
                    continue
                counts = tally(connection, pair)
                reasons = dict(
                    connection.execute(
                        "SELECT reason, count(*) FROM votes WHERE pair_id = ? GROUP BY reason",
                        (pair.id,),
                    ).fetchall()
                )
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
