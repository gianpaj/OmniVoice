from pathlib import Path

from sqlalchemy import URL, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool


SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS comparisons (
        id TEXT PRIMARY KEY,
        fingerprint TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS votes (
        pair_id TEXT NOT NULL REFERENCES comparisons(id),
        voter TEXT NOT NULL,
        left_clip INTEGER NOT NULL CHECK (left_clip IN (0, 1)),
        choice TEXT NOT NULL CHECK (choice IN ('a', 'b', 'both_good', 'both_bad')),
        reason TEXT,
        PRIMARY KEY (pair_id, voter)
    )
    """,
    "CREATE INDEX IF NOT EXISTS votes_by_voter ON votes (voter)",
)


def enable_sqlite_foreign_keys(connection, _record):
    connection.execute("PRAGMA foreign_keys = ON")


def make_engine(path, postgres_url):
    if postgres_url:
        url = make_url(postgres_url)
        if url.get_backend_name() not in ("postgres", "postgresql"):
            raise ValueError("DATABASE_URL must point to PostgreSQL.")
        return create_engine(
            url.set(drivername="postgresql+psycopg"),
            poolclass=NullPool,
            connect_args={"connect_timeout": 5, "prepare_threshold": None},
            hide_parameters=True,
        )

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        URL.create("sqlite", database=str(path)),
        connect_args={"timeout": 10},
        hide_parameters=True,
    )
    event.listen(engine, "connect", enable_sqlite_foreign_keys)
    return engine


def initialize(engine, pairs):
    with engine.begin() as connection:
        # Serialize schema setup and catalog claims across cold starts.
        if engine.dialect.name == "postgresql":
            connection.exec_driver_sql("SELECT pg_advisory_xact_lock(1806761050)")
        else:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
        for statement in SCHEMA:
            connection.exec_driver_sql(statement)
        for pair in pairs.values():
            connection.execute(
                text("""
                    INSERT INTO comparisons (id, fingerprint) VALUES (:id, :fingerprint)
                    ON CONFLICT (id) DO NOTHING
                """),
                {"id": pair.id, "fingerprint": pair.fingerprint},
            )
            fingerprint = connection.execute(
                text("SELECT fingerprint FROM comparisons WHERE id = :id"),
                {"id": pair.id},
            ).scalar_one()
            if fingerprint != pair.fingerprint:
                raise ValueError(
                    f"{pair.id} changed. Give the revised comparison a new ID."
                )


def votes_for(connection, voter):
    return set(
        connection.execute(
            text("SELECT pair_id FROM votes WHERE voter = :voter"), {"voter": voter}
        ).scalars()
    )


def record_vote(connection, pair_id, voter, left_clip, choice, reason):
    connection.execute(
        text("""
            INSERT INTO votes (pair_id, voter, left_clip, choice, reason)
            VALUES (:pair_id, :voter, :left_clip, :choice, :reason)
            ON CONFLICT (pair_id, voter) DO NOTHING
        """),
        {
            "pair_id": pair_id,
            "voter": voter,
            "left_clip": left_clip,
            "choice": choice,
            "reason": reason,
        },
    )


def tally(connection, pair_id):
    counts = {"clip_1": 0, "clip_2": 0, "both_good": 0, "both_bad": 0}
    rows = connection.execute(
        text("""
            SELECT left_clip, choice, count(*) AS total FROM votes WHERE pair_id = :pair_id
            GROUP BY left_clip, choice
        """),
        {"pair_id": pair_id},
    )
    for left_clip, choice, total in rows:
        if choice in ("a", "b"):
            index = left_clip if choice == "a" else 1 - left_clip
            choice = f"clip_{index + 1}"
        counts[choice] += total
    return counts


def reason_totals(connection, pair_id):
    return dict(
        connection.execute(
            text(
                "SELECT reason, count(*) FROM votes WHERE pair_id = :pair_id GROUP BY reason"
            ),
            {"pair_id": pair_id},
        ).all()
    )
