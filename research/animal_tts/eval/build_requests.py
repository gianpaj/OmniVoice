"""Build the frozen request JSONL files and their manifest from requests/spec.json.

    python build_requests.py            # write requests/*.jsonl and requests/manifest.json
    python build_requests.py --check    # verify files match the spec and the manifest hashes

Each JSONL row is one take (item x seed) in the schema read by
research/animal_tts/baseline/generate.py and metrics.py. The voice comes from
the single ``voice`` field of the spec; only exploratory items override it.
Every middle-tag animal item gets a plain twin (tag removed) with the same seeds.

Immutability: once any take of a file has been generated, set that file's
``frozen`` to true in manifest.json and record the run under ``used_by``. The
builder then refuses to write different content to it. Changes go to a new
versioned file (for example dev-v2.jsonl), never into a used one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402

REQUESTS = HERE / "requests"
SPEC = REQUESTS / "spec.json"
MANIFEST = REQUESTS / "manifest.json"
BANNED_STEMS = ("roar", "growl", "snarl", "lion")
INTERJECTIONS = {"oh", "ah", "uh", "um", "hmm", "huh", "grr", "rawr", "hah", "ha"}
HUMAN_TAGS = (
    "laughter sigh confirmation-en question-en question-ah question-oh question-ei question-yi "
    "surprise-ah surprise-oh surprise-wa surprise-yo dissatisfaction-hnn"
).split()
RULE = (
    "A request file is immutable once any of its takes has been generated: set frozen=true and record the run "
    "in used_by. Fix mistakes in a new versioned file. confirm-v1 stays ungenerated until a final claim and "
    "is run once."
)


def voice_fields(voice: dict) -> dict:
    mode = voice["mode"]
    if mode == "design":
        return {"voice_mode": mode, "instruct": voice["instruct"]}
    if mode == "auto":
        return {"voice_mode": mode}
    if mode == "clone":
        return {"voice_mode": mode, "ref_audio": voice["ref_audio"], "ref_text": voice["ref_text"]}
    raise ValueError(f"unknown voice mode {mode!r}")


def check_text(item: str, text: str) -> None:
    spoken = metrics.reference_words(text)
    if re.search(r"\d", metrics.TAG.sub(" ", text)):
        raise ValueError(f"{item}: digits in sentence text")
    bad = [w for w in spoken if w.startswith(BANNED_STEMS) or w in INTERJECTIONS]
    if bad:
        raise ValueError(f"{item}: sentence uses {bad}, which ASR could confuse with a call or tag")
    for tag in HUMAN_TAGS + [f"{s}-lion" for s in BANNED_STEMS[:3]]:
        if metrics.contains(spoken, metrics.words(tag)):
            raise ValueError(f"{item}: sentence contains the words of [{tag}]")


def expand_set(name: str, spec: dict, base: dict) -> list[dict]:
    items = []
    for it in spec["items"]:
        items.append(it)
        req = metrics.parse_request({"id": it["item"], "text": it["text"]})
        if it["kind"] == "animal" and req["position"] == "middle":
            before, after = it["text"].split(req["tag"])
            items.append({"item": f"{it['item']}-plain", "kind": "plain", "text": f"{before.strip()} {after.strip()}",
                          "prefix": before.strip(), "suffix": after.strip(), "twin_of": it["item"]})
    names = [i["item"] for i in items]
    if len(names) != len(set(names)):
        raise ValueError(f"{name}: duplicate item ids")
    rows = []
    for it in items:
        kind = it["kind"]
        seeds = spec.get("seeds_by_kind", {}).get(kind, spec["seeds"])
        check_text(it["item"], it["text"])
        parsed = metrics.parse_request({"id": it["item"], "text": it["text"]})
        for seed in seeds:
            row = {
                "id": f"{it['item']}__s{seed}",
                "item": it["item"],
                "set": name,
                "kind": kind,
                "text": it["text"],
                "seed": seed,
                "language": base["language"],
            }
            row |= voice_fields(it.get("voice", base["voice"]))
            row["generation"] = base["generation"]
            row |= {"tag": parsed["tag"], "position": parsed["position"]}
            if parsed["tag"] is not None and parsed["tag_at"] is not None:
                ref = parsed["reference"]
                k = parsed["tag_at"]
                if parsed["position"] == "middle":
                    before, after = it["text"].split(parsed["tag"])
                    row |= {"prefix": before.strip(), "suffix": after.strip()}
                row["spoken_words_before_tag"] = k
                row["spoken_words"] = len(ref)
            if kind == "plain":
                row |= {"prefix": it["prefix"], "suffix": it["suffix"], "twin_of": it["twin_of"]}
            if kind == "exploratory":
                row |= {"exploratory": True, "note": it.get("note")}
            rows.append(row)
    ids = {r["id"] for r in rows}
    for r in rows:
        if r["kind"] == "animal" and r["position"] == "middle":
            twin = f"{r['item']}-plain__s{r['seed']}"
            r["plain_id"] = twin if twin in ids else None
    for r in rows:
        metrics.parse_request(r)
    return rows


def encode(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def describe(rows: list[dict]) -> dict:
    items = {r["item"]: r for r in rows}
    return {
        "items": len(items),
        "takes": len(rows),
        "items_by_kind": dict(Counter(r["kind"] for r in items.values())),
        "tagged_items_by_tag_position": dict(
            Counter(f"{r['tag']}@{r['position']}" for r in items.values() if r["tag"])
        ),
        "seeds": sorted({r["seed"] for r in rows}),
    }


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="verify only; write nothing")
    args = p.parse_args(argv)
    spec_text = SPEC.read_text()
    spec = json.loads(spec_text)
    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"files": {}}
    files = {}
    for name, set_spec in spec["sets"].items():
        rows = expand_set(name, set_spec, spec)
        content = encode(rows)
        path = REQUESTS / f"{name}.jsonl"
        prev = old["files"].get(path.name, {})
        if prev.get("frozen") and prev.get("sha256") != sha(content):
            raise SystemExit(f"{path.name} is frozen; its content would change. Write a new version instead.")
        if args.check:
            if not path.exists() or path.read_text() != content or prev.get("sha256") != sha(content):
                raise SystemExit(f"{path.name} differs from the spec or the manifest")
        else:
            path.write_text(content)
        files[path.name] = describe(rows) | {
            "sha256": sha(content),
            "frozen": prev.get("frozen", False),
            "used_by": prev.get("used_by", []),
        }
    manifest = {
        "rule": RULE,
        "spec": {"path": SPEC.name, "sha256": sha(spec_text)},
        "voice": spec["voice"],
        "generator": "research/animal_tts/baseline/generate.py (one row = one take; seed fixed per row)",
        "files": files,
    }
    if not args.check:
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("items", "takes", "sha256", "frozen")} for k, v in files.items()}, indent=1))


if __name__ == "__main__":
    main()
