"""Automatic speech-retention and audio checks for tagged TTS takes.

ASR measures recognized words. It cannot tell whether an animal call was
performed, and it may spell a call as a word. Every output keeps call status
separate from word metrics, so "low WER, no call" and "low WER, call" stay
distinguishable once a listener fills in the listener file.

Commands
--------
    python metrics.py asr-input --requests R.jsonl --audio-dir D --out asr-input.jsonl
    python metrics.py score --requests R.jsonl --asr asr-output.jsonl --audio-dir D \
        --out-dir OUT [--listener listener.jsonl]

Inputs
------
Requests JSONL: one row per take, as consumed by
``research/animal_tts/baseline/generate.py``. Read here: ``id``, ``text`` and,
when present, ``item``, ``kind``, ``set``, ``seed``, ``tag``, ``position``,
``prefix``, ``suffix`` and ``plain_id``. The tag and position are derived from
``text`` and must agree with declared values. A plain row may carry ``prefix``
and ``suffix`` copied from its tagged twin so retention is comparable.

Audio dir: ``<id>.wav`` per take. A ``results.jsonl`` written by the generator
in the same directory, if present, supplies each take's ``status``.

ASR JSONL: one line per transcribed take, either the Qwen3-ASR worker response
``{"id", "status": "ok", "results": [{"text", "language"}]}`` (one item per
request, as written by ``asr-input``) or ``{"id", "text"}``. Takes without
audio need no ASR line; they score as an empty hypothesis.

Listener JSONL (optional): rows of ``listener-template.jsonl`` filled in by a
person. Only listener rows can set a tag outcome other than the ASR proposal.

Outputs (``--out-dir``)
-----------------------
``items.json``: one row per take with counts, alignment, retention, audio checks
and the ASR-rule tag proposal. ``summary.json``: pooled metrics per group plus
input hashes and the method text. ``listener-template.jsonl``: one row per take
with every listener field null (written only if absent).

Metric definitions
------------------
Normalization (identical for reference and hypothesis):
  1. Reference only: delete every bracketed span ``[...]``. Hypothesis words
     are never deleted, including call-like words such as "grr" or "roar".
  2. Unicode NFKC, casefold, curly apostrophes to ``'``.
  3. Words are runs of letters/digits with internal apostrophes ("don't" is one
     word). Every other character, hyphens included, separates words.
  4. A standalone integer 0-999 becomes its English words ("21" -> "twenty
     one"). Larger numbers, ordinals and decimals stay as written.
WER = (S + D + I) / reference words; CER is the same over the characters of
the normalized words joined by single spaces. Group numbers are pooled (micro):
sum the counts, then divide. Alignment is unit-cost Levenshtein; the backtrace
from the end prefers match/substitution, then deletion, then insertion.
Totals do not depend on that order; the S/D/I split can.

Retention (ported from ZONOS3-Mini ``finetuning/tts_metrics.py``): the prefix is
the reference words before the tag, the suffix the words after it.
``present`` means those words occur contiguously in the hypothesis. ``matched``,
``substituted`` and ``deleted`` count the alignment op of each of those words.
``retained`` is the gate value: equal to ``present``.

Possible call transcriptions: hypothesis words inserted in the alignment gap at
the tag, plus substitutions of the reference word just before or after the tag.
They stay in WER and are listed, never removed.

Proposed tag outcome: ``spoken_aloud`` when the tag's own words (``[roar-lion]``
-> "roar lion") occur contiguously in the hypothesis; otherwise ``unknown``.
Nothing automatic can propose any other outcome.

Audio checks: completion = generator status not "error", WAV exists, at least
one frame, peak >= 1e-4 and RMS >= -60 dBFS. Clipping counts samples with
|x| >= 0.999. Truncation flags: ``trailing_deleted_words`` (reference words
deleted after the last matched or substituted word), ``too_short_for_text``
(duration < 0.15 s per reference word), and ``duration_ratio_to_plain``
against the matched plain take with the same seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

TAG = re.compile(r"\[[^\[\]]*\]")
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
APOSTROPHES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'"})
POSITIONS = ("start", "middle", "end")
CLIP_LEVEL = 0.999
SILENT_PEAK = 1e-4
SILENT_RMS_DBFS = -60.0
MIN_SECONDS_PER_WORD = 0.15

TAG_OUTCOMES = (
    "spoken_aloud",  # the tag was read as words
    "omitted",  # nothing audible where the tag was
    "non_speech_sound_unverified",  # some non-speech sound, not judged to be the requested call
    "wrong_call_type",  # a recognisable call, but not the requested one
    "call_confirmed_by_listener",  # the requested call, judged by a listener
    "unclear",
)
RATING_FIELDS = (
    "call_presence",
    "call_type",
    "character_identity",
    "naturalness",
    "transitions",
    "speech_recovery",
)

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> list[str]:
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        tens, ones = divmod(n, 10)
        return [_TENS[tens]] + ([_ONES[ones]] if ones else [])
    hundreds, rest = divmod(n, 100)
    return [_ONES[hundreds], "hundred"] + (number_words(rest) if rest else [])


def words(text: str) -> list[str]:
    out = []
    for w in WORD.findall(unicodedata.normalize("NFKC", text).casefold().translate(APOSTROPHES)):
        if w.isascii() and w.isdigit() and len(w) <= 3 and (w == "0" or not w.startswith("0")):
            out.extend(number_words(int(w)))
        else:
            out.append(w)
    return out


def reference_words(text: str) -> list[str]:
    return words(TAG.sub(" ", text))


def tag_words(tag: str) -> list[str]:
    return words(tag.strip("[]"))


def align(ref: list, hyp: list) -> list[tuple[str, object, object]]:
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
            )
    ops, i, j = [], n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def counts(ops) -> dict:
    c = Counter(op for op, _, _ in ops)
    ref = c["="] + c["S"] + c["D"]
    errors = c["S"] + c["D"] + c["I"]
    return {"ref": ref, "sub": c["S"], "del": c["D"], "ins": c["I"], "rate": rate(errors, ref)}


def rate(num: int, den: int):
    return num / den if den else None


def contains(seq: list, part: list) -> bool:
    return any(seq[k : k + len(part)] == part for k in range(len(seq) - len(part) + 1))


def ref_index_ops(ops):
    """Yield (reference index before this op, op, ref word, hyp word)."""
    index = 0
    for op, r, h in ops:
        yield index, op, r, h
        if op != "I":
            index += 1


def retention(ops, hyp: list, span: range, span_words: list):
    if not span_words:
        return None
    kinds = [op for k, op, _, _ in ref_index_ops(ops) if op != "I" and k in span]
    present = contains(hyp, span_words)
    return {
        "words": len(span_words),
        "present": present,
        "retained": present,
        "matched": kinds.count("="),
        "substituted": kinds.count("S"),
        "deleted": kinds.count("D"),
    }


def call_zone(ops, tag_at: int) -> list[dict]:
    """Insertions in the gap at the tag and substitutions of the words beside it."""
    out = []
    for k, op, r, h in ref_index_ops(ops):
        if op == "I" and k == tag_at:
            out.append({"op": "I", "hyp": h})
        elif op == "S" and k in (tag_at - 1, tag_at):
            out.append({"op": "S", "ref": r, "hyp": h})
    return out


def trailing_deleted(ops) -> int:
    n = 0
    for op, _, _ in reversed(ops):
        if op == "D":
            n += 1
        elif op in ("=", "S"):
            break
    return n


# ---------------------------------------------------------------- requests


def parse_request(row: dict) -> dict:
    ident = row.get("id")
    if not isinstance(ident, str) or not ident:
        raise ValueError(f"request without a string id: {row!r:.200}")
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{ident}: text must be a non-empty string")
    tags = TAG.findall(text)
    if len(tags) > 1:
        raise ValueError(f"{ident}: at most one tag per request, found {tags}")
    ref = reference_words(text)
    if not ref:
        raise ValueError(f"{ident}: reference has no spoken words")
    out = {
        "id": ident,
        "item": row.get("item", ident),
        "kind": row.get("kind"),
        "set": row.get("set"),
        "seed": row.get("seed"),
        "text": text,
        "reference": ref,
        "tag": None,
        "position": None,
        "tag_at": None,
        "plain_id": row.get("plain_id"),
    }
    if tags:
        tag = tags[0]
        stripped = text.strip()
        position = "start" if stripped.startswith(tag) else "end" if stripped.endswith(tag) else "middle"
        before = reference_words(text[: text.index(tag)])
        out |= {"tag": tag, "position": position, "tag_at": len(before)}
        for key, value in (("tag", tag), ("position", position)):
            if row.get(key) is not None and row[key] != value:
                raise ValueError(f"{ident}: declared {key} {row[key]!r} but text gives {value!r}")
    else:
        if row.get("tag") or row.get("position"):
            raise ValueError(f"{ident}: plain text cannot declare a tag or position")
        if row.get("prefix") is not None or row.get("suffix") is not None:
            prefix, suffix = words(row.get("prefix") or ""), words(row.get("suffix") or "")
            if prefix + suffix != ref:
                raise ValueError(f"{ident}: prefix + suffix do not cover the reference")
            out["tag_at"] = len(prefix)
    for key in ("prefix", "suffix"):
        if tags and row.get(key) is not None:
            k = out["tag_at"]
            expect = ref[:k] if key == "prefix" else ref[k:]
            if words(row[key]) != expect:
                raise ValueError(f"{ident}: declared {key} differs from the text around the tag")
    return out


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_requests(path: Path) -> list[dict]:
    reqs = [parse_request(r) for r in load_jsonl(path)]
    ids = [r["id"] for r in reqs]
    dupes = sorted(k for k, v in Counter(ids).items() if v > 1)
    if dupes:
        raise ValueError(f"duplicate request ids: {dupes[:10]}")
    known = set(ids)
    for r in reqs:
        if r["plain_id"] is not None and r["plain_id"] not in known:
            raise ValueError(f"{r['id']}: plain_id {r['plain_id']} is not a request")
    return reqs


def load_asr(path: Path) -> dict[str, str]:
    out = {}
    for row in load_jsonl(path):
        ident = row.get("id")
        if ident in out:
            raise ValueError(f"duplicate ASR id: {ident}")
        if "results" in row:
            if row.get("status") != "ok":
                raise ValueError(f"{ident}: ASR worker error: {row.get('message')}")
            if len(row["results"]) != 1:
                raise ValueError(f"{ident}: expected one ASR result per request")
            text = row["results"][0].get("text")
        else:
            text = row.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{ident}: ASR text must be a string")
        out[ident] = text
    return out


def load_listener(path: Path) -> dict[str, dict]:
    out = {}
    for row in load_jsonl(path):
        ident = row.get("id")
        outcome = row.get("tag_outcome")
        if outcome is not None and outcome not in TAG_OUTCOMES:
            raise ValueError(f"{ident}: tag_outcome {outcome!r} not in {TAG_OUTCOMES}")
        if row.get("words_lost") not in (None, True, False):
            raise ValueError(f"{ident}: words_lost must be true, false or null")
        for k, v in (row.get("ratings") or {}).items():
            if k not in RATING_FIELDS:
                raise ValueError(f"{ident}: unknown rating {k}")
            if v is not None and not (isinstance(v, (int, float)) and 0 <= v <= 100):
                raise ValueError(f"{ident}: rating {k} must be 0-100 or null")
        filled = outcome is not None or row.get("words_lost") is not None or any(
            v is not None for v in (row.get("ratings") or {}).values()
        )
        if filled and not row.get("listener"):
            raise ValueError(f"{ident}: filled listener row needs a listener name")
        out[ident] = row
    return out


# ---------------------------------------------------------------- audio


def audio_checks(wav: Path, status: str | None) -> dict:
    out = {
        "generation_status": status,
        "wav_exists": wav.exists(),
        "completed": False,
        "duration_s": None,
        "sample_rate": None,
        "peak": None,
        "rms_dbfs": None,
        "clipped_samples": None,
        "sha256": None,
    }
    if not wav.exists():
        return out
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    x = np.abs(data)
    peak = float(x.max()) if x.size else 0.0
    rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2))) if x.size else 0.0
    out |= {
        "duration_s": len(data) / sr,
        "sample_rate": int(sr),
        "peak": peak,
        "rms_dbfs": 20 * math.log10(rms) if rms > 0 else None,
        "clipped_samples": int((x >= CLIP_LEVEL).sum()),
        "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
    }
    audible = peak >= SILENT_PEAK and out["rms_dbfs"] is not None and out["rms_dbfs"] >= SILENT_RMS_DBFS
    out["completed"] = status != "error" and len(data) > 0 and audible
    return out


def generator_status(audio_dir: Path) -> dict[str, str]:
    path = audio_dir / "results.jsonl"
    return {r["id"]: r.get("status") for r in load_jsonl(path)} if path.exists() else {}


# ---------------------------------------------------------------- scoring


def score_item(req: dict, hypothesis: str, audio: dict | None = None) -> dict:
    ref, hyp = req["reference"], words(hypothesis)
    ops = align(ref, hyp)
    k = req["tag_at"]
    row = {key: req[key] for key in ("id", "item", "kind", "set", "seed", "text", "tag", "position", "plain_id")}
    row |= {
        "reference": ref,
        "hypothesis_raw": hypothesis,
        "hypothesis": hyp,
        "exact": hyp == ref,
        "words": counts(ops),
        "chars": counts(align(list(" ".join(ref)), list(" ".join(hyp)))),
        "alignment": [list(op) for op in ops],
        "prefix_retention": None,
        "suffix_retention": None,
        "possible_call_transcriptions": [],
        "other_insertions": [],
        "tag_words_heard": False,
        "proposed_tag_outcome": None,
        "trailing_deleted_words": trailing_deleted(ops),
    }
    if k is not None:
        row["prefix_retention"] = retention(ops, hyp, range(0, k), ref[:k])
        row["suffix_retention"] = retention(ops, hyp, range(k, len(ref)), ref[k:])
    if req["tag"] is not None:
        zone = call_zone(ops, k)
        row["possible_call_transcriptions"] = zone
        heard = contains(hyp, tag_words(req["tag"]))
        row["tag_words_heard"] = heard
        row["proposed_tag_outcome"] = "spoken_aloud" if heard else "unknown"
    row["other_insertions"] = [
        {"after_ref_words": i, "hyp": h}
        for i, op, _, h in ref_index_ops(ops)
        if op == "I" and not (req["tag"] is not None and i == k)
    ]
    row["audio"] = audio
    if audio is not None and audio["duration_s"] is not None:
        row["too_short_for_text"] = audio["duration_s"] < MIN_SECONDS_PER_WORD * len(ref)
    else:
        row["too_short_for_text"] = None
    row["duration_ratio_to_plain"] = None
    return row


def link_plain(rows: list[dict]) -> None:
    by_id = {r["id"]: r for r in rows}
    for r in rows:
        plain = by_id.get(r["plain_id"]) if r["plain_id"] else None
        if plain and r["audio"] and plain["audio"] and r["audio"]["duration_s"] and plain["audio"]["duration_s"]:
            r["duration_ratio_to_plain"] = r["audio"]["duration_s"] / plain["audio"]["duration_s"]


def outcome_of(row: dict, listener: dict) -> str:
    if row["tag"] is None:
        return "no_tag"
    filled = listener.get(row["id"], {}).get("tag_outcome")
    return filled if filled is not None else "unreviewed"


def pool(rows: list[dict]) -> dict:
    out = {"takes": len(rows)}
    for unit, name in (("words", "wer"), ("chars", "cer")):
        t = {k: sum(r[unit][k] for r in rows) for k in ("ref", "sub", "del", "ins")}
        out[unit] = t | {name: rate(t["sub"] + t["del"] + t["ins"], t["ref"])}
    out["exact"] = sum(r["exact"] for r in rows)
    out["empty_hypotheses"] = sum(not r["hypothesis"] for r in rows)
    for side in ("prefix", "suffix"):
        spans = [r[f"{side}_retention"] for r in rows if r[f"{side}_retention"]]
        out[f"{side}_retained"] = (
            {"takes": len(spans), "retained": sum(s["retained"] for s in spans), "words": sum(s["words"] for s in spans),
             "deleted_words": sum(s["deleted"] for s in spans)}
            if spans else None
        )
    audio = [r["audio"] for r in rows if r["audio"] is not None]
    if audio:
        durations = [a["duration_s"] for a in audio if a["duration_s"] is not None]
        out["audio"] = {
            "completed": sum(a["completed"] for a in audio),
            "missing_wav": sum(not a["wav_exists"] for a in audio),
            "takes_with_clipping": sum((a["clipped_samples"] or 0) > 0 for a in audio),
            "max_peak": max((a["peak"] for a in audio if a["peak"] is not None), default=None),
            "duration_s_min": min(durations, default=None),
            "duration_s_max": max(durations, default=None),
        }
    out["trailing_deletion_takes"] = sum(r["trailing_deleted_words"] > 0 for r in rows)
    out["too_short_for_text"] = sum(bool(r["too_short_for_text"]) for r in rows)
    out["asr_proposed_spoken_aloud"] = sum(r["proposed_tag_outcome"] == "spoken_aloud" for r in rows)
    out["takes_with_possible_call_transcriptions"] = sum(bool(r["possible_call_transcriptions"]) for r in rows)
    return out


def group_names(row: dict) -> list[str]:
    names = ["all"]
    if row["kind"]:
        names.append(f"kind={row['kind']}")
    if row["tag"] is None:
        return names + ["plain"]
    t, p = row["tag"], row["position"]
    return names + ["tagged", f"tag={t}", f"position={p}", f"tag={t},position={p}"]


def summarize(rows: list[dict], listener: dict) -> dict:
    groups = defaultdict(list)
    for r in rows:
        for name in group_names(r):
            groups[name].append(r)
    summary = {}
    for name, members in sorted(groups.items()):
        g = pool(members)
        by_outcome = defaultdict(list)
        for r in members:
            by_outcome[outcome_of(r, listener)].append(r)
        g["by_listener_tag_outcome"] = {
            o: {"takes": len(rs), "wer": pool(rs)["words"]["wer"]} for o, rs in sorted(by_outcome.items())
        }
        summary[name] = g
    return summary


METHOD = {
    "asr_scope": "speech retention only; ASR says nothing about whether a call was performed",
    "normalization": "reference: [..] spans removed; both sides: NFKC, casefold, curly apostrophes to ', "
    "words = letter/digit runs with internal apostrophes, hyphens split, integers 0-999 to English words; "
    "hypothesis words are never removed",
    "wer": "pooled (S+D+I)/reference words per group; per take in items.json",
    "cer": "same over characters of normalized words joined by single spaces",
    "alignment_tie_break": "backtrace from the end: diagonal, then deletion, then insertion",
    "retention": "prefix/suffix = reference words before/after the tag; retained = words occur contiguously "
    "in the hypothesis (ported from ZONOS3-Mini finetuning/tts_metrics.py 'suffix present')",
    "possible_call_transcriptions": "insertions in the alignment gap at the tag plus substitutions of the "
    "reference word on either side; counted in WER, never removed",
    "proposed_tag_outcome": "spoken_aloud iff the tag's words occur contiguously in the hypothesis, "
    "else unknown; automatic code proposes nothing else",
    "completion": f"status != error, WAV exists, >=1 frame, peak >= {SILENT_PEAK}, RMS >= {SILENT_RMS_DBFS} dBFS",
    "clipping": f"samples with |x| >= {CLIP_LEVEL}",
    "truncation": f"trailing deleted reference words; duration < {MIN_SECONDS_PER_WORD} s per reference word; "
    "duration ratio to the matched plain take",
    "call_status": "by_listener_tag_outcome is 'unreviewed' until a listener file sets tag_outcome",
}


def score(requests: list[dict], asr: dict[str, str], audio_dir: Path | None, listener: dict | None = None):
    listener = listener or {}
    status = generator_status(audio_dir) if audio_dir else {}
    rows = []
    missing_asr = []
    for req in requests:
        audio = audio_checks(audio_dir / f"{req['id']}.wav", status.get(req["id"])) if audio_dir else None
        if req["id"] in asr:
            hyp = asr[req["id"]]
        elif audio is not None and not audio["wav_exists"]:
            hyp = ""
        else:
            missing_asr.append(req["id"])
            continue
        rows.append(score_item(req, hyp, audio))
    unexpected = sorted(set(asr) - {r["id"] for r in requests})
    if missing_asr or unexpected:
        raise ValueError(f"ASR ids do not match requests: missing {missing_asr[:10]}, unexpected {unexpected[:10]}")
    stray = sorted(set(listener) - {r["id"] for r in requests})
    if stray:
        raise ValueError(f"listener rows for unknown takes: {stray[:10]}")
    link_plain(rows)
    return rows, summarize(rows, listener)


def listener_template(rows: list[dict]) -> list[dict]:
    return [
        {
            "id": r["id"],
            "tag": r["tag"],
            "listener": None,
            "tag_outcome": None,
            "words_lost": None,
            "ratings": {k: None for k in RATING_FIELDS},
            "notes": None,
        }
        for r in rows
    ]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_asr_input(requests: list[dict], audio_dir: Path, out: Path, language: str = "English") -> int:
    lines = []
    for req in requests:
        wav = (audio_dir / f"{req['id']}.wav").resolve()
        if wav.exists():
            lines.append(json.dumps({"id": req["id"], "op": "transcribe", "items": [{"audio": str(wav), "language": language}]}))
    with out.open("x") as f:
        f.write("".join(line + "\n" for line in lines))
    return len(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("asr-input", help="write Qwen3-ASR worker input, one take per request")
    a.add_argument("--requests", type=Path, required=True)
    a.add_argument("--audio-dir", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score", help="score ASR output and audio against requests")
    s.add_argument("--requests", type=Path, required=True)
    s.add_argument("--asr", type=Path, required=True)
    s.add_argument("--audio-dir", type=Path, required=True)
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--listener", type=Path)
    args = p.parse_args(argv)
    requests = load_requests(args.requests)
    if args.command == "asr-input":
        n = write_asr_input(requests, args.audio_dir, args.out)
        print(json.dumps({"takes": len(requests), "with_audio": n, "out": str(args.out)}))
        return
    listener = load_listener(args.listener) if args.listener else {}
    rows, summary = score(requests, load_asr(args.asr), args.audio_dir, listener)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = {"requests": args.requests, "asr": args.asr} | ({"listener": args.listener} if args.listener else {})
    meta = {
        "method": METHOD,
        "inputs": {k: {"path": str(v.resolve()), "sha256": sha256(v)} for k, v in inputs.items()},
        "audio_dir": str(args.audio_dir.resolve()),
    }
    (args.out_dir / "items.json").write_text(json.dumps({"items": rows}, indent=1) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(meta | {"groups": summary}, indent=1) + "\n")
    template = args.out_dir / "listener-template.jsonl"
    if not template.exists():
        template.write_text("".join(json.dumps(r) + "\n" for r in listener_template(rows)))
    for name in ("all", "plain", "tagged", "position=middle"):
        g = summary.get(name)
        if g:
            print(json.dumps({
                "group": name, "takes": g["takes"], "wer": g["words"]["wer"], "cer": g["chars"]["cer"],
                "suffix_retained": g["suffix_retained"], "call_status": g["by_listener_tag_outcome"],
            }))


if __name__ == "__main__":
    sys.exit(main())
