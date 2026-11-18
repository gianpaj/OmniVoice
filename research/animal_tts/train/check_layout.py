"""Check that a training label file makes the tag the only explanation for a call.

Rules, per label row (`id`, `text`, `num_tokens`, optional `prompt_max_tokens`):

1. A tagged row carries `prompt_max_tokens`, the number of audio frames before
   the call starts. The sample processor never extends the voice prompt past
   it, so the call is always in the loss region and never given as prompt.
2. A tagged row has a plain twin: a row whose text equals the tagged text with
   the tags removed. The twin has the same words and no call.
3. A plain row carries no `prompt_max_tokens`.

Usage:
    python check_layout.py LABELS.jsonl [LABELS.jsonl ...]

Exits 1 and lists every violation when a rule is broken.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preserve import TAG  # noqa: E402


def untagged(text: str) -> str:
    return " ".join(TAG.sub(" ", text).split())


def violations(rows):
    plain_texts = {untagged(r["text"]) for r in rows if not TAG.search(r["text"])}
    found = []
    for r in rows:
        tagged = TAG.search(r["text"]) is not None
        cap = r.get("prompt_max_tokens")
        if not tagged:
            if cap is not None:
                found.append((r["id"], "plain row has prompt_max_tokens"))
            continue
        if cap is None:
            found.append((r["id"], "tagged row lacks prompt_max_tokens"))
        elif not 0 <= cap < r["num_tokens"]:
            found.append((r["id"], f"prompt_max_tokens {cap} outside 0..{r['num_tokens'] - 1}"))
        if untagged(r["text"]) not in plain_texts:
            found.append((r["id"], "no plain twin"))
    return found


def main():
    rows = []
    for path in sys.argv[1:]:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    found = violations(rows)
    for ident, problem in found:
        print(f"{ident}: {problem}")
    tagged = sum(TAG.search(r["text"]) is not None for r in rows)
    print(f"{len(rows)} rows, {tagged} tagged, {len(found)} violations")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
