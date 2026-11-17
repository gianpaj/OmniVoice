"""Check that the new request sentences are unseen and that dev and confirm stay apart.

    python check_overlap.py --out overlap-check.json [--root DIR ...]

Sentences are the spoken parts of each spec item (tags removed), split at the
tag and at . ? ! ; ; each is normalized with metrics.words. Prior text is
every string in JSON/JSONL files and every line of other text files under the
roots (default: the old dataset and the old repo's finetuning/ and docs/).

Failures (exit 1):
  * a dev or confirm sentence equals a prior sentence;
  * a dev or confirm sentence of five or more words occurs inside prior text;
  * dev, confirm and the audition share a sentence.
Reported only: shared word 5-grams with prior text, the audition's prior
matches, and content words shared between dev and confirm.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402

DEFAULT_ROOTS = [
    Path("/home/gianpaj/datasets/zonos3-animals"),
    Path("/home/gianpaj/github/gianpaj/ZONOS3-Mini.feat-zonos3-mini-finetuning/finetuning"),
    Path("/home/gianpaj/github/gianpaj/ZONOS3-Mini.feat-zonos3-mini-finetuning/docs"),
]
EXCLUDE = ("omnivoice-v1",)
TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".csv", ".tsv", ".py", ".md", ".html", ".log"}
MAX_BYTES = 64 << 20
SPLIT = re.compile(r"[.?!;]+|\[[^\[\]]*\]|\n")
STOPWORDS = set(
    "a an the and or but if so to of in on at by for with from up out off over into onto as is am are was were be "
    "been being it its this that these those there here i me my mine we us our ours you your yours he him his she her "
    "they them their what who whom which how why when where not no do does did done have has had will would can could "
    "shall should must may might let all any some every each both one more most much many very just now then than too "
    "again only own same such get got go goes going come came".split()
)


def sentences(text: str) -> list[tuple[str, ...]]:
    return [tuple(w) for w in (metrics.words(s) for s in SPLIT.split(text)) if w]


def ngrams(ws, n=5):
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)


def file_texts(path: Path):
    raw = path.read_text(errors="replace")
    if path.suffix == ".json":
        try:
            yield from strings(json.loads(raw))
            return
        except ValueError:
            pass
    if path.suffix == ".jsonl":
        for line in raw.splitlines():
            try:
                yield from strings(json.loads(line))
            except ValueError:
                yield line
        return
    yield from raw.splitlines()


def scan(roots: list[Path]):
    prior_sentences: dict[tuple, str] = {}
    blobs: list[tuple[str, str]] = []
    grams: dict[tuple, str] = {}
    files = 0
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in TEXT_SUFFIXES or path.stat().st_size > MAX_BYTES:
                continue
            if any(part in EXCLUDE for part in path.relative_to(root).parts):
                continue
            files += 1
            label = str(path)
            parts = []
            for text in file_texts(path):
                for s in sentences(text):
                    prior_sentences.setdefault(s, label)
                ws = metrics.words(metrics.TAG.sub(" ", text))
                if ws:
                    parts.append(" ".join(ws))
            blob = " | ".join(parts)
            blobs.append((label, f" {blob} "))
            for part in parts:
                for g in ngrams(part.split()):
                    grams.setdefault(g, label)
    return files, prior_sentences, blobs, grams


def spec_sentences(spec: dict) -> dict[str, dict[tuple, str]]:
    out = {}
    for name, s in spec["sets"].items():
        found = {}
        for it in s["items"]:
            for sent in sentences(it["text"]):
                found.setdefault(sent, it["item"])
        out[name] = found
    return out


def content_words(sents) -> set[str]:
    return {w for s in sents for w in s if w not in STOPWORDS}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--spec", type=Path, default=HERE / "requests" / "spec.json")
    p.add_argument("--root", type=Path, action="append")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    roots = args.root or DEFAULT_ROOTS
    spec = json.loads(args.spec.read_text())
    sets = spec_sentences(spec)
    files, prior, blobs, grams = scan(roots)

    report = {"roots": [str(r) for r in roots], "excluded_dirs": list(EXCLUDE), "files_scanned": files,
              "prior_sentences": len(prior), "sets": {}, "failures": []}
    for name, sents in sets.items():
        gated = name != "baseline-audition-v1"
        exact = [{"item": it, "sentence": " ".join(s), "file": prior[s]} for s, it in sents.items() if s in prior]
        contained = []
        for s, it in sents.items():
            if len(s) >= 5:
                needle = f" {' '.join(s)} "
                hit = next((label for label, blob in blobs if needle in blob), None)
                if hit:
                    contained.append({"item": it, "sentence": " ".join(s), "file": hit})
        shared_grams = sorted({(" ".join(g), grams[g]) for s in sents for g in ngrams(list(s)) if g in grams})
        report["sets"][name] = {
            "sentences": len(sents),
            "exact_prior_matches": exact,
            "contained_in_prior_5plus_words": contained,
            "shared_5grams_with_prior": [{"ngram": g, "file": f} for g, f in shared_grams],
            "gated": gated,
        }
        if gated and (exact or contained):
            report["failures"].append(f"{name}: {len(exact)} exact and {len(contained)} contained prior matches")

    names = list(sets)
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = sorted(" ".join(s) for s in set(sets[a]) & set(sets[b]))
            wa, wb = content_words(sets[a]), content_words(sets[b])
            common = sorted(wa & wb)
            pairs[f"{a} vs {b}"] = {
                "shared_sentences": shared,
                "shared_content_words": common,
                "content_word_jaccard": round(len(common) / len(wa | wb), 4) if wa | wb else 0.0,
            }
            if shared:
                report["failures"].append(f"{a} and {b} share {len(shared)} sentences")
    report["between_sets"] = pairs
    report["pass"] = not report["failures"]
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({
        "files_scanned": files,
        "prior_sentences": len(prior),
        "per_set": {n: {k: len(v) if isinstance(v, list) else v for k, v in r.items() if k != "gated"}
                    for n, r in report["sets"].items()},
        "between_sets": {k: {"shared_sentences": len(v["shared_sentences"]), "shared_content_words": v["shared_content_words"],
                             "jaccard": v["content_word_jaccard"]} for k, v in pairs.items()},
        "pass": report["pass"],
        "failures": report["failures"],
    }, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
