from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import wave


ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


@dataclass(frozen=True)
class Clip:
    label: str
    path: Path
    provenance: str
    duration: float
    peaks: tuple[int, ...]
    digest: str


@dataclass(frozen=True)
class Pair:
    id: str
    study: str
    title: str
    prompt: str
    demo: bool
    status: str
    clips: tuple[Clip, Clip]
    fingerprint: str


def read_clip(root, data):
    path = (root / data["file"]).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".wav":
        raise ValueError("Clip files must be WAVs inside the manifest directory.")
    if not data["label"].strip() or not data["provenance"].strip():
        raise ValueError("Each clip needs a label and a provenance record.")
    if path.stat().st_size > 4_000_000:
        raise ValueError(f"{path.name} exceeds the 4 MB clip size limit.")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with wave.open(str(path), "rb") as audio:
        frames = audio.getnframes()
        if frames < 40 or audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError(f"{path.name} must contain 16-bit mono PCM audio.")
        if frames > audio.getframerate() * 60:
            raise ValueError(f"{path.name} exceeds 60 seconds.")
        peaks = []
        for index in range(40):
            count = (index + 1) * frames // 40 - index * frames // 40
            chunk = audio.readframes(count)
            peak = max(
                abs(int.from_bytes(chunk[i : i + 2], "little", signed=True))
                for i in range(0, len(chunk), 2)
            )
            peaks.append(peak)
        high = max(peaks) or 1
        return Clip(
            data["label"],
            path,
            data["provenance"],
            frames / audio.getframerate(),
            tuple(round(100 * peak / high) for peak in peaks),
            digest,
        )


def load_pairs(manifest):
    manifest = Path(manifest).resolve()
    records = json.loads(manifest.read_text(encoding="utf-8"))
    pairs = {}
    for row in records["pairs"]:
        pair_id = row["id"]
        status = row["status"]
        if not ID.fullmatch(pair_id) or pair_id in pairs:
            raise ValueError(f"Invalid or duplicate pair ID: {pair_id}")
        if status not in ("active", "closed") or type(row["demo"]) is not bool:
            raise ValueError(f"Invalid status or demo flag for {pair_id}")
        clipped = tuple(read_clip(manifest.parent, clip) for clip in row["clips"])
        if len(clipped) != 2 or clipped[0].digest == clipped[1].digest:
            raise ValueError(f"{pair_id} needs two different clips.")
        first, second = clipped
        fixed_data = [
            row["study"],
            row["title"],
            row["prompt"],
            row["demo"],
            [(clip.label, clip.provenance, clip.digest) for clip in clipped],
        ]
        fingerprint = sha256(
            json.dumps(fixed_data, ensure_ascii=False).encode()
        ).hexdigest()
        pairs[pair_id] = Pair(
            pair_id,
            row["study"],
            row["title"],
            row["prompt"],
            row["demo"],
            status,
            (first, second),
            fingerprint,
        )
    return pairs
