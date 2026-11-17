"""Generate a frozen request set with OmniVoice, one request per call.

Run only under the shared GPU lock:
  research/animal_tts/gpu_run.sh 5000 .venv/bin/python \
      research/animal_tts/baseline/generate.py --requests R.jsonl --out DIR

Each request is one JSON object: `id`, `text`, `seed`, and optionally
`language`, `instruct`, `ref_audio`, `ref_text`, `duration`, `speed`, and
`generation` (keyword overrides for OmniVoiceGenerationConfig). Other fields
are carried into the result untouched.

Every attempt is retained, including failures. Audio is written as float WAV
exactly as `generate()` returns it (unity gain). Existing outputs are never
overwritten. `samples_sha256` hashes the float32 samples and is reproducible
for a fixed seed; `wav_sha256` is not, because libsndfile stamps float WAV
files with a time-dependent PEAK chunk.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import transformers

from omnivoice import OmniVoice, OmniVoiceGenerationConfig
from omnivoice.utils.common import fix_random_seed

MODEL_REPO = "k2-fsa/OmniVoice"
MODEL_REVISION = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"
GENERATE_KEYS = ("language", "instruct", "ref_audio", "ref_text", "duration", "speed")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=None, help="local model dir; default pinned snapshot")
    p.add_argument("--lora-adapter", default=None)
    p.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    requests = [json.loads(l) for l in Path(args.requests).read_text().splitlines() if l.strip()]
    ids = [r["id"] for r in requests]
    assert len(ids) == len(set(ids)), "duplicate request ids"

    if args.model:
        model_path = args.model
    else:
        from huggingface_hub import snapshot_download

        model_path = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_files_only=True)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = OmniVoice.from_pretrained(model_path, device_map="cuda", dtype=getattr(torch, args.dtype))
    if args.lora_adapter:
        from omnivoice.utils.lora import load_lora_adapter

        model = load_lora_adapter(model, args.lora_adapter)
    load_s = time.time() - t0

    run = {
        "requests_path": str(Path(args.requests).resolve()),
        "requests_sha256": sha256_file(args.requests),
        "model_path": model_path,
        "model_revision": None if args.model else MODEL_REVISION,
        "lora_adapter": args.lora_adapter,
        "dtype": args.dtype,
        "repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "sampling_rate": model.sampling_rate,
        "default_generation": vars(OmniVoiceGenerationConfig()),
        "playback_gain": 1.0,
        "load_seconds": round(load_s, 2),
        "vram_after_load_mib": torch.cuda.memory_allocated() >> 20,
        "argv": sys.argv,
    }

    with open(out / "results.jsonl", "x") as results:
        for req in requests:
            rec = dict(req)
            kwargs = {k: req[k] for k in GENERATE_KEYS if req.get(k) is not None}
            kwargs.update(req.get("generation") or {})
            try:
                fix_random_seed(int(req["seed"]))
                torch.cuda.manual_seed_all(int(req["seed"]))
                t = time.time()
                audio = model.generate(text=req["text"], **kwargs)[0]
                rec["seconds"] = round(time.time() - t, 3)
                audio = np.asarray(audio, dtype=np.float32)
                wav = out / f"{req['id']}.wav"
                assert not wav.exists()
                sf.write(wav, audio, model.sampling_rate, subtype="FLOAT")
                rec.update(
                    status="ok",
                    wav=wav.name,
                    wav_sha256=sha256_file(wav),
                    samples_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
                    samples=int(audio.shape[-1]),
                    duration_s=round(audio.shape[-1] / model.sampling_rate, 4),
                    peak=float(np.abs(audio).max()) if audio.size else 0.0,
                    rms=float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0,
                )
            except Exception as e:  # keep failed attempts in the record
                rec.update(status="error", error=repr(e), traceback=traceback.format_exc())
                if isinstance(e, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
            results.write(json.dumps(rec, ensure_ascii=False) + "\n")
            results.flush()
            print(rec["id"], rec["status"], rec.get("duration_s"), flush=True)

    run["vram_peak_allocated_mib"] = torch.cuda.max_memory_allocated() >> 20
    run["vram_peak_reserved_mib"] = torch.cuda.max_memory_reserved() >> 20
    with open(out / "run.json", "x") as f:
        json.dump(run, f, indent=2)
    print(json.dumps({k: run[k] for k in ("vram_after_load_mib", "vram_peak_allocated_mib", "vram_peak_reserved_mib")}))


if __name__ == "__main__":
    main()
