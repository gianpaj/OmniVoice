"""Quantify how much Higgs tokens and decodes depend on the encode device.

Training extraction runs on GPU; the listening page decodes CPU tokens. This
encodes the frozen protocol on GPU twice, decodes the GPU tokens, and reports
log-mel distances between the GPU-token decode, the CPU-token decode and the
resampled source. Descriptive only.

Run under the shared GPU lock:
  HF_HUB_OFFLINE=1 research/animal_tts/gpu_run.sh 3000 .venv/bin/python \
      research/animal_tts/codec/device_check.py <higgs-codec-v1 dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import higgs_codec as H

out = Path(sys.argv[1]) / "gpu-device-check"
out.mkdir(exist_ok=False)
root = out.parent
p = H.protocol_items()
fe, model = H.load_codec("cuda")


def scaled(x):
    return x * (0.9 / np.abs(x).max())


first = {it["id"]: H.encode_sample(fe, model, s) for it, s in H.training_samples(p["items"], out / "inputs-1.jsonl")}
rows = {}
for it, sample in H.training_samples(p["items"], out / "inputs-2.jsonl"):
    i = it["id"]
    gpu = H.encode_sample(fe, model, sample)
    cpu = np.load(root / "codes" / f"{i}.npy")
    np.save(out / f"{i}.gpu-codes.npy", gpu)
    gpu_wav = H.decode_codes(model, gpu)[0]
    cpu_on_gpu_wav = H.decode_codes(model, cpu)[0]
    sf.write(out / f"{i}.higgs-gpu.wav", gpu_wav, H.SR, subtype="FLOAT")
    cpu_wav = sf.read(root / "raw" / f"{i}.higgs.wav", dtype="float32")[0]
    ref = scaled(sf.read(root / "raw" / f"{i}.resample24k.wav", dtype="float32")[0])
    rows[i] = {
        "gpu_encode_repeatable": bool((gpu == first[i]).all()),
        "token_agreement_gpu_vs_cpu": float((gpu == cpu).mean()),
        "decode_device_maxabs": float(np.abs(cpu_on_gpu_wav - cpu_wav).max()),
        "logmel_gpu_tokens_vs_cpu_tokens": H.logmel_l1(cpu_wav, gpu_wav, H.SR)["mean"],
        "logmel_cpu_tokens_vs_source": H.logmel_l1(ref, cpu_wav, H.SR)["mean"],
        "logmel_gpu_tokens_vs_source": H.logmel_l1(ref, gpu_wav, H.SR)["mean"],
    }
    print(i, json.dumps(rows[i]), flush=True)
(out / "device-check.json").write_text(json.dumps(rows, indent=1) + "\n")
