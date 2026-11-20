"""Generate speech around a fixed call in one OmniVoice pass (call-infill-v1).

DIAGNOSTIC: the call is planted. See protocol.json beside this file.

Run only under the shared GPU lock:
  research/animal_tts/gpu_run.sh 5000 .venv/bin/python \
      research/animal_tts/infill/generate_infill.py

Writes one float WAV and one token file per take, results.jsonl in the format
research/animal_tts/eval/metrics.py scores, and run.json. Refuses to overwrite.
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download

from omnivoice import OmniVoice, OmniVoiceGenerationConfig
from omnivoice.models.omnivoice import _get_time_steps, _gumbel_sample, _resolve_instruct, _resolve_language
from omnivoice.utils.common import fix_random_seed

HERE = Path(__file__).resolve().parent
MODEL_REPO = "k2-fsa/OmniVoice"
MODEL_REVISION = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"
DATA = Path("/home/gianpaj/datasets/zonos3-animals/omnivoice-v1")
OUT = DATA / "call-infill-v1"
PEAK = 0.5


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unmask_schedule(masked_cells, cfg):
    """Cells to fill per step: the upstream schedule over masked cells only."""
    t = _get_time_steps(t_start=0.0, t_end=1.0, num_step=cfg.num_step, t_shift=cfg.t_shift).tolist()
    remaining, steps = masked_cells, []
    for step in range(cfg.num_step):
        last = step == cfg.num_step - 1
        n = remaining if last else min(math.ceil(masked_cells * (t[step + 1] - t[step])), remaining)
        steps.append(int(n))
        remaining -= int(n)
    return steps


@torch.no_grad()
def infill(model, text, lang, instruct, fixed, cfg):
    """Fill the masked cells of `fixed` [C, T]; cells holding a token stay as given.

    Mirrors OmniVoice._generate_iterative for one item, which cannot keep a
    cell fixed: its schedule counts every cell and its last step overwrites.
    """
    mask_id = model.config.audio_mask_id
    C, T = fixed.shape
    fixed = fixed.to(model.device)
    inp = model._prepare_inference_inputs(text, T, None, None, lang, instruct, cfg.denoise)
    L = inp["input_ids"].size(2)
    ids = torch.full((2, C, L), mask_id, dtype=torch.long, device=model.device)
    audio_mask = torch.zeros((2, L), dtype=torch.bool, device=model.device)
    attention = torch.zeros((2, 1, L, L), dtype=torch.bool, device=model.device)
    ids[0] = inp["input_ids"][0]
    audio_mask[0] = inp["audio_mask"][0]
    attention[0] = True
    audio_mask[1, :T] = True
    attention[1, :, :T, :T] = True
    pad = torch.arange(T, L, device=model.device)
    attention[1, :, pad, pad] = True

    tokens = fixed.clone().unsqueeze(0)
    layer_ids = torch.arange(C, device=model.device).view(1, -1, 1)
    for k in unmask_schedule(int((tokens == mask_id).sum()), cfg):
        ids[0, :, L - T :] = tokens[0]
        ids[1, :, :T] = tokens[0]
        if k <= 0:
            continue
        logits = model(input_ids=ids, audio_mask=audio_mask, attention_mask=attention).logits.to(torch.float32)
        pred, scores = model._predict_tokens_with_scoring(logits[0:1, :, L - T :], logits[1:2, :, :T], cfg)
        scores = scores - layer_ids * cfg.layer_penalty_factor
        if cfg.position_temperature > 0.0:
            scores = _gumbel_sample(scores, cfg.position_temperature)
        scores.masked_fill_(tokens != mask_id, -float("inf"))
        _, top = torch.topk(scores.flatten(), k)
        flat = tokens.flatten()
        flat[top] = pred.flatten()[top]
        tokens = flat.view_as(tokens)
    assert not (tokens == mask_id).any()
    return tokens[0]


def main():
    protocol_path = HERE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    OUT.mkdir(exist_ok=False)
    cfg = OmniVoiceGenerationConfig.from_dict(protocol["generation"])
    model_path = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_files_only=True)
    model = OmniVoice.from_pretrained(model_path, device_map="cuda", dtype=torch.float16)
    model.eval()
    mask_id, gap = model.config.audio_mask_id, protocol["gap_frames"]
    lang = _resolve_language(protocol["language"])
    instruct = _resolve_instruct(protocol["instruct"])

    with open(OUT / "results.jsonl", "x") as results:
        for item in protocol["items"]:
            call_path = DATA / "higgs-codec-v1" / "codes" / f"{item['call']}.npy"
            call = torch.from_numpy(np.load(call_path).astype(np.int64))
            pre = model._estimate_target_tokens(item["prefix"], None, None)
            post = model._estimate_target_tokens(item["suffix"], None, None)
            start = pre + gap
            fixed = torch.full((call.shape[0], start + call.shape[1] + gap + post), mask_id, dtype=torch.long)
            fixed[:, start : start + call.shape[1]] = call
            plain = f"{item['prefix']} {item['suffix']}"
            for seed in protocol["seeds"]:
                ident = f"{item['item']}__s{seed}"
                fix_random_seed(seed)
                torch.cuda.manual_seed_all(seed)
                tokens = infill(model, plain, lang, instruct, fixed, cfg)
                assert torch.equal(tokens[:, start : start + call.shape[1]].cpu(), call)
                with torch.no_grad():
                    audio = model.audio_tokenizer.decode(tokens.to(model.audio_tokenizer.device).unsqueeze(0))
                audio = audio.audio_values[0].float().cpu().numpy().squeeze(0)
                audio = (audio / np.abs(audio).max() * PEAK).astype(np.float32)
                np.save(OUT / f"{ident}.tokens.npy", tokens.cpu().numpy().astype(np.int16))
                sf.write(OUT / f"{ident}.wav", audio, model.sampling_rate, subtype="FLOAT")
                rec = {
                    "id": ident, "item": item["item"], "set": protocol["id"], "kind": "animal", "seed": seed,
                    "text": f"{item['prefix']} {item['tag']} {item['suffix']}", "model_text": plain,
                    "tag": item["tag"], "position": "middle", "prefix": item["prefix"], "suffix": item["suffix"],
                    "plain_id": None, "baseline_plain_id": item["plain_id"],
                    "language": protocol["language"], "instruct": protocol["instruct"],
                    "call": item["call"], "call_codes_sha256": sha(call_path),
                    "frames": int(fixed.shape[1]), "call_start_frame": start,
                    "call_end_frame": start + int(call.shape[1]), "prefix_frames": pre, "suffix_frames": post,
                    "status": "ok", "wav": f"{ident}.wav", "tokens": f"{ident}.tokens.npy",
                    "samples_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
                    "duration_s": round(audio.shape[-1] / model.sampling_rate, 4),
                }
                results.write(json.dumps(rec, ensure_ascii=False) + "\n")
                results.flush()
                print(ident, rec["frames"], rec["call_start_frame"], rec["call_end_frame"], flush=True)

    run = {
        "protocol_sha256": sha(protocol_path), "script_sha256": sha(__file__),
        "model_revision": MODEL_REVISION, "dtype": "float16",
        "repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "vram_peak_allocated_mib": torch.cuda.max_memory_allocated() >> 20, "argv": sys.argv,
    }
    with open(OUT / "run.json", "x") as f:
        json.dump(run, f, indent=1)


if __name__ == "__main__":
    main()
