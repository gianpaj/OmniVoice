#!/usr/bin/env python3
"""Higgs codec ceiling for OmniVoice training audio (experiment higgs-codec-v1).

Encodes each protocol item exactly as omnivoice/scripts/extract_audio_tokens.py
does at training time, decodes the codes as OmniVoice._decode_and_post_process
does before its TTS-only post-processing, and records descriptive metrics.

  freeze   write protocol.json (here), the cat excerpt and the private blind map
  run      CPU encode -> codes -> decode, two passes, token determinism asserted
  compare  re-encode on --device and report token agreement with saved codes

Every subcommand refuses to overwrite an existing output.

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
    .venv/bin/python research/animal_tts/codec/higgs_codec.py run
"""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

EXPERIMENT = "higgs-codec-v1"
PROTOCOL = HERE / "protocol.json"
DATA = Path("/home/gianpaj/datasets/zonos3-animals")
OUT = DATA / "omnivoice-v1" / EXPERIMENT
BLIND = OUT / "blind-map.json"
TOKENIZER_REPO = "eustlb/higgs-audio-v2-tokenizer"
TOKENIZER_REV = "0e3a9177c2991016b8e5e17d23aa474ee665bef2"
OMNI_REPO = "k2-fsa/OmniVoice"
OMNI_REV = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"
SR = 24_000  # extract_audio_tokens.HIGGS_INPUT_SAMPLE_RATE
ARMS = ["source", "resample24k", "higgs"]
LETTERS = "ABC"
SEED = 20261117
MAX_LAG_S = 0.05


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def refuse_existing(*paths):
    for p in paths:
        if Path(p).exists():
            sys.exit(f"refusing to overwrite existing output: {p}")


def write_new(path, text):
    refuse_existing(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def info(path):
    i = sf.info(str(path))
    return {"sample_rate": i.samplerate, "channels": i.channels, "frames": i.frames,
            "seconds": i.frames / i.samplerate, "subtype": i.subtype}


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------

CALL_IDS = ["growl-annoyed", "growl-playful", "roar-protective", "roar-proud",
            "snarl-indignant", "snarl-warning"]
CAT_PARENT = "lion-research-v2/acted-corpus-search-v1/audio/expresso/ex03-ex02_animal-animaldir_005.wav"
CAT_WINDOW_S = (104, 124)  # whole-take-timbre-v1 protocol review window 4
CAT_SOURCE = "omnivoice-v1/higgs-codec-v1/sources/perf-cat-expresso-104s.wav"


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def build_items():
    items = []
    calls = {r["id"]: r for r in jsonl(DATA / "lion-designed-v1/codec-only.jsonl")}
    for cid in CALL_IDS:
        rel = f"lion-designed-v1/gate/{cid}.input.wav"
        c = calls[cid]
        items.append({
            "id": f"call-{cid}", "role": "approved-isolated-call", "tag": c["event"],
            "parent_path": rel, "source_path": rel, "channel_handling": "mono file; used as is",
            "approval": "User-approved isolated lion call. Training permission user-confirmed "
                        "2026-11-14 for these six calls only.",
            "provenance": c["provenance"] + "; mono codec input from the lion-designed-v1 gate "
                          "(the stereo provider original is not used)",
            "license": c["license"], "rating_dims": ["call"]})

    ns = [r for r in jsonl(DATA / "lion-research-v2/natural-speech/sources.jsonl") if r["split"] == "train"][0]
    gen = {s["id"]: s for s in json.load(open(DATA / "lion-research-v2/continuous-performances-v1/generation-results.json"))["samples"]}

    def take(tid):
        g = gen[tid]
        rel = f"lion-research-v2/continuous-performances-v1/{tid}/audio.wav"
        assert sha(DATA / rel) == g["sha256"], tid
        return g, rel

    g, rel = take("plain-control")
    items.append({
        "id": "speech-elevenlabs-plain", "role": "speech-control", "tag": None,
        "parent_path": rel, "source_path": rel, "channel_handling": "mono file; used as is",
        "spoken_text": g["spoken_text"],
        "approval": "Speech control only. ElevenLabs v3 plain-control take; no listener verdict; "
                    "not a training target.",
        "provenance": f"fal-ai/elevenlabs/tts/eleven-v3 request {g['request_id']}, voice Brian, "
                      "continuous-performances-v1 plain-control (same voice and sentence as the growl takes)",
        "license": "ElevenLabs output; training not admitted", "rating_dims": ["speech"]})
    rel = "lion-research-v2/natural-speech/" + ns["audio"]
    assert sha(DATA / rel) == ns["sha256"]
    items.append({
        "id": "speech-libritts-2086", "role": "speech-control", "tag": None,
        "parent_path": rel, "source_path": rel, "channel_handling": "mono file; used as is",
        "spoken_text": ns["text"],
        "approval": "Speech control only. LibriTTS-R recorded speech, first 'train'-split row of "
                    "lion-research-v2 natural-speech (test and heldout rows avoided); not a lion target.",
        "provenance": ns["provenance"] + f"; speaker {ns['speaker']} ({ns['gender']})",
        "license": "CC-BY-4.0 (LibriTTS-R, Google LLC; LibriSpeech/LibriVox)", "rating_dims": ["speech"]})

    for tid in ["growl-directed", "roar-directed", "snarl-directed"]:
        g, rel = take(tid)
        items.append({
            "id": f"perf-{tid}", "role": "unapproved-diagnostic", "tag": g["intended_event"],
            "parent_path": rel, "source_path": rel, "channel_handling": "mono file; used as is",
            "spoken_text": g["spoken_text"], "requested_text": g["input"]["text"],
            "approval": "UNAPPROVED diagnostic. ElevenLabs v3 speech-call-speech take; NOT accepted "
                        "by the user; not a training target.",
            "provenance": f"fal-ai/elevenlabs/tts/eleven-v3 request {g['request_id']}, voice Brian, "
                          "continuous-performances-v1, unedited",
            "selection": "The 'directed' variant of each tag (prompt names an animated lion character "
                         "and a lion call), chosen by name before any reconstruction, not by quality.",
            "license": "ElevenLabs output; training not admitted",
            "rating_dims": ["speech", "call", "transitions"]})

    parent = DATA / CAT_PARENT
    pi = info(parent)
    a, b = (s * pi["sample_rate"] for s in CAT_WINDOW_S)
    items.append({
        "id": "perf-cat-expresso-104s", "role": "unapproved-diagnostic", "tag": None,
        "non_lion": True, "parent_path": CAT_PARENT, "source_path": CAT_SOURCE,
        "excerpt": {"channel": 0, "start_sample": a, "end_sample": b,
                    "start_s": CAT_WINDOW_S[0], "end_s": CAT_WINDOW_S[1],
                    "definition": "whole-take-timbre-v1 protocol review window [104, 124] s, the window "
                                  "the listener's '104s sequence' feedback refers to; samples copied "
                                  "unchanged (PCM_24) from the actor channel"},
        "channel_handling": "stereo parent; channel 0 (ex03 actor channel, as in whole-take-timbre-v1) "
                            "is extracted, not the channel mean. The other actor can remain as bleed.",
        "approval": "UNAPPROVED diagnostic. NON-LION talking-cat actor, non-commercial source. The user "
                    "called this passage 'kind of ok' (weak reference only); not approved for training.",
        "provenance": "Expresso ex03-ex02_animal-animaldir_005, performer ex03",
        "license": "CC BY-NC 4.0 (Expresso, Nguyen et al. 2023, Meta AI); non-commercial research only",
        "rating_dims": ["speech", "call", "transitions"]})
    return items


def cmd_freeze(_args):
    refuse_existing(PROTOCOL, BLIND, DATA / CAT_SOURCE)
    items = build_items()

    # Cat excerpt: exact 24-bit samples of channel 0.
    cat = items[-1]
    ex = cat["excerpt"]
    x, rate = sf.read(DATA / CAT_PARENT, dtype="int32", start=ex["start_sample"], stop=ex["end_sample"],
                      always_2d=True)
    assert info(DATA / CAT_PARENT)["subtype"] == "PCM_24"
    out = DATA / CAT_SOURCE
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, x[:, 0], rate, subtype="PCM_24")
    back, _ = sf.read(out, dtype="int32")
    assert np.array_equal(back, x[:, 0])

    for it in items:
        it["parent_sha256"] = sha(DATA / it["parent_path"])
        it["parent"] = info(DATA / it["parent_path"])
        it["source_sha256"] = sha(DATA / it["source_path"])
        it["source"] = info(DATA / it["source_path"])
        assert it["source"]["channels"] == 1

    blind = {}
    for it in items:
        arms = list(ARMS)
        random.Random(int(hashlib.sha256(f"{EXPERIMENT}:{it['id']}".encode()).hexdigest(), 16)).shuffle(arms)
        blind[it["id"]] = dict(zip(LETTERS, arms))
    write_new(BLIND, json.dumps(blind, indent=1) + "\n")

    protocol = {
        "id": EXPERIMENT,
        "frozen": time.strftime("%Y-%m-%d"),
        "purpose": "Codec ceiling: how much of each clip survives the Higgs audio tokenizer that "
                   "OmniVoice trains on and decodes with. Reconstruction only; no training, no TTS.",
        "data_root": str(DATA),
        "codec": {
            "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REV,
                          "note": "default --tokenizer_path of extract_audio_tokens.py"},
            "omnivoice_copy": {"repo": OMNI_REPO, "revision": OMNI_REV, "subfolder": "audio_tokenizer",
                               "note": "loaded by OmniVoice.from_pretrained at inference; run.json "
                                       "records whether its files match the tokenizer repo"},
            "sample_rate": SR, "hop_length": 960, "frame_rate_hz": 25, "num_codebooks": 8,
            "codebook_size": 1024, "bitrate_bps": 2000, "omnivoice_num_audio_codebook": 8,
        },
        "encode": [
            "omnivoice.data.dataset.JsonlDatasetReader(sample_rate=24000, shuffle=False, normalize_audio=True), "
            "the reader extract_audio_tokens.py uses for --input_jsonl",
            "load_audio: soundfile float32; channel mean if >1 channel; torchaudio.functional.resample "
            "(default sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99) to 24 kHz",
            "peak normalisation: x / (max|x| + 1e-7) * 0.9 (training default)",
            "extract_audio_tokens.process_single_sample: DacFeatureExtractor right-pads with zeros to a "
            "multiple of 960 samples; HiggsAudioV2TokenizerModel.encode(input_values) at its default "
            "bandwidth 2 kbps = all 8 codebooks; codes cast to int16, shape (8, T)",
            "fp32 weights and activations; no chunking (extract_audio_tokens.py has none)",
        ],
        "decode": [
            "HiggsAudioV2TokenizerModel.decode(codes.long().unsqueeze(0)).audio_values[0], the call in "
            "OmniVoice._decode_and_post_process (non-chunked branch)",
            "Excluded, TTS-only: OmniVoice._post_process_audio (remove_silence, RMS/peak volume "
            "rescale, fade_and_pad_audio) and chunk cross-fades",
        ],
        "arms": {
            "source": "the item's source samples, unchanged (listening reference and hidden reference)",
            "resample24k": "source through the same mono + 24 kHz resample path, no peak normalisation, "
                           "no codec: isolates the 24 kHz band limit",
            "higgs": "full training encode -> int16 codes -> decode",
        },
        "levels": {
            "raw": "raw/ keeps every output at unity gain: higgs decodes stay on the peak-normalised "
                   "codec-input scale; resample24k stays on the source scale",
            "denormalisation": "listening copies of higgs are multiplied by (max|x24| + 1e-7) / 0.9, the "
                               "exact inverse of the training peak normalisation, so all arms share the "
                               "source scale (OmniVoice inference also rescales decoded audio to the "
                               "reference level)",
            "playback_gain": "1.0 for every arm, unless any arm of an item would reach |x| >= 0.999; then "
                             "one common -6 dB gain for all arms of that item; abort if that still clips",
            "length": "higgs listening copy is cut to the resample24k length (the extra samples come "
                      "from the feature extractor's zero padding); raw keeps the full decoded length",
            "format": "listening copies use the source's PCM subtype at their own sample rate "
                      "(source native rate; resample24k and higgs 24 kHz); no other conversion",
        },
        "metrics": "Descriptive only, not perceptual evidence: multi-resolution log-mel L1 vs source at the "
                   "source rate (24 kHz arms upsampled with torchaudio), higgs vs resample24k log-mel L1 "
                   "at 24 kHz (codec-only), RMS level difference, lag and correlation, long-term spectral "
                   "centroid and 85% rolloff, and source energy above 8/10/12 kHz.",
        "determinism": "two full CPU passes in one run must give identical codes; a separate "
                       "`compare --device cpu` process re-checks against the saved codes",
        "blinding": {
            "letters": "A-C per item; arms permuted by random.Random(int(sha256('higgs-codec-v1:' + item_id), 16)).shuffle",
            "hidden_reference": "one letter is the source itself",
            "key": "blind-map.json in the dataset directory; the page and its results JSON do not contain it",
            "blind_map_sha256": sha(BLIND),
        },
        "seed": SEED,
        "items": items,
    }
    write_new(PROTOCOL, json.dumps(protocol, indent=1, ensure_ascii=False) + "\n")
    print("protocol", sha(PROTOCOL), "blind-map", sha(BLIND), "items", len(items))


# ---------------------------------------------------------------------------
# model and encode/decode
# ---------------------------------------------------------------------------

def load_codec(device):
    from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel
    fe = AutoFeatureExtractor.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REV)
    model = HiggsAudioV2TokenizerModel.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REV, device_map=device)
    model.eval()
    c = model.config
    assert (c.sample_rate, c.hop_length, c.frame_rate, c.num_quantizers, c.codebook_size) == (SR, 960, 25, 8, 1024)
    return fe, model


def protocol_items(protocol_sha=None):
    if protocol_sha is not None:
        assert sha(PROTOCOL) == protocol_sha, "protocol.json changed"
    p = json.load(open(PROTOCOL))
    for it in p["items"]:
        assert sha(DATA / it["source_path"]) == it["source_sha256"], it["id"]
    return p


def training_samples(items, jsonl_path):
    """Yield (item, sample) from the training reader, in protocol order."""
    from omnivoice.data.dataset import JsonlDatasetReader
    if not Path(jsonl_path).exists():
        with open(jsonl_path, "x", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps({"id": it["id"], "audio_path": str(DATA / it["source_path"])}) + "\n")
    reader = JsonlDatasetReader(str(jsonl_path), sample_rate=SR, shuffle=False)
    by_id = {it["id"]: it for it in items}
    seen = []
    for sample in reader:
        seen.append(sample["label"]["id"])
        yield by_id[sample["label"]["id"]], sample
    assert seen == [it["id"] for it in items], "reader skipped or reordered items"


def encode_sample(fe, model, sample):
    import omnivoice.scripts.extract_audio_tokens as E
    E.worker_feature_extractor, E.worker_tokenizer = fe, model
    r = E.process_single_sample(sample)
    assert r["status"] == "success", r["error_msg"]
    return r["audio_tokens"]  # int16 (8, T)


def decode_codes(model, codes):
    import torch
    with torch.inference_mode():
        t = torch.from_numpy(codes.astype(np.int64)).to(model.device)
        return model.decode(t.unsqueeze(0)).audio_values[0].cpu().numpy()  # (1, M)


# ---------------------------------------------------------------------------
# descriptive metrics
# ---------------------------------------------------------------------------

def rms_db(x):
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    return 20 * np.log10(r) if r > 0 else None


def stats(x):
    return {"samples": int(x.size), "peak": float(np.abs(x).max()), "rms_dbfs": rms_db(x),
            "at_or_above_one": int((np.abs(x) >= 1.0).sum()), "nonfinite": int((~np.isfinite(x)).sum())}


def lag(ref, x, rate):
    n = min(ref.size, x.size)
    a, b = ref[:n].astype(np.float64), x[:n].astype(np.float64)
    m = int(MAX_LAG_S * rate)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    c = np.concatenate([c[-m:], c[:m + 1]])
    k = int(np.argmax(c))
    norm = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return {"lag_samples": k - m, "lag_ms": 1000 * (k - m) / rate, "xcorr_at_lag": float(c[k]) / norm if norm else None}


def logmel_l1(ref, x, rate):
    import librosa
    n = min(ref.size, x.size)
    vals = {}
    for n_fft in (512, 1024, 2048):
        kw = dict(sr=rate, n_fft=n_fft, hop_length=n_fft // 4, n_mels=80, fmin=0.0, fmax=rate / 2, power=1.0)
        A = np.log10(librosa.feature.melspectrogram(y=ref[:n].astype(np.float32), **kw) + 1e-5)
        B = np.log10(librosa.feature.melspectrogram(y=x[:n].astype(np.float32), **kw) + 1e-5)
        vals[str(n_fft)] = float(np.mean(np.abs(A - B)))
    return {"mean": float(np.mean(list(vals.values()))), "per_n_fft": vals}


def ltas(x, rate, n_fft=2048):
    import librosa
    S = np.abs(librosa.stft(x.astype(np.float32), n_fft=n_fft, hop_length=n_fft // 4)) ** 2
    p = S.mean(axis=1)
    f = np.linspace(0, rate / 2, p.size)
    total = p.sum()
    cum = np.cumsum(p) / total
    out = {"centroid_hz": float((f * p).sum() / total), "rolloff85_hz": float(f[np.searchsorted(cum, 0.85)])}
    for k in (8, 10, 12):
        frac = float(p[f > k * 1000].sum() / total)
        out[f"energy_above_{k}k_pct"] = 100 * frac
        out[f"energy_above_{k}k_db"] = 10 * np.log10(frac) if frac > 0 else None
    return out


def upsample(x, rate):
    import torch
    import torchaudio
    if rate == SR:
        return x
    return torchaudio.functional.resample(torch.from_numpy(x[None].astype(np.float32)), SR, rate).numpy()[0]


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def env_record(device):
    import torch
    import torchaudio
    import transformers
    import librosa
    from huggingface_hub import snapshot_download
    tok = Path(snapshot_download(TOKENIZER_REPO, revision=TOKENIZER_REV, local_files_only=True))
    omni = Path(snapshot_download(OMNI_REPO, revision=OMNI_REV, local_files_only=True,
                                  allow_patterns=["audio_tokenizer/*"])) / "audio_tokenizer"
    files = {}
    for name in ("model.safetensors", "config.json", "preprocessor_config.json"):
        files[name] = {"tokenizer_repo": sha(tok / name), "omnivoice_audio_tokenizer": sha(omni / name)}
        files[name]["identical"] = files[name]["tokenizer_repo"] == files[name]["omnivoice_audio_tokenizer"]
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return {
        "commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "worktree_dirty_paths": git("status", "--short").splitlines(),
        "python": platform.python_version(), "torch": torch.__version__, "torchaudio": torchaudio.__version__,
        "transformers": transformers.__version__, "numpy": np.__version__, "soundfile": sf.__version__,
        "librosa": librosa.__version__, "device": device, "torch_threads": torch.get_num_threads(),
        "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "HF_HUB_OFFLINE")},
        "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
        "models": {"tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REV},
                   "omnivoice": {"repo": OMNI_REPO, "revision": OMNI_REV, "subfolder": "audio_tokenizer"}},
        "files_sha256": files,
        "tokenizer_copies_identical": all(v["identical"] for v in files.values()),
    }


def cmd_run(args):
    import torch
    from omnivoice.utils.audio import load_audio
    assert os.environ.get("HF_HUB_OFFLINE") == "1", "run with HF_HUB_OFFLINE=1"
    raw_dir, codes_dir = OUT / "raw", OUT / "codes"
    refuse_existing(OUT / "run.json", raw_dir, codes_dir)
    p = protocol_items(args.protocol_sha256)
    items = p["items"]
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()
    env = env_record(args.device)
    fe, model = load_codec(args.device)
    jsonl_path = OUT / "encode-inputs.jsonl"
    refuse_existing(jsonl_path)

    passes = []
    for _ in range(2):
        codes, inputs = {}, {}
        for it, sample in training_samples(items, jsonl_path):
            codes[it["id"]] = encode_sample(fe, model, sample)
            inputs[it["id"]] = sample["audio"].numpy()[0]
        passes.append((codes, inputs))
    (c1, in1), (c2, _) = passes
    determinism = {i: bool(np.array_equal(c1[i], c2[i])) for i in c1}
    assert all(determinism.values()), determinism

    raw_dir.mkdir(parents=True)
    codes_dir.mkdir(parents=True)
    outputs, metrics = [], {}
    for it in items:
        iid = it["id"]
        src, rate = sf.read(DATA / it["source_path"], dtype="float32")
        x24 = load_audio(str(DATA / it["source_path"]), SR)[0]
        peak24 = float(np.abs(x24).max())
        g = 0.9 / (peak24 + 1e-7)
        norm_err = float(np.abs(in1[iid] - x24 * g).max())
        codes = c1[iid]
        np.save(codes_dir / f"{iid}.npy", codes)
        y = decode_codes(model, codes)[0]
        y2 = decode_codes(model, c2[iid])[0]
        assert np.array_equal(y, y2), iid
        rec = {"item": iid, "codes_file": f"codes/{iid}.npy", "codes_sha256": sha(codes_dir / f"{iid}.npy"),
               "codes_shape": list(codes.shape), "codes_dtype": str(codes.dtype),
               "codes_min": int(codes.min()), "codes_max": int(codes.max()),
               "encode_input_samples": int(in1[iid].size),
               "feature_extractor_padded_samples": int(-(-in1[iid].size // 960) * 960),
               "normalisation_gain": g, "normalisation_gain_db": 20 * np.log10(g),
               "normalisation_check_max_abs_err": norm_err, "decode_repeat_identical": True, "arms": {}}
        for arm, sig, path in (("resample24k", x24, raw_dir / f"{iid}.resample24k.wav"),
                               ("higgs", y, raw_dir / f"{iid}.higgs.wav")):
            sf.write(path, sig, SR, subtype="FLOAT")
            back, _ = sf.read(path, dtype="float32")
            assert np.array_equal(back, sig)
            s = stats(sig)
            s.update(file=f"raw/{path.name}", sha256=sha(path), sample_rate=SR, seconds=sig.size / SR,
                     playback_gain=1.0, scale="codec-input (peak-normalised)" if arm == "higgs" else "source",
                     length_diff_vs_source_s=sig.size / SR - src.size / rate,
                     length_diff_vs_resample24k_samples=int(sig.size - x24.size))
            rec["arms"][arm] = s
        rec["arms"]["source"] = dict(stats(src), file=it["source_path"], sha256=it["source_sha256"],
                                     sample_rate=rate, seconds=src.size / rate, playback_gain=1.0, scale="source")
        outputs.append(rec)

        # Descriptive metrics on the source scale (higgs denormalised, cut to input length).
        h = (y[: x24.size] / g).astype(np.float32)
        tail = y[x24.size:]
        m = {"source_spectrum": ltas(src, rate),
             "higgs_cut_tail": {"samples": int(tail.size), "peak_codec_scale": float(np.abs(tail).max()) if tail.size else 0.0},
             "arms": {}}
        for arm, sig in (("resample24k", x24), ("higgs", h)):
            up = upsample(sig, rate)
            m["arms"][arm] = {"logmel_l1_vs_source": logmel_l1(src, up, rate),
                              "rms_minus_source_db": rms_db(sig) - rms_db(src),
                              "alignment_vs_source": lag(src, up, rate),
                              "spectrum": ltas(sig, SR)}
        m["arms"]["higgs"]["logmel_l1_vs_resample24k_at_24k"] = logmel_l1(x24, h, SR)
        m["arms"]["higgs"]["alignment_vs_resample24k"] = lag(x24, h, SR)
        m["arms"]["source"] = {"spectrum": m["source_spectrum"]}
        metrics[iid] = m
        print(iid, codes.shape, f"g={20*np.log10(g):+.2f} dB",
              f"mel(r24)={m['arms']['resample24k']['logmel_l1_vs_source']['mean']:.3f}",
              f"mel(higgs)={m['arms']['higgs']['logmel_l1_vs_source']['mean']:.3f}", flush=True)

    run = {
        "id": EXPERIMENT, "protocol_sha256": sha(PROTOCOL), "blind_map_sha256": sha(BLIND),
        "script_sha256": sha(__file__), "encode_inputs_sha256": sha(jsonl_path),
        "started_unix": t0, "finished_unix": time.time(), "seed": SEED,
        "seed_note": "No stochastic step exists in encode or decode (model in eval mode); seeds are "
                     "set anyway. Deterministic-algorithm mode is not forced, matching the training script.",
        "env": env, "token_determinism_two_passes": determinism,
        "settings": {"sample_rate": SR, "bandwidth_kbps": 2.0, "num_codebooks": 8, "dtype": "float32",
                     "reader": "JsonlDatasetReader(sample_rate=24000, shuffle=False, normalize_audio=True)",
                     "encode": "extract_audio_tokens.process_single_sample",
                     "decode": "HiggsAudioV2TokenizerModel.decode(codes.long().unsqueeze(0)).audio_values[0]",
                     "tts_post_processing": "not applied"},
        "metrics_note": "Descriptive signal measures only; they are not perceptual evidence and nobody has listened.",
        "outputs": outputs, "metrics": metrics,
    }
    write_new(OUT / "run.json", json.dumps(run, indent=1, ensure_ascii=False) + "\n")
    print("run.json", sha(OUT / "run.json"), f"{time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# compare (token agreement on another device or process)
# ---------------------------------------------------------------------------

def cmd_compare(args):
    import torch
    assert os.environ.get("HF_HUB_OFFLINE") == "1", "run with HF_HUB_OFFLINE=1"
    refuse_existing(args.out)
    ref_dir = Path(args.tokens_only_compare)
    p = protocol_items()
    fe, model = load_codec(args.device)
    tmp = Path(args.out).with_suffix(".inputs.jsonl")
    refuse_existing(tmp)
    t0 = time.time()
    rows = {}
    for it, sample in training_samples(p["items"], tmp):
        new = encode_sample(fe, model, sample)
        ref = np.load(ref_dir / f"{it['id']}.npy")
        row = {"shape_new": list(new.shape), "shape_ref": list(ref.shape), "shape_equal": new.shape == ref.shape}
        if row["shape_equal"]:
            eq = new == ref
            row.update(identical=bool(eq.all()), agreement=float(eq.mean()),
                       per_codebook_agreement=[float(v) for v in eq.mean(axis=1)],
                       first_mismatch_frame=int(np.argmax(~eq.all(axis=0))) if not eq.all() else None)
        rows[it["id"]] = row
        print(it["id"], row.get("agreement"), row.get("per_codebook_agreement"), flush=True)
    rec = {"id": EXPERIMENT, "mode": "tokens-only-compare", "device": args.device,
           "device_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else platform.processor(),
           "reference_codes_dir": str(ref_dir), "protocol_sha256": sha(PROTOCOL), "script_sha256": sha(__file__),
           "torch": torch.__version__,
           "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
           "seconds": time.time() - t0, "all_identical": all(r.get("identical", False) for r in rows.values()),
           "items": rows}
    write_new(args.out, json.dumps(rec, indent=1) + "\n")
    print("all_identical", rec["all_identical"], "->", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    r = sub.add_parser("run")
    r.add_argument("--device", default="cpu")
    r.add_argument("--protocol-sha256", required=True, help="sha256 of protocol.json, checked before running")
    c = sub.add_parser("compare")
    c.add_argument("--device", required=True, help="cpu or cuda")
    c.add_argument("--tokens-only-compare", required=True, metavar="CODES_DIR",
                   help="directory with the reference <item>.npy codes, e.g. higgs-codec-v1/codes")
    c.add_argument("--out", required=True, help="new JSON report path (refused if it exists)")
    args = ap.parse_args()
    {"freeze": cmd_freeze, "run": cmd_run, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
