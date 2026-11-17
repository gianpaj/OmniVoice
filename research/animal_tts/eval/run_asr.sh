#!/bin/sh
# Transcribe one directory of generated takes with Qwen3-ASR-1.7B under the
# shared GPU lock, then score it. Needs GPU access; refuses to overwrite.
# Usage: run_asr.sh <requests.jsonl> <audio_dir> <out_dir>
set -euC
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
OLD=/home/gianpaj/github/gianpaj/ZONOS3-Mini.feat-zonos3-mini-finetuning
ASR_PY=/home/gianpaj/github/gianpaj/ZONOS3-Mini/.venv-asr/bin/python
REQ=$1
AUDIO=$2
OUT=$3
mkdir -p "$OUT"
"$REPO/.venv/bin/python" "$HERE/metrics.py" asr-input --requests "$REQ" --audio-dir "$AUDIO" --out "$OUT/asr-input.jsonl"
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="$OLD/model/src" \
  "$REPO/research/animal_tts/gpu_run.sh" 5000 \
  timeout 1200 "$ASR_PY" "$OLD/model/src/zonos3/workers/asr.py" --device cuda:0 \
  <"$OUT/asr-input.jsonl" >"$OUT/asr-output.jsonl" 2>"$OUT/asr.log"
"$REPO/.venv/bin/python" "$HERE/metrics.py" score --requests "$REQ" --asr "$OUT/asr-output.jsonl" \
  --audio-dir "$AUDIO" --out-dir "$OUT"
