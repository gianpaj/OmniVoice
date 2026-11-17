#!/bin/sh
# Run one GPU job under the lock shared with the ZONOS lion experiments.
# Usage: gpu_run.sh <min_free_mib> <command...>
# Exits 3 without starting the job when free VRAM is below the floor, so a
# job never competes with Studio for memory.
set -eu
MIN_FREE_MIB=$1
shift
exec flock /tmp/lion-audio-experiment-gpu.lock sh -c '
  set -eu
  floor=$1
  shift
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)
  echo "free VRAM ${free} MiB (floor ${floor} MiB)" >&2
  [ "$free" -ge "$floor" ] || { echo "below floor; not starting" >&2; exit 3; }
  exec "$@"
' gpu_run "$MIN_FREE_MIB" "$@"
