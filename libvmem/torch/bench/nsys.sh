#!/usr/bin/env bash
# one nsys profile of one infer.py config, to check whether compute bounds it
#   nsys.sh [config] [infer.py args...]     default config: torch
# run after `sys.sh gpu` (or `up`) so the clock is locked as in the benchmark.
# writes results/nsys/<config>.nsys-rep (open in nsys-ui) and prints kernel and memcpy time sums.
# compute-bound if the compute stream has no gaps between kernels and each HtoD copy ends before its layer's matmul.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/../.venv/bin/python
CONFIG=${1:-torch}; shift || true
OUT=$HERE/results/nsys/$CONFIG
mkdir -p "$(dirname "$OUT")"

# same cpus as run.py; no --vram-mib, as in the first run of each set (38 of 64 layers resident at defaults)
taskset -c 2-7 nsys profile -t cuda,nvtx --cuda-memory-usage=false -o "$OUT" --force-overwrite true \
    "$PY" "$HERE/infer.py" --config "$CONFIG" "$@"

nsys stats -q -r cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "$OUT.nsys-rep"
