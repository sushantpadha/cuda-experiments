#!/usr/bin/env bash
# tracker 1Biv: each four-process test (gemm, image, mix) on raw, uvm, vmem-local, vmem, 5 times; median and range
#   run from a text console (ctrl+alt+f3), as your user:  libvmem/tests/repeat.sh [ROUNDS] [MHZ]
# quiets the machine with torch/bench/sys.sh up, restores it with sys.sh down on exit (also on ctrl-c or failure)
# output: analysis/repeat/WORKLOAD-BACKEND-rN.csv (+ .events.csv), runs.csv (one row per run), summary.md
# then reruns the traces behind the report's plots (make trace-* + plot-traces): analysis/WORKLOAD-BACKEND.csv, *.png
# host pool off (VMEM_HOST_POOL_MIB=0) so every run matches the libvmem default
# repeats leave cuda out (it runs out of memory in every workload); the plot traces include it, as make trace-all does
set -uo pipefail
export VMEM_HOST_POOL_MIB=0

ROUNDS=${1:-5}
MHZ=${2:-1800}
COOL=50   # start each run at or below this GPU temperature, degrees C
cd "$(dirname "$0")/.."
LIB=$PWD
OUT=analysis/repeat
SYS=torch/bench/sys.sh
WORKLOADS=(gemm image mix)
BACKENDS=(raw uvm vmem-local vmem)

make bin/vmemd bin/worker || exit 1
"$SYS" up "$MHZ" || exit 1
trap '"$SYS" down' EXIT
mkdir -p "$OUT"
echo "round,workload,backend,status" > "$OUT/runs.csv"

for r in $(seq 1 "$ROUNDS"); do
    # rotate the backend order each round, so every backend takes every slot
    order=("${BACKENDS[@]:$(( (r-1) % 4 ))}" "${BACKENDS[@]:0:$(( (r-1) % 4 ))}")
    for w in "${WORKLOADS[@]}"; do
        for b in "${order[@]}"; do
            while (( $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits) > COOL )); do sleep 2; done
            outs="/tmp/vmemd-$w-*/worker*.out"
            echo "== round $r/$ROUNDS: $w on $b"
            python3 ../scripts/memtrace.py -o "$OUT/$w-$b-r$r.csv" \
                --event "hints moved=$outs:^hint moved ([0-9.]+)" \
                --event "hints noop=$outs:^hint noop ([0-9.]+)" \
                --event "hints refused=$outs:^hint refused ([0-9.]+)" -- \
                python3 tests/daemon/workers_check.py --workload "$w" --backend "$b" --no-solo \
                && st=ok || st=fail
            echo "$r,$w,$b,$st" >> "$OUT/runs.csv"
        done
    done
done

# ---- traces for the report's plots: one run per workload and backend, cuda included ----
for w in "${WORKLOADS[@]}"; do
    for b in cuda "${BACKENDS[@]}"; do
        while (( $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits) > COOL )); do sleep 2; done
        echo "== trace: $w on $b"
        make --no-print-directory trace-$w BACKEND=$b || echo "   (failed: expected for cuda, out of memory)"
    done
done
make --no-print-directory plot-traces

# ---- summary: median [min, max] per workload and backend ----
python3 - "$OUT" <<'EOF' | tee "$OUT/summary.md"
import csv, statistics as st, sys
from pathlib import Path
d = Path(sys.argv[1])
runs = list(csv.DictReader(open(d / "runs.csv")))
def fmt(xs, f): return f"{f(st.median(xs))} [{f(min(xs))}, {f(max(xs))}]" if xs else "-"
s, mib, n = (lambda x: f"{x:.1f} s"), (lambda x: f"{x:.0f} MiB"), (lambda x: f"{x:g}")
print(f"{len({r['round'] for r in runs})} rounds; time is the trace length; peaks are above the value at the start\n")
for w in ["gemm", "image", "mix"]:
    print(f"| {w} | ok | time | peak VRAM | peak DRAM | hints moved | already in place | refused |\n|---|---|---|---|---|---|---|---|")
    for b in ["raw", "uvm", "vmem-local", "vmem"]:
        rs = [r for r in runs if r["workload"] == w and r["backend"] == b]
        ok = [r for r in rs if r["status"] == "ok"]
        t, vr, dr, mv, no, rf = [], [], [], [], [], []
        for r in ok:
            rows = list(csv.DictReader(open(d / f"{w}-{b}-r{r['round']}.csv")))
            t.append(float(rows[-1]["t_s"]))
            vr.append(max(int(x["vram_mib"]) for x in rows) - int(rows[0]["vram_mib"]))
            dr.append(max(int(x["dram_mib"]) for x in rows) - int(rows[0]["dram_mib"]))
            ev = [e["event"] for e in csv.DictReader(open(d / f"{w}-{b}-r{r['round']}.events.csv"))]
            mv.append(ev.count("hints moved")); no.append(ev.count("hints noop")); rf.append(ev.count("hints refused"))
        print(f"| {b} | {len(ok)}/{len(rs)} | {fmt(t, s)} | {fmt(vr, mib)} | {fmt(dr, mib)} | {fmt(mv, n)} | {fmt(no, n)} | {fmt(rf, n)} |")
    print()
EOF
