#!/usr/bin/env bash
# trace which ioctls each vmm call issues; raw traces and summary go to results/
set -euo pipefail
cd "$(dirname "$0")"
make -s
mkdir -p results
trace() { strace -f -y -o "$1" -e trace=ioctl,write "${@:2}" 2>/dev/null; }

trace results/basic.txt ./basic
tmp=$(mktemp -d)
for r in 1 2 3 4 5; do trace "$tmp/patterns-$r.txt" ./patterns 3; done
cp "$tmp/patterns-1.txt" results/patterns.txt
./summarize.py "$tmp"/patterns-{1,2,3,4,5}.txt > results/summary.txt
rm -r "$tmp"
tail -6 results/summary.txt
