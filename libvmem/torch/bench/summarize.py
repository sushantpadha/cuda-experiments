#!/usr/bin/env python3
"""medians from run.py's runs.csv. leaves out warm-up, failed and clock-limited runs.
per config: median, min and max seconds per pass, and median peak VRAM and DRAM. per round: each config's time divided by the base config's time
in the same round of the same file (runs minutes apart, so slow drift cancels), then the median of those ratios.
several files merge: a config's times come from the last file that has it, so a rerun replaces older rows.
usage: summarize.py results/final/runs.csv results/pool/runs.csv [--base torch]"""
import argparse
import csv
from collections import defaultdict
from statistics import median

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="+")
ap.add_argument("--base", default="torch")
a = ap.parse_args()

OLD = {"vmem": "vmem-0", "vmem-hints": "vmem-0-hints"}   # tag final ran before the host pool existed
rows = []
for i, path in enumerate(a.csv):
    for r in csv.DictReader(open(path)):
        r["config"] = OLD.get(r["config"], r["config"])
        r["round"] = (i, r["round"])   # pair ratios within one file only
        r["file"] = i
        rows.append(r)
good = [r for r in rows if r["warmup"] == "0" and r["status"] == "ok" and r["slow"] != "1"]
last = {r["config"]: r["file"] for r in good}   # files are in order, so this keeps the last one
print(f"{len(rows)} runs, {len(good)} used (dropped: warm-up, failed, or clock-limited)")

by_cfg, by_round, mem = defaultdict(list), defaultdict(dict), defaultdict(list)
for r in good:
    by_round[r["round"]][r["config"]] = float(r["s"])   # every file, for pairing with the base
    if r["file"] != last[r["config"]]:
        continue
    by_cfg[r["config"]].append(float(r["s"]))
    mem[r["config"]].append((float(r["vram_peak_mib"] or "nan"), float(r["dram_peak_mib"] or "nan")))

print(f"{'config':<14}{'n':>3}{'median s':>10}{'min':>9}{'max':>9}{'ratio to ' + a.base:>18}"
      f"{'VRAM MiB':>10}{'DRAM MiB':>10}")
for cfg, s in by_cfg.items():
    ratios = [rd[cfg] / rd[a.base] for (f, _), rd in by_round.items() if f == last[cfg] and cfg in rd and a.base in rd]
    ratio = f"{median(ratios):.3f} (n={len(ratios)})" if ratios else "-"
    v, h = (median(m) for m in zip(*mem[cfg]))   # peak memory: median over runs
    print(f"{cfg:<14}{len(s):>3}{median(s):>10.3f}{min(s):>9.3f}{max(s):>9.3f}{ratio:>18}{v:>10.0f}{h:>10.0f}")
