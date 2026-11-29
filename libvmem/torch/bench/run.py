#!/usr/bin/env python3
"""run benchmark configs in interleaved rounds; one CSV row per run, plus nvidia-smi telemetry per run.

usage: run.py --tag NAME [--configs torch,vmem-max,vmem-max-hints] [--rounds 6] [--cool 50] [--vram-mib V] [--dram-mib D] [-- bench args]
output: results/NAME/{meta.txt, runs.csv, logs/, smi/}

heat drift:
- round 0 runs every config once as a warm-up (warmup=1 in the CSV, left out of the medians)
- each round rotates the config order, so every config takes every slot equally often
- each run starts only once the GPU is at or below --cool degrees C, so every run starts from the same heat
- VRAM: before each run, wait until GPU memory.used is back at its level from the start (a previous process may
  still be freeing); without --vram-mib, the first run's free VRAM (minus 16 MiB) becomes --vram-mib for all
  later runs, so every config gets the same layer split
- slow=1 runs are left out of the medians: a thermal or hardware slowdown reported by nvidia-smi, or (with --mhz,
  the clock locked by sys.sh) a busy sample with the SM clock more than 50 MHz under it. the sw power cap reason
  (0x4) is not used: this laptop reports it under almost any load

memory, machine-wide, so only meaningful on a quiet machine (sys.sh up):
- vram_peak_mib: highest GPU memory.used during the run minus memory.used before it minus the bench's ballast
  (includes the CUDA context, about 300 MiB, in every config)
- dram_peak_mib: MemAvailable before the run minus its lowest value during it (pinned memory, Python, torch, CUDA libs)

the bench (infer.py) takes --config, --vram-mib, --dram-mib, runs its own warm-up passes,
and prints a last line `RESULT {"s": <median seconds per pass>, "ballast_mib": ..., ...}`"""
import argparse
import csv
import json
import os
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = HERE.parent / ".venv" / "bin" / "python"
BENCH = HERE / "infer.py"
SLOW = 0x8 | 0x40 | 0x80 | 0x100   # clock-limit reasons: hw slowdown, sw/hw thermal, power brake
SMI = "timestamp,clocks.sm,temperature.gpu,power.draw,memory.used,clocks_event_reasons.active"
COLS = ["round", "warmup", "slot", "config", "status", "s", "wall_s", "temp_start", "temp_max", "sm_min", "sm_max",
        "power_max", "slow", "vram_peak_mib", "dram_peak_mib", "ram_avail_mib", "result"]


def smi(q):
    return subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], text=True).strip()


def cool(limit, timeout=600):
    t0 = time.time()
    while (t := int(smi("temperature.gpu"))) > limit and time.time() - t0 < timeout:
        time.sleep(2)
    return t


def ram_avail_mib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024


def num(x):
    try:
        return float(x)
    except ValueError:
        return float("nan")


# one run's nvidia-smi log: lowest and highest SM clock, highest temp, power and memory.used, slowed or not
def smi_summary(path, mhz):
    rows = [[c.strip() for c in r] for r in csv.reader(open(path)) if len(r) == 6]
    if not rows:
        return dict(temp_max="", sm_min="", sm_max="", power_max="", mem_max=float("nan"), slow="")
    sm = [num(r[1]) for r in rows]
    return dict(temp_max=max(num(r[2]) for r in rows), sm_min=min(sm), sm_max=max(sm),
                power_max=max(num(r[3]) for r in rows), mem_max=max(num(r[4]) for r in rows),
                slow=int(any(int(r[5], 16) & SLOW or (mhz and not int(r[5], 16) & 1 and num(r[1]) < mhz - 50)
                             for r in rows)))   # bit 0x1: GPU idle, clock irrelevant


# wait until GPU memory.used is back near its idle level, so a run never starts with less VRAM than the others
def vram_settled(base, timeout=120):
    t0 = time.time()
    while (u := int(smi("memory.used"))) > base + 64 and time.time() - t0 < timeout:
        time.sleep(1)
    if u > base + 64:
        print(f"   warning: {u} MiB VRAM used, idle level {base} MiB")


def run_one(a, cfg, rnd, slot, out, extra):
    name = f"r{rnd}-{cfg}"
    vram_settled(a.vram_base)
    temp0 = cool(a.cool)
    ram = ram_avail_mib()
    if a.dram_mib and ram < a.dram_mib + 1024:
        print(f"   warning: {ram} MiB RAM available, bench may pin up to {a.dram_mib} MiB")
    cmd = ["taskset", "-c", a.cpus, str(PY), str(BENCH), "--config", cfg, *extra]
    if a.vram_mib:
        cmd += ["--vram-mib", str(a.vram_mib)]
    if a.dram_mib:
        cmd += ["--dram-mib", str(a.dram_mib)]
    vram0 = int(smi("memory.used"))
    low, stop = [ram], threading.Event()

    def sample_ram():   # lowest MemAvailable while the bench runs
        while not stop.wait(0.2):
            low[0] = min(low[0], ram_avail_mib())

    sampler = threading.Thread(target=sample_ram)
    sampler.start()
    smi_log = out / "smi" / f"{name}.csv"
    mon = subprocess.Popen(["nvidia-smi", f"--query-gpu={SMI}", "--format=csv,noheader,nounits", "-lms", "200",
                            "-f", str(smi_log)])
    t0 = time.time()
    status, result = "ok", {}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
        (out / "logs" / f"{name}.log").write_text(p.stdout + p.stderr)
        last = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
        if p.returncode != 0 or not last:
            status = f"exit {p.returncode}"
        else:
            result = json.loads(last[-1][len("RESULT "):])
    except subprocess.TimeoutExpired:
        status = "timeout"
    wall = time.time() - t0
    mon.terminate()
    mon.wait()
    stop.set()
    sampler.join()
    g = smi_summary(smi_log, a.mhz)
    vram_peak = g.pop("mem_max") - vram0 - result.get("ballast_mib", 0)
    row = dict(round=rnd, warmup=int(rnd == 0), slot=slot, config=cfg, status=status, s=result.get("s", ""),
               wall_s=round(wall, 2), temp_start=temp0, ram_avail_mib=ram, result=json.dumps(result),
               vram_peak_mib="" if vram_peak != vram_peak else int(vram_peak), dram_peak_mib=ram - low[0], **g)
    print(f"   {status}: {row['s'] or '-'} s/pass, wall {wall:.1f} s, temp {temp0}->{row['temp_max']} C, "
          f"sm {row['sm_min']}-{row['sm_max']} MHz, power max {row['power_max']} W, slow {row['slow']}, "
          f"peak VRAM {row['vram_peak_mib']} MiB, DRAM {row['dram_peak_mib']} MiB"
          + ("" if status == "ok" else f"  (see logs/{name}.log)"), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--configs", default="torch,vmem-max,vmem-max-hints")
    ap.add_argument("--rounds", type=int, default=6, help="measured rounds, after one warm-up round")
    ap.add_argument("--cool", type=int, default=50, help="start each run at or below this GPU temperature (C)")
    ap.add_argument("--vram-mib", type=int, default=0)
    ap.add_argument("--dram-mib", type=int, default=0)
    ap.add_argument("--mhz", type=int, default=0, help="clock locked by sys.sh; busy samples under it mark slow")
    ap.add_argument("--cpus", default="2-7", help="taskset core list for the bench")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("extra", nargs="*", help="after --: passed to the bench as is")
    a = ap.parse_args()
    cfgs = a.configs.split(",")
    out = HERE / "results" / a.tag
    for d in ("logs", "smi"):
        (out / d).mkdir(parents=True, exist_ok=True)

    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout
    state = subprocess.run(["bash", str(HERE / "sys.sh"), "status"], capture_output=True, text=True).stdout
    env = {k: v for k, v in os.environ.items() if k.startswith("VMEM_")}   # e.g. VMEM_HOST_POOL_MIB
    (out / "meta.txt").write_text(f"date {time.ctime()}\ngit {git}args {vars(a)}\nenv {env}\n\n{state}")
    print(state)

    a.vram_base = int(smi("memory.used"))
    runs = out / "runs.csv"
    new = not runs.exists()
    with open(runs, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new:
            w.writeheader()
        total = (a.rounds + 1) * len(cfgs)
        for rnd in range(a.rounds + 1):
            order = cfgs[rnd % len(cfgs):] + cfgs[:rnd % len(cfgs)]   # rotate: each config in each slot
            for slot, cfg in enumerate(order):
                n = rnd * len(cfgs) + slot + 1
                print(f"[{n}/{total}] round {rnd}{' (warm-up)' if rnd == 0 else ''}: {cfg}", flush=True)
                row = run_one(a, cfg, rnd, slot, out, a.extra)
                w.writerow(row)
                if not a.vram_mib and "free_mib" in row["result"]:
                    a.vram_mib = json.loads(row["result"])["free_mib"] - 16
                    print(f"   VRAM budget fixed at {a.vram_mib} MiB for every later run")
                f.flush()
    print(f"done: {runs}\nsummary: {HERE / 'summarize.py'} {runs}")


if __name__ == "__main__":
    main()
