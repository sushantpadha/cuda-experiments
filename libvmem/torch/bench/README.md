# torch-vmem benchmark: inference on a model bigger than VRAM

`infer.py` sweeps a chain of fp16 matrix multiplies (one 8192 x 8192 weight per layer, 64 layers, 8 GiB) over a fixed batch of 4096 tokens. A token is one row of the input, so more tokens mean more work per byte of weight. On the 6 GB GPU the first 38 layers stay in VRAM and the other 26 rotate through host memory. Only the passes are timed, not setup. The configs are:

- `torch`: PyTorch's own allocator, with the next layer copied into one of two GPU slots on a copy stream, the way accelerate-style offload works.
- `vmem-0` and `uvm`: torch-vmem with no hints. `vmem` leaves what does not fit on host, and `uvm` migrates pages on fault.
- `vmem-0-hints` and `uvm-hints`: the same, with a touch, evict and prefetch around every offloaded layer.
- `vmem-max` and `vmem-max-hints`: `vmem` with a host pool (`VMEM_HOST_POOL_MIB`) of the offloaded bytes plus 256 MiB.

## Files

| File | What it does |
|---|---|
| `infer.py` | One config in one process. `--model-mib`, `--d`, `--tokens`, `--passes` and `--fresh` change the workload; `--vram-mib` caps usable VRAM with a `cudaMalloc` ballast. Last line: `RESULT {...}` with the median seconds per pass. |
| `run.py` | Runs configs in interleaved rounds and records one CSV row per run, with `nvidia-smi` telemetry. |
| `summarize.py` | Medians per config, and each config's time relative to `torch` within the same round. |
| `sys.sh` | Quiets the machine for a run and restores it after. |
| `nsys.sh` | One Nsight Systems profile of one config, to check whether compute bounds it. |

## Running

The benchmark needs a quiet machine. `sys.sh up MHz` stops the desktop, drops the page cache, turns swap off and locks the GPU clock. `sys.sh down` restores the saved state. Run `up` from a text console, since it closes the desktop (it refuses to run inside one). `sys.sh gpu MHz` locks only the clock and is safe while you work. Run `sys.sh` as your user, not with sudo; it calls sudo itself.

```
cd libvmem/torch/bench
./sys.sh up 1800
./run.py --tag NAME --configs torch,vmem-max-hints,uvm-hints --rounds 4 --mhz 1800
./summarize.py results/NAME/runs.csv
./sys.sh down
```

`run.py` runs one warm-up round, rotates the config order each round, starts each run below 50 C (`--cool`) with VRAM back at its idle level, and fixes the VRAM budget from the first run so every config gets the same layer split. It pins the bench to cores 2-7 (`--cpus`). Runs that the GPU throttled, or whose clock fell more than 50 MHz under `--mhz`, are marked `slow` and left out of the medians. Arguments after `--` go to `infer.py`.

It writes `results/NAME/meta.txt` (date, commit, arguments, machine state), `runs.csv`, and `logs/` and `smi/` per run. Only `meta.txt` is tracked by git; the CSV files and logs stay local.

To reproduce the table below:

```
./run.py --tag final --configs torch,vmem-0,vmem-0-hints,uvm,uvm-hints --rounds 4 --mhz 1800
./run.py --tag pool  --configs torch,vmem-max,vmem-max-hints,uvm,uvm-hints --rounds 4 --mhz 1800
./summarize.py results/final/runs.csv results/pool/runs.csv
```

`summarize.py` uses the last file that has each config. The `final` run was made before the host pool existed, under the names `vmem` and `vmem-hints`; `summarize.py` reads them as `vmem-0` and `vmem-0-hints`.

## Results (2026-11-30)

These are single-laptop observations: RTX 4050 Laptop at 1800 MHz, 4 measured rounds, spread under 2%. The run data (`runs.csv`, logs) for `results/final` (before the pool) and `results/pool` stays local; git tracks only each run's `meta.txt`. `results/fits-desktop` is a separate check with a 4 GiB model that fits in VRAM (`--model-mib 4096`), run with the desktop on and the GPU clock unlocked: `torch`, `vmem-0` and `uvm` all took 0.712 s per pass.

| Config | s/pass | vs `torch` | Peak DRAM MiB |
|---|---|---|---|
| `torch` | 1.955 | 1.000 | 3996 |
| `vmem-max-hints` | 1.981 | 1.013 | 4011 |
| `uvm-hints` | 1.981 | 1.013 | 6670 |
| `vmem-0-hints` | 2.201 | 1.126 | 4005 |
| `uvm` | 3.788 | 1.94 | 8895 |
| `vmem-0` | 11.28 | 5.77 | 3350 |
| `vmem-max` | 11.77 | 6.02 | 3480 |

- The workload is compute bound: `torch` reaches 18.0 TFLOP/s, close to the GPU's fp16 peak at this clock, so its copies hide behind compute.
- Without hints, `vmem` reads 21 host layers over PCIe inside every matrix multiply, which costs about 0.44 s per layer and pass.
- The host pool cut `vmem` with hints from 2.201 to 1.981 s, the same as `uvm-hints`, at 40% less DRAM. Each evict no longer pins new host memory.
- `vmem-max` without hints moves nothing, so the pool is unused. It keeps one more layer on host than `vmem-0`, because the fixed VRAM budget adds a 16 MiB ballast.
- Both hint configs trail `torch` by 0.026 s per pass. Each pass ends with a blocking evict of the last layer and a prefetch of layer 38 while the GPU is idle, and `torch` overlaps its first copy with the resident layers instead. Moving that prefetch into the next pass should close the gap; this is untested.

Peak DRAM is measured machine-wide from `MemAvailable`, so it includes Python, PyTorch and the CUDA libraries. These runs had no `vmemd`, so nothing capped pinned host memory.
