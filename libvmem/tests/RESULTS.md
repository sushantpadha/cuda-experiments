# libvmem test results

These are the measured results of the tests described in [README.md](README.md). All runs are on an RTX 4050 Laptop (6141 MiB of VRAM, about 5770 MiB usable) with 15 GB of RAM and CUDA 13.0. The four-process tests ran 5 times each (`tests/repeat.sh`); the one-process runs ran once.

## Findings

1. **Device memory from VMM is as fast as `cudaMalloc`.** When the data fits, the sharpen step takes 0.92 s on `vmem` and 1.04 s on `cuda`. Managed memory (`raw`, `uvm`) takes about five times longer, because every page faults on first touch.
2. **When the data does not fit, `vmem` gets through fastest.** `cuda` runs out of memory in every such run. With four processes sharing the GPU, the image test takes 3.1 s on `vmem` with the daemon, 4.3 s on `vmem` alone, 8.8 s on `uvm` and 13.0 s on `raw` (medians of 5 runs). Under UVM the prefetch hints cut the time by a third.
3. **The price is pinned host memory, and the daemon caps it.** On its own, `vmem` carries out every hint, 120 moves in all, and DRAM use climbs by 6917 MiB. With `vmemd`, the 3000 MiB host budget holds the rise to 3347 MiB. The daemon refuses the evictions that would go over the budget (29 in the median run), and those images stay on the device, so about 22 later prefetches find their image in place and only 69 hints move data. The copies it saves are why the daemon run is faster here.
4. **Sharing the GPU through the daemon does not change results.** In every four-process run on `vmem` with `vmemd`, every worker passed its spot checks, and the daemon's counts returned to zero when the workers exited. All 60 repeat runs passed.

## Four processes at once (`tests/repeat.sh`)

These runs are from 2026-11-30, on a quiet machine: desktop stopped, swap off, GPU clock locked at 1800 MHz, host pool off (`VMEM_HOST_POOL_MIB=0`). Each workload ran 5 times on each backend, in a rotated order, each run starting with the GPU at or below 50 C. The tables give the median and, in brackets, the range. Times are the length of the trace, so they include start-up; peaks are above the value at the start. The per-run CSVs (not tracked) and `summary.md` are in `analysis/repeat/`.

Each plot overlays one further run per backend (also 2026-11-30, same conditions, `make trace-*` then `make plot-traces`). The left axis shows VRAM (solid) and DRAM (dashed) above their values at the start, with a dotted line at each peak. The right axis counts the hints that moved data in each `vmem` run, each step at the time the hint returned. A hint that is accepted but finds the image already in place (a prefetch after a refused eviction) moves nothing and is not counted. `raw` is labelled "uvm, no hints". `cuda` is left out of the plots because it ran out of memory in every workload: in its trace runs 2 of 4 GEMM workers and 1 of 4 workers in the image and mix tests failed for lack of memory. The CSVs and one plot per run, `cuda` included, are in [`analysis/`](../analysis/) as `WORKLOAD-BACKEND.csv`, `.events.csv` (one row per hint) and `.png`.

![image test, memory over time](../analysis/image.png)

| Image test | Time | Peak VRAM | Peak DRAM | Hints that moved data | Already in place | Refused |
|---|---|---|---|---|---|---|
| `raw` | 13.0 s [12.9, 13.3] | 5767 MiB | 6301 MiB [6169, 6551] | no hints | | |
| `uvm` | 8.8 s [8.7, 8.8] | 5767 MiB | 6556 MiB [6537, 6566] | 120 | 0 | 0 |
| `vmem` local | 4.3 s [4.1, 4.5] | 1907 MiB [1907, 2195] | 6917 MiB [6728, 6975] | 120 | 0 | 0 |
| `vmem` + `vmemd` | 3.1 s [3.0, 3.2] | 5069 MiB [4845, 5229] | 3347 MiB [3303, 3631] | 69 [68, 71] | 22 [21, 23] | 29 [27, 30] |

The two `vmem` runs move images at the same rate until the daemon's host budget fills. From then on the daemon refuses evictions, so its run stops at about 69 moves while the local run goes on to 120. `raw` keeps the VRAM full for the whole run and lets the driver page images out on faults, which takes about 1.5 times as long as `uvm`, where the hints move each image before it is used.

![mix test, memory over time](../analysis/mix.png)

| Mix test | Time | Peak VRAM | Peak DRAM | Hints that moved data | Already in place | Refused |
|---|---|---|---|---|---|---|
| `raw` | 12.8 s [12.8, 12.8] | 5767 MiB | 1691 MiB [1576, 1705] | no hints | | |
| `uvm` | 13.0 s [13.0, 13.0] | 5767 MiB | 3846 MiB [3806, 3880] | 60 | 0 | 0 |
| `vmem` local | 8.4 s [8.4, 8.4] | 4013 MiB [3789, 4013] | 3968 MiB [3946, 3990] | 60 | 0 | 0 |
| `vmem` + `vmemd` | 8.5 s [8.5, 8.5] | 4589 MiB [4365, 4717] | 3317 MiB [3227, 3434] | 53 | 3 | 4 |

In the mix test the two GEMM workers hold their matrices while the two image workers stream. Both `vmem` runs take about 8.5 s; the daemon refuses 4 evictions and keeps DRAM about 0.65 GB lower. Under UVM the hints do not help here: `uvm` and `raw` take about the same time. We have not yet looked into why.

![GEMM test, memory over time](../analysis/gemm.png)

| GEMM test | Time | Peak VRAM | Peak DRAM |
|---|---|---|---|
| `raw` | 21.5 s [21.5, 21.5] | 5223 MiB | 365 MiB [351, 377] |
| `uvm` | 21.5 s [21.5, 21.5] | 5223 MiB | 385 MiB [352, 390] |
| `vmem` local | 20.7 s [20.7, 20.7] | 5625 MiB [5433, 5753] | 1170 MiB [1024, 1367] |
| `vmem` + `vmemd` | 20.7 s [20.7, 20.8] | 5225 MiB [5049, 5225] | 1593 MiB [1579, 1764] |

The GEMM test makes no hints, so `raw` and `uvm` run the same code and take the same time, and the `vmem` matrices stay where they were placed. Without the daemon, `vmem` fills the device and puts about 1.2 GB on the host. With the daemon, its 5400 MiB device limit moves about 0.4 GB more to the host, at no cost in time. The workers finish one after another, smallest matrix first, because without MPS their kernels take turns on the GPU.

**Against the earlier single runs (2026-10-21, unlocked clock, swap on):** GEMM and mix now take about 30% longer (GEMM 16.6 s to 21.5 s, mix `vmem` 6.5 s to 8.5 s), which we attribute to the clock lock at 1800 MHz, not checked. The image test got faster on every backend, most on `raw` (17.0 s to 13.0 s), which in the earlier run pushed 947 MiB into swap; swap is now off. The order of the backends and every conclusion above are unchanged.

## One process

These runs are from 2026-10-20, made with the single-process `stress` program that the churn stress test has since replaced. It ran a matrix multiply and then the image workload; the image part now runs as `make test-workers-image ARGS="--workers 1 --image-mib 2404 --images 4 --passes 1 --backend BACKEND"`, with `--no-resident` for the rows without `--resident`. Each used four images of 2404 MiB and 8192 x 8192 matrices, and every run gave the checksum `12b62e4bb28`. With `--resident` the images need more than the VRAM.

| Mode | Total | Sharpen | Peak VRAM | Peak DRAM |
|---|---|---|---|---|
| raw | 6.99 s | 5.61 s | 4916 MiB | 146 MiB |
| cuda | 2.31 s | 1.04 s | 4814 MiB | 38 MiB |
| uvm | 6.15 s | 4.79 s | 4914 MiB | 51 MiB |
| vmem | 2.16 s | 0.92 s | 4814 MiB | 10 MiB |
| raw `--resident` | 41.21 s | 39.82 s | 5666 MiB | 5710 MiB |
| uvm `--resident` | 14.18 s | 12.78 s | 5666 MiB | 9320 MiB |
| vmem `--resident` | 9.60 s | 8.36 s | 4830 MiB | 7264 MiB |
| vmem `--resident`, with `vmemd` | 11.41 s | 10.18 s | 4828 MiB | 7015 MiB |
| cuda `--resident` | out of memory at image 2 | | | |

## Caveats

The one-process numbers come from a single run. VRAM and DRAM cover the whole GPU and the whole machine, so other programs shift them; the repeat runs keep this small by stopping the desktop. Peak DRAM counts all host memory the processes use, not only pinned chunks, which is why the `vmemd` runs peak above the 3000 MiB host budget. We have not measured how much time each daemon round trip costs. In the single-process stress test the daemon made `--resident` slower (11.4 s against 9.6 s), even though it also refused hints there; that run had no hint timing, so we cannot yet say where the time went.
