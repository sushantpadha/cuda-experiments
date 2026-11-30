# Tracker

**libvmem**: VMM-based Generalized GPU Memory Virtualization for Multi-Tenant applications. Processes share one GPU; each chunk lives in VRAM or pinned host memory, placed by `vmemd`.
Sushant Padha (S), Koduru Tejeswar (K). Mentor: Prof. Purushottam Kulkarni. IIT Bombay, CSE.

Authoritative list of goals and status; other docs link here by ID. Status: `[ ]` pending, `[~]` in progress; done items move to the Log. IDs: goal 1, subgoal 1A, sub-subgoal 1Ai.
Current stage (from 2026-11-16, about 1.5 months in total): PyTorch integration (6B to 6E), the report and slides (7), the 1Biv repeat runs. The rest is parked below.

## 1. Prototype

1A primitives done; 1B `libvmem` + `vmemd` done and on hold.

- [~] 1Biv Repeat each four-process test 5 times, report median and range (libvmem/tests/RESULTS.md)
- [ ] 1Bix Find why `vmemd` beats local mode in the image test (report 5.4): host pool on, sweep the host limit (none to 1500 MiB) against moves and time; a local control that evicts only when VRAM is short; per-worker VRAM/4 quotas as an option (needs a config key)

## 6. PyTorch integration (torch-vmem)

Plan: `notes/pytorch-plan.md`. 6C, 6D and 6E build on each other in order.

- [~] 6B `libvmem` as PyTorch's allocator: built and tested (libvmem/torch/alloc.cpp). Benchmark bigger than VRAM done (libvmem/torch/bench). Left: one script that fits in VRAM
- [ ] 6Bi Allocator gives idle cached memory back before asking for a new chunk, so placement stays with the backend; then drop the host retry (alloc.cpp:create)
- [~] 6C Safe remap points: evict or prefetch only when no queued kernel uses the chunk, called by hand (touch, then evict or prefetch). Methods ranked; next, prototype the two-phase move (libvmem/torch/NEXT.md)
- [ ] 6D Generic `rebalance` call: under memory pressure, move idle blocks towards a device budget through 6C; the rule plugs in
- [ ] 6E Workload study: how a few PyTorch workloads use memory, to pick the rule for 6D

## 7. Report (top priority)

Gaps are red TODOs and REFs in `report/`; rules in `report/report-rules.md`.

- [ ] 7A Introduction
- [ ] 7B Background: CUDA allocation, UVM vs. VMM, MPS
- [ ] 7C Survey: ideas from Nixie and Prism, then the gap table
- [ ] 7D First design: transparent remap and why it failed
- [ ] 7E `libvmem` and `vmemd`, with results (needs 1Biv)
- [ ] 7F torch-vmem: design, then 6B to 6E results
- [ ] 7G Next steps, limitations, conclusion; abstract last
- [ ] 7H Verify every REF and add it to references.bib
- [ ] 7I Beamer slides from the finished report

## After the report

Parked; IDs kept so other docs still resolve.

- 1Biii MPS for `libvmem` clients; 1Bv non-blocking hints; 1Bvi `vmemd` policies; 1Bvii content hashing; 1Bviii v2 additions
- 2C `vmemd` driving MPS limits
- 3A LLM inference hints; 3B streaming workloads larger than VRAM
- 4A MSched; 4B GMLake, vAttention, vTensor, Concordia; 4C page-fault cost numbers from Soham; 4D verify related work; 4E tensor offload in DNN frameworks
- 5B, 5C UVM vs. VMM experiments (notes/pytorch-plan.md); 5D read the UVM driver; 5E side-by-side runs with Nixie and others; 5F Nsight profiling
- 6F smart rebalance rule, with UVM and the same hints as baseline; 6G multi-tenant reclaim through `vmemd`

## Log

- 2026-09-23: tracker and report skeleton created (project then named `vmadvise`).
- 2026-09-24: repo reorganised; PyTorch allocator study done on `pytorch-study`; BoxD read.
- 2026-09-27: notes moved to `notes/`.
- 2026-09-28: Nixie and MSched cover most of the original pitch.
- 2026-09-29: direction set: Nixie-style multiplexing with spatial sharing, host fallback, general workloads. PyTorch study ended.
- 2026-10-04: renamed `libvmem`; work moved to `main`.
- 2026-10-05: Nixie and Prism read. 5A first run.
- 2026-10-05: compute sharing (2A, `notes/compute-sharing.md`). Without MPS, processes take turns on the GPU; with MPS, their kernels run at the same time. VMM (device and host memory, remap, handle export) works under MPS, and MPS memory caps apply to VMM device memory only. Under MPS one client's bad access kills every client, so evicted memory must never stay unmapped. Host-backed reads run at about 13 GB/s against 187 GB/s on the device.
- 2026-10-05: eviction signals (2B, `notes/eviction-signals.md`). VMM ranges have no hardware access bits. A CUPTI launch-argument scan shows which buffers a kernel may touch, cheaply and including library kernels, but misses pointers stored in GPU memory. Kernel time grows as more data sits on the host, which gives a per-tenant pain signal. GPU block hashing runs at about 188 GB/s and finds unchanged blocks.
- 2026-10-07: v0 action runner, tests and fuzz done (0 disagreements in 600 programs).
- 2026-10-09: 5A done: VMM matches `cudaMalloc`; managed cost moves to first touch. A daemon hides call costs.
- 2026-10-14: 1A done: VMM-backed primitives (`primitives/`: Manager, runner, tests, fuzz). `primitives/tests/test4.cu` showed that remapping memory under a running kernel crashes or loses writes, so live remap is impossible in userspace. Dropped live remap, launch interception and `LD_PRELOAD`; pivoted to 1B.
- 2026-10-19: `libvmem/` started: backend interface, SmallPool and LargePool. `evict`/`prefetch` move a large chunk now; `free` is a plain free.
- 2026-10-20: `cuda` and `uvm` backends done; tests 1 and 2 pass on both.
- 2026-10-20: 8A done: PDFs other than `report/report.pdf`, tool state and `HANDOFF.md` purged from git history; `main` and `vmemd-slab` force-pushed (repo 44 MB to 5 MB).
- 2026-10-20: `vmem` backend (local mode) written; `test1v` and `test3 vmemd` pass. With `--resident`, `vmem` took 9.6 s against 14.2 s for `uvm` and 41.2 s for plain managed memory. `vmemd` skeleton and wire protocol written.
- 2026-10-20: `vmemd` broker side done: all messages, limits from a mandatory config file, file logging. `test4` checks it against a model with 3000 random calls. Messages without a reply are ordered only per tenant, so another tenant can briefly see old counts.
- 2026-10-20: 1Bi done: `vmem` backend in local mode; `test1v`, `test2v` and `test3 vmemd` pass without a daemon.
- 2026-10-20: 1Bii done: `vmem` is a `vmemd` client (location on create, grant on move, `AllocFail`, `MoveDone`, `Resync` on `reconnect()`; local mode without a broker or after losing it, 3 s receive timeout). Context overhead measured: 90 MiB bare context, 102 MiB with cuBLAS (lazy), 306 MiB eager, 81 MiB per MPS client plus 37 MiB for the MPS server; the broker adds `ctx_overhead_mib` on the first `Hello`. Tests reorganised: `test1`/`test2` on `c u v d`, `stress`, and `tests/daemon/` (`state`, `pair`, `workers`) that check the broker's `--debug` log against what clients saw. With `vmemd`, `stress vmemd --resident` took 11.4 s against 9.6 s in local mode.
- 2026-10-21: review of the client work. Config flag `auto_reconnect` (default off): `create` and `move` reconnect once while unlinked. `state_check.py` got `autoreconnect` and `config` scenarios (bad config files are refused). `worker.cu` takes `--backend vmem|cuda|uvm` and `--workload gemm|image`; the four-process test is split into `test-workers-gemm` and `test-workers-image`; first baseline runs in `libvmem/tests/RESULTS.md`.
- 2026-10-21: memory traces: `scripts/memtrace.py` records VRAM, DRAM and log-line counts while any command runs, `scripts/memplot.py` overlays the CSVs. One run each of both four-process tests on four backends. Image test: `vmem` local 3.3 s with 5.9 GB of DRAM, `vmem` + `vmemd` 2.3 s with DRAM capped at 3.4 GB and 18 of 72 hints refused, `uvm` 5.3 s, `cuda` out of memory.
- 2026-10-21: tests regrouped into unit, stress and workload. `test1.cu`/`test2.cu` take the backend letter (`make test-unit` runs all eight) and check more pool edges; test 2's out-of-memory step stops at VRAM + 1 GiB. `stress.cu` replaced by `make stress`: four processes of 2000 random calls each, data and counts checked after every call, against the broker's log. Image workload now oversubscribes every run (6144 MiB) and goes over its images twice; new `raw` baseline (managed memory, no hints) and mix test (gemm and image tenants together). First runs, image test: `vmem` + `vmemd` 3.5 s, `vmem` local 4.5 s, `uvm` 9.0 s, `raw` 25.2 s, `cuda` out of memory.
- 2026-11-03: plan changed: UVM vs. VMM experiments (5B, 5C, now split into concrete runs), then PyTorch (goal 6, unparked). 1B on hold. PyTorch source read at `f904ab8` (2.16.0a0): `CUDAPluggableAllocator` sends every CUDA storage through two C functions; `MemPool` with `no_split` keeps the caching allocator but routes one thread only; `TorchDispatchMode` and the CUDA sanitizer give per-op read and write sets; `save_on_cpu` copies without lookahead. Plan in `notes/pytorch-plan.md`.
- 2026-11-04: report restructured into eight sections (introduction, background, survey, first design, `libvmem`, PyTorch plan, limitations, conclusion), with red TODOs and REFs for every gap; BoxD dropped from it. Tracker cut to the report and 1Biv; other items parked.
- 2026-11-16: final plan: a basic PyTorch integration (6B, 6C unparked) plus the report and Beamer slides (7I), in about one week. 6A, 6D, 6E, 5B and 5C stay parked as future work.
- 2026-11-29: goal 6 reordered into a chain: safe remap points (6C), a generic `rebalance` call (6D), a workload study for its rule (6E), then the smart rule (6F, parked). The old simple hints and safe remap points merged into 6C, async moves into 6C, the trace study into 6E; reclaim renamed 6G.
- 2026-11-30: 6B benchmark bigger than VRAM (inference, 8 GiB model, 4096 tokens, quiet machine). PyTorch's own offload 1.955 s per pass; `vmem` and `uvm` with hints 1.981 s, `vmem` at 40% less DRAM once a pinned host pool (`VMEM_HOST_POOL_MIB`) stopped each evict from pinning new memory (2.201 s before). Without hints `vmem` 11.3 s, `uvm` 3.8 s. Tests regrouped by streams and moves; out of memory now raises `torch.OutOfMemoryError`.
