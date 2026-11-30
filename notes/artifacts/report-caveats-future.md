# Report sections 7 and 8: caveats and future work (sweep, 2026-11-30)

Sweep of whole repo for report 7G (sections 7 next steps, 8 limitations) and 7F. Each item: claim, then source in repo. Report text already covering item marked **[in report]**. Overclaims in report prose that clash with a caveat listed at end.

## A. Caveats (section 8)

### A1. Setup and evidence

- One machine: RTX 4050 Laptop, CC 8.9, 6 GB, PCIe 4.0 x8, CUDA 13.0, driver 580, software-coherent UVM. No datacenter GPU, no hardware-coherent platform (Grace Hopper), no multi-GPU. Source: CLAUDE.md, 05_libvmem setup. **[in report, TODO]**
- libvmem four-process results: one run per config (1Biv). `tests/repeat.sh` written, not yet run (`analysis/repeat/` absent). Times include process start-up. Source: RESULTS.md, 05 TODO. **[in report]**
- torch-vmem bench: 4 runs per config, spread under 2%. Report rules ask rounding to 2-3 significant figures. Source: bench/README.md, report-rules "False precision".
- Bench ran on quiet machine: desktop stopped, swap off, GPU clock locked 1800 MHz (boost reaches 2355). Numbers describe that state, not normal desktop use. Source: results/*/meta.txt, sys.sh.
- Fits-in-VRAM result (0.712 s, all three equal, ~250-290 MiB less VRAM) comes from `results/fits-desktop`: desktop on, clock unlocked, swap on. Quiet rerun (`--tag fits`) planned in `.txt`, not done. Report keeps this only in a comment. Source: fits-desktop/meta.txt, 06 comment.
- Peak DRAM = largest drop in machine-wide `MemAvailable`; VRAM = whole-GPU use. Other programs shift both. Source: RESULTS.md caveats, 06 setup.
- All workloads synthetic, written for project (GEMM, sharpen filter, mix, fp16 matmul chain). No real model, no training benchmark with moves (`test_train.py` checks correctness only). Source: 05, 06, tests/README.
- No profiler (nsys) runs: overlap of copies with compute and GPU idle time inferred from wall time, not observed (5F). Source: pytorch-plan Metrics, tracker 5F.

### A2. Comparisons and baselines

- No side-by-side runs with Nixie, Prism/kvcached, MSched, nvshare, GMLake. Gap table and all contrasts from papers (5E). Source: benchmarks-ideas.md note, tracker 5E.
- Tuned-UVM baseline only partly tuned: `uvm` backend turns hint into blocking `cudaMemPrefetchAsync`, no `cudaMemAdvise` (TODO in `uvm.h:46`). Fair baseline per plan = async prefetch on compute stream + advise. Source: uvm.h, pytorch-plan 6F.
- PyTorch offload baseline = project's own double-buffer copy-stream loop in `infer.py`, not Accelerate/DeepSpeed itself. Source: infer.py docstring.
- Hints placed by hand with same resident/offload split as baseline and known layer order: measures move mechanism, not policy. **[in report]**
- H1 (job that OOMs on vanilla PyTorch runs on torch-vmem) not shown as such: bench compares against offload, not plain PyTorch OOM. README test item open. H2 (smart moves beat vanilla and UVM) and H3 (multi-tenant via vmemd) untested. Source: pytorch-plan Hypotheses, torch/README Testing.
- Related tensor-offload work (vDNN, SwapAdvisor, Capuchin, DeepUM, ZeRO-Offload/Infinity, FlexGen, Accelerate hooks, `save_on_cpu`, torchtune) not yet read (4E). torch-vmem novelty against it unverified. Related work verification 4D open. Source: pytorch-plan "Read before claiming", tracker.

### A3. Unexplained or untested explanations

- Mix workload: UVM hints give no speedup (uvm 11.4 s vs raw 11.3 s). Cause unknown. **[in report]**
- vmemd faster than local in image test attributed to 30 refused evictions saving copies: explanation not tested ("we think"). Source: 05 results.
- Single-process stress: vmemd slower (11.4 s vs 9.6 s local); no hint timing, cause unknown. Broker round-trip cost never measured. Source: RESULTS.md caveats, daemon/README Open points.
- Residual 0.026 s gap vs PyTorch offload attributed to two blocking moves at end of pass while GPU idle; fix (early prefetch) untested. Source: bench/README, HANDOFF.
- uvm-hints holds ~1.7x DRAM of vmem (6.5 vs 3.9 GiB): not checked on machine. Driver source suggests CPU chunks stay allocated after migration to GPU until `cudaFree` (read in source, not run; test 5Cii). Source: HANDOFF, uvm-driver reading.
- ~2 ms stalls in device `cuMemSetAccess`/`cuMemUnmap` after large free; suspected VRAM clearing, unconfirmed. **[in report]**
- vmem-max vs vmem-0 (no hints): +0.47 s, one more layer on host, blamed on 16 MiB ballast from fixed VRAM budget. Source: bench/README.

### A4. Design limits (VMM, userspace)

- Move unit = whole handle, 2 MiB granularity; handle cannot map partially (observed). Large tensors rounded up to 2 MiB; waste unmeasured. Objects <= 1 MiB share chunks, never move. Source: CLAUDE.md [Observed], torch/README Limits.
- No access info: no access bits, no fault handler, no hotness. Placement relies on app/framework hints or nothing. UVM itself orders eviction by allocation/migration time, not access. Source: limitations.md, eviction-signals.md.
- Remap not atomic (unmap then map), no stream-ordered map for linear memory; safe only when no queued kernel uses chunk. Moves block host. Source: 04, NEXT.md.
- Spill target is pinned host memory: OS cannot swap it; host reads ~13 GB/s vs ~187 GB/s device; host create ~115 us/MiB. **[in report, TODO]**
- Wrong hint is slow, not wrong, only while memory stays mapped. Under MPS one client's bad access kills all clients. Source: compute-sharing.md.
- Indirect pointers (pointers stored in GPU memory) escape any launch-argument scan. Source: eviction-signals.md.
- Wins limited to predictable access; unpredictable or sparse access favours UVM's 4-64 KB fault migration. Same PCIe link, so no raw-bandwidth win. Source: limitations.md.

### A5. libvmem and vmemd limits

- Hints by hand; each hint calls `cuCtxSynchronize` (whole process waits) and blocks until copy done. Source: 05, libvmem README Rules.
- libvmem single-threaded. Source: libvmem README Rules.
- vmemd limits are cooperative: tenants create and map own memory; broker only counts. Memory outside libvmem (direct `cudaMalloc`, library workspaces, CUDA context beyond fixed `ctx_overhead_mib` estimate) invisible. Broker trusts `Resync`/`AllocFail` even over limit and never makes a tenant evict (K4). Source: daemon/README K1-K4, Edge cases.
- Context overhead fixed estimate (100 MiB); measured 90 bare, 102 cuBLAS lazy, 306 eager, 81 per MPS client + 37 server. Real app drift unmeasured. Source: tracker Log 2026-10-20.
- Placement rule = first fit (device until VRAM limit, then host, then NoMemory); no per-tenant quotas in use (fields exist, unset), no fairness or priority. Source: vmemd.cpp:211, :51.
- One move in flight per tenant. Source: vmemd.cpp:263.
- Messages without reply ordered per tenant only; another tenant can see stale counts. No protocol version field. Source: daemon/README.
- Limits (5400 MiB VRAM, 3000 MiB DRAM) set by hand per machine. Source: 05.
- No MPS runs: four processes time-slice; G2 "at the same time" untested. **[in report]**
- Local mode (no broker): nothing caps pinned host memory; big spill ends with OOM killer. Source: torch/README Limits.
- `uvm` backend: `Ok` means requested not resident; `where()` reports last request; `used()` unsupported. Source: libvmem README Backends.

### A6. torch-vmem limits

- Memory stats (`memory_allocated()` etc.) fail with pluggable allocator; own `info()` instead. **[in report, TODO]**
- `record_stream` ignored (C++-only hook); cross-stream safety needs `touch` on second stream. **[in report, TODO]**
- Touch placement is correctness-critical: touch before last queued use lets move run under live kernel (illegal address or lost writes). Touch marks enqueue time. Source: torch/README Phase 3.
- Moves block calling thread; bench staggers them. **[in report]**
- Device 0 only, eager only; `torch.compile`/Triton, CUDA graphs, NCCL, extensions with raw pointers untested and their memory never moves. **[in report, TODO]**
- One global mutex (autograd thread allocates too). Source: alloc.cpp, README.
- Small-tensor slabs never destroyed. Source: alloc.cpp:12.
- Cached chunk keeps its location: new tensor can get host chunk from cache (6Bi; current workaround: drop cache and retry on host placement). Source: tracker 6Bi, torch/README Limits.
- Cache cap `VMEM_CACHE_MIB` 512 default, untuned. Source: torch/README.
- Host pool: exact-size match, never shrinks until exit, not counted in `used()`, not reported to vmemd (broker under-counts DRAM with pool on); off by default. Source: vmem.h:6, :376.
- Links `libc10` from installed PyTorch: tied to one PyTorch build (2.14.1 cu130); source read at 2.16 `f904ab8`. Source: NEXT.md Gotchas.
- No torch-vmem runs under vmemd yet. Source: NEXT.md "What exists today".
- Python per-call cost of touch/evict/prefetch not measured. Source: pytorch-plan Risks.

### A7. Bench-specific (torch-vmem, 6B)

- One input size, 4096 tokens, compute-bound regime (18.0 TFLOP/s). Copy-bound side unmeasured. **[in report]**
- One workload shape: inference over identical layers in fixed order, same ops every pass. Source: 06.
- VRAM budget fixed by `cudaMalloc` ballast so every config gets 38 resident layers; artificial split. Source: infer.py docstring.

## B. Future work (section 7)

### B1. torch-vmem chain (goal 6)

- 6Bi: allocator returns idle cached memory to backend before asking for new chunk; drop host retry in `create`; prefer device blocks when taking from cache.
- 6B leftovers: quiet fits-in-VRAM run; token sweep 256-16384 (copy-bound side, planned figure); prefetch of first offloaded layer during resident layers; `expandable_segments` baseline; 2 MiB rounding waste; `VMEM_CACHE_MIB` sweep; all spill cases under vmemd with DRAM limit; 5 runs, median and range; OOM test with full cache; native-OOM-vs-spill demo (H1).
- 6C safe remap points, non-blocking: ranked methods; first two-phase move (copy stream waits last-use event, reads hit old copy, swap at later call, write cancels); fallbacks event-polling thread, `cuStreamWaitValue32` gate, `cuLaunchHostFunc` gate. Check by fuzz probe like `test4.cu`, host time vs blocking evict 16 MiB-1 GiB. Source: NEXT.md.
- 6D generic `rebalance`: under pressure, move idle blocks towards device budget, copy early, swap on call, rule pluggable. Allocator already holds block registry.
- 6E workload study: GPT-2-small-size training, ResNet-50 training, synthetic fp16 decode; footprint over time, movable share (>= 2 MiB), idle gap vs move time, iteration regularity, hook cost; stop rule (module-level only if most bytes small or gaps short).
- 6F smart rule (parked): Belady over previous iteration with break-even filter (move pays at ~4 reads while resident); policy ladder P0-P3 (zero-copy floor, oldest-last-use, farthest-next-use, clean eviction via schema write sets + host pool); include phased workload; baselines same hints on `uvm` (async + advise), `save_on_cpu`, activation checkpointing, hand-written layer-window prefetch.
- Automatic hints: `TorchDispatchMode` + CUDA sanitizer read/write sets per op; `saved_tensors_hooks`; module hooks; C++ `RecordFunction` if Python cost too high.
- 6G reclaim across tenants: `Reclaim(bytes)` broker-to-tenant message answered at next op; rewrite K4; balloon idea (ESX, Prism); scenario bursty inference tenant + training tenant; baselines UVM, `cudaMalloc`, Nixie-like whole-app swap.
- Host pool sized from workload, call to free it, counted by vmemd.
- Coverage: `record_stream` via C++ extension, CUDA graphs, `torch.compile`, NCCL, multi-GPU.

### B2. libvmem and vmemd (parked 1B)

- 1Biv repeat runs (script ready).
- 1Biii MPS for clients; 2C vmemd sets MPS limits (`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` caps VMM device memory only).
- 1Bv non-blocking hints (`evict(p, wait=false)` + `wait(p)`).
- 1Bvi broker policies: per-tenant quotas, fairness, priority; several moves in flight.
- 1Bvii per-block content hashing (~188 GB/s on GPU): clean-chunk elision, cross-process dedup via handle export, copy-before-write (no CoW possible without fault handler).
- 1Bviii: more locations (NUMA nodes, GPUs), per-tenant priority, `cudaMemAdvise` in `uvm` backend, address ranges reserved up front (`reserve_va`).
- Measure broker round-trip cost and real context overhead; protocol version.
- Automatic hints for non-PyTorch programs: CUPTI launch-argument scan; profile-guided hints (Compute Sanitizer/NVBit, one-off); per-tenant "pain" signal from kernel slowdown.
- Workloads: 3A LLM inference / KV-cache style (grow, free, evict idle requests); 3B streaming larger than VRAM; Rodinia (hotspot, SRAD, BFS as UVM-thrash case); control runs that fit.
- Use both PCIe directions at once (Nixie reports UVM half-duplex).

### B3. Measurement and study

- 5B/5C UVM vs. VMM runs. **[in report]**
- 5D UVM driver: access counters, thrashing code, CPU-chunk retention test.
- 5E side-by-side runs: Nixie, nvshare, MSched, kvcached, GMLake; tuned UVM vs. Nixie on 6 GB laptop.
- 5F Nsight Systems profiling (fault tracing overhead up to ~70%, cross-check totals).
- 4A-4E reading: MSched, GMLake, vAttention, vTensor, Concordia; page-fault costs from Soham; verify related work; tensor offload in DNN frameworks.
- Explain open anomalies listed in A3.
- Other hardware: datacenter GPU, larger VRAM, hardware-coherent platform.

## C. Report prose that overclaims against these caveats

- 01 intro: vmemd "smartly decides the placement"; rule is first fit by limits.
- 01 intro: "compare them with the other existing solutions"; only CUDA baselines (`cuda`, `raw`, `uvm`) run.
- 01 intro: torch-vmem "uses this knowledge"; 03 survey: torch-vmem "finds these hints itself". Today hints placed by hand.
- 06 goal 2 claims cross-stream correctness; `record_stream` ignored, relies on touch.
- 06 summary "adds no measurable time" when it fits: from desktop-on unlocked run, one workload.
