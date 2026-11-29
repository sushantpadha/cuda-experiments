# Plan: UVM vs. VMM experiments, then PyTorch

> AI-generated :) plan, 2026-11-03. Tracker 5B, 5C, 6. PyTorch read at `f904ab8` (2.16.0a0), not run. Nothing here measured yet

## Hypotheses (torch-vmem vs. vanilla PyTorch, 2026-11-16)

features, each to be shown against the native caching allocator
- H1 capacity: VRAM + pinned host memory runs jobs that OOM on vanilla
- H2 smart evict/prefetch: op-level hints (each op's tensors known before launch, iterations repeat) beat vanilla, and beat UVM given the same hints
- H3 multi-tenant: `vmemd` coordinating every process beats each acting alone

guarantees, not features (must hold, not claimed as wins)
- wrong guess is slow, never a crash: a host chunk stays mapped, kernels read it over PCIe
- transparent: a tensor keeps its address through a move, model code unchanged
- small overhead when everything fits

6B tests H1 and the guarantees only. 6F tests H2, 6G tests H3

## Why PyTorch

- CUDA never says which memory a kernel touches. so far: hints explicit and blocking, or move the whole app while it is idle (Nixie)
- a PyTorch op does say: every aten op names its tensors, and its schema marks the ones it writes (`Tensor(a!)`). known on the host before any kernel is queued
- so the dispatcher is the fault handler VMM never had: before an op, make its inputs resident (or accept zero-copy); after it, record an event = last use
- host-backed VMM chunk stays mapped, so a wrong guess is slow (zero-copy, ~13 GB/s observed), not a crash. the policy can be approximate
- tensor keeps its address through a move: no `.to()`, no new tensor, autograd, optimizer and CUDA graph pointers stay valid
- multi-tenant: the tenant knows which chunks have no queued kernels, so `vmemd` can take VRAM back from a *running* tenant, per tensor, not the whole app

## What PyTorch offers (read in source)

- `CUDAPluggableAllocator(so, alloc, free)` + `change_current_allocator`: every CUDA storage goes through two C functions, `void *alloc(size, device, stream)` and `void free(ptr, size, device, stream)`. set before the first CUDA allocation. cuBLAS workspace goes through it too. one storage = one call
  - lost: caching, expandable segments, stats (`getDeviceStats` throws, so `memory_allocated()` breaks)
  - `free` comes on the host when the tensor dies, kernels may still use it. stream passed = allocation stream
- `MemPool(allocator, no_split=True)` + `use_mem_pool(pool)`: caching allocator keeps caching, takes segments from us, one tensor per segment. routes the current thread only (backward runs on autograd's device thread, not routed). everything else stays `cudaMalloc`, invisible to `vmemd`
- `TorchDispatchMode` (`torch/utils/_python_dispatch.py`): every aten op with args and outputs, eager mode. `torch/cuda/_sanitizer.py` (CSAN) already turns the schema into per-op read and write sets (`ArgumentHandler`): copy it
- `saved_tensors_hooks(pack, unpack)`: tensors saved for backward. built-in `save_on_cpu` copies to a new pinned tensor at pack and `.to(cuda)` at unpack, no lookahead
- module forward/backward pre/post hooks: layer granularity, cheapest
- C++ `RecordFunction` global callback with inputs and outputs (`aten/src/ATen/record_function.h`), if Python per-op cost is too high
- blind spots: `torch.compile`/Triton kernels skip the dispatcher; CUDA graph replay; extensions with raw pointers; NCCL. their chunks never move

## Choices

- global pluggable allocator, not `MemPool`: one storage = one chunk; `vmemd` sees every byte; PyTorch cannot reuse an evicted block behind our back
- no PyTorch fork, no rebuild. public hooks only. PyTorch source is for reading
- own allocator with a C ABI (`alloc`, `free`, `evict`, `prefetch`, `where` by pointer), one mutex (the autograd thread allocates too)
- moves blocking first (as now), safe non-blocking moves later (6C)

## Allocator versions

new allocator in `libvmem/torch/alloc.cpp`, reuses `src/backends/` and `vmemd` as they are. `src/libvmem.cuh` stays frozen for the 1Biv runs and the report
- v1 (built; v2 replaced its cache): cache per (stream, size), reuse on the same stream only (stream order makes it safe, no sync). small tensors in power-of-two slots of one 2 MiB chunk. out of memory: sync once, drop cached large chunks, retry. one mutex. Python path only (`CUDAPluggableAllocator`)
- v2 (built): CUDA events
  - free records an event on the tensor's stream; reuse on another stream waits for it (`cudaStreamWaitEvent`) or skips not-ready chunks. host never stalls on free
  - destroy and move wait on that chunk's event, not `cuCtxSynchronize`, so later kernels keep running. needed before evict can overlap compute (6C). `vmem` backend's copy sync in `move` must change too
  - `record_stream` (cross-stream use) is ignored on the Python path: torch 2.14 `CUDAPluggableAllocator` has `set_record_stream_fn` in C++ only, unset = no-op. no C++ extension planned; single-stream scripts never call it
- v3 (built): harness for policies. `torchvmem.Harness` (dispatch mode) gives each op's read and write addresses to a `Policy` (`before`, `after`, `on_step`) and calls `vmem_touch`, which records a last-use event per block. allocator keeps per block: last-use event, last op, uses, location. op trace stays in Python (`h.trace`, `h.prev`). no policy yet. details and next steps: `libvmem/torch/README.md`

## UVM vs. VMM experiments (5B, 5C)

one small `.cu` each in `experiments/uvm-vs-vmm/`, 5 runs, median and range. each answers a design question

| ID | Experiment | Question it answers |
|---|---|---|
| 5Bi | kernel reads a buffer k times (k = 1..8, 64 MiB..1 GiB): VMM host chunk (zero-copy), UVM preferred CPU + accessed-by GPU, UVM faults, UVM prefetch, VMM move then read. plus cuBLAS GEMM with A on host, sweep M | when is "leave it on host" fine? break-even k. can decode run on host weights? |
| 5Bii | move cost per size, both ways. VMM split into create, copy, unmap, map, access, release; UVM `cudaMemPrefetchAsync` to GPU and to CPU. host time vs. GPU time. both directions at once | what a hint costs, how much of it blocks the host |
| 5Biii | same moves while an unrelated kernel runs | can moves hide behind compute; kernel slowdown; the ~2 ms set-access stalls |
| 5Biv | `cuStreamWaitValue32` gate: device attribute, host write to kernel start latency, kernel queued behind the gate while its chunk is swapped (fuzz, like `primitives` test 4) | can an async remap be ordered at all (1Bv, 6C) |
| 5Ci | working set 0.5x..2x VRAM: sequential, repeated, random 4 KiB, sparse. UVM plain, UVM advise + prefetch, VMM device first then host, no moves. nsys for bytes migrated | where UVM wins (sparse, unpredictable) and loses (thrash) |
| 5Cii | UVM host memory kept behind GPU pages (CPU-written, prefetched, `MemAvailable`); does prefetch to CPU free VRAM at once (`cudaMemGetInfo`); first-touch cost | host memory accounting, `vmemd` vs. UVM |

output: one "UVM vs. VMM semantics" table (who decides, unit, faults, ordering, move cost, host memory, multi-process, MPS, graphs) for 7B

## PyTorch steps (6)

one change per step, measured against the baselines on the same script before the next

**6B PyTorch on `libvmem`, no hints.** allocator built (v1 to v3 above), benchmarks left. gate: overhead small when it fits (my guess at a bar: 5%)
- backends `cuda`, `uvm`, `vmem`, `vmem` + `vmemd`, same PyTorch script
- fits: time, peak VRAM, waste from 2 MiB rounding vs. native caching allocator
- doesn't fit: native OOMs, `vmem` spills to host (zero-copy), `uvm` faults. first real result

**6C safe remap points.** a remap runs only when no queued kernel uses the chunk. called explicitly (a policy calls `evict`/`prefetch`) or implicitly (the allocator acts at a harness hook)
- ranked: two-phase move first. copy stream waits the block's last-use event, then copies; reads meanwhile hit the old copy; swap at a later hook once copy and last use are done; a write cancels
- fallbacks: event-polling thread, `cuStreamWaitValue32` gate (5Biv), host-function gate
- prototype with a fuzz test like `primitives` test 4

**6D generic `rebalance` call.** one call instead of hand-placed `evict`/`prefetch`
- allocator already keeps every block and its last-use event
- on memory pressure, move idle blocks towards a device budget through 6C. copy early, swap on the call
- the rule that picks blocks plugs in (6E finds one, 6F builds it)

**6E workload study, no allocator change.** gate: op level worth it?
- dispatch mode logs per op: name, storages read and written (pointer, bytes). kernel times from a separate `torch.profiler` run
- 3 workloads that fit the 6 GB laptop, traced on the GPU: GPT-2-small-sized training (`nn.TransformerEncoderLayer` stack, no download), ResNet-50 training, decode on a synthetic fp16 transformer (fewer layers for the trace; pattern repeats per layer)
- out: footprint over time; share of bytes in storages >= 2 MiB (movable); per-storage idle gap vs. move time (2 x size / 13 GB/s); same op order every iteration?; hook cost per op
- stop if most bytes are small or gaps shorter than moves: then module level only
- out: a rule for `rebalance` (6D)

**6F smart rebalance rule (parked).** gate: does VMM beat UVM given the same hints?
- rule from the 6E study, run through `rebalance` (iterations repeat): after an op, evict storages whose next use is far; at op i, prefetch storages op i+d needs. Belady over last iteration. activations keyed by (op index, output index)
- training activations > VRAM: vs. `save_on_cpu`, vs. activation checkpointing
- inference weights > VRAM: vs. hand-written `.to()` layer-window prefetch on a side stream
- same hooks on `uvm` with `cudaMemPrefetchAsync` on the compute stream (non-blocking, fair). the key baseline
- if UVM + hints matches VMM, single-tenant speed is not the contribution: say so, go to 6G

**6G multi-tenant reclaim through `vmemd`**
- new message, broker to tenant: `Reclaim(bytes)`. tenant answers at its next op (dispatch hook = safe point), evicts idle chunks (last use done, next use far)
- breaks broker rule K4 (never makes a tenant evict): rewrite it
- scenario: inference tenant idle with bursts + training tenant that wants more VRAM, two processes; MPS later (1Biii)
- vs. UVM for both, `cudaMalloc` (training sized down or OOM), whole-app swap on idle (Nixie-like: evict everything)

## Metrics

iteration time or tokens/s; peak VRAM, peak pinned DRAM, swap; bytes moved each way; host time blocked in moves; hook cost per op; GPU idle time (nsys). 5 runs, median and range

## Risks

- Python hook costs tens of µs per op; small-kernel models drown in it. fix: C++ `RecordFunction`, or hook only ops that touch movable storages
- 2 MiB rounding per large tensor; activations churn, so the cache must work
- eager only. `torch.compile`, CUDA graph and NCCL memory stays put
- blocking moves: host waits last use, GPU queue drains, bubbles. 6C fixes it
- pinned host memory cannot swap; `vmemd` host limit already caps it
- UVM + hints may simply win single-tenant (6F gate)

## Read before claiming anything (4E, unverified)

DeepUM (UVM + prefetch for DNN training), vDNN, SwapAdvisor, Capuchin (tensor swap in training), ZeRO-Offload and ZeRO-Infinity, FlexGen, Hugging Face `accelerate` offload hooks, torchtune activation offloading; MSched (4A), kvcached (Prism)
