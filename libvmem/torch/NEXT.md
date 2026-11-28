# Next for torch-vmem: when can the allocator remap? (handoff, 2026-11-28)

This file hands torch-vmem to the next session. Read `CLAUDE.md`, `TRACKER.md` and `libvmem/torch/README.md` first; this file adds only what they don't say. Follow the session-start rule in `CLAUDE.md` (ask which tracker IDs).

## The task

The allocator needs moments when it may remap a chunk (evict or prefetch) without a queued kernel touching it. There are two ways to get them:

- detect implicit events: when PyTorch's kernels are enqueued, start or finish;
- insert explicit events of our own into the stream, at points where the allocator can act.

**Do not pick a method and implement it.** First review the possible methods and present the user with a summary, ordered from most to least promising, with the trade-offs of each. Then ask which one to prototype. Before researching, ask the user (per `CLAUDE.md`), and save the research as a file under `notes/artifacts/`.

This is not in `TRACKER.md` yet. It is closest to 6D (async moves) and 5Biv (`cuStreamWaitValue32` gate). Ask the user whether to add it, and under which ID.

## Why it is hard

- A remap is `cuMemUnmap` plus `cuMemMap`. Both are host calls with no stream argument, so they cannot be queued in stream order.
- `cuLaunchHostFunc` runs a host function when a stream reaches a point, but the function may not call CUDA. It can only wake another thread, and the stream does not wait for that thread.
- Remapping under a running kernel crashes it or loses its writes. We saw this in `primitives/tests/test4.cu`.
- VMM ranges have no fault handler, so a miss cannot be caught and fixed.
- A chunk on host stays mapped, and kernels read it over PCIe (about 13 GB/s against about 187 GB/s on device). So a late or skipped move is slow, never wrong. Only the swap itself needs a safe moment.

## What exists today (all on `main`)

- `alloc.cpp`, three phases (see `README.md`): caching allocator, CUDA event per block for cross-stream reuse, and per-block last-use events from the harness (`vmem_touch`).
- Moves are blocking today. `evict` and `prefetch` wait on the host for the block's last-use event (`cudaEventSynchronize`). They then copy on the backend's private non-blocking stream, wait for that stream, and swap. The GPU keeps running other queued work, but the Python thread stops.
- The `TorchDispatchMode` harness calls `Policy.before(op)` and `Policy.after(op)` on the host around every op. These are the only explicit points today, and they are enqueue-time points, not kernel start or finish.
- Cache fixes (2026-11-28): the cache is capped by `VMEM_CACHE_MIB` (default 512), `tv.trim()` empties it, and a chunk born on host while cached chunks exist triggers a trim and a retry for the device. Tests: `test_cache.py`, `test_spill.py`.
- `make test-torch` runs 6 tests on `cuda`, `uvm` and `vmem`, and all pass. The `vmemd` runs and the 6B benchmarks are not done.

## Methods to review (unordered; add others)

For each method, answer these questions:

- Which event does it give: enqueue, start or finish?
- How large is its latency?
- Does the host block, and does the GPU stream stall?
- Can the remap happen safely at that event?
- Does it work with stock PyTorch, with no fork and no C++ extension? The user rejected a C++ extension on 2026-11-17.
- How much work is it, and how would we test it (a fuzz test like `primitives/tests/test4.cu`)?

The candidates:

1. **Status quo.** Harness `before`/`after` hooks plus last-use events, with the host waiting. It is the baseline the others must beat.
2. **Event polling.** A background thread calls `cudaEventQuery` on last-use events and moves a block once it is idle. While a swap runs, ops that touch the block must be held back at dispatch, because the harness knows them on the host.
3. **Host callbacks.** `cuLaunchHostFunc` gives a stream-ordered "reached here" signal to a worker thread. The stream does not wait for the worker, so on its own this gives notice, not safety.
4. **Stream memory ops as a gate.** `cuStreamWaitValue32` and `cuStreamWriteValue32` (5Biv). Before an op that needs a moving block, queue a wait on a flag. A worker swaps, then writes the flag. Check the device attribute, the latency from flag write to kernel start, behaviour on the legacy default stream PyTorch uses, and deadlock risk if the worker needs a sync.
5. **CUPTI.** The callback API fires on the host at launch, so it is enqueue time again. The activity API gives kernel start and end times, but delivers them later in buffers, so it suits measurement more than control. The project already probed CUPTI (tracker 2B, `notes/eviction-signals.md`).
6. **PyTorch hooks above the op level:**
   - module forward and backward pre/post hooks;
   - optimizer step hooks;
   - `saved_tensors_hooks`, whose pack and unpack are natural evict and prefetch points for activations;
   - autograd graph hooks.
   They are coarser than ops and cheaper per call. C++ `RecordFunction` needs a C++ extension, so it is out unless the user changes the decision.
7. **Two-phase moves.** Copy without blocking on the copy stream, then swap the mapping at a later safe point (a later harness callback, a gate, or a callback). Reads in between hit the old copy. A write in between must cancel the move; the op schema marks writes, so the harness can tell.

Expected output: a table with one row per method and the questions above as columns, an ordered recommendation, and the cheapest experiment that would confirm the top one. Probes or code only with the user's say-so.

## Facts and numbers to reuse

These are this project's preliminary observations from one laptop, not established facts.

- Evicting 1 GiB costs about 210 ms by arithmetic on per-call timings. About 120 ms of that is pinning new host memory (`cuMemCreate` on host, about 115 us/MiB), and about 80 ms is the copy. Prefetching costs about 104 ms. Neither has been timed end to end.
- So a round trip pays only if kernels read the block about 4 times while it sits on device. Reusing host handles instead of releasing them would roughly halve that.
- `cudaEventQuery(ev) == cudaSuccess` shows without blocking that a block's last use has finished.
- An op can queue a kernel and then allocate a temporary in the same op, before the harness's `after` hook records any event. Never remap inside `vmem_alloc` without excluding the current op's inputs and the blocks allocated since `before(op)`.
- In 5A we saw occasional 2 ms stalls in `cuMemSetAccess` and `cuMemUnmap` after a large device free.

## Gotchas

- **File modes:** every file in the working tree currently shows a mode change (100644 to 100755), probably from how the disk is mounted. These are not real changes. Do not commit them: use `git -c core.filemode=false status` and `git -c core.filemode=false add`.
- **venv:** `libvmem/torch/.venv` is not tracked. Recreate it with the commands in `README.md` (PyTorch 2.14.1 for CUDA 13.0, plus `numpy`). The PyTorch source the plan was read from is 2.16 (`f904ab8`); check a PyTorch API against the installed version before relying on it.
- **Timing:** time anything only on an idle GPU. Two sessions timing at once corrupt both.
- **`pkill`:** `pkill -f <pattern>` from a Bash call can kill the shell running it. Kill by pid.
