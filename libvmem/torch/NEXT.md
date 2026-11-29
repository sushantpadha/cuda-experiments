# Next for torch-vmem: safe remap points, then `rebalance` (handoff, 2026-11-29)

This file hands torch-vmem to the next session. Read `CLAUDE.md`, `TRACKER.md` and `libvmem/torch/README.md` first; this file adds only what they don't say. Follow the session-start rule in `CLAUDE.md` (ask which tracker IDs).

## The task

Goal 6 is a chain: 6C, then 6D, then 6E. The smart rule (6F) is parked.

- **6C safe remap points.** An event-based setup where a remap (evict or prefetch) runs only when no queued kernel uses the chunk. Today it is called by hand: `touch` marks a last use, then `evict`/`prefetch` wait for it. The methods are surveyed and ranked (below). Next: the user picks one, then a probe confirms it, then it goes into `alloc.cpp`. Ask before writing probes or code.
- **6D generic `rebalance` call**, on top of 6C. On memory pressure, it moves idle blocks towards a device budget, copying early and swapping on the call. The rule that picks blocks plugs in.
- **6E workload study.** Find out how a few PyTorch workloads use memory, to pick a rule for `rebalance`.

## Why it is hard

- A remap is `cuMemUnmap` plus `cuMemMap`. Both are host calls with no stream argument, so they cannot be queued in stream order. The only stream-ordered map call, `cuMemMapArrayAsync`, is for CUDA arrays, not linear memory.
- Remapping under a running kernel crashes it or loses its writes. We saw this in `primitives/tests/test4.cu`.
- VMM ranges have no fault handler, so a miss cannot be caught and fixed.
- A chunk on host stays mapped, and kernels read it over PCIe (about 13 GB/s against about 187 GB/s on device). So a late or skipped move is slow, never wrong. Only the swap itself needs a safe moment.
- Only the copy needs the last write to be done. Reads during the copy are fine, because the old backing stays mapped until the swap. A write during the copy must cancel the move.

## Methods, ranked

| Rank | Method | Safe point it gives | Host blocks? | Stream stalls? |
|---|---|---|---|---|
| 1 | Two-phase move: the copy stream waits on the block's last-use event and copies; the swap runs at a later call once the copy and the last use are done; a write cancels | GPU finish (events), acted on at a hook | no (swap only, short) | no |
| 2 | Event-polling thread: a worker polls last-use events with `cudaEventQuery` and moves idle blocks; ops on a moving block are held at dispatch | GPU finish | only for an op on a moving block | no |
| 3 | `cuStreamWaitValue32` gate (5Biv): queue a wait on a flag before an op that needs the block; a worker swaps, then sets the flag | stream reaches the gate | no | yes, everything behind the gate |
| 4 | `cuLaunchHostFunc` gate: the host function blocks until a worker has swapped | stream reaches the function | no | yes, and host functions may serialize across streams |
| 5 | PyTorch hooks above the op level (module, optimizer, `saved_tensors_hooks`) | enqueue, coarser | as today | no |
| 6 | Repoint the storage to a new block instead of remapping | stream order | no | no, but the address changes |
| 7 | CUPTI | enqueue, or start and end delivered late | no | no |

Rows 5 to 7: 5 gives better policy inputs, not new safety; 6 gives up the fixed address that VMM was chosen for; 7 suits measurement only. Today's blocking `evict`/`prefetch` is the baseline.

The `cuda.h` comments of CUDA 13.0 state the facts behind rows 3 and 4:
- `cuLaunchHostFunc` blocks work queued after it until the function returns. The function must not call CUDA, so a separate worker has to do the swap.
- The 32-bit stream memory ops are always supported, and their old device attribute is deprecated.
- The header warns that memory-op gates can deadlock. If the copy is queued behind a gate on a shared hardware queue, the copy waits for the gate and the gate waits for the copy. To avoid this, finish the copy before queuing the gate.

**Cheapest check of rank 1.** A C++ probe like `primitives/tests/test4.cu`:
- One stream keeps reading chunk A. Begin a move of A, queue more reads, and swap only when both events are done.
- Variants: a write during the copy must cancel the move; a free during the copy must also be handled.
- Check the data every round and run many trials.
- Then compare host time against today's blocking `evict` from 16 MiB to 1 GiB on an idle GPU.
- Finally, `tests/test_moves.py`, `tests/test_streams.py` and `tests/test_train.py` must still pass with two-phase moves.

## What exists today (all on `main`)

- `alloc.cpp`, three phases (see `README.md`): caching allocator, CUDA event per block for cross-stream reuse, and per-block last-use events from `tv.touch` (`vmem_touch`). The allocator already keeps every block, which is the registry `rebalance` needs.
- Moves block. `evict` and `prefetch` wait on the host for the block's last-use event (`cudaEventSynchronize`), copy on the backend's private non-blocking stream, wait for it, and swap. The GPU keeps running other queued work, but the Python thread stops.
- `tv.touch` runs on the host when the script calls it, so it marks enqueue time, not kernel start or finish.
- The `vmem` backend can keep freed pinned host handles in a pool (`VMEM_HOST_POOL_MIB`, default 0), so an evict skips pinning.
- `bench/` holds the 6B benchmark bigger than VRAM, its run scripts and results (`bench/README.md`). The one that fits in VRAM is not done.
- `make test-torch` runs 6 tests (`tests/`) on `cuda`, `uvm` and `vmem`. All pass. PyTorch does not check the allocator's result for null, so `vmem_alloc` throws `c10::OutOfMemoryError` (the `.so` links `libc10` from the venv). The `vmemd` runs are not done.

## Facts and numbers to reuse

These are this project's preliminary observations from one laptop, not established facts.

- Evicting 1 GiB costs about 210 ms by arithmetic on per-call timings. About 120 ms of that is pinning new host memory (`cuMemCreate` on host, about 115 us/MiB), and about 80 ms is the copy. Prefetching costs about 104 ms. Neither has been timed end to end.
- So a round trip pays only if kernels read the block about 4 times while it sits on device. With the host pool, `vmem` with hints went from 2.201 to 1.981 s per pass in `bench/`, level with `uvm` with hints.
- An op can queue a kernel and then allocate a temporary in the same op, before any touch records an event. Never remap inside `vmem_alloc` without excluding the current op's inputs and the blocks allocated since `before(op)`.
- In 5A we saw occasional 2 ms stalls in `cuMemSetAccess` and `cuMemUnmap` after a large device free.

## Gotchas

- **File modes:** every file in the working tree may show a mode change (100644 to 100755), probably from how the disk is mounted. These are not real changes. Do not commit them: use `git -c core.filemode=false status` and `git -c core.filemode=false add`.
- **venv:** `libvmem/torch/.venv` is not tracked. Recreate it with the commands in `README.md` (PyTorch 2.14.1 for CUDA 13.0, plus `numpy`). The PyTorch source the plan was read from is 2.16 (`f904ab8`); check a PyTorch API against the installed version before relying on it.
- **Timing:** time anything only on an idle GPU. Two sessions timing at once corrupt both.
- **`pkill`:** `pkill -f <pattern>` from a Bash call can kill the shell running it. Kill by pid.
