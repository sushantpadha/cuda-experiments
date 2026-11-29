# Safe remap points for torch-vmem (6C)

2026-11-28. Survey of ways the allocator learns when a chunk may be swapped (evict or prefetch) with no queued kernel touching it. Brief: `libvmem/torch/NEXT.md`.

Tags: **[hdr]** doc comment in `cuda.h`, CUDA 13.0.96 (docs.nvidia.com unreachable from the session, header text is the same source); **[obs]** this project's earlier runs; **[code]** read in `libvmem/torch/` or `libvmem/src/backends/`; **[inf]** inferred, not run; **[unv]** PyTorch API known from older versions, not checked on 2.14.1 (no torch install reachable).

## Safety rule

- Swap = `cuMemUnmap` + `cuMemMap` + `cuMemSetAccess` on host. No stream argument. Returns when done (`\note_sync`). **[hdr]**
- VMM calls do not wait for kernels: 64 MiB remap took 16 ms beside a running 450 ms kernel; unmap under a reader crashes it. **[obs]**
- So swap is safe iff every kernel that may touch the chunk has finished and none is queued (or able to start) before the new mapping is in place.
- Copy is the costly part. Copy only needs: last *write* finished before copy starts, and no write between copy start and swap. Reads in between are fine: old backing stays mapped and valid until swap. **[inf]**
- Host chunk stays mapped, readable over PCIe. Late swap = slow, never wrong. **[obs]**
- Only stream-ordered map API is `cuMemMapArrayAsync`, for CUDA arrays (sparse/tiled), not linear memory. Not usable. **[hdr]**

## Facts from cuda.h (CUDA 13.0.96)

- `cuLaunchHostFunc`: "will be called after currently enqueued work and will block work added after it." So the stream *does* wait for the function to return (NEXT.md says it does not: wrong). Rules: "must not make any CUDA API calls"; "must not perform any synchronization that may depend on outstanding CUDA work not mandated to run earlier"; "Host functions without a mandated order (such as in independent streams) execute in undefined order and may be serialized." Not called on context error. **[hdr]**
- So a host func that blocks on a condvar until a worker thread finishes unmap/map is a real gate. Legal only if the worker's calls do not depend on outstanding CUDA work. Swap-only (no copy) worker fits the letter; whether the driver's callback thread holds a lock that `cuMemMap` needs is unknown. **[inf]**
- Stream memops: `cuStreamWaitValue32` blocks work ordered after it until `(int32_t)(*addr - value) >= 0` (default) or other flag condition. Address must be a device pointer; host-registered memory via `cuMemHostGetDevicePointer`; no managed memory. **[hdr]**
- Support attribute `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1` is "Deprecated ... cuStreamBatchMemOp and related APIs are supported". Only NOR wait, 64-bit ops and `CU_STREAM_WAIT_VALUE_FLUSH` still have attributes. So 32-bit wait/write = always on in 13.0. **[hdr]** Probe anyway.
- Memop warning: "Improper use of these APIs may deadlock the application. Synchronization ordering established through these APIs is not visible to CUDA. CUDA tasks that are (even indirectly) ordered by these APIs should also have that order expressed with CUDA-visible dependencies such as events." **[hdr]**
- Deadlock path **[inf]**: streams share hardware queues (`CUDA_DEVICE_MAX_CONNECTIONS`, default 8). If the swap copy is queued on the backend copy stream after a gate on the compute stream, and both streams land on one queue, the copy waits behind the gate, the gate waits for the copy. Fix: finish the copy before queuing the gate, so the gate waits only on host-side work (unmap/map, host store to flag).

## Today (status quo) **[code]**

- Harness hooks `before(op)` / `after(op)`: host, enqueue time. `vmem_touch` records one last-use event per block after op is queued.
- `move()`: holds `mu`, `cudaEventSynchronize(last_use)`, backend `swap`: `cuMemCreate` target, scratch map, copy on own non-blocking stream, `cuStreamSynchronize`, unmap, map, release. Python thread blocked for all of it. GPU keeps running earlier queued work.
- Cost per GiB **[obs, arithmetic]**: evict about 210 ms (120 ms host pinning in `cuMemCreate`, 80 ms copy), prefetch about 104 ms.

## Methods

| # | Method | Event | Latency | Host blocks? | Stream stalls? | Safe at event? | Stock PyTorch? | Work, test |
|---|---|---|---|---|---|---|---|---|
| 1 | Status quo: hooks + host waits last-use event | enqueue (hook), finish (event) | wait = GPU lag + full move | yes, whole move | no | yes | yes | done |
| 2 | Event polling worker thread | finish (`cudaEventQuery` / blocking-sync event on worker) | poll period | only if an op touches a moving block (dispatch hold) | no | yes, if harness holds dispatch of ops on the block | yes | medium-high: worker + locks around backend and `mu`, cancel on free; fuzz |
| 3 | Host func gate (`cuLaunchHostFunc` waits on worker) | stream reaches point (≈ start of next op) | driver callback thread wake-up, unmeasured | no | yes, that stream until worker done; host funcs may serialize across streams | yes if worker does only unmap/map | yes (our .so calls it) | medium; legality grey (rule on syncs); fuzz + deadlock test |
| 4 | Memop gate (`cuStreamWaitValue32` + host store / `cuStreamWriteValue32`) | stream reaches point; GPU front-end polls flag | unmeasured (5Biv); likely µs | no | yes, gated stream; PyTorch eager = one stream, so everything after waits | yes if copy finished before gate | yes (our .so calls it; works on legacy stream 0 per API, unverified) | medium; deadlock risk above; watchdog needed (worker death = hung stream); fuzz like test4 |
| 5 | CUPTI | callback API: enqueue; activity API: start/end, delivered late in buffers | ms, batched | no | no | no (too late to control) | yes (injection) | high; measurement only |
| 6 | PyTorch hooks above op: module fwd/bwd pre/post (global `register_module_forward_pre_hook` etc.), optimizer `register_step_pre_hook`/`post`, `saved_tensors_hooks` pack/unpack, `register_multi_grad_hook` **[unv]** | enqueue, coarser | per module, not per op | same as status quo | no | only with events (same as 1) | yes | low; gives *policy* points (which tensors survive fwd→bwd, layer windows), not new safety |
| 7 | Two-phase move: begin = target handle + stream-ordered copy (copy stream `cudaStreamWaitEvent` on last-use, memcpy, record copy-done event); commit = swap at a later hook once copy-done and last-touch events both query done | finish (events), acted on at enqueue hooks | ≤ one op of dispatch after GPU passes last use | no (commit = unmap+map+access, short; 2 ms spikes seen in 5A) | no | yes: commit only when all seen users done; write during copy cancels | yes | medium: split backend move into begin/commit/cancel, state per block, poll in hooks, cancel on write/free; fuzz + timing |
| 8 | Repoint storage instead of remap: copy into a new block stream-ordered, then point the StorageImpl at it (`UntypedStorage.resize_`-style, as FSDP frees params) | enqueue; stream order does the rest | none | no | no | yes by construction: old VA freed through event cache | maybe; Python path to swap a storage's pointer in place unverified **[unv]** | medium; breaks fixed-VA (address-keyed `h.prev`, CUDA graphs), double copy if only resize exists |

## Ranking (most to least promising)

1. **#7 two-phase, commit at hooks.** No GPU gate, no deadlock surface, no extra thread for the swap, host never waits in the common case. Reads during the move hit the old backing: correct. Only writes need care (op schema marks them; harness knows on host). Commit runs on the Python thread inside a hook, so `mu` and the backend stay single-threaded. Weak spots: `cuMemCreate` pinning (120 ms/GiB) still on the Python thread at begin (fix: host-handle pool or create on a side thread, no allocator state); VRAM freed only at commit (bounded by GPU lag); commit cost spikes.
2. **#2 worker thread.** Same safety. Adds: commit while Python thread is blocked elsewhere; hides pinning. Costs: locking across alloc.cpp and backend, dispatch hold. Use later only for handle creation, on top of #7.
3. **#4 memop gate.** Needed only for an op that must see the block on device (or writes it) before the move is done, without the host waiting. On one stream it stalls everything behind it, so gain over a host wait = only "host may keep queuing". Probe 5Biv first.
4. **#3 host func gate.** Like #4, higher latency, grey legality, serialization. Fallback if memops misbehave.
5. **#6 coarse hooks.** Complement, not alternative: cheaper decision points and better policy inputs. Pairs with any of the above.
6. **#8 repoint.** Elegant safety, but gives up fixed VA, the reason VMM was chosen. Keep as a note.
7. **#5 CUPTI.** Measurement (5F), not control.
- #1 stays the baseline.

## Cheapest confirming experiment for #7

- Probe (C++/CUDA, like `primitives/tests/test4.cu`): one stream runs `bump` passes over chunk A (and B untouched). Begin move of A (copy waits on last-touch event). Loop: queue more reads of A, poll; commit only when copy-done and last-touch events are done. Variants: write to A during copy must cancel; free during copy. Check data each round, count crashes. Many trials (one per process).
- Timing: host time in begin and in commit vs. today's blocking `evict`, same sizes (16 MiB to 1 GiB), idle GPU.
- Then in torch-vmem: `test_harness.py` worst-case policy with two-phase moves must still match the CPU loss.
- Needs the user's GPU (cloud session has none).
