# VMMRemapShared

Two prototypes on the CUDA VMM driver API:

1. A remap primitive (`remap_backing`, called `cudaremap` below) that moves a virtual range's physical backing between GPU VRAM and host DRAM (`HOST_NUMA`) without changing the virtual address. Contents are preserved. Plain VMM has no such call.
2. A multi-process allocator. One owner process holds a shared VMM segment. Other processes attach, map the same physical memory at their own virtual base, and allocate from a shared offset-based bump allocator. The owner can remap a chunk while tenants are attached, through a revoke/remap handshake.

`remap()` is written so it can be dropped into `../VMMVector/`. Notes on how PyTorch drives the same APIs are in [`../pytorch-vmm-study/README.md`](../pytorch-vmm-study/README.md).

## Files

| File | What |
|---|---|
| `remap.cuh` | `remap_backing(va, size, handle&, to_host, acc, handle_types)`, the primitive, and a `remap_granularity()` helper |
| `vmm_remap.cuh` | `VMMRemapVector<T>`: the growable vector from `../VMMVector/vmm_vector.cuh` plus `remap(chunk_idx, to_host)` |
| `remap_test.cu` | demo 1, one process: fill on device, remap all chunks to host, verify address and contents, remap back, run a kernel, verify |
| `ipc_common.h` | `SharedState` (shm layout, process-shared mutex, bump allocator, chunk-location table), `SCM_RIGHTS` fd send/recv, the wire `Msg` |
| `owner.cu` | demo 2 owner: creates chunks, serves fds, coordinates growth and remap |
| `subscriber.cu` | demo 2 tenant: imports chunks at its own base, bump-allocates, answers the remap handshake, verifies |
| `common.cuh` | `CU_CHECK`, `CUDA_CHECK`, `DPRINT` |
| `run.sh` | builds, runs both demos, writes `example_output.txt` |
| `example_output.txt` | a captured passing run (RTX 4050 Laptop, CUDA 13.0) |

## Build and run

You need `nvcc` (tested with CUDA 13.0), `-lcuda -lpthread -lrt`, and a GPU with `HOST_NUMA` support. The NUMA node id and device id are hard-coded to 0, which matches this machine; change `location.id` in the sources for other setups.

```
make                    # remap_test, owner, subscriber; make -B debug for -g -G -DDEBUG
./run.sh                # both demos -> example_output.txt
./remap_test [n_elems] [chunk_MB]
./owner [n_subscribers] [n_chunks] [chunk_MB]   # then one ./subscriber <label> per subscriber
```

`run.sh` runs `./remap_test 1048576 2`, then `./owner 2 4 2` with subscribers `A` and `B`.

## How the remap works

`remap_backing(va, size, h, to_host, acc, handle_types)` does four steps:

1. `cuMemCreate` a new handle at the target location (`HOST_NUMA` or `DEVICE`).
2. `cuMemAddressReserve` a scratch VA, `cuMemMap` the new handle there, `cuMemSetAccess`, then `cuMemcpyDtoD` the live bytes from `va` to the scratch range and `cuCtxSynchronize`. A device access descriptor reaches host memory over the bus.
3. `cuMemUnmap(va)` and `cuMemRelease(old handle)`, then `cuMemMap(va, new handle)` and `cuMemSetAccess`. The virtual address is now backed by the new location.
4. `cuMemUnmap` and `cuMemAddressFree` the scratch VA. The new handle stays mapped at `va`.

On this machine a remap of 4 MB (2 chunks) took about 1.3 ms device to host and 0.8 ms host to device, mostly the staged copy.

### Multi-process remap

A tenant that maps the same physical handle keeps the old backing alive and would see stale device memory after a migration. The owner therefore runs a handshake:

```
owner: broadcast MSG_REVOKE{chunk}          tenants: cuMemUnmap + cuMemRelease that chunk, ack
owner: remap_backing(owner_va, ...)          (only the owner maps the chunk now, so the copy is clean)
owner: cuMemExportToShareableHandle(new)
owner: broadcast MSG_REMAP{chunk} + new fd   tenants: cuMemImportFromShareableHandle + cuMemMap
                                                      at the same slot, cuMemSetAccess, ack
owner: proceed
```

Tenant VAs never move; only that chunk's backing does, and other chunks are untouched. The remap is visible to tenants: each gets a revoke message, and its mapping of that chunk is gone until the remap message arrives.

## Shared state

Shared state is one `SharedState` struct in POSIX shared memory (`shm_open` + `mmap`):

- a `pthread_mutex_t` with `PTHREAD_PROCESS_SHARED`, initialized by the owner;
- a bump offset and a fixed `allocs[]` table. Allocations are byte offsets into the segment, valid in every process whatever its virtual base;
- `chunk_on_host[]`, the location of each chunk, for observability.

The owner is the only writer of segment geometry (`chunk_count`, `total_bytes`). Tenants only bump-allocate under the lock.

## Status

These work: the primitive and its round trip, cross-process mapping at distinct bases, segment growth streamed to tenants, live device-to-host remap of a chunk with tenants attached, and data checked from 3 address spaces.

These are stubbed:

- The bump allocator never frees; anything long-lived needs a free list.
- One global lock covers `SharedState`.
- The `MAX_CHUNKS` and `MAX_ALLOCS` tables are fixed-size.
- The wire protocol is a fixed-size `Msg` with strict request/ack alternation and no framing.
- There is no crash recovery. An owner or tenant crash leaves the shm lock and the segment in an undefined state. This needs robust mutexes (`pthread_mutexattr_setrobust`) and an owner liveness check.
- The remap handshake waits for every tenant to ack, so a slow or dead tenant stalls it. This needs a timeout and an eviction path.

## Open questions

- The owner is a single point of failure. Geometry and the lock could move into a small daemon or the driver, or ownership could become transferable.
- Who decides that a chunk should be evicted, and on what signal (pressure, idle time, an explicit tenant hint)?
- Could a per-tenant fault handler hide the revoke window (`cuMemSetAccess` with `PROT_NONE` and a handler that blocks until the chunk is mapped again) instead of an explicit callback?

## References

- CUDA Driver API, Virtual Memory Management: <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html>
- CUDA Programming Guide, Extended GPU Memory (EGM): <https://docs.nvidia.com/cuda/cuda-c-programming-guide/egm.html>
- NVIDIA blog, Introducing Low-Level GPU Virtual Memory Management: <https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/>
