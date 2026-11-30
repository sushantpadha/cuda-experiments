# libvmem

libvmem lets several processes share one GPU's memory. Each app calls the `libvmem` allocator directly. A small daemon, `vmemd`, decides for every new chunk whether it goes in VRAM or in pinned host memory, which kernels then read over PCIe. Memory that is in use never moves; only the app's explicit `evict` and `prefetch` calls move it. The code is a research prototype.

## Why

Unified Memory (UVM) shares VRAM by faulting pages in and out, so the driver, not the app, decides what lives on the device, for the whole GPU at once. Plain `cudaMalloc` never shares: once VRAM is full, the next allocation fails. We want something in between, where every tenant keeps fast device memory for as long as there is room and spills to host memory instead of failing, and where moves happen only when the app says its data is idle. CUDA's Virtual Memory Management (VMM) API gives us the pieces: a chunk is an address range with a physical handle behind it, and that handle can come from the device or from host memory and be swapped under the same address.

## Core ideas

- **Never move live memory.** Our earlier VMM primitives (`primitives/` in this repository) showed that remapping memory under a running kernel crashes it or loses writes, so live remapping from userspace is impossible. Memory moves only on `evict(p)` and `prefetch(p)`, after a `cuCtxSynchronize`, and the app promises that `p` is idle.
- **Place once, move on request.** A new chunk goes to the device if there is room, otherwise to pinned host memory. Kernels work on host chunks too, only more slowly, so running out of VRAM costs speed instead of failing.
- **One broker for the whole machine.** `vmemd` counts every tenant's device and host bytes against global limits. It answers two questions: where a new chunk goes, and whether a move may happen. It owns no memory, so a crashed tenant only costs it a socket, and a lost broker only sends its clients into local mode until they reconnect.
- **Same allocator, swappable backends.** The `cuda`, `uvm` and `vmem` backends sit behind one interface, so every test and workload runs unchanged on all of them and the baselines are fair.

## What we found so far

These numbers come from an RTX 4050 Laptop (6141 MiB of VRAM, about 5770 MiB usable). The four-process numbers are medians of 5 runs; the single-process numbers come from one run each. The details are in [`tests/RESULTS.md`](tests/RESULTS.md).

- VMM device memory is as fast as `cudaMalloc`: with one process, the sharpen step takes 0.92 s on `vmem` and 1.04 s on `cuda`. Managed memory takes about five times longer for the same work when it fits, because every page faults on its first touch.
- When four processes together need more than the VRAM (the image test), `vmem` with `vmemd` finishes in 3.1 s, `vmem` alone in 4.3 s, `uvm` with prefetch hints in 8.8 s and plain managed memory in 13.0 s. `cudaMalloc` runs out of memory.
- The cost of spilling is pinned host memory, which the OS cannot swap. Alone, `vmem` raises DRAM use by 6917 MiB; the daemon's 3000 MiB host limit holds the rise to 3347 MiB. The evictions it refuses also save copies, which is why the daemon run is the fastest.
- In an earlier single run with swap on, plain managed memory under oversubscription pushed 947 MiB of other programs into swap.
- When GEMM tenants and image tenants share the GPU (the mix test), prefetch hints do not speed up UVM; we have not found out why.
- A CUDA context costs about 90 MiB of VRAM before the first allocation, and 81 MiB per client under MPS, plus 37 MiB once for the MPS server. `vmemd` adds a fixed estimate (`ctx_overhead_mib`) per tenant.

## How it works

Apps include `src/libvmem.cuh` and call it directly. It gets its memory from one backend, which the app picks at `init`: `vmem` (VMM), `uvm`, or `cuda`. On `vmem`, `evict` and `prefetch` move memory between device and host while keeping the same address. When `vmemd` runs, the `vmem` backend asks it where each new chunk goes and whether a move may happen; without it, the backend runs in local mode and places chunks on the device until `cuMemCreate` fails. If the daemon is lost, the backend carries on in local mode until the app calls `reconnect()`, or, with `auto_reconnect` set, until the next `create` or `move` reconnects by itself.

### Layout

```
src/libvmem.cuh     the allocator: pools, synchronization, public API (header only)
src/backend.h       backend interface and shared types (Loc, Status, Link, Chunk)
src/backends/       one header per backend: cuda.h, uvm.h, vmem.h
src/protocol.h      vmemd wire messages, shared by the vmem backend and the daemon
daemon/             vmemd broker: vmemd.cpp, example config vmemd.toml, design in README.md
tests/              test1.cu, test2.cu (first argument = backend: c cuda, u uvm, v vmem, d vmem with vmemd); utils.cuh helpers;
                    workload.cuh (churn, gemm, image: the work of bin/worker)
tests/daemon/       tests driven by Python checkers: state_*, pair_*, worker.cu + workers_check.py (stress and workloads); harness.py shared
tests/data/         small base images (PGM) and make_images.py; the image workload tiles them up to big images
tests/repeat.sh     repeated four-process runs behind tests/RESULTS.md
analysis/           memory traces (CSV) and plots from make trace-all
torch/              torch-vmem, a PyTorch allocator on these backends (own README)
bin/                build output (not tracked)
```

### Requirements

- An NVIDIA GPU whose driver supports VMM on both device and host NUMA memory; the `vmem` backend checks both at `init` and fails otherwise. We use an RTX 4050 Laptop (compute capability 8.9) with driver 580.
- CUDA 13.0 (`nvcc` 13.0.88) and a host compiler with C++20 for `vmemd`.
- Python 3 for the daemon and workload tests; `nvidia-smi` for `scripts/memtrace.py`; `matplotlib` for `scripts/memplot.py`.

### Build and run

Run these from `libvmem/`. Everything builds into `bin/`.

```
make daemon            # build bin/vmemd
make test N=1c         # bin/test1 c; also 1u, 1v, 1d, 2c, 2u, 2v, 2d (d = vmem with vmemd)
make test-unit         # all eight
make test-daemon       # test-state, test-pair, stress, test-workers-gemm, -image and -mix; stops at the first failure
make trace-all         # memory traces of the workload tests on every backend, then plots in analysis/
make clean             # remove bin/
```

`make test-unit`, `make test-state`, `make test-pair` and `make stress` each take a few seconds. The workload tests fill the GPU; the four-process GEMM run alone takes about 21 s. [`tests/README.md`](tests/README.md) describes every test, and [`tests/RESULTS.md`](tests/RESULTS.md) has the measured results. The daemon design is in [`daemon/README.md`](daemon/README.md).

To use libvmem in your own program, add `-Isrc` and link `-lcuda`, as the makefile does:

```
nvcc -std=c++20 -O2 -arch=native -Isrc app.cu -o app -lcuda
bin/vmemd --config daemon/vmemd.toml &     # optional: without it the vmem backend runs in local mode
VMEM_BACKEND=vmem ./app
```

### Configuration

| Name | Where | Meaning |
|---|---|---|
| `VMEM_BACKEND` | environment | `vmem`, `uvm` or `cuda`; overrides `Config::backend` |
| `VMEM_DAEMON` | environment | `vmemd` socket path; overrides `Config::daemon` (default `/tmp/vmemd.sock`) |
| `VMEM_HOST_POOL_MIB` | environment | `vmem` only: MiB of freed pinned host memory to keep for reuse (default 0, off) |
| `ARCH` | make | GPU architecture flag (default `-arch=native`), e.g. `make ARCH=-arch=sm_89` |
| `N`, `ARGS` | make | test number and backend letter for `make test`; extra options for the Python checkers |
| `BACKEND`, `TRACE_ARGS` | make | backend for `make trace-*`; options passed to `scripts/memtrace.py` |

The broker's limits come from its config file; see [`daemon/README.md`](daemon/README.md#configuration).

### API

```
vmem::init({.backend = vmem::Kind::Cuda});   // once per process; VMEM_BACKEND=vmem|uvm|cuda overrides
                                             // .daemon = vmemd socket (default /tmp/vmemd.sock); VMEM_DAEMON overrides
                                             // .name = tenant name in the vmemd log (default: the program name)
                                             // .auto_reconnect = retry vmemd at each create/move while unlinked (default false: call reconnect())
float *p = vmem::alloc<float>(n);            // or vmem::alloc(bytes); nullptr when out of memory
vmem::free(p);                               // just a free: no caching, no hints
vmem::Status s = vmem::evict(p);             // hard hint: p is idle, move it to host now
s = vmem::prefetch(p);                       // hard hint: move it back to the device now
vmem::get().info();                          // backend, daemon link, bytes held, chunk counts
vmem::get().reconnect();                     // vmem: connect to vmemd again and report every live chunk
vmem::get().used();                          // bytes in live chunks (rounded to 2 MiB), every backend
vmem::get().used(vmem::Loc::Host);           // per location; throws Unsupported on uvm, which cannot tell
vmem::shutdown();                            // also runs at exit
```

### Hints

`alloc` and `free` do not take hints. Instead, we add two calls, `evict(p)` and `prefetch(p)`, which move one large allocation right away. `libvmem.cuh` first calls `cuCtxSynchronize`, then asks the backend to `move` the chunk. The address stays the same and the data is kept. By calling a hint, the app promises that `p` is idle. Small objects share chunks with each other, so they never move.

Hints block until the copy is done. We plan to add non-blocking hints. The copy itself can run on its own stream, but swapping the old backing for the new one (`cuMemUnmap` + `cuMemMap`) is a host call that no event or stream can order. The app would therefore have to call `wait(p)` before it touches `p` again.

A hint never fails the program. It returns a `Status`, and for anything other than `Ok` the chunk stays where it was:

| Status | Meaning |
|---|---|
| `Ok` | the chunk is at the target (also when it already was) |
| `NoMemory` | no room at the target |
| `Unsupported` | small object, pointer not from libvmem, or the backend cannot move (`cuda`) |
| `Fatal` | the CUDA context is dead; later `alloc` and `free` throw |

Other errors work as follows. `alloc` returns `nullptr` when the backend runs out of memory. Misuse, such as freeing a foreign pointer or freeing twice, throws `vmem::Error`. A fatal CUDA error (a dead context) also throws, and so does every call after it.

### Pools

The allocator sends each request to one of two pools, depending on its size:

| | SmallPool | LargePool |
|---|---|---|
| Takes | at most 1 MiB | more than 1 MiB |
| Chunks | 2 MiB, shared | one per allocation, rounded up to 2 MiB |
| Inside a chunk | power-of-two objects of one size, at least 512 B | the whole allocation |
| On free | slot reused; empty chunk released | chunk released |
| Moves | never | `evict` and `prefetch` |

We took the thresholds from PyTorch's caching allocator. Unlike PyTorch, our large pool does not cache freed chunks.

### Backends

A backend only sees chunks. It can `create` a chunk of any multiple of its granularity (and decides itself whether it goes on the device or the host), `destroy` it, and `move` it. A move keeps the same address. Backends also implement `open`, `close`, `link`, `reconnect`, and `used`. They never synchronize; the allocator does that for them.

`move` gives the **strong guarantee**: it either finishes, or it fails and leaves the chunk exactly as it was. It reports failure through its `Status` and never throws. The one exception is `Fatal`. On `vmem`, a move copies into new memory first and swaps it in under the chunk's address only after the copy succeeds. If the swap fails, the backend maps the old memory back. If that also fails, `move` returns `Fatal`, the chunk has no memory behind it, and the allocator marks itself dead. A CUDA call that fails for any other reason than running out of memory (the copy, the unmap) also returns `Fatal`, and the allocator treats that as a dead context too.

| Backend | Memory | Moves |
|---|---|---|
| `cuda` | `cudaMalloc`, device only | no |
| `uvm` | `cudaMallocManaged`; `move` is a blocking `cudaMemPrefetchAsync` | yes, but `Ok` means requested, not resident |
| `vmem` | VMM chunks; `vmemd` picks device or pinned host memory, or, in local mode, the device until `cuMemCreate` fails | yes, same address; `vmemd` must grant it |

On `uvm` the driver decides where pages live. `where()` therefore reports the last location we asked for, and `used(Loc)` throws `Unsupported`.

### Rules

- libvmem is single-threaded.
- `libvmem.cuh` calls `cuCtxSynchronize` (on the current context) before every backend `move` and `destroy`, so memory never moves or disappears under a running kernel.
- When the app calls `evict(p)` or `prefetch(p)`, it promises that `p` is idle.

## Open work

- Run the clients under MPS so that their kernels overlap, and find out whether `vmemd` can set MPS limits per client.
- Non-blocking `evict` and `prefetch` (see Hints above).
- Broker policies (quotas, fairness), then per-block content hashing to share identical blocks across processes.
- More than two locations (NUMA nodes, GPUs), per-tenant priority, `cudaMemAdvise` in the `uvm` backend, and address ranges reserved up front.
- A KV-cache-style workload, where requests grow and free their own blocks and idle requests are evicted and later prefetched.
- Not yet measured: the time each broker round trip costs, and how far a real app's context overhead strays from the 100 MiB estimate.
