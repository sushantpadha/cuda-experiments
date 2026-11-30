# torch-vmem

torch-vmem makes `libvmem` the CUDA allocator of an unmodified PyTorch program. It plugs in through PyTorch's `CUDAPluggableAllocator`, so neither PyTorch nor the model code changes. On top of allocation it adds three calls, `touch`, `evict` and `prefetch`, that move a tensor's memory between VRAM and pinned host memory at points the script chooses. A tensor keeps its address through a move, and a tensor on host stays usable: kernels read it over PCIe, slower but correct.

PyTorch suits this because it knows, on the host and before each op is queued, which tensors the op reads and writes. A general CUDA program never says. We want to test three things against plain PyTorch:

- VRAM plus host memory lets a job run that would otherwise run out of memory.
- Evicting after last use and prefetching before next use makes it faster, also faster than UVM given the same hints.
- With several processes, `vmemd` coordinating all of them beats each acting alone.

So far only the first is measured, on one benchmark (`bench/README.md`). No automatic policy exists yet: moves happen only where the script calls them. The plan and hypotheses are in [`notes/pytorch-plan.md`](../../notes/pytorch-plan.md).

## Setup

You need an NVIDIA GPU, CUDA 13.0 (`nvcc` on `PATH`), Python 3.12 and [uv](https://docs.astral.sh/uv/). We tested on an RTX 4050 Laptop (6 GB), driver 580, Ubuntu 24.04. PyTorch 2.14.0 built for CUDA 13.0 goes into an untracked venv at `libvmem/torch/.venv`, which the makefile and the scripts expect:

```
cd libvmem
uv venv torch/.venv --python 3.12
uv pip install --python torch/.venv/bin/python torch==2.14.0 numpy --index-url https://download.pytorch.org/whl/cu130
```

`torch` is the only package the code imports. `numpy` only silences PyTorch's warning when it is missing. To use another Python with PyTorch, pass `PY=/path/to/python` to `make`.

## Build and test

```
cd libvmem
make torch          # builds bin/libtorchvmem.so from torch/alloc.cpp
make test-torch     # 6 tests on the cuda, uvm and vmem backends, about a minute
```

The `.so` links `libc10` from the venv's PyTorch (with an rpath to it), so rebuild it after you change the PyTorch version. Running the tests is described in `tests/README.md`.

## Use it in a program

Call `install()` before the first CUDA tensor exists:

```python
import sys
sys.path.insert(0, "libvmem/torch")     # where torchvmem.py lives
import torchvmem as tv

tv.install()                            # loads ../bin/libtorchvmem.so next to torchvmem.py
model = MyModel().cuda()                # every CUDA tensor now comes from libvmem
```

`install(so)` takes another path to the `.so`. It runs two things: PyTorch's `change_current_allocator(CUDAPluggableAllocator(so, "vmem_alloc", "vmem_free"))`, and a `ctypes` load of the same `.so` for the extra calls. You can make the PyTorch call yourself, but then `touch`, `evict` and the rest are not bound.

To move memory by hand, touch the tensors after their last queued use, then evict them, and prefetch them before the next use:

```python
y = model_a(x)
tv.touch(*model_a.parameters())                 # A's last use is queued
for p in model_a.parameters(): tv.evict(p)      # waits up to the touch, then moves
z = model_b(y)                                  # B runs while A sits on host
for p in model_a.parameters(): tv.prefetch(p)   # bring A back before its next use
```

Call `touch` after the last op that uses the tensors is queued. A touch placed too early lets the move run under a kernel that still uses the block. Without any touch, a move waits for the whole GPU, which is safe but slower.

## Python API

All calls are in `torchvmem.py`. `p` is a tensor or an address inside one.

| Call | What it does |
|---|---|
| `install(so=SO)` | Makes the `.so` PyTorch's CUDA allocator and binds the calls below. Must run before the first CUDA allocation. |
| `touch(*ps)` | Records each block's event on the current stream: "last used here". If the block already had an event, the stream first waits for it, so a touch on a second stream covers both. |
| `evict(p)` | Waits on the host for the block's event (or the whole GPU if never touched), moves the chunk to pinned host memory, returns when done. |
| `prefetch(p)` | The same, back to the device. |
| `trim()` | Destroys all cached large chunks, after their last queued work finishes. |
| `info()` | Bytes as a dict: `live` tensors, `cached`, backend memory on `device` and on `host` (-1 if the backend cannot tell). |
| `block(p)` | The block holding `p`: `base`, `size`, `loc` (`"device"` or `"host"`), `last_op` (last touch id), `uses` (touch count). `None` if the block is not ours. |

`evict` and `prefetch` return `tv.OK` (0), `tv.NO_MEMORY` (1: no room, or `vmemd` refused), `tv.UNSUPPORTED` (2: a small tensor, an unknown address, or the `cuda` backend) or `tv.FATAL` (4).

## Environment variables

The allocator reads these at the first CUDA allocation, so set them before it.

| Variable | Default | Meaning |
|---|---|---|
| `VMEM_BACKEND` | `vmem` | `vmem`, `uvm` or `cuda` (table below). |
| `VMEM_CACHE_MIB` | 512 | Most large-block bytes the cache keeps. Above it, a free destroys idle cached blocks. |
| `VMEM_HOST_POOL_MIB` | 0 (off) | `vmem` only: keep this much freed pinned host memory for reuse, so an evict does not pin new memory each time. |
| `VMEM_DAEMON` | `/tmp/vmemd.sock` | `vmemd` socket. With no broker running, `vmem` works alone in local mode. |

| `VMEM_BACKEND` | Memory | Moves |
|---|---|---|
| `cuda` | `cudaMalloc` | none |
| `uvm` | `cudaMallocManaged` | `cudaMemPrefetchAsync`; the driver also moves pages on faults |
| `vmem` | VMM chunks in VRAM or pinned host memory, placed by `vmemd` if one runs | backing swap under the same address; a host chunk stays mapped |

To run under the broker, build and start it first (`make daemon`, then `bin/vmemd --config daemon/vmemd.toml`). See `../daemon/README.md`.

## How the allocator works

The allocator (`alloc.cpp`) reuses the `libvmem` backends in `../src/backends/` as they are. It does not use `../src/libvmem.cuh`, which has no caching and no notion of streams.

- A tensor larger than 1 MiB gets its own backend chunk, rounded up to 2 MiB. Only these chunks can move.
- A tensor of 1 MiB or less gets a power-of-two slot in a shared 2 MiB chunk. Slots never move, and their chunks are never destroyed.
- A freed block goes to a cache, and the next tensor of that size reuses it. Without the cache, every tensor would cost a `cuMemCreate` call (0.2 to 0.6 ms).
- When the backend runs out of memory, the allocator destroys the cached large chunks and tries once more. If that fails, it throws `c10::OutOfMemoryError`, which Python sees as `torch.OutOfMemoryError`. PyTorch does not check the returned pointer for null, which is why the `.so` links `libc10`.
- The `vmem` backend does not fail when VRAM is full; it places the chunk on host. So when a new chunk lands on host while the cache holds chunks, the allocator drops the cache and tries again for the device.
- One mutex guards all state, because the autograd thread allocates too.

PyTorch frees a tensor on the host as soon as its last reference dies, while kernels that use it may still be queued. Each block therefore has one CUDA event and a flag, `recorded`, that says the event covers all work queued on the block.

- A free records the event on the tensor's stream, after waiting for any earlier recorded event, so the event covers every stream that touched the block.
- Reuse from the cache makes the new tensor's stream wait for the event on the GPU (`cudaStreamWaitEvent`). The host never blocks. After reuse the block is no longer `recorded`.
- A move or a destroy waits on the host for that block's event only, or for the whole device if the block is not `recorded`.
- The `vmem` and `uvm` backends copy on their own non-blocking stream, so a move does not wait for unrelated work on PyTorch's default stream.

## Benchmark

`bench/` runs inference on an 8 GiB model on the 6 GB GPU and compares torch-vmem with PyTorch's own offload and with UVM. How to run it and the measured results are in `bench/README.md`.

## Files

| File | What it is |
|---|---|
| `alloc.cpp` | The allocator, built into `../bin/libtorchvmem.so` |
| `torchvmem.py` | `install`, `touch`, `evict`, `prefetch`, `trim`, `info`, `block` |
| `tests/` | One script per behaviour; see `tests/README.md` |
| `bench/` | Inference on a model larger than VRAM, run scripts and results; see `bench/README.md` |

## Limitations

- Only device 0 and eager mode. `torch.compile`, CUDA graphs and NCCL are untested.
- `tensor.record_stream()` is ignored, because PyTorch exposes that hook only in C++ and we chose not to build a C++ extension. A `touch` on the second stream covers the case.
- A move is only as safe as its touch: touch after the last queued use, or not at all.
- Small tensors never move, and their chunks are never freed.
- A cached chunk keeps its location, so a new tensor can get a host chunk from the cache and stay on host.
- In local mode (no `vmemd`) nothing caps pinned host memory. A model much larger than VRAM spills until the OOM killer stops it. Run anything that spills under `vmemd` with `dram_limit_mib` set in its config.
- `torch.cuda.memory_allocated()` and the other memory stats fail with a pluggable allocator. Use `tv.info()` or `scripts/memtrace.py`.
- Every large tensor is rounded up to 2 MiB.

## Not done yet

- Moves that run only once no queued kernel uses the block, so a script does not need exact touch points. The first idea is a two-phase move that copies without blocking and swaps the backing at a later call.
- A `rebalance` call that, on memory pressure, moves idle blocks towards a device budget, with a pluggable rule for picking blocks. Then a smarter rule, and the same hints on the `uvm` backend as a baseline.
- Preferring device blocks when a new tensor takes a block from the cache.
- Running the tests under `vmemd`, including a refused move, and an out-of-memory test with a full cache.
- More benchmarks: a token-count sweep that reaches the copy-bound side, runs under `vmemd` with a DRAM limit, and a comparison with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
