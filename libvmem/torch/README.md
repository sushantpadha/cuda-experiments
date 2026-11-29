# torch-vmem

torch-vmem makes `libvmem` the CUDA allocator of an unmodified PyTorch program. This README tells how it was built, in three phases. Each phase solves one problem, adds one piece of code, and has one test that proves it works. Read them in order; each builds on the last.

The plan, the hypotheses and the design choices are in [`notes/pytorch-plan.md`](../../notes/pytorch-plan.md). Tracker items: 6B (allocator), 6C (safe remap points), 6D (`rebalance` call), 6E (workload study).

## Why we are doing this

`libvmem` showed that VMM chunks can live in VRAM or in pinned host memory, and that a chunk on host stays usable: kernels read it over PCIe, slower but correct. What `libvmem` could not know is which memory a kernel will touch next. A general CUDA program never says.

PyTorch does say. Before each op runs, PyTorch knows on the host which tensors the op reads and writes. So if PyTorch allocates from `libvmem`, we can move tensors to host after their last use and back before their next one. That gives us three things to test against plain PyTorch:

- H1: VRAM plus host memory lets a job run that would otherwise run out of memory.
- H2: smart evict and prefetch makes it faster, including faster than UVM given the same hints.
- H3: with several processes, `vmemd` coordinating all of them beats each acting alone.

We built the machinery in three phases. None of them contains a real policy yet. Next come safe remap points and a generic `rebalance` call (see Next steps).

## Setup

You need the venv with PyTorch 2.14 built for CUDA 13.0 in `torch/.venv`:

```
cd libvmem
uv venv torch/.venv --python 3.12
uv pip install --python torch/.venv/bin/python torch numpy --index-url https://download.pytorch.org/whl/cu130
make torch          # builds bin/libtorchvmem.so from torch/alloc.cpp
make test-torch     # 6 tests x 3 backends (tests/), about a minute
```

`VMEM_BACKEND=vmem|uvm|cuda` picks the backend (default `vmem`). `VMEM_DAEMON` sets the `vmemd` socket (default `/tmp/vmemd.sock`). With no broker running, `vmem` works alone in local mode. `VMEM_HOST_POOL_MIB` (default 0, off) lets the `vmem` backend keep that much released pinned host memory for reuse, so an evict does not pin new memory each time.

## Phase 1: PyTorch runs on libvmem

**Problem.** PyTorch must allocate every CUDA tensor from `libvmem`, without changes to PyTorch or to the model code.

**What we added.** PyTorch lets you swap its allocator for two C functions through `CUDAPluggableAllocator`. We wrote them in `alloc.cpp` and load them in `torchvmem.install()`:

```python
import torchvmem as tv
tv.install()                 # before the first CUDA tensor
model = MyModel().cuda()     # every CUDA tensor now comes from libvmem
```

`install()` is two PyTorch calls. To load the `.so` by hand (for example to pass your own path), do the same:

```python
import torch
so = "libvmem/bin/libtorchvmem.so"   # built by `make torch`
torch.cuda.memory.change_current_allocator(
    torch.cuda.memory.CUDAPluggableAllocator(so, "vmem_alloc", "vmem_free"))
```

This must run before the first CUDA allocation. The `tv.touch`, `tv.evict` and `tv.prefetch` calls still need `install()`, since it also binds the extra C functions.

The allocator reuses the `libvmem` backends (`../src/backends/`) as they are, but not the older `../src/libvmem.cuh`. That one has no caching and no idea of streams.

- A tensor larger than 1 MiB gets its own backend chunk, rounded up to 2 MiB. Only these chunks can move later.
- A tensor of 1 MiB or less gets a power-of-two slot inside a shared 2 MiB chunk. Slots never move.
- Free puts the block in a cache, and the next tensor of that size reuses it. Without the cache, every tensor would cost a `cuMemCreate` call (0.2 to 0.6 ms).
- The cache keeps at most `VMEM_CACHE_MIB` of large blocks (default 512). Above that, free destroys cached blocks whose work is done, so a tenant does not hold idle VRAM forever. `tv.trim()` drops all of them.
- When the backend runs out of memory, the allocator destroys the cached large chunks and tries once more. If that fails too, it throws `c10::OutOfMemoryError`, which Python sees as `torch.OutOfMemoryError`. PyTorch does not check the pointer for null, so the `.so` links `libc10` from the venv to throw it.
- The `vmem` backend does not fail when VRAM is full; it places the chunk on host. So when a new chunk lands on host while cached chunks exist, the allocator drops the cache and tries again for the device.
- One mutex guards everything, because the autograd thread allocates too.

**Tests.**

- `tests/test_basic.py` checks the allocator on one stream: 200 small tensors in shared chunks keep their own values, a view finds its block, a freed block goes to the next tensor of its size, and a 1 TiB request raises `torch.OutOfMemoryError`.
- `tests/test_train.py` trains a small MLP for 5 steps on the GPU and on the CPU. The losses must match (0.517937 vs. 0.517936), and a second run must give the same loss and not grow the live bytes.
- `tests/test_cache.py` frees twenty large tensors of different sizes with a 64 MiB cap. The cache must stay near the cap, and `tv.trim()` must empty it. Then it frees a tensor while adds on it are still queued on a side stream and trims: the trim must wait for the adds, or the next synchronize reports an illegal address.
- `tests/test_spill.py` (`vmem` only) fills most of the VRAM with one tensor, frees it, and asks for a slightly smaller one. The new tensor must land on the device, not on host. It fails without the retry.

## Phase 2: reuse without stalls

**Problem.** PyTorch frees a tensor on the host as soon as its last reference dies. Kernels that use it may still be queued on the GPU. Handing that memory to a new tensor too early corrupts data. Waiting for the whole GPU on every free is safe but drains the GPU queue each time.

**What we added.** One CUDA event per block, plus a flag, `recorded`, that says the event covers all work queued on the block.

- At free, we record the event on the tensor's stream. If the block already had a recorded event, for example from a touch on another stream, the free stream first waits for it, so the new event covers both streams.
- Reuse from the cache makes the new tensor's stream wait for the event on the GPU (`cudaStreamWaitEvent`). The host never blocks. After reuse the block is no longer `recorded`: the old owner's event says nothing about the new owner's work.
- Destroying a cached chunk waits for that chunk's event only, not for the whole device.

We also changed the `vmem` and `uvm` backends to copy on their own non-blocking stream, so a move does not wait for unrelated work on PyTorch's default stream.

**Test: `tests/test_streams.py`, cases 1 and 2.** A side stream queues 1000 slow adds on a tensor, the tensor is freed, and the main stream gets the same memory and fills it with -1. Any add that lands after the fill shows up in the new tensor. The test runs this twice: once with the tensor freed on the side stream, and once with it allocated and freed on the main stream but used and touched on the side stream. We checked that the second case fails without the touch.

## Phase 3: manual moves

**Problem.** A script should be able to say "move these tensors now" at chosen points, and the move must be safe. Moving a chunk while a queued kernel still uses it crashes that kernel or loses its writes.

**What we added.** Three calls in `torchvmem.py`:

- `tv.touch(*tensors)` marks the tensors as last used at this point: it records the block's event on the current stream. Like free, it first makes the stream wait for an earlier recorded event, so a touch on a second stream still covers the first.
- `tv.evict(t)` and `tv.prefetch(t)` wait on the host for that block's event, then move the chunk to host or to the device. Without a touch since the tensor was allocated, they wait for the whole GPU instead, which is safe but slower. The call returns when the chunk is at its target, so no new event is needed after a move.

```python
y = model_a(x)
tv.touch(*model_a.parameters())                 # A's last use is queued
for p in model_a.parameters(): tv.evict(p)      # waits up to the touch, then moves
z = model_b(y)                                   # B runs while A sits on host
for p in model_a.parameters(): tv.prefetch(p)   # bring A back before its next use
```

Call `touch` after the last op that uses the tensors is queued, not before. A touch placed too early lets the move run under a kernel that still uses the block.

`tv.evict(p)` and `tv.prefetch(p)` take a tensor or an address. They return `tv.OK`, `tv.NO_MEMORY` (no room, or `vmemd` refused), `tv.UNSUPPORTED` (a small tensor, an unknown address, or the `cuda` backend) or `tv.FATAL`. `tv.block(p)` returns the block's base, size, location, last touch id and touch count. `tv.info()` returns the live, cached, device and host bytes.

**Tests.**

- `tests/test_moves.py` first evicts a 16 MiB tensor by hand, reads and writes it while it sits on host, prefetches it back, and checks the data. Small tensors must refuse to move. Then it queues 1000 adds on a tensor and evicts it at once, then 100 more adds and a prefetch, once without a touch and once with one. No add may be lost.
- `tests/test_streams.py`, case 3, queues the adds on a side stream and touches there; the evict from the main thread must still wait for them. Case 4 moves an idle tensor while the main stream is busy with adds on another one; the main stream must still be busy when the move returns, so a move waits for its own block only.
- `tests/test_train.py` also trains for 5 steps while touching and evicting the first layer's weight after each step and prefetching it before the next. The loss must equal the loss without moves exactly, and every move must succeed.

We checked that the wait tests fail when the allocator is broken on purpose: with no wait before a move or a destroy, `test_moves`, `test_streams` and `test_cache` end in an illegal address; with a whole-device wait before every move, case 4 fails.

## Reference

### Files

| File | Phase | What it is |
|---|---|---|
| `alloc.cpp` | 1-3 | The allocator, built into `bin/libtorchvmem.so` |
| `torchvmem.py` | 1, 3 | `install()`, `touch`, `evict`, `prefetch`, `block`, `info`, `trim` |
| `tests/` | 1-3 | One script per behaviour; table in `tests/README.md` |
| `bench/` | 1-3 | Inference on a model bigger than VRAM, the quiet-machine run scripts and results; see `bench/README.md` |

### Backends

| `VMEM_BACKEND` | Memory | Moves |
|---|---|---|
| `cuda` | `cudaMalloc` | none |
| `uvm` | `cudaMallocManaged` | `cudaMemPrefetchAsync`; the driver also moves pages on faults |
| `vmem` | VMM chunks in VRAM or pinned host memory, placed by `vmemd` if one runs | backing swap; a host chunk stays mapped and kernels read it over PCIe |

### Limits

- `tensor.record_stream()` is ignored. PyTorch exposes that hook only in C++, and we decided against a C++ extension. A touch on the second stream covers the case.
- A move is only as safe as its touch: touch after the last queued use, or not at all.
- Small-tensor chunks are never destroyed, and small tensors never move.
- A cached chunk keeps its location, so a new tensor can get a host chunk from the cache and stay there.
- In local mode (no `vmemd`) nothing caps pinned host memory. A model much larger than VRAM spills until the OOM killer stops it. Run anything that spills under `vmemd` with `dram_limit_mib` set in its config.
- `torch.cuda.memory_allocated()` and the other memory stats fail with a pluggable allocator. Use `tv.info()` or `scripts/memtrace.py`.
- Every large tensor is rounded up to 2 MiB.
- Only device 0, eager mode. `torch.compile`, CUDA graphs and NCCL are untested.

## Next steps

Implementation:

- [ ] Safe remap points (6C): moves that run only when no queued kernel uses the block, called by hand. First choice: a two-phase move that copies without blocking and swaps at a later call. See `NEXT.md`.
- [ ] A generic `rebalance` call (6D) on top of 6C: on memory pressure, move idle blocks towards a device budget, with the rule that picks blocks plugged in.
- [ ] Prefer device blocks when a new tensor takes a block from the cache.
- [ ] Benchmark manual moves on a two-phase workload: no moves, moves without touch, moves with touch, and the same script on `uvm`.
- [ ] Later (6F): a smart rule for `rebalance`, from the workload study (6E), and the same hints on the `uvm` backend as the baseline.

Testing:

- [ ] Run the tests with `vmemd` running (`make daemon`, then `bin/vmemd --config daemon/vmemd.toml`), including a refused move.
- [ ] Add a model larger than VRAM: native PyTorch runs out of memory, `vmem` spills to host and finishes.
- [ ] Test running out of memory with a full cache: the allocator must trim and retry.

Benchmarking (6B):

- [x] A model that does not fit: inference on an 8 GiB model (`bench/`). With hints and a host pool, `vmem` is 1.3% behind PyTorch's own offload and ties `uvm` at 40% less DRAM.
- [ ] A script that fits in VRAM, to measure overhead.
- [ ] Sweep the token count to cover the copy-bound side, and start the first prefetch of a pass early in `bench/infer.py`.
- [ ] Run every case that spills under `vmemd` with a DRAM limit (`dram_limit_mib` in `daemon/vmemd.toml`); local mode has no host cap.
- [ ] Set `VMEM_CACHE_MIB` per run and record it: a small cap returns memory sooner but recreates chunks every iteration.
- [ ] Compare native PyTorch, native with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and torch-vmem on `cuda`, `uvm`, `vmem`, and `vmem` with `vmemd`.
- [ ] Record iteration time, peak VRAM, peak pinned DRAM and the 2 MiB rounding waste. Run each case 5 times and report the median and range.
