# torch-vmem tests

Each test is one script. It prints what it measured, prefixed with the backend, ends with PASS (or SKIP), and exits non-zero on failure. The tests need the venv from `../README.md`; `make test-torch` builds `bin/libtorchvmem.so` first if it is missing or stale.

```
cd libvmem
make test-torch                                         # every test on cuda, uvm and vmem (18 runs, about a minute)
make test-torch BACKENDS=vmem,uvm TESTS=moves,streams   # a subset (names without test_)
cd torch/tests && VMEM_BACKEND=vmem ../.venv/bin/python test_moves.py   # one test, one backend
```

The tests that check waiting queue 1000 adds on a 32 MiB tensor (`slow_adds` in `common.py`), a few hundred milliseconds of GPU work. An allocator call that does not wait for them shows up as lost writes, a CUDA error, or wrong data.

| File | Streams | Moves | Checks |
|---|---|---|---|
| `test_basic.py` | 1 | no | Small slots do not overlap; a view finds its block; one touch counts a block once; a freed block is reused; out of memory raises `torch.OutOfMemoryError` (skipped on `uvm`, where allocation never fails) |
| `test_train.py` | 1 | yes | A small MLP trains to the CPU's loss; a second run gives the same loss and leaks nothing; evicting and prefetching a weight every step gives exactly the same loss |
| `test_moves.py` | 1 | yes | Evict and prefetch keep data, reads and writes work on host; small tensors refuse to move; a move waits for queued writes, with and without a touch |
| `test_streams.py` | 2 | both | Reused memory waits for the old owner's work on another stream (freed there, or only touched there); evict waits for a touch on another stream; a move of an idle block does not wait for busy streams |
| `test_cache.py` | 1, 2 | no | The cache stays near `VMEM_CACHE_MIB` (64 unless set); `tv.trim()` empties it and waits for work still queued on a block |
| `test_spill.py` | 1 | no | `vmem` only (SKIP elsewhere): after a large tensor is freed, a slightly smaller one lands on the device, not on host |

`common.py` holds the import path for `torchvmem`, `slow_adds`, and the shared training run.

We checked that the wait tests catch a broken allocator. With no wait before a move or a destroy, `test_moves`, `test_streams` and `test_cache` end in an illegal address. With a whole-device wait before every move, case 4 of `test_streams` fails. The second reuse case of `test_streams` (touched on the side stream only) fails without the touch, and `test_spill` fails without the retry for the device.
