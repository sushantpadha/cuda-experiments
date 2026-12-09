# Experiments

Scratch experiments that led to `primitives/` and `libvmem/`. Results here are preliminary observations on one machine (RTX 4050 Laptop, CUDA 13.0, driver 580). Each folder builds on its own; folders without a makefile give the `nvcc` command below or in their README.

| Folder | What it is |
|---|---|
| `VMMVector/` | a growable vector on VMM: one reserved range, physical chunks mapped in as it grows |
| `VMMRemapShared/` | a remap primitive (move backing between VRAM and host, same address) and a multi-process shared allocator built on it |
| `vmm-latency/` | per-call latency of the VMM API from 2 MiB to 4 GiB, compared with `cudaMalloc` and `cudaMallocManaged` |
| `vmm-strace/` | which VMM calls reach the kernel driver, from `strace` of each call: only create and set access do |
| `ctx-overhead/` | VRAM taken by one process's CUDA context (lazy, eager, MPS) |
| `lookups/2A/` | probes for compute sharing: time slicing vs. MPS vs. green contexts, and VMM behavior under each |
| `lookups/2B/` | probes for eviction signals without hardware access bits: launch-argument scanning, slowdown, block hashing |
| `pytorch-vmm-study/` | how PyTorch's caching allocator uses VMM (`expandable_segments`): a source study guide and a notebook with three off-vs-on experiments |
| `warmups/` | CUDA warm-up programs: device properties (`props.cu`, output in `props.txt`), vector add with pinned memory (`vecAdd/manual.cu`) and with managed memory plus optional prefetch (`vecAdd/uvm.cu`), matrix transpose with and without shared memory (`transpose/transpose.cu`), a managed-memory sanity check (`test.cu`) |
| `are-we-dead/` | checks what happens when a kernel writes a read-only VMM mapping, reads a `PROT_NONE` mapping, or reads a reserved but unmapped range |

The warm-ups and `are-we-dead` have no makefile. Build each file with `nvcc`, adding `-lcuda` for driver API code:

```
nvcc warmups/props.cu -o props && ./props
nvcc warmups/vecAdd/uvm.cu -o uvm && ./uvm 1048576 1          # vector length, prefetch on (1) or off (0)
nvcc warmups/transpose/transpose.cu -o transpose && ./transpose 4096   # matrix size
nvcc are-we-dead/main.cu -o are-we-dead -lcuda
./are-we-dead readonly-write    # or none-read, unmapped-read; exit 1 means the access broke the context
```
