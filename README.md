# libvmem: Two-Tier Memory Virtualization for Shared Consumer GPUs

**Sushant Padha, Koduru Tejeswar.** Mentor: Prof. Purushottam Kulkarni. Department of Computer Science and Engineering, IIT Bombay.

**[Report (PDF)](report/report.pdf)**

Consumer GPUs have little VRAM, and the larger host memory sits behind a slow PCIe link. This project treats VRAM and pinned host memory as one two-tier memory that several programs share, built in userspace on CUDA's Virtual Memory Management (VMM) API with no driver changes. `libvmem` is an allocator that places each chunk in VRAM or pinned host memory and moves it on `evict` and `prefetch` hints; `vmemd` is a broker that places chunks and enforces VRAM and host limits across processes; torch-vmem makes `libvmem` the CUDA allocator of an unmodified PyTorch program.

## Repository layout

```
libvmem/                  the allocator, the broker and the PyTorch integration
  src/                    libvmem.cuh (header-only allocator), backend.h, protocol.h (broker messages)
    backends/             cuda.h (cudaMalloc), uvm.h (cudaMallocManaged), vmem.h (VMM)
  daemon/                 vmemd.cpp (broker), vmemd.toml (its limits)
  tests/                  unit, broker, stress and workload tests; RESULTS.md holds measured results
  analysis/               memory-trace CSVs and plots of the workload tests
  torch/                  torch-vmem: alloc.cpp (allocator for PyTorch), torchvmem.py (install, touch, evict, prefetch)
    tests/                one script per allocator behavior, run on every backend
    bench/                inference benchmark larger than VRAM, run scripts and result metadata
primitives/               first prototype: per-process VMM wrapper (src/vmem.cuh), .vm action runner, tests, fuzzer
experiments/              exploratory experiments; index in experiments/README.md
  vmm-latency/            cost of each VMM call against cudaMalloc and cudaMallocManaged
  ctx-overhead/           VRAM taken by a CUDA context (lazy, eager, MPS)
  lookups/2A/             compute-sharing probes (time slicing, MPS, green contexts)
  lookups/2B/             eviction-signal probes (launch-argument scanning, slowdown, block hashing)
  VMMVector/              growable vector on VMM
  VMMRemapShared/         same-address remap and a multi-process shared allocator
  pytorch-vmm-study/      notes on PyTorch's expandable_segments
  warmups/, are-we-dead/  small CUDA warm-ups and VMM fault probes
scripts/                  memtrace.py (VRAM and DRAM over time for any command), memplot.py (plots the CSVs)
report/                   LaTeX source of the report; report.pdf is the built copy
notes/                    short notes on papers and findings
references/               links to papers and documentation, and snapshots of cited source files
```

Each folder has a README with details. Results under `experiments/` are preliminary observations from one machine.

## Hardware and software

All results come from one machine:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop, compute capability 8.9, 20 SMs, 6141 MiB VRAM, PCIe 4.0 x8 |
| CPU, memory | AMD Ryzen 7 7840HS (16 threads), 15 GB DRAM |
| OS | Ubuntu 24.04 |
| CUDA | 13.0 (`nvcc` 13.0.88), NVIDIA driver 580.178.04 |
| Python | 3.12, PyTorch 2.14.0+cu130 |
| LaTeX | TeX Live 2023 (`pdflatex`, `bibtex`) |

## Dependencies

Install in this order:

1. NVIDIA driver with VMM support for device and host NUMA memory (580 tested).
2. CUDA Toolkit 13.0: `nvcc`, the driver API (`-lcuda`), cuBLAS, CUPTI and NVML (the last three for some experiments), `nsys` for `vmm-latency`.
3. A C++ compiler with C++20 (`primitives/`, `libvmem/`) and C++17 (`experiments/`).
4. Python 3.12 with `matplotlib` and `numpy`, for plots, the fuzzer and test images.
5. For torch-vmem, [uv](https://docs.astral.sh/uv/) and PyTorch in a venv:
   ```
   cd libvmem
   uv venv torch/.venv --python 3.12
   uv pip install --python torch/.venv/bin/python torch==2.14.0 numpy --index-url https://download.pytorch.org/whl/cu130
   ```
6. For the report, TeX Live with `pdflatex` and `bibtex`.

## Build and run

There is no top-level build; each folder builds on its own.

```
# libvmem and vmemd (from libvmem/)
make daemon                            # bin/vmemd
bin/vmemd --config daemon/vmemd.toml   # start the broker
make test-unit                         # allocator tests on every backend
make test-daemon                       # broker tests
make stress                            # four processes of random calls, checked after every call
make trace-all                         # four-process workloads with memory traces into analysis/
VMEM_BACKEND=vmem ./app                # pick the backend for an app: vmem, uvm or cuda

# torch-vmem (from libvmem/)
make torch                             # bin/libtorchvmem.so
make test-torch                        # torch tests on the cuda, uvm and vmem backends

# first prototype (from primitives/)
make test N=1                          # also: make run N=1, make fuzz

# experiments
cd experiments/vmm-latency && ./run.sh
cd experiments/vmm-strace && ./run.sh
cd experiments/ctx-overhead && ./run.sh

# report (from report/)
make                                   # report.pdf
```

The torch-vmem benchmark needs a quiet machine; `libvmem/torch/bench/README.md` gives the full procedure.
