# Eviction signal probes

VMM memory has no hardware access bits, so a userspace allocator cannot see which chunks a kernel touched. These probes test signals that need no hardware support: inferring a kernel's working set from its launch arguments, kernel slowdown as data moves to host memory, and GPU-side hashing to find unchanged blocks. They are scratch code. A summary of the findings is in `notes/eviction-signals.md`.

## Files

| File | What |
|---|---|
| `argshim.cpp` | `LD_PRELOAD` shim: hooks `cudaMalloc`/`cudaFree` and `cudaLaunchKernel`, scans each launch's parameters for pointers into known allocations (layout from `cuFuncGetParamInfo`) |
| `cupti_shim.cpp` | the same scan, injected through CUPTI (`CUDA_INJECTION64_PATH`) on driver API callbacks, so library launches (cuBLAS) are seen too |
| `argapp.cu` | test app with known ground truth: direct pointer args, pointers in a by-value struct, a pointer stored in GPU memory, an interior pointer, cuBLAS sgemm, and N empty launches for overhead; arg `[N]` |
| `signals.cu` | `frac`: kernel time vs. fraction of a buffer on `HOST_NUMA`; `hash`: GPU block-hashing throughput and whether a 1-byte change is caught |

Environment variables for the shims: `ARGSHIM_LOG=1` prints every launch; `ARGSHIM_NOSCAN=1` (CUPTI shim only) subscribes without scanning, to isolate CUPTI's own cost.

## Build

```
nvcc -O2 -std=c++17 -arch=sm_89 -cudart shared argapp.cu -o argapp -lcublas
nvcc -O2 -std=c++17 -arch=sm_89 signals.cu -o signals -lcuda
g++ -O2 -std=c++17 -shared -fPIC argshim.cpp -o argshim.so -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcudart -lcuda -ldl
g++ -O2 -std=c++17 -shared -fPIC cupti_shim.cpp -o cupti_shim.so -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcupti -lcuda
```

`argapp` links the shared CUDA runtime (`-cudart shared`) so that `LD_PRELOAD` can intercept it. The CUPTI shim needs `cupti.h` and `libcupti` under `/usr/local/cuda`.

## Runs

```
ARGSHIM_LOG=1 LD_PRELOAD=$PWD/argshim.so ./argapp 1000 2>&1 | grep -v k_empty           # app kernels found, cuBLAS missing
ARGSHIM_LOG=1 CUDA_INJECTION64_PATH=$PWD/cupti_shim.so ./argapp 1000 2>&1 | grep -v "k_empty\|{ }$"   # cuBLAS found
./argapp 100000 | tail -1                                                                # baseline us/launch
ARGSHIM_NOSCAN=1 CUDA_INJECTION64_PATH=$PWD/cupti_shim.so ./argapp 100000 2>/dev/null | tail -1   # CUPTI only
CUDA_INJECTION64_PATH=$PWD/cupti_shim.so ./argapp 100000 2>&1 | grep -E "us/launch|scan cost"    # CUPTI + scan
nm -D --undefined-only argapp | grep -i launch                                           # shows __cudaLaunchKernel
./signals frac                                                                           # kernel time vs chunks on host
./signals hash                                                                           # hash GB/s, dirty detection
```

## Findings

- The CUPTI shim sees every launch, including cuBLAS. The `LD_PRELOAD` shim misses library kernels.
- The scan misses pointers stored in GPU memory (the `k_indirect` case in `argapp`).
- CUDA 13 binaries launch through `__cudaLaunchKernel`, not `cudaLaunchKernel`.
- Kernel time grows steadily as more of a buffer moves to host memory, so it can serve as a per-tenant slowdown signal.
- GPU block hashing of 1 GiB in 2 MiB blocks runs at about 160 to 190 GB/s, roughly 14x faster than copying it to the host, and finds exactly the blocks changed by single-byte writes.
