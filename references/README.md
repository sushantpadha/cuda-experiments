# References

Documentation and literature used by the project. PDFs are kept locally in this folder and are not tracked by git.

## Documentation

- NVIDIA blog, Introducing Low-Level GPU Virtual Memory Management (Perry and Sakharnykh, 2020): <https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/>. This is the main reference for VMM. It is old, but the mechanism still holds; `notes/vmm-api.md` summarizes it, including the synchronization behavior.
- CUDA Programming Guide: <https://docs.nvidia.com/cuda/cuda-programming-guide/index.html>, with sections on [Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html), [Unified Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html) and the [Stream-Ordered Memory Allocator](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)
- CUDA Driver API, Virtual Memory Management: <https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html>
- CUDA Runtime API, memory management: <https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html>; synchronization behavior: <https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html>
- MPS architecture: <https://docs.nvidia.com/deploy/mps/architecture.html>
- PyTorch CUDA caching allocator source: <https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDACachingAllocator.cpp>
- PyTorch memory snapshot tooling: <https://docs.pytorch.org/docs/stable/torch_cuda_memory.html>
- NVIDIA open GPU kernel modules (the `nvidia-uvm` source): <https://github.com/NVIDIA/open-gpu-kernel-modules>
- Linux `madvise(2)`: <https://man7.org/linux/man-pages/man2/madvise.2.html>

## Related systems

- Nixie, OSDI 2026: <https://www.usenix.org/conference/osdi26/presentation/xu-yechen>
- Prism, OSDI 2026: <https://www.usenix.org/conference/osdi26/presentation/yu-shan>
- MSched (Towards Fully-fledged GPU Multitasking via Proactive Memory Scheduling): <https://arxiv.org/abs/2512.24637>
- GMLake, ASPLOS 2024: <https://arxiv.org/pdf/2401.08156>
- vTensor: <https://arxiv.org/pdf/2407.15309>
- antgroup/glake: <https://github.com/antgroup/glake>

## Tracked source snapshots

`cited/` holds copies of the source files the report cites, at the versions it cites:

| File | Source |
|---|---|
| `CUDACachingAllocator-v2.14.0.cpp` | PyTorch v2.14.0, `c10/cuda/CUDACachingAllocator.cpp` |
| `CUDAPluggableAllocator-v2.14.0.cpp` | PyTorch v2.14.0, `torch/csrc/cuda/CUDAPluggableAllocator.cpp` |
| `CUDACachingAllocator-main-2026-09.cpp` | PyTorch `main` around 2026-09-23 (commit not recorded), `c10/cuda/CUDACachingAllocator.cpp`; the line numbers in `experiments/pytorch-vmm-study/STUDY-GUIDE.md` refer to it |
| `AllocatorConfig-v2.14.0.h` | PyTorch v2.14.0, `c10/core/AllocatorConfig.h` |
| `uvm_va_block-580.178.04.h` | NVIDIA open GPU kernel modules 580.178.04, `kernel-open/nvidia-uvm/uvm_va_block.h` |

The other files in `cited/` (PDFs and saved HTML pages) are local only.

## Local only

- `boxd_socc_winter2026_v3 1.pdf`: an anonymous manuscript on managing GPU managed memory. Not redistributed.
- `iitm-gpu-course-slides/`: lecture slides from a GPU course. Not redistributed.
- `cuda-programming-guide.pdf`: local copy of the guide above.
- `uvm-figures/`: UVM figures taken from papers (Allen and Ge SC21, BoxD, Nixie).
