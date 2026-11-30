# Slides: content draft

Source: report (authoritative). Style: the old project deck in `R&D Project (libvmem).pptx`.

Format per slide:
- `##` heading = slide title, phrased as the takeaway where possible.
- `Figure:` = the visual. A path means a file under `report/`; "clip" means a figure or table to cut out of report.pdf (number and page given).
- Bullets and tables = slide text as written. **Bold** = bold on the slide.
- `Note:` = small footnote at the bottom of the slide.
- Main deck stays lean; setup, extra plots and nuance live in the appendix (A1 onward).

---

## DRAFT DO NOT REMOVE

for sides ---
Introduction
context --- gpus, memory requirements, memory oversubscription techniques --- benefits and limits
current broad memory handling techniques
scope/goals  of this work
background --- technical details 
requirements of libvmem
design deatils of libvmem
implementation details
evaluation
questions of evaluation
experiments
todos/future work
experiences/challenges

---

## 1. Title

B.Tech R&D Project Presentation

**libvmem**
Two-Tier Memory Virtualization for Shared Consumer GPUs

Sushant Padha (24b1057@iitb.ac.in), Koduru Tejeswar (24b0918@iitb.ac.in)
Mentor: Prof. Purushottam Kulkarni
Department of Computer Science and Engineering, IIT Bombay

---

## 2. Problem statement

- **Setup**: Consumer GPUs have **small, fast VRAM**; the larger host DRAM sits behind a **slow PCIe link**.
- **Problem**: Large models, long inputs, or several programs on one GPU: **data does not fit in VRAM**.
- **Today**: The program either **fails (out of memory)**, or lets the **driver move pages** on demand.
- **Idea**: Use VRAM and host DRAM as **one two-tier memory**, managed in userspace, on the stock driver.

| Our laptop | Capacity | Bandwidth |
|---|---|---|
| VRAM (RTX 4050 Laptop) | 6 GB | 187 GB/s |
| Host DRAM, over PCIe | 15 GB | 13 GB/s |

Note: Bandwidths measured on our machine; setup in Appendix A1.

---

## 3. When data does not fit in VRAM

Figure: `figures/uvm-oversub-pagefault.png` and `figures/uvm-oversub-zerocopy.png` side by side.
Caption: Read bandwidth vs. oversubscription factor*, A100 over PCIe 4.0 (Garg et al., NVIDIA blog).

- `cudaMalloc`: **fails** once VRAM is full; DRAM stays unused.
- **UVM**: keeps running, but **page faults stall kernels**; random access **collapses** past VRAM size.
- **Zero-copy**: kernels read pinned host memory in place, **steady 17-23 GB/s**, but slower than VRAM.

Note: * Oversubscription factor = data size / VRAM size.

## 4. Each option has a limit

| | Benefit | Limit |
|---|---|---|
| `cudaMalloc` | full VRAM speed | **out of memory**, DRAM idle |
| UVM | never fails, no code change | **fault stalls**; driver decides for the whole GPU |
| Zero-copy | never fails, steady speed | **slower than VRAM** for data read many times |

- **Best of both**: hot data in VRAM, cold data in host memory, **chosen per buffer**. None of the three options does this.
- With several programs, **someone must decide** who gets VRAM. Today the driver decides, page by page, on demand.

---

## 5. Current memory handling techniques

Figure: clip Table 4 "Systems for sharing GPU memory between processes" (report.pdf p. 11).

- **Nixie**: swaps whole apps in and out of VRAM; **one app on the GPU at a time**.
- **Prism**: grows and shrinks each model's memory on demand, **policies built for LLM serving only**.
- **MSched**: predicts each task's pages and loads them at context switch; **needs a patched GPU driver**.
- **UVM**: shares memory (classic oversubscription), but **the driver decides on demand** for every program.

Note: References in Appendix A3.

---

## 6. Scope and goals of this work

**Goal**: Let several programs oversubscribe one GPU by virtualizing VRAM and host DRAM as a single two-tier memory, managed in userspace on the stock driver.

Figure: clip Figure 2 "The goal" (report.pdf p. 4).

(dont write this: below is based on sec 3.5)

- Expose VRAM and host DRAM as **one two-tier memory**, shared by several programs
- Later: place data **by access pattern**, across several programs
- Out of VRAM: **slow down, never fail**
- **Userspace** on the stock driver, **general** GPU workloads
- **Scope**: one consumer GPU; CUDA programs, then PyTorch

---

## 7. Background: VMM picks the memory behind an address

Figure: clip Figure 13 "The VMM calls of the first design" (report.pdf p. 13; source `figures/vmm-flow.tex`).

- VMM splits one `cudaMalloc` into **four calls**: reserve a virtual range, create physical memory, map it, set access.
- Backing can be **VRAM or pinned host memory** (a NUMA node); kernels read host memory **over PCIe**.
- **Idea**: swap the backing, and the **address stays the same** (next slide).

## 7B. Background: `remap` keeps the address

Figure: clip Figure 12 "remap(c, Host)" (report.pdf p. 12; source `figures/vmm-remap.tex`).

- `remap`: create the new backing, copy, unmap the old one, map the new one **at the same address**.
- **Exact control** over placement, unlike on-demand migration (UVM) or fixed placement (`cudaMalloc`).

## 8. Background: what VMM does not give

| | UVM | VMM |
|---|---|---|
| Who places data | driver (on-demand); hints advisory | **programmer**; exact |
| Unit | page | whole handle (multiple of 2 MiB) |
| Kernel touches missing data | driver migrates page | **crash!** |
| Ordering | queueable on GPU stream; can overlap | **every VMM call is synchronous/host-blocking** |

- Pinning host memory is slow: **~115 µs per MiB** (1 GiB ≈ 120 ms).

Figure (optional): `figures/uvm-architecture.png` (Figure 14, p. 13): UVM's fault path, which VMM lacks.

Note: VMM crash and blocking rows are confirmed in our tests.

---

## 9. Requirements of libvmem

- Never move data while a queued or running kernel may use it: that **crashes**.
- So the **programmer adds hints** (`evict`, `prefetch`) that say when data is idle.
- No room in VRAM: place on **host** and keep running.
- One system-wide **broker** (`vmemd`) counts and limits **every process**.
- Same program runs on any backend (`cuda`, `uvm`, `vmem`), with or without `vmemd`.
- No driver changes.

---

## 10. Design: allocator in each app, one broker

Figure: clip Figure 16 "libvmem on one GPU" (report.pdf p. 15).

```
float *p = vmem::alloc<float>(n);
vmem::evict(p);     // p is idle: move to host
vmem::prefetch(p);  // back to VRAM
vmem::free(p);
```

- **Allocator + backend** (in each app): hand out pointers, create and **move** chunks.
- **vmemd** (one per machine): **places** each new chunk, **grants or refuses** each move.

## 11. Design: a chunk moves only when the app says so

Figure: clip Figure 17 "Life cycle of a chunk" (report.pdf p. 16).

- New chunk: **VRAM if room**, else pinned host.
- `evict` / `prefetch`: placed by the programmer; the **address stays the same**.
- Objects up to 1 MiB share a chunk and **never move**.

---

## 12. Implementation: libvmem

Figure: clip Figure 18 "The data plane for a create and a move" (report.pdf p. 17).

- **Move**: wait for the GPU, create at target, copy, swap; **rolls back** on failure.
- **Broker**: Unix socket; **no memory handle** crosses processes.
- **Backends**: `vmem` (VMM), `uvm`, `cuda`, so baselines run the **same code**.

## 12B. Why torch-vmem

- **Gap**: libvmem needs **hand-placed hints**; a CUDA program never says which buffers a kernel touches.
- **PyTorch knows**: the tensors each op reads and writes, **before** its kernels are queued.
- **One entry point**: every CUDA allocation goes through **one replaceable allocator**.

Goals
1. Unmodified PyTorch program, **no PyTorch fork**.
2. Freed memory reused, **safe across streams**.
3. Move a tensor at a chosen point: **no crash, no wait for the whole GPU**.
4. Fits in VRAM: **as fast as PyTorch's own allocator**.
5. * Does not fit: close to hand-placed moves, **decided by torch-vmem**.
6. * Several programs **share** VRAM and host memory.

Note: * Future work, not covered here.

## 13. Implementation: torch-vmem

Figure: clip Figure 21 "Lifetime of one block" (report.pdf p. 21).

- libvmem as **PyTorch's allocator**: no PyTorch fork, one `install()` call.
- `touch(t)` marks a tensor's last use; `evict(t)` / `prefetch(t)` move it.
- One **CUDA event per block**: a move waits for **that block only**, not the whole GPU.
- **Host pool**: reuse pinned host chunks instead of pinning on every evict.

---

## 14. Evaluation

- **Machine**: RTX 4050 Laptop, 6 GB VRAM, 15 GB DRAM.
- **libvmem**: 4 processes at once. **GEMM** (fixed footprint), **Image** (streams data), **Mix**.
- **torch-vmem**: inference over an **8 GiB model**; 38 of 64 layers fit in VRAM.
- **Baselines**: `cudaMalloc`, UVM with and without hints, hand-written offload in PyTorch.

Note: Details in Appendix A1.

## 15. Questions of evaluation

- **Q1**: Do programs **finish correctly** when together they exceed VRAM?
- **Q2**: How does run time compare with **UVM**?
- **Q3**: How much **pinned host memory** does spilling cost, and can `vmemd` **cap** it?
- **Q4**: Can a PyTorch model **larger than VRAM** run as fast as **hand-written offload**?

---

## 16. libvmem: no OOM, 2.8x faster than UVM on streaming

Figure: `../libvmem/analysis/image.png` (Figure 19, p. 18: memory over time, image workload).

| 4 processes | GEMM | Image | Mix |
|---|---|---|---|
| `cuda` | OOM | OOM | OOM |
| `uvm` | 21.5 s | 8.8 s | 13.0 s |
| `vmem` + vmemd | 20.7 s | **3.1 s** | **8.5 s** |

- **Q1**: `cuda` runs out of memory; **all others finish** with correct results.
- **Q2**: Image: **2.8x faster** than UVM with the same hints.
- **Q3**: vmemd held peak DRAM to **3.3 GiB**, against 6.8 GiB without the broker.

Note: Full table in Appendix A2.

## 17. torch-vmem: within 1% of hand-written offload

Figure: clip Figure 23 "Time per pass and peak DRAM" (report.pdf p. 23).

- **Q4**: **1.98 s** per pass, against **1.96 s** for hand-written offload.
- **Host memory**: **3.9 GiB**, against 6.5 GiB for UVM with the same hints.
- Model fits in VRAM: **no measurable overhead**.

Note: Moves placed by hand. Full table in Appendix A2.

---

## 18. Future work

1. **Two programs** on one GPU, under vmemd.
2. **Non-blocking** moves, with a hook that sees every tensor use.
3. **`rebalance`**: the allocator picks the moves itself.
4. vmemd **reclaims VRAM** from running programs (ballooning).

## 19. Experiences and challenges

(Your own words. Candidates from the work:)

- **First design** (transparent remap) died on one test: 20 of 20 crashes.
- **VMM** has no fault handler, and every call blocks the host.
- **Pinning cost** hid in the evict path; the host pool fixed it.
- **CUDA contexts** take VRAM the allocator never sees (~100 MiB each).

---
---

# Appendix

## A1. Setup

| Component | Configuration |
|---|---|
| GPU | RTX 4050 Laptop, CC 8.9, 20 SMs, 6141 MiB VRAM, PCIe 4.0 x8 |
| Host | Ryzen 7 7840HS, 16 threads, 15 GB DRAM |
| Software | Ubuntu 24.04, CUDA 13.0, driver 580 |
| Machine state | desktop off, swap off, GPU clock locked at 1800 MHz |
| libvmem runs | 4 processes, no MPS, 5 runs, median; vmemd limits 5400 MiB VRAM, 3000 MiB host |
| torch-vmem runs | 64 layers of 128 MiB, 4096 tokens; 4 runs, spread under 2%, median |

## A2. Full results

| libvmem, 4 processes | GEMM | Image | Mix |
|---|---|---|---|
| `cuda` | OOM | OOM | OOM |
| `raw` (managed, no hints) | 21.5 s | 13.0 s | 12.8 s |
| `uvm` | 21.5 s | 8.8 s | 13.0 s |
| `vmem` local | 20.7 s | 4.3 s | 8.4 s |
| `vmem` + vmemd | 20.7 s | 3.1 s | 8.5 s |

| torch-vmem | s / pass | Peak DRAM |
|---|---|---|
| Hand-written offload | 1.96 | 3.9 GiB |
| `vmem` + pool + hints | 1.98 | 3.9 GiB |
| `uvm` + hints | 1.98 | 6.5 GiB |
| `vmem` + hints | 2.20 | 3.9 GiB |
| `uvm` | 3.79 | 8.7 GiB |
| `vmem` | 11.3 | 3.3 GiB |

## A3. References

- Nixie: Efficient, Transparent Temporal Multiplexing for Consumer GPUs (OSDI '26)
- Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning (OSDI '26)
- Towards Fully-fledged GPU Multitasking via Proactive Memory Scheduling (MSched; arXiv '25)
- In-Depth Analyses of Unified Virtual Memory System for GPU Accelerated Computing (SC '21)
- Introducing Low-Level GPU Virtual Memory Management (NVIDIA blog, 2020)
- Improving GPU Memory Oversubscription Performance (NVIDIA blog, 2021)
- CUDA C++ Programming Guide, Release 13.0 (NVIDIA)
