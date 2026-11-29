# PyTorch workloads and memory policies for torch-vmem (P2)

2026-11-28. P2 = pick representative workloads, survey memory management and scheduling heuristics, back one basic heuristic with motivation and experiments, then implement it. Closest tracker items: 6E (workload study), 6F (smart rebalance rule, parked).

Tags: **[abs]** checked against abstract, venue page or secondary summary through web search, full paper not read; **[obs]** this project's earlier runs; **[arith]** arithmetic, no source needed; **[inf]** inferred, not run.

## Sources (venue, claim used)

- vDNN, Rhu et al., MICRO 2016, arXiv 1602.08124. Runtime offload, prefetch, release of feature maps using layer-wise access pattern. GPU memory down 73-98% on 666 networks (wording: "memory-hungry networks") at 1-18% slowdown vs. an oracle GPU; VGG-16 batch 256 (~28 GB) on a 12 GB Titan X. **[abs]**
- Chen, Xu, Zhang, Guestrin, arXiv 1604.06174 (2016). Checkpointing: O(sqrt n) memory for n layers at one extra forward pass. 1000-layer ResNet 48 GB to 7 GB, +30% time. **[abs]**
- SwapAdvisor, Huang, Jin, Li (NYU), ASPLOS 2020. Genetic algorithm jointly over op schedule, memory allocation, swap plan, on a static dataflow graph. Models up to 12x GPU memory at 53-99% of unlimited-memory throughput. **[abs]**
- Capuchin, Peng et al., ASPLOS 2020, DOI 10.1145/3373376.3378505. Tensor-level evict/prefetch plus recompute, decided from access pattern measured in first iteration ("regular during training iterations"). Swap first, recompute when swap cannot hide; MSPS metric (memory saved per second of recompute). Up to 85% footprint cut; beats vDNN by up to 286%, checkpointing by 55%; BERT batch 7x TF. **[abs]**
- DTR, Kirisame et al., ICLR 2021, arXiv 2006.09616. Online greedy rematerialization, tensor-level cache; evicts min of c(t)/(m(t) s(t)): recompute cost, size, staleness. Omega(sqrt N) memory with O(N) ops for N-layer linear net. **[abs]**
- ZeRO-Offload, Ren et al., USENIX ATC 2021. Gradients, optimizer states and optimizer compute on CPU; params and fwd/bwd on GPU. >13B params on one V100, 10x PyTorch. Small-batch CPU bottleneck, one-step delayed update. **[abs]**
- Sentinel, Ren et al., HPCA 2021, pp. 598-611 (author order differs between sources). Tensor-level profiling; avoids page-level false sharing; fast memory -80% at near fast-only speed; DNN training "high repeatability ... highly predictable" (arXiv 1909.05182). **[abs]**
- DeepUM, Jung, Kim, Lee, ASPLOS 2023, pp. 207-221. UVM oversubscription + correlation prefetching of pages; kernel and access patterns "mostly fixed and repeated"; pre-eviction, invalidation of dead pages; driver fault-path changes; <10 lines PyTorch change. **[abs]**
- FlexGen, Sheng et al., ICML 2023, PMLR 202. OPT-175B on one 16 GB GPU, GPU+CPU+disk, LP search over placement and I/O schedule, 4-bit weights and KV; 1 token/s at batch 144. **[abs]**
- vLLM PagedAttention, Kwon et al., SOSP 2023. Existing systems: 20.4-38.2% of KV cache memory holds token state; fixed-size blocks; 2-4x throughput. **[abs]**
- Belady, IBM Systems Journal 5(2):78-101, 1966. MIN: evict the page used farthest in the future; needs the full reference string. **[abs]**
- GreedyDual-Size, Cao and Irani, USITS 1997. Credit = cost/size, priority queue, no tuning. **[abs]**
- MLPerf Training, Mattson et al., MLSys 2020 (vol. 2, 336-349). Standard suite; ResNet-50 image classification among its tasks. **[abs]**
- TorchBench, Hao et al., arXiv 2304.14226: 84 models, 2.3x MLPerf's PyTorch API coverage. **[abs]**
- MSched, arXiv 2512.24637: Belady over the scheduler timeline, working set from launch args, modified driver. (already in `research-directions.md`)
- PyTorch docs: `save_on_cpu` built on `saved_tensors_hooks` (pack/unpack); `pin_memory=True` allows async copy back. Memory Snapshot blog (pytorch.org/blog/understanding-gpu-memory-1): optimizer state explains growth between iteration 1 and 2. PyTorch devlog 2026-06-23: eager offload via saved tensor hooks lacks global reordering. **[abs]**
- HF Accelerate big model inference: `device_map="auto"`, per-layer `AlignDevicesHook` moves weights to execution device; `cpu_offload`, `disk_offload`. **[abs]**

## Workloads (pick for 6 GB RTX 4050)

- W1 transformer training (GPT-2 class). Fp32 Adam = 16 B/param (weight, grad, m, v) **[arith]**: 124M params about 2.0 GB, 355M about 5.7 GB, so 355M OOMs at batch 1 before activations. Pattern: activations grow in forward, consumed in reverse in backward (LIFO); weights read in fwd and bwd; optimizer state touched once per step, idle rest of iteration. Iterations repeat (Capuchin, Sentinel, DeepUM).
- W2 CNN training (ResNet-50, MLPerf task): same shape, big early-layer activations with long fwd-to-bwd gap (vDNN's target).
- W3 inference, weights > VRAM (3B params fp16 about 6 GB **[arith]**). Decode reads every layer once per token: cyclic sweep larger than cache. LRU misses every access on a loop larger than the cache; MIN keeps a fixed subset **[arith, textbook]**.
- Out of scope: embedding tables (one huge tensor, skewed rows; torch-vmem moves whole chunks only); KV-cache paging (vLLM owns its memory).

## Heuristic families

- Reactive: FIFO, LRU, LFU. No future needed. LRU = UVM driver's view (updated only on faults per Nixie/Allen-Ge).
- Future-aware: Belady MIN; training gives the future from the previous iteration (h.prev). Variable sizes: farthest-next-use or next-use x size heuristics; DTR/GreedyDual-Size fold in cost and size.
- Lookahead prefetch: fetch d ops ahead so copy time <= compute between (vDNN).
- Static plan search: SwapAdvisor (GA), FlexGen (LP). Too heavy for 1 week.
- Category placement: optimizer state to host (ZeRO-Offload), weights by layer (Accelerate), activations to host (save_on_cpu).
- Recompute (checkpointing, DTR, Capuchin): needs autograd changes, not allocator. Out of scope.
- torch-vmem's own option: zero-copy, leave on host, read over PCIe.

## Cost model (project numbers, preliminary) **[obs, arith]**

- Evict 210 ms/GiB, prefetch 104 ms/GiB, round trip about 314 ms/GiB.
- Read 1 GiB from host at 13 GB/s about 83 ms; from device at 187 GB/s about 6 ms; saving about 77 ms per read.
- Break-even: move pays if the block is read k >= 314/77 = about 4 times while on device. Else leave it on host.

## Proposed basic heuristic: "Belady over the last iteration, with a break-even filter"

- Identity across iterations: params and optimizer state by address (stable); activations by (op index in iteration, output index).
- Evict (after hook), only when free VRAM below a reserve: among large live blocks not used in next d ops, evict farthest next use in h.prev; tie: larger first.
- Prefetch (before hook): at op i, blocks needed at op i+d that are on host, only if reads expected while resident >= 4; else stay on host.
- d from cost model: smallest d with sum of prev-iteration op times over (i, i+d) >= prefetch time of the block.

## Backing experiments (cheapest first)

- E0 memory arithmetic per workload (no GPU).
- E1 regularity: 5 iterations with the harness; fraction of ops identical (name, shapes) between iterations. Expect near 100% for fixed shapes.
- E2 next-use gap histogram weighted by bytes: bytes idle longer than round trip = upper bound of profitable eviction.
- E3 offline simulator on the E1 trace: capacity 3/4/5 GiB; none, FIFO, LRU, Belady-prev, Belady-prev + break-even; metrics bytes moved, estimated stall from the cost model. Picks the heuristic before any GPU run.
- E4 real runs (6F): chosen heuristic vs. no hints vs. same hints on `uvm` vs. native; iteration time, bytes moved, peak VRAM/DRAM, 5 runs median and range.

## Policy ladder (from the 2026-11-17 review)

- P0 no moves, device first then host: zero-copy floor (6B result). P1 make room in `before(op)`, victim by oldest `last_op`, promote on k-th touch. P2 = P1 with victim by farthest next use in `h.prev`. P3 = P2 + clean eviction (dirty flag from write sets) + host handle pool.
- Run each on `vmem` and `uvm`. Evict only under pressure, to a device budget: "evict after last use" moves every weight out and in each iteration even when all fits.
- Predictions **[inf]**: activations > VRAM, P0 ~ P1 ~ P2 (read once); decode weights > VRAM, P0 ~ P2, P3 ahead (clean weights); two phased models (train/eval, GAN, encoder/denoise/VAE), P1 far ahead of P0. Include one phased workload, or H2 has no favourable case.
- If P0 matches P2 everywhere: gain comes from placement and host fallback; moves must be async or copy-free. Still a finding.
