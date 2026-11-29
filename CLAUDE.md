# CLAUDE.md

Guidance for AI coding agents working in this repository. Human readers: see `README.md`.

## Project

`libvmem` ("VMM-based Generalized GPU Memory Virtualization for Multi-Tenant applications") is an R&D project on GPU memory management at the Department of Computer Science and Engineering, IIT Bombay. Authors: Sushant Padha, Koduru Tejeswar. Mentor: Prof. Purushottam Kulkarni.

Direction: Nixie-style GPU memory multiplexing on VMM, extended to true spatial sharing (several processes run at once under MPS). The v0 primitives showed that memory cannot be remapped under a running kernel from userspace, so live remap, launch interception and `LD_PRELOAD` hooks are dropped. Goals so far:

- apps call a slab allocator (`libvmem`) directly; a daemon, `vmemd`, places each new chunk in VRAM or pinned host memory (read by kernels over PCIe); memory in use never moves, only explicit `prefetch`/`evict` hints move it;
- general CUDA workloads, not LLM serving alone (Prism is too LLM-centric);
- scheduling and eviction policies across processes, then smarter eviction and prefetching;
- userspace only, no driver changes; later per-block content hashing;
- deeper study of UVM internals and UVM vs. VMM, and side-by-side comparison with Nixie, MSched and tuned UVM (advise plus prefetch);
- from 2026-11-03, PyTorch: `libvmem` as PyTorch's CUDA allocator, called torch-vmem. Each op names its tensors on the host before its kernels are queued, so hooks can evict after last use, prefetch ahead, and let `vmemd` reclaim VRAM from a running tenant. Public extension points only, no PyTorch fork. Plan and hypotheses (H1 to H3, measured against vanilla PyTorch): `notes/pytorch-plan.md`.

**This is a vague starting point.** Goals, scope, and terms will change as the project develops. Treat them as provisional, not as fixed requirements.

Deliverables: a report (`report/`) and a prototype. **`TRACKER.md` is the single authoritative source for goals, subgoals, priorities and status.** Do not restate them elsewhere; link to tracker IDs instead. Current top priority is in the tracker.

**Goal-tracking rule (never confuse):** when the user says add, update or delete a goal or subgoal, find the matching higher-level goal (if it is new) or the exact goal/subgoal (if it exists) and make the change in `TRACKER.md` **and** `README.md` Status. That is the only meaning of those words. Tracker format: goals `1`, subgoals `1A`, sub-subgoals `1Ai` at most; keep it simple and human readable. When a subtask is done, mark it in the tracker (then move it to the Log). There is no progress file: the user records specifics in `notes/`. Keep the tracker always current.

## Notes and artifacts

- `notes/`: short, human-readable notes for the user to refer back to (for example `nixie.md`, `benchmarks-ideas.md`, `limitations.md`). Keep the set minimal. `notes/nixie.md` is the user's own handwriting: never edit it unasked.
- `notes/artifacts/`: your long-form research, compiled for you (`01-landscape-survey.md`, `remap-vs-uvm.md`, `RESOURCES.md`, `BENCHMARKS.md`). Pull from it when answering questions.
- When the user asks a new detailed question that needs research: ask first, then save the result as a dedicated file in `notes/artifacts/` for future reference.
- **Never reference `notes/artifacts/` from anything the user owns.** Artifacts are only for your own knowledge and for answering the user's questions. No paths to them, and no "see artifact" pointers, in code comments, READMEs, `notes/*.md`, `TRACKER.md`, `README.md`, the report, or commit messages. State the fact itself instead.
- Style. Artifacts: always caveman full plus `plain-docs`; no slop. Pure notes (in `notes/`): write with caveman full plus `plain-docs`, using the Opus model (Agent with `model: opus`), short and human-sounding, like `notes/nixie.md`.

## Session start (mandatory)

1. Read `TRACKER.md`, and `HANDOFF.md` if it exists.
2. Before any other work, ask the user which tracker items (by ID) they are working on today, using `AskUserQuestion`. Wait for the answer.
3. Stay inside those items. If something outside them comes up, mention it and ask. Do not act on it.

## Keeping the docs current

- Ask, occasionally and at natural stopping points, whether `TRACKER.md` needs updating.
- Whenever you ask about `TRACKER.md`, ask in the same question whether this `CLAUDE.md` needs updating too.
- Do not edit either file without the user's confirmation.
- Keep both lean. When updating, remove finished or obsolete entries instead of accumulating them; record dated facts in the tracker's Log.

## Prototype stages

`TRACKER.md` goals 1 and 6 record the stages. v0 (VMM primitives and an action runner, `primitives/`) is done. 1B, `libvmem` + `vmemd` (`libvmem/`), has the `vmem` backend and the `vmemd` broker done and is on hold since 2026-11-03. Current work (from 2026-11-16, about one week): a basic PyTorch integration (6B allocator, 6C safe remap points, 6D generic `rebalance` call, 6E workload study), the report (goal 7) with Beamer slides (7I), and the 1Biv repeat runs; 6F, 6G, 5B and 5C are future work. Do not build ahead of the current stage. The user drives the experiment, implementation, testing, and writing steps. Do not run that loop on your own initiative.

## Experiments

- Know the scope of the experiment you were asked to run and do not exceed it.
- State assumptions before running. Report results as measured, including negative results.
- Verify claims against the source, the documentation, or a run before asserting them.
- Check the GPU is healthy (see Hardware) before suspecting your code.

## Writing the report

- Write formal, simple academic prose. Follow the `plain-docs` skill: state things directly, no filler, no repeated hedging (collect caveats in one place), concrete numbers and names.
- **Before writing report text, ask the user what to refer to**: which sources, experiments, or sections it should draw on. Do not choose on your own.
- Cite only sources you have verified. Add them to `report/references.bib` and cite with `\citep{}`.
- Everything under `experiments/` is scratch work that will be cleaned up or discarded. Never cite it as established fact. Attribute it as this project's preliminary observation.
- Build with `cd report && make`. The built `report/report.pdf` is committed.

## Domain primer

Facts come from the CUDA Programming Guide unless marked. **[Observed]** means seen in this project's experiments: a working assumption, not an established fact.

**Unified Memory (UVM)**

- `cudaMallocManaged` returns one pointer valid on host and device. The driver migrates pages on demand.
- Behaviour depends on the platform. This machine is the full-support, software-coherent case (page-fault based). Hardware-coherent platforms (for example Grace Hopper with NVLink-C2C) behave differently.
- Hints are advisory: `cudaMemAdvise` (preferred location, accessed-by, read-mostly) and `cudaMemPrefetchAsync` (stream-ordered asynchronous migration).
- Residency and eviction are decided by the driver for the whole device, not per process.

**Virtual Memory Management (VMM)**

- Driver API (`-lcuda`, explicit `cuInit` and context). Allocation is split into steps: `cuMemAddressReserve` (virtual range), `cuMemCreate` (physical handle, `CUmemGenericAllocationHandle`), `cuMemMap`, `cuMemSetAccess`. Teardown: `cuMemUnmap`, `cuMemRelease`, `cuMemAddressFree`.
- Sizes must be multiples of the allocation granularity (`cuMemGetAllocationGranularity`).
- Backing memory is pinned, not migrated by page faults. It can live on the device or on host NUMA memory (`CU_MEM_LOCATION_TYPE_HOST_NUMA`).
- A handle can be exported (`cuMemExportToShareableHandle`, POSIX file descriptor) and imported by another process.
- **[Observed]** A handle cannot be mapped partially: `cuMemMap` needs offset 0 and the full handle size.
- **[Observed]** No fault handler covers these ranges. A kernel that touches an unmapped address crashes.
- **[Observed]** Cross-process writes have no automatic ordering. Synchronise before handing off.

**Related**

- PyTorch's caching allocator with `expandable_segments` is built on VMM. Details: `experiments/pytorch-vmm-study/` (`STUDY-GUIDE.md`, on branch `pytorch-study`).
- PyTorch extension points (read in source at `f904ab8`, not run): `CUDAPluggableAllocator` + `change_current_allocator` (before the first CUDA allocation) sends every CUDA storage through two C functions, and the stats calls (`memory_allocated()`) then fail; `MemPool(allocator, no_split=True)` + `use_mem_pool` keeps the caching allocator but routes the current thread only; `TorchDispatchMode` sees every eager op, and `torch/cuda/_sanitizer.py` derives per-op read and write sets from the schema; `saved_tensors_hooks` sees tensors saved for backward. The PyTorch source is a shallow clone outside the repo, not tracked.
- `cudaMallocAsync` memory pools, MPS, and MIG are the usual points of comparison.

## Hardware and toolchain

- RTX 4050 Laptop (compute capability 8.9, 20 SMs, about 5.7 GB, 2 copy engines), CUDA 13.0 (`nvcc` 13.0.88), driver 580. Host NUMA-backed VMM works.
- `nvidia-smi` can look healthy while CUDA is broken. If CUDA reports error 999 or "unknown error", run `journalctl -k | grep -i Xid`. A driver fatal error needs a reboot.

## Layout

```
report/        LaTeX report (TMLR-style); make -> report/report.pdf
primitives/    v0 (done): src/vmem.cuh (per-process vmem::Manager), src/runner/ (.vm action runner),
               actions/*.vm (runner input), tests/testN.cu + fuzz.py (test4.cu: remap race), bin/ output
libvmem/       allocator apps call (1B): src/libvmem.cuh (SmallPool, LargePool), src/backends/ (cuda, uvm, vmem),
               src/protocol.h + daemon/vmemd.cpp (vmemd broker), tests/ (test1.cu, test2.cu take the backend letter c u v d; workload.cuh: churn, gemm, image; daemon/ for vmemd, stress and workload tests; README.md describes, RESULTS.md measures), analysis/ (memtrace CSVs and plots: make trace-all, make plot-traces),
               torch/ (torch-vmem, 6B to 6D: alloc.cpp PyTorch allocator on the backends, torchvmem.py install + touch/evict/prefetch,
               tests/ (test_*.py, README.md), bench/ (infer.py, sys.sh, run.py, summarize.py, README.md; results/ untracked),
               README.md; venv with torch 2.14 cu130 in torch/.venv, untracked)
scripts/       memtrace.py (samples VRAM, DRAM and log-line counts while any command runs -> CSV), memplot.py (overlays CSVs)
TRACKER.md     authoritative goals, subgoals, status, current stage
notes/         short human notes; notes/artifacts/ holds long-form research for Claude
experiments/   scratch experiments: VMMVector (growable vector on VMM),
               VMMRemapShared (remap primitive + multi-process allocator),
               VMMSlab, lookups (tracker goal 2 probes), vmm-latency (5A), pytorch-vmm-study,
               warmups (small kernels and device probes), dbg
references/    README.md with links; local-only PDFs are not tracked
```

Branches: `main` is the published branch; `vmemd-slab` is the pushed working branch for 1B; `vmemd-client` (from it, local until the user pushes) holds the `vmemd` client and test work. `vmm-experiments` holds earlier experiments and stays local unless the user says otherwise; `pytorch-study` is retired.

## Build and run

No top-level build. Each directory is standalone:

```
cd primitives && make test N=1       # also: make run N=1 (runner on actions/test1.vm), make fuzz, make debug
cd libvmem && make test N=1c         # allocator tests: 1c 1u 1v 1d 2c 2u 2v 2d (make test-unit: all); make stress (churn), make test-daemon (vmemd); make trace-all (memory traces into libvmem/analysis/); make daemon builds bin/vmemd
cd libvmem && make torch             # torch-vmem: bin/libtorchvmem.so; make test-torch runs torch/tests/test_*.py on cuda uvm vmem
cd experiments/VMMVector && make && ./main 1000000 4 6
```

Others: `nvcc file.cu -o out` (add `-lcuda` for driver-API code).

## Conventions

- `common.cuh` (experiments): `CUDA_CHECK` for runtime calls, `CU_CHECK` for driver calls, `DPRINT` under `-DDEBUG`. `primitives/src/vmem.cuh` instead throws `vmem::Error` via `VMEM_CU`.
- C++17 (`primitives/`: C++20). The driver API needs an explicit `cuInit` and primary context (see `init_driver_state` in `VMMVector/main.cu`).
- Code comments: short lowercase one-liners, `// ---- section ----` separators; guide the reader, put details in the README.
- `.gitignore` is allowlist-style: add extensions explicitly to track them. `*.txt` files are captured run output, not source; experiment results are tracked only as `experiments/**/results/*.csv` and `*.png`, and memory traces as `libvmem/analysis/*.csv` and `*.png`.

## Git and files

- Commit only when asked. Never force-push or rewrite history unless the user explicitly asks.
- Other sessions may be working in the repository. Check `git status` and re-read a file before editing it, and never revert changes you did not make.
- Do not track PDFs other than `report/report.pdf`, nor tool state (`.claude/`, `.serena/`, `.vscode/`), nor `HANDOFF.md` (local session handoff; read it at session start if present).
- Keep the `Co-Authored-By` trailer on commits. Omit `Claude-Session` links: they are private.
