# PyTorch caching-allocator study

This folder studies how PyTorch's CUDA caching allocator manages GPU memory
and how its `expandable_segments` option uses CUDA's Virtual Memory
Management (VMM) API. It serves the report's allocator section and informs
the `libvmem` design: it shows what an existing production allocator does
with VMM and what it leaves out (device-to-host remapping, cross-process
sharing, residency hints).

The work is exploratory. Results come from one machine and are preliminary;
in the report they are attributed as this project's own observations.

## Contents

| File | Purpose |
|---|---|
| `STUDY-GUIDE.md` | Self-reading guide: allocator structure, source walkthrough with line numbers, VMM call map, memory diagrams for expandable off and on, observation tools, experiments, limitations, links. |
| `allocator_lab.ipynb` | Test generator and runner, plus the three experiments as cells. |
| `env_check.py` | Checks the PyTorch and CUDA setup and that `expandable_segments` and the snapshot APIs are available. Run it first. |
| `../../references/cited/CUDACachingAllocator-main-2026-09.cpp` | Copy of PyTorch's `c10/cuda/CUDACachingAllocator.cpp`, the source that the guide's line numbers refer to. |

Generated, untracked folders next to the notebook: `dumps/<test>/NNN.pickle`
(memory snapshots) and `generated_tests/` (the scripts the notebook writes).

The source copy comes from the PyTorch repository, which is distributed under
a BSD-style licence
(<https://github.com/pytorch/pytorch/blob/main/LICENSE>). The upstream commit
was not recorded.

## Setup

```
source <path-to-venv>/bin/activate     # a venv with a CUDA build of PyTorch
cd experiments/pytorch-vmm-study
python env_check.py
```

Open `allocator_lab.ipynb` from this folder so that the relative `dumps/` and
`generated_tests/` paths resolve here.

## Running tests from the notebook

The notebook defines four helpers. Each test runs in a fresh process, so the
`expandable_segments` setting takes effect without restarting the kernel.

| Helper | Use |
|---|---|
| `make_test(name, lines, expandable=False)` | Writes `generated_tests/<name>.py`: setup code, then each entry of `lines` followed by a snapshot named `<name>/NNN`. Returns the pickle paths. |
| `run_test(name)` | Runs that script in a subprocess and returns the pickles produced. Clears the test's old dumps first. |
| `show(pkls, trace=False, idx=[-1])` | Prints `segsum` (and `trace`) for chosen snapshots: `[-1]` is the last, `[]` all, or a list such as `[0, 2, -1]`. |
| `viz_hint(pkls)` | Prints the path of the last pickle, the viewer URL and what the viewer shows. |

Use a different test name for each allocator configuration. The last pickle
holds the whole event history, so one upload to the HTML viewer is enough.

The experiment cells run experiments 1 to 3 from `STUDY-GUIDE.md` (section 10)
for both configurations.

## Direction

### Workloads to run

Tensor sizes should be multiples of 2 MiB. Requests of 1 to 10 MiB get a
20 MiB segment with expandable off, so small tensors split it visibly. Run
each workload with `expandable=False` and `expandable=True`.

- [ ] Fresh allocation: `a = T(4)`
- [ ] Split: `b = T(4)` (same segment, no new one)
- [ ] Freed but cached: `del a` (allocated drops, reserved does not)
- [ ] Merge: `del b` (the freed blocks show as one)
- [ ] Reuse: `c = T(4)` (same address, no new segment)
- [ ] Forced release: `del c`, then `torch.cuda.empty_cache()`
- [ ] Growth with expandable on: keep allocating 4, 8, 16, 32 MiB tensors
- [ ] Release under pressure: cap the memory fraction, fill it with cached
      blocks, then request something larger

### What to look at

- [ ] `segsum`: segment count and size, where the free gaps sit, and how the
      picture changes across split, free and merge.
- [ ] `trace`: `segment_alloc` only on first use, no driver events on a plain
      free or reuse, `segment_free` (off) or `segment_unmap` (on) on
      `empty_cache`. Splits and merges are not events; compare block sizes
      between snapshots.
- [ ] HTML viewer: Active Memory Timeline, Active Cached Memory Timeline,
      Allocator State History. Check how expandable-on runs are drawn.
- [ ] Note what the viewers cannot show (block pools, `prev`/`next` links,
      unmapped ranges, physical pages) and draw those by hand.

### Open items

- [ ] Run experiment 2 with a second, unrelated busy stream (see
      `STUDY-GUIDE.md`, section 10).
- [ ] Test the effect of the large segment size setting on pinning.
- [ ] Produce report figures: `segsum` text for two or three key steps and
      screenshots for the same steps, off and on, plus one hand-drawn figure
      per configuration. Copy them to `report/figures/`.

## Status

Source study and the three experiments are done. Hands-on runs with the
viewers are pending.
