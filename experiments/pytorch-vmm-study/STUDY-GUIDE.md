# Study guide: the PyTorch CUDA caching allocator

A self-contained guide to how PyTorch's CUDA caching allocator manages GPU
memory, how `expandable_segments` uses the VMM API, and what the
experiments in this folder show. Read it top to bottom once, then use the
sections as reference. `README.md` explains the folder and the hands-on
runs.

All line numbers refer to the checked-in copy
[`CUDACachingAllocator-main-2026-09.cpp`](../../references/cited/CUDACachingAllocator-main-2026-09.cpp) (5578 lines). Names
with a trailing underscore such as `DriverAPI::get()->cuMemCreate_` are the
wrappers through which the file calls the driver, so searching for plain
`cuMemCreate(` finds nothing.

## Contents

1. Overview and terminology
2. Data structures
3. The allocation path
4. The free and release path
5. Expandable segments
6. Memory state with expandable off and on
7. What expandable segments change
8. What PyTorch does not do
9. Observing the allocator
10. Experiments
11. Suggested study path
12. Limitations
13. Links

---

## 1. Overview and terminology

The allocator has two layers.

**Bookkeeping layer (independent of VMM).** Every allocation is a *block*.
Blocks live inside *segments*. Free blocks are indexed by one of two *block
pools*: small (requests up to 1 MiB) and large (everything else). `malloc`
searches a pool for the best-fitting free block, splits it if the remainder
is worth keeping, and returns the piece. `free` marks the block free, merges
it with free neighbours and returns it to the pool. The common path makes no
driver call. Blocks merge only within one segment.

**Segment layer (where VMM enters).** A segment is the memory that blocks are
carved from. It is one of two kinds:

| | plain segment (expandable off) | expandable segment (expandable on) |
|---|---|---|
| created by | one `cudaMalloc` | one `cuMemAddressReserve` for the whole range, physical pages mapped on demand |
| grows by | allocating another segment | mapping more pages in the same address range |
| returned by | `cudaFree` of the whole segment | `cuMemUnmap` and `cuMemRelease` of whole free pages |

**Terms**

- **Block:** the unit of allocation (one tensor's memory, or a free fragment).
- **Segment:** the unit the driver knows about: one `cudaMalloc`, or one
  reserved address range.
- **Block pool:** an index of free blocks, not a memory region. It spans many
  segments. Pools never share memory.
- **Page (expandable only):** one `cuMemCreate` handle of `segment_size_`
  bytes: 2 MiB in the small pool, 20 MiB by default in the large pool. It is
  not the hardware page size (2 MiB). A handle cannot be split after
  mapping, and mapping cost grows with the number of handles, so the large
  pool uses fewer, larger handles.
- **Cached-but-unreleasable memory:** memory the allocator holds and cannot
  give back or use, because a live block pins it. Informal usage calls this
  a "leak"; it is not one, since nothing is unreachable.

Expandable segments are used only on the default pool, not in CUDA-graph
private pools.

---

## 2. Data structures

- `Block`, `:227`. Fields: `size`, `ptr`, `pool`, `allocated`, `mapped`
  (false for address space with no physical pages, expandable only),
  `prev`/`next` (neighbours in the same segment, used for split and merge),
  `expandable_segment_`. `requested_size` may be smaller than `size` when the
  allocator did not split the leftover.
- `BlockPool`, `:204`. Three sets:

  | set | contents |
  |---|---|
  | `blocks` | free, mapped blocks, ordered by size then address (the best-fit index) |
  | `blocks_by_addr` | the same blocks ordered by address |
  | `unmapped` | unmapped address ranges of expandable segments, ordered by address |

  `unmapped` is empty when expandable segments are off. A range enters it
  when a segment is created (the whole reservation), when mapping a request
  leaves an unmapped remainder, and when `unmap_block` returns pages. It
  leaves when the range is mapped, merged into a neighbour, or the segment is
  released. `find_expandable_block` scans it to decide where to grow.
- With expandable on, each (pool, stream) pair gets its own segment, created
  when no existing one has room. The small pool is normally one segment. The
  large pool can have several.

---

## 3. The allocation path

### Call sequence

```
malloc(orig_size, stream)                                   :1804
 ├─ prepare_for_malloc                                      :1775  process stream events
 ├─ round_size                                              :3180  up to a multiple of 512 B
 ├─ get_pool                                                :3776  small if size <= 1 MiB, else large
 ├─ get_allocation_size                                     :3830  2 MiB / 20 MiB / rounded up to 2 MiB
 │
 ├─ 1. get_free_block                                       :3840  best fit in pool.blocks
 │      └─ on failure: trigger_free_memory_callbacks, retry :3900
 ├─ 2. no block found:
 │      ├─ garbage_collect_cached_blocks                    :3909  only if the GC threshold is set
 │      └─ alloc_block                                      :3976
 │           ├─ off: cudaMalloc(alloc_size), new segment    (SEGMENT_ALLOC)
 │           └─ on:  try_allocate_expandable_block          :3598
 │                     ├─ find_expandable_block             :3463  scan pool.unmapped, or create a segment
 │                     └─ map_block                         :3523  cuMemCreate, cuMemMap  (SEGMENT_MAP)
 ├─ 3. still none, retry chain in this order:
 │      ├─ try_mempool_fallback
 │      ├─ release_available_cached_blocks, alloc_block     :4134
 │      ├─ release_cached_blocks, alloc_block (retry)       :4191
 │      └─ OOM error                                        (OOM event)
 ├─ should_split                                            :3810
 └─ alloc_found_block                                       :2207  split, mark allocated, ALLOC event
```

`alloc_found_block` splits by creating a new `Block` for the allocated head
and shifting the original block to be the remainder, which it inserts into
the pool.

### Sizes

`round_size` rounds every request up to a multiple of `kMinBlockSize`
(512 B), or to a power-of-two division if configured.
`get_allocation_size` gives the segment size used when a new segment is
needed with expandable off:

| request | pool | new segment size |
|---|---|---|
| up to 1 MiB | small | 2 MiB (`kSmallBuffer`) |
| 1 MiB to below 10 MiB (`kMinLargeAlloc`) | large | 20 MiB (`large_segment_size()`) |
| 10 MiB and above | large | request rounded up to a multiple of 2 MiB (`kRoundLarge`) |

With expandable on, `alloc_block` passes the request size, and
`ExpandableSegment::map` rounds it up to whole pages.

### `get_free_block`

`lower_bound` on the (size, address)-ordered free set returns the smallest
free block that fits, on the right stream. Two oversize guards
(`:3880-3887`) stop a large block being handed to a small request (unless it
is at least `max_split_size`) and stop a block much larger than requested
being returned (`max_non_split_rounding_size`). With expandable on, a block
that is followed by unmapped address space is compared by its expandable
size, meaning its own size plus the unmapped range after it.

### `should_split`

| case | split when |
|---|---|
| pool marked no-split (CUDA-graph private pools) | never |
| small pool, or expandable segment | remainder >= `kMinBlockSize` (512 B) |
| large pool, plain segment | request < `max_split_size` and remainder > `kSmallSize` (1 MiB) |

The rule differs because a fragment in an expandable segment can later merge
back with its neighbours, so splitting is reversible. In a plain large-pool
segment a sliver is permanent, so the allocator splits only when the
leftover could serve a later large request. `max_split_size` defaults to
unlimited, so in practice the large-pool rule is `remainder > 1 MiB`. Its
purpose is to keep very large blocks whole when a user sets it.

### Requests of 1 MiB or less

A request goes to the small pool, is rounded to a multiple of 512 B (a
1-byte tensor takes 512 B), and is served from a 2 MiB segment (off) or 2 MiB
pages (on). The remainder is split off whenever it is at least 512 B, so many
small tensors share one segment. PyTorch's own small allocations (scalars,
RNG state) also land here, which makes the small pool noisy in snapshots.

### Constants

| constant | value | meaning |
|---|---|---|
| `kMinBlockSize` | 512 B | minimum size and rounding unit |
| `kSmallSize` | 1 MiB | largest small-pool request |
| `kSmallBuffer` | 2 MiB | small segment size and small page size |
| `kMinLargeAlloc` | 10 MiB | threshold for request-sized segments |
| `kRoundLarge` | 2 MiB | rounding for requests of 10 MiB and above |
| large segment or page size | 20 MiB | `large_segment_size()`, configurable |

The first five live in the header, not in the `.cpp`.

### Worked example: a 4 MiB request, expandable on, empty large pool

1. `get_free_block` finds no free mapped block.
2. `find_expandable_block` returns the unmapped range (creating the segment if
   needed). `map_block` maps `min(range size, 4 MiB)`, which
   `ExpandableSegment::map` rounds up to one 20 MiB page. The rest of the
   range stays an unmapped block in `pool.unmapped`.
3. `should_split` finds a 16 MiB remainder (at least 512 B) and splits it: a
   4 MiB allocated block and a 16 MiB free, mapped block in `pool.blocks`.

```
before: [//////////////////// unmapped ////////////////////////]
map:    [ 20 MiB mapped ][//////////// unmapped ///////////////]
split:  [ #### 4 MiB ][ .... 16 MiB free ....][///// unmapped ///]
```

With expandable off the first 4 MiB request reaches the same state, from a
20 MiB `cudaMalloc` segment. The modes differ only once memory grows.

---

## 4. The free and release path

### `free`

`free` (`:2596`) calls `free_locked` (`:2533`), which records
`FREE_REQUESTED`. If the block was used on other streams, events are inserted
and the free is deferred (`insert_events`). Otherwise `free_block` (`:3637`)
merges the block with free neighbours through `try_merge_blocks` (`:3715`),
reinserts it into its pool and records `FREE_COMPLETED`. No driver call
happens. Merging requires the same segment, adjacent addresses and both
blocks free.

### `release_cached_blocks`

`release_cached_blocks` (`:4191`) returns cached memory to the driver. It is
called by `torch.cuda.empty_cache()` (through `emptyCache`, `:2701`) and as
the last step of the retry chain in `malloc`, after `alloc_block` and the
cheaper `release_available_cached_blocks` have failed. On the retry path it
counts as an allocation retry.

For the default pool, when no CUDA-graph capture is running, it:

1. calls `synchronize_and_free_events`, which waits (`cudaEventSynchronize`)
   on pending events of blocks used across streams so they return to the pool;
2. calls `release_blocks` (`:4381`) for the large and small pools:
   - expandable off: a free block with no `prev` and no `next` is a whole,
     unsplit segment and is `cudaFree`d (`release_block`, `:4251`). A segment
     with any live block is skipped;
   - expandable on: `unmap_block` (`:4303`) runs on every free block. If the
     segment becomes a single block, `release_expandable_segment` (`:4237`)
     deletes it and frees the address range (`cuMemAddressFree`).

`release_available_cached_blocks` (`:4134`) is the targeted variant. It does
nothing unless `max_split_size` is set, and frees only oversize blocks.

### What `unmap` releases

`ExpandableSegment::unmap` (`:647`) unmaps only pages that lie entirely inside
the free range: it rounds the start up and the end down to page boundaries,
and returns size 0 when no whole page fits. Partial edges stay mapped and
become separate free blocks (`before_free`, `after_free` in `unmap_block`).
A page containing any live block is never released. In the example above, the
16 MiB free block starts inside the first page, contains no whole page and is
not unmapped while the 4 MiB block lives.

`unmapHandles` (`:1008`) calls `cudaStreamSynchronize` on the segment's
stream (`cudaDeviceSynchronize` if it has none) before `cuMemUnmap` and
`cuMemRelease`, because those calls do not always synchronise. It then
always releases the physical handle: there is no path that keeps a handle for
a quick remap. Growing the segment again creates a new handle with
`cuMemCreate`. Upstream issue #166116 argues for retaining handles.

---

## 5. Expandable segments

Implemented by `struct ExpandableSegment` (`:416`), guarded by
`PYTORCH_C10_DRIVER_API_SUPPORTED`. A same-named stub at `:1122` is the
fallback for unsupported platforms and shows nothing of the mechanism.

| operation | driver calls | where |
|---|---|---|
| construct: reserve address range | `cuMemAddressReserve` | `:498` |
| `map(range)`: back pages | per page `cuMemCreate` (`:600`), then `cuMemMap` (`:992`), `cuMemSetAccess` (`:972`) | `:523` onwards |
| `unmap(range)` | stream sync, then per page `cuMemUnmap` (`:1031`), `cuMemRelease` (`:1047`) | `:647`, `:1008` |
| destroy | `cuMemAddressFree` | `:902` |
| add a peer GPU | `cuMemSetAccess` again over all mapped ranges | `:890`, `:950` |
| export to another process | `cuMemExportToShareableHandle` | `share`, `:665` |
| import from another process | `pidfd_open`, `pidfd_getfd`, `cuMemImportFromShareableHandle`, own reserve, map | `:824`, `:852` |

- **Reservation size.** The constructor reserves `1.125 x` the device's total
  memory of address space per segment (`totalGlobalMem + totalGlobalMem/8`,
  rounded to whole pages), so each (pool, stream) segment costs that much
  address space but no physical memory. The extra eighth allows unmapping
  pages early in the segment and mapping them at the end. Importing a handle
  reserves it again per import (upstream issue #186213).
- **Growth.** New pages are mapped at the lowest address where they fit,
  normally the tail. After an OOM release it first refills earlier holes,
  which encourages fragments to merge (source comment at `:366`).
- **Handles.** A handle cannot be mapped partially: `cuMemMap` needs offset 0
  and the whole handle size. Verified against the CUDA 13.0 header and a test
  program. Chunked allocators therefore create granularity-sized handles.
- **Peer access** is granted per segment, unlike `cudaEnablePeerAccess`,
  which maps every allocation.
- Segments can adopt VMM allocations made by other libraries (RFC #165419).

`VMMVector/vmm_vector.cuh` in this repository makes the same calls in the
same order. It differs in address range sizing (a caller-supplied cap) and in
retaining the last handle on shrink.

---

## 6. Memory state with expandable off and on

Legend: `####` allocated block, `....` free cached block (still backed by
physical memory), `////` unmapped address range.

### Expandable off: each segment is its own `cudaMalloc`

```
large_blocks (free blocks only, best fit)
   (4M, A+8M) ─► (6M, C+0) ─► (30M, B+20M)   ordered by size
        │             │              │
Segment A (20 MiB)    │              │      blocks form a prev/next chain
[#### 8M][.. 4M][###### 8M ####]     │      inside one segment; merges
Segment C (6 MiB)     │              │      never cross segments
[........ 6M ........]               │
Segment B (64 MiB) ◄─────────────────┘
[###### 20M ######][........ 30M free ........][### 14M ###]

device address space: [Seg A] ··· [Seg S] ··· [Seg B] ··· [Seg C]
                      every segment fully backed; ··· = address space used by others
```

### Expandable on: one reserved range, pages mapped on demand

```
large_blocks: free mapped blocks     unmapped: address ranges with no pages
   (8M, E+12M) ─► (20M, E+40M)          ( E+60M .. end of reservation )

Segment E: one reservation of about 1.125 x device memory
[#### 12M][.. 8M][###### 20M #####][.... 20M ....][///// unmapped ~5.9 GiB /////]
|<--- page 0 (20M) --->|<--- page 1 --->|<-- page 2 -->|

device: [ p0 ][ p1 ][ p2 ][///////// unmapped /////////]
          │     │     │
          └─────┴─────┴── one cuMemCreate handle each, physical chunks anywhere
```

### Operations on the "on" layout

```
free(tensor)   #### becomes ....; the page stays mapped; neighbours merge
malloc, fits   best-fit block, maybe split; no driver call
malloc, big    cuMemCreate + cuMemMap of the next page(s) at the tail  (SEGMENT_MAP)
empty_cache    fully free pages: cuMemUnmap + cuMemRelease            (SEGMENT_UNMAP)
```

| | off | on |
|---|---|---|
| unit the driver sees | many `cudaMalloc` segments | one range, many page handles |
| unmapped state | none | the `////` ranges |
| merge boundary | segment edge | none (one segment) |
| grow | new segment | map pages at the tail |
| give back | `cudaFree` a whole empty segment | unmap whole free pages |

---

## 7. What expandable segments change

For the small pool and for 1 to 10 MiB requests, what off calls a segment is
the size of what on calls a page, and both are released only when entirely
free. The release granularity there is the same. Two differences remain.

1. **Adjacent free space merges.** Free blocks in neighbouring pages combine
   because they are in one segment and the address range is contiguous. With
   plain segments, PyTorch merges only within a segment, so even two
   `cudaMalloc` segments that happen to be adjacent in address never merge.
   Example: a 15 MiB request can use two adjacent 10 MiB free blocks that
   straddle a page boundary with expandable on, and needs a new segment with
   it off.
2. **Pages differ from segments for requests of 10 MiB and above.** Off
   allocates a request-sized segment, on allocates 20 MiB pages. An 80 MiB
   request maps four pages. If 20 MiB of that region stays live and the other
   60 MiB is free next to the unmapped tail, the next 80 MiB request reuses
   three pages and maps one. Off is pinned by the live block and needs a new
   80 MiB `cudaMalloc` while the old 60 MiB stays cached.

**Where it does not help, or hurts**

- A live block pins its whole page, exactly as it pins a segment with off.
  Small live blocks scattered over many pages retain all of them.
- One large segment can be harder to reclaim than many small ones
  (experiment 3).
- Once a workload reuses cached blocks, both modes behave alike
  (experiment 2).

**Where it helps**

- Growing or varying sizes: pages are mapped at the tail instead of a new
  `cudaMalloc` per new peak (experiment 1).
- Free space that becomes adjacent after frees.
- Cases where a new segment is costly, such as CUDA-graph capture.

Both the merging and the mapping at the tail follow from decoupling address
contiguity from physical placement, which is what VMM provides. The page
size is a design choice of the allocator within the VMM constraint that
handles cannot be split.

---

## 8. What PyTorch does not do

Candidate gaps for the project, as observed in this source copy.

- No remap of backing store between device and host. Pages are device-only
  and `unmap` always frees them.
- No shared allocator state across processes. `share()` moves handles, but
  each process runs its own block allocator over the imported range.
- No handle retention on unmap.
- No residency hints or priorities.

---

## 9. Observing the allocator

### Events

Every lifecycle event goes through `record_trace()` (`:4564`):

| kind | line | meaning |
|---|---|---|
| `ANNOTATE` | `:1682` | user marker |
| `OOM` | `:1932` | out-of-memory raised |
| `ALLOC` | `:2268` | block handed out |
| `FREE_REQUESTED` | `:2554` | `free()` called, before merge |
| `SNAPSHOT` | `:3137` | snapshot taken |
| `SEGMENT_MAP` | `:3583` | expandable segment grew |
| `FREE_COMPLETED` | `:3644` | after merge, block back in the pool |
| `SEGMENT_ALLOC` | `:4119` | new segment |
| `SEGMENT_FREE` | `:4256` | segment released |
| `SEGMENT_UNMAP` | `:4372` | expandable segment shrank |

Splits and merges are not events. They appear only as changes in block sizes
between snapshots.

### Recording

```python
import torch
torch.cuda.memory._record_memory_history(max_entries=100_000)
run_the_code()
torch.cuda.memory._dump_snapshot("snapshot.pickle")
torch.cuda.memory._record_memory_history(enabled=None)
```

- `enabled="state"` records live blocks only; `"all"` also records events.
  `context` and `stacks` attach Python tracebacks, which is expensive.
- Set `max_entries` explicitly for long runs.
- Set `PYTORCH_CUDA_ALLOC_CONF` before `import torch`. It is read once at
  first CUDA initialisation.
- The last snapshot contains the whole event history since recording began
  (checked: three operations, one final snapshot, all events present), so one
  upload to a browser viewer is enough. Per-step snapshots are needed only
  for text comparisons of intermediate states.
- `torch.cuda.memory._snapshot()["allocator_settings"]` shows the active
  allocator configuration.

### Snapshot structure

```python
{"segments": [{"total_size": ..., "is_expandable": True,
               "blocks": [{"size": ..., "state": "active_allocated"},
                          {"size": ..., "state": "inactive"}]}],
 "device_traces": [...],          # the record_trace() log
 "allocator_settings": {...}}
```

Derived numbers: reserved is the sum of `total_size`; active is the sum of
`active_allocated` blocks; reserved-but-idle is `1 - active/reserved`, which
mixes cache slack with fragmentation. A gap between two live blocks in a
segment view is fragmentation.

The snapshot walks mapped blocks only and reports one segment per contiguous
mapped range. Unmapped address space is absent, and an expandable segment
with holes appears as several segments.

### Viewers

Text, from `torch.cuda._memory_viz`:

- `segsum(snapshot)`: segments as bars of blocks, with free totals. It lists
  only segments of at least 20 MiB.
- `trace(snapshot)`: the event log with short names for segments and
  allocations.

HTML, at <https://pytorch.org/memory_viz> (drag a pickle in; the viewer is
fetched from a CDN, so it needs internet):

- **Active Memory Timeline:** live tensors over time; hover for size,
  address, allocation stack.
- **Active Cached Memory Timeline:** the same at segment level.
- **Allocator State History:** segments and their blocks at each event; the
  best view for splits, merges and fragmentation.

The viewers cannot show block pools, `prev`/`next` links, unmapped ranges or
physical pages. Those belong in a hand-drawn figure.

---

## 10. Experiments

Run from `allocator_lab.ipynb`. Each experiment runs in a fresh process for
both allocator configs, with `set_per_process_memory_fraction` keeping the
footprint to 450 to 850 MB. Each was run twice, on 2026-09-14 and on
2026-09-24 after a reboot, on an RTX 4050 Laptop with torch 2.14.0+cu130. One
run per session; treat all numbers as preliminary.

### Experiment 1: dynamic shapes

Triangle-wave tensor sizes (10 waves, peak 400 MB, 400 alloc/free steps), as
a training loop with variable batch or sequence length produces. Under plain
segments each new peak larger than anything freed so far needs a fresh
`cudaMalloc`, and smaller freed segments are stranded. With expandable
segments the one segment grows.

| | off | on |
|---|---|---|
| `cudaMalloc` calls (`SEGMENT_ALLOC`), both runs | 20 | 0 |
| wall time, 09-14 | 560 ms | 533 ms |
| wall time, 09-24 | 550 ms | 508 ms |

The call count is the clean result. The latency gap (5 to 8%) is modest
because the device is otherwise idle and `cudaMalloc` is cheap here.

### Experiment 2: `empty_cache()` under load

Hypothesis: `cudaFree` synchronises the device and the expandable release path
does not, so `empty_cache()` should stall less with expandable on while work
is queued. The test queues 400 matmuls without syncing, then times one
`empty_cache()`.

| | off | on |
|---|---|---|
| idle | 0.15 to 0.25 ms | 0.13 to 0.21 ms |
| with 485 to 630 ms queued (09-14, 09-24) | 449 ms, 530 ms | 446 ms, 526 ms |

No difference. Reading the source explains part of it: the expandable path
also synchronises, because `unmapHandles` calls `cudaStreamSynchronize` before
unmapping (section 4). The test also frees the previous matmul's own output on
the same stream, so both paths wait for it. A stream-level sync (on) waits
only for its own stream, while `cudaFree` synchronises the device, so a
second, unrelated busy stream might show a difference. That version has not
been run.

### Experiment 3: checkerboard fragmentation

24 blocks of 16 MB, every other one freed so no two freed blocks are
adjacent, then one 130 MB request with the process capped near 500 MB.

| | off | on |
|---|---|---|
| segments before and after the frees | 24 and 24 | 1 and 1 |
| 130 MB request | succeeds | `OutOfMemoryError` |

Same result in every run (3 of 3 each way on 09-14, once on 09-24). With
plain segments each block owns a segment, so freeing one leaves a wholly
empty segment that `release_cached_blocks` can `cudaFree` and replace with a
130 MB segment. With expandable segments all 24 blocks share one segment;
each freed slot sits between live blocks, nothing merges, and growth would
pass the cap. The result depends on where the frees fall, not on total free
bytes, and does not show in a percentage metric.

The opposite direction (expandable avoiding an OOM that plain hits) could
not be built with `set_per_process_memory_fraction`, because
`release_cached_blocks` eventually reclaims stranded whole segments.

An earlier generic stress test reported reserved-but-idle memory of 17.1% (off)
and 17.2% (on). The number is correct and uninformative. Only the segment
count (about 91 against 1) carried information.

---

## 11. Suggested study path

1. Read sections 1 to 5 next to the source until the sequence `malloc`,
   split, `free`, merge, and `map`/`unmap` is clear.
2. Derive the outcome of experiment 3 yourself from `try_merge_blocks` and
   `release_blocks` before rerunning it.
3. Run the workloads listed in `README.md` and compare each snapshot with the
   diagrams in section 6.
4. Run the second-stream version of experiment 2 (section 10).
5. Test the `large_segment_size` setting and its effect on pinning.
6. Read the upstream issues in section 13.
7. Decide which of the gaps in section 8 the `vmadvise` design addresses.

---

## 12. Limitations

- All measurements are from one machine and one run per session; experiment 3
  was repeated only on 09-14. Report variance before using any number in the
  report.
- Experiment 2 has a confounded design (same-stream free), and its
  explanation combines source reading with measurement.
- Line numbers apply only to the checked-in copy. Its upstream commit was not
  recorded, so it cannot be tied to a PyTorch revision. PyTorch is
  distributed under a BSD-style licence
  (<https://github.com/pytorch/pytorch/blob/main/LICENSE>).
- Section 8 reflects this copy; PyTorch changes quickly, so check `main`
  before stating a gap as current.
- `garbage_collect_cached_blocks`, `try_mempool_fallback` and `insert_events`
  were not read in detail.
- The HTML viewer's script is fetched at view time, so its rendering of
  expandable segments was not checked.
- These experiments are scratch work. In the report, present them as this
  project's preliminary observations.

---

## 13. Links

- Source: <https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDACachingAllocator.cpp>
- Allocator configuration (`PYTORCH_CUDA_ALLOC_CONF`): `c10/cuda/CUDAAllocatorConfig.h`
- PyTorch DevLog, when does fragmentation occur:
  <https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/>
- Docs, optimizing memory usage:
  <https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf>
- Docs, memory snapshots: <https://docs.pytorch.org/docs/stable/torch_cuda_memory.html>
- `torch/cuda/memory.py` and `torch/cuda/_memory_viz.py`:
  <https://github.com/pytorch/pytorch/blob/main/torch/cuda/memory.py>,
  <https://github.com/pytorch/pytorch/blob/main/torch/cuda/_memory_viz.py>
- Zach DeVito, Debugging PyTorch memory use with snapshots:
  <https://zdevito.github.io/2022/08/16/memory-snapshots.html>
- Zach DeVito, Visualizing PyTorch memory usage over time:
  <https://zdevito.github.io/2022/12/09/memory-traces.html>
- PyTorch blog, Understanding GPU Memory 1:
  <https://pytorch.org/blog/understanding-gpu-memory-1/>
- Issues: [#166116](https://github.com/pytorch/pytorch/issues/166116) (retain
  handle on unmap), [#186213](https://github.com/pytorch/pytorch/issues/186213)
  (address range reserved per import),
  [#165419](https://github.com/pytorch/pytorch/issues/165419) (adopt external
  VMM allocations)
- NVIDIA, Introducing Low-Level GPU Virtual Memory Management:
  <https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/>
- CUDA Driver API, Virtual Memory Management:
  <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html>
- CUDA Programming Guide, Extended GPU Memory:
  <https://docs.nvidia.com/cuda/cuda-c-programming-guide/egm.html>
- Bruce-Lee-LY, Nvidia GPU Virtual Memory Management:
  <https://bruce-lee-ly.medium.com/nvidia-gpu-virtual-memory-management-7fdc4122226b>
- GMLake (ASPLOS 2024): <https://arxiv.org/pdf/2401.08156>
- vTensor: <https://arxiv.org/pdf/2407.15309>
- antgroup/glake: <https://github.com/antgroup/glake>
