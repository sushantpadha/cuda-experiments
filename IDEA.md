# Ideas

- TODO1 Goal: emulate OS page swapping
    - store registry of all allocated tensors -- hooks into alloc/free of tensors
    - last-use event of a tensor -- hooks into use and done events of tensors
    - under some condition (memory usage too high etc) call `rebalance`
    - have it copy data from VRAM to DRAM as per OS page swapping semantics
    - handle "page faults", someone else writing the memory should cancel the copy... trigger the method again? or assume the caller will trigger it again?
    - swap when done (ideally can eagerly copy over pages to DRAM, and swap only on `rebalance` call, this is a later feature/optimization and needs tweaking to control memory usage)

- TODO2 QUESTION can u determine if a use is read/write on the tensor?

- TODO3 Study memory usage patterns and identifiers of autograd, and other cases, handle allocation separately

- TODO4 For ML workloads, pixie probably tackles this EXACT problem when it says ballooning!

- TODO5 Find another workload where we can try to optimize (for future plans)

## REPORT GOALS

0. read report; verify the justifications; verify the references and links

1. mention the scheme in benchmark for torch and why its optimal

2. table to list pros and cons of torchvmem and base pytorch pluggable allocator:
    - pro 1: allows using host + device memory in workloads that go beyond VRAM. this is fundamentally missing. some pytorch code will just OOM when DRAM is available.
    - pro 2: allows fairer and probably faster net runtime in multi-tenant applications
    - cons: added overhead of tracking chunks in backend
    - cons: caching semantics are lost when talking to backend (next steps address this) leading to suboptimal placement decisions
    - pros?: if writing hints is an issue with vmem, using uvm gives you just the pro 1 without need for extra code... vmem will be better tho after rebalance is implemented

3. steps of mesauring this improvement
    - level 1 is to just see what tv makes feasible...
    measure torch with offloads as optimal vs basic tv vs tv with hints
        - here torch vs uvm vs vmem-max-hints are the relevant fields, bolden them
    - try same at different token counts to see compute vs memory bound
        - measure compute time seperately for each first
    - level 1.5 is to see if the added overhead is significant when working set is VRAM resident
    - level 2 is to compare on multi-tenant WITH vram limits set appropriately; two identical inferences
        - multiple torch programs vs sequential in one torch program vs tv vmemd vs tv uvm
        - also compare w/ and w/o hints; keep the pinned buffer always
        - ideally hope to see some improvement even w/o hints... remember multiple torch programs will most likely not run!
    - level 2.5 is same as above but both run different workloads, one more batchy and spikey (occassionally WS goes beyond VRAM cap) and the other slow and consistent (WS sits right on VRAM cap) --- need to map this to a real world scenario
    - NEXT STEPS level 3 is to repeat both the above with two-phase move that overlaps as much as possible but reqires tapping into dispatcher hooks
    - NEXT STEPS level 4 requires new code: smart rebalance: reorganize within one process
    - NEXT STEPS level 5 requires new code: same as above but with multiple processes WITH vram limits set
    - NEXT STEPS level 6 requires new code: regain: make broker actively force backend to move data

4. hence major code changes are to implement:
    - add a way to smartly catch touches and hence implement two-phase move
    - tracking last uses and next uses more smartly
    - using those events to build detailed bookkeeping of allocations
    - use those to implement rebalance call
    - merge allocator with backend state to allow {cached?} x {device/pinned-dram/new-dram} to be dynamic

---

- a very long term goal im not even stating in report coz idk how to frame it well is to do all this dynamically, i.e., in classic networks fashion, figure out optimal sizes of pinned buffers (via observed access pattern), vram-dram limits across processes (via priorities), to get close to optimal hand-written memory managed performance

- need to study workloads here and get a reasonable baseline coz hand-written software and problem-specific hardware are always real things and there's an arbitrary degree of performance you can target while keeping generality above a certain threshold