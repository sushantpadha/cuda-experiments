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