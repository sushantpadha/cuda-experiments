# vmm-strace

This experiment checks which VMM calls reach the kernel driver. Each program prints a `== step` marker before every driver call, and `strace` records the ioctls that the call issues. Results are from one machine: RTX 4050 Laptop, CUDA 13.0, driver 580.178.04.

- `basic.cu` runs each call once, on one device chunk and then one `HOST_NUMA` chunk.
- `patterns.cu` repeats the calls 3 times per process. It covers:
  - sizes of 2 MiB, 64 MiB and 1 GiB;
  - four handles mapped behind one range;
  - changing access from read-write to read-only and back;
  - a device-to-host remap at the same address;
  - a map that is undone before set access.
- `summarize.py` lists the ioctls under each marker, and checks that several traces agree.

```
./run.sh    # builds, traces basic once and patterns 5 times, writes results/
```

`results/basic.txt` and `results/patterns.txt` are raw traces. `results/summary.txt` is the per-step summary of `patterns`, followed by the agreement check.

## Result

The 5 traces of `patterns` were identical.

| Call | Ioctls |
|---|---|
| `cuMemAddressReserve`, `cuMemMap`, `cuMemAddressFree` | none |
| `cuMemCreate` | one RM alloc on `/dev/nvidiactl` |
| `cuMemSetAccess` | `UVM_CREATE_EXTERNAL_RANGE` and `UVM_MAP_EXTERNAL_ALLOCATION` on `/dev/nvidia-uvm`, once per mapped handle; a host chunk adds one RM call first |
| `cuMemSetAccess` on a range that already has access | `UVM_FREE`, then the pair above, per handle |
| `cuMemUnmap` | `UVM_FREE` per mapping that had access |
| `cuMemRelease` | one RM free |

Reserve and map stay in `libcuda`. A map that is undone before set access never reaches the kernel. Set access is the call that makes `nvidia-uvm.ko` write the GPU page-table entries.

The UVM ioctl numbers come from `nvidia-uvm/uvm_ioctl.h` in the driver source. The RM codes (`0x2b` alloc, `0x29` free, `0x34` dup object) are not checked against the source. `strace` sees only system calls, so work done through shared memory would not show. `../are-we-dead/` gives a separate check: on this machine, a read of a range mapped with `PROT_NONE` faults as `FAULT_PDE` (Xid 31), the same as an unmapped range.
