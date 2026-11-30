# VMMVector

A growable vector on the CUDA VMM driver API, following the growing-vector example in NVIDIA's VMM blog post. It reserves one virtual range up front and maps physical chunks into it as the vector grows, so the base address never changes. This was the project's first VMM experiment; `../VMMRemapShared/` builds on it.

## Files

| File | What |
|---|---|
| `vmm_vector.cuh` | `VMMVector<T>`: reserve, `push_back`, `resize`, chunk map/unmap, `retain_last` (how many empty chunks stay mapped when the vector shrinks; -1 keeps all) |
| `main.cu` | six tests: push_back + kernel, shrink with `retain_last` 0, 2 and -1, regrow; checks values on the host |
| `common.cuh` | `CU_CHECK`, `CUDA_CHECK`, `DPRINT` (under `-DDEBUG`) |
| `out_device.txt`, `out_host_numa.txt` | captured debug runs of `./main 1000000 4 6` with device and with host NUMA backing |

## Build and run

```
make                       # ./main
make -B debug              # -g -G -DDEBUG, prints [DBG] lines (-B: rebuild a non-debug ./main)
./main <vec_len> [chunk_MB] [n_tests]   # defaults: chunk 16 MiB, all 6 tests
./run.sh                   # debug build, then ./main 1000000 4 6
```

Backing memory is device memory by default. `out_host_numa.txt` came from constructing the vector with `use_device = false` in `main.cu`, which backs it with pinned host memory (`CU_MEM_LOCATION_TYPE_HOST_NUMA`). The NUMA node id is hard-coded to 0, which matches this machine.

## Notes

- VMM allocates only pinned memory, not managed memory.
- The backing location can be `DEVICE` or `HOST_NUMA`. For host backing, use the NUMA id of the CPU attached to GPU 0 and set the access descriptor to match.
- All six tests pass with both backings. Test times are in the two output files. They come from one debug (`-G`) run each and are not benchmarks.
