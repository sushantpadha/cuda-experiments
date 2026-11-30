# libvmem v0 primitives

This folder is the first stage of libvmem. `src/vmem.cuh` is a header-only `vmem::Manager` that wraps the CUDA VMM driver API in blocking, error-checked calls, and `bin/runner` runs `.vm` action files on one Manager. The tests here showed that a chunk cannot be remapped while a kernel may touch it (`tests/test4.cu`), so the allocator in `libvmem/` moves chunks only after the app has synchronized.

## Layout

```
src/vmem.cuh        the Manager (header only)
src/pattern.cuh     fill/check kernels: word i = k * (i + 1); shared by runner and tests
src/runner/         the action runner, one file per part (entry point src/runner/main.cu)
actions/            .vm action files: input for the runner
tests/              testN.cu (C++ on the Manager), test4.sh (repeats test 4), fuzz.py (runner vs. a model)
bin/  logs/         build output and runner logs (not tracked)
```

A test checks something and passes or fails on its own (`tests/testN.cu`, `tests/fuzz.py`). An action file is a script of Manager calls that the runner executes and logs (`actions/*.vm`). `actions/test1.vm` and `actions/test2.vm` replay `tests/test1.cu` and `tests/test2.cu` as actions.

## Build and run

You need `nvcc` with C++20 support (tested with CUDA 13.0) and a GPU with VMM and host NUMA support. The makefile builds for the local GPU (`-arch=native`); override with `make ARCH=-arch=sm_89`.

```
make                    # bin/runner
make test N=1           # build and run tests/test1.cu
make test N=2 ARGS=-d   # tests/test2.cu with state dumps
make test N=3 ARGS="12 24"
make test N=4 ARGS="64 2000 4"
tests/test4.sh 20       # test 4 in 20 separate processes, outcomes tallied
make run N=1            # bin/runner on actions/test1.vm; ARGS passes runner flags
make fuzz               # tests/fuzz.py; ARGS="-n 200" for more programs
make debug              # clean rebuild of bin/runner with -g -G -DDEBUG
```

| Test | Checks |
|---|---|
| `test1.cu` | basic workflow: reserve, create, map, fill, remap to host and back, check, tear down |
| `test2.cu` | every call, data across remaps, error paths |
| `test3.cu` | timing: remap a MiB to host vs. `cudaMemcpyAsync` b MiB (sizes in MiB, default 12 24) |
| `test4.cu` | remap racing a running kernel; it crashes or loses writes. Args: chunk MiB, kernel passes, round trips. Exit 0 OK, 1 CORRUPT, 2 CRASH |
| `fuzz.py` | random `.vm` programs; a model of the Manager's rules predicts which lines fail, and the runner must agree on every line |

## Manager API

There is one `Manager` per process, and it owns only that process's memory. It is not a shared allocator or a daemon.

| Call | Does | Returns |
|---|---|---|
| `Manager(Options)` | `cuInit`, primary context, checks VMM and host-NUMA support, granularity | |
| `reserve(size)` | reserve a virtual range | base VA |
| `create(size, Loc::Device \| Loc::Host)` | physical memory on the GPU or in pinned host memory | `ChunkToken` |
| `map(tok, va)` | map inside a reservation, grant device read/write | `va` |
| `unmap(tok)` | unmap from its stored address | that address |
| `remap(tok, Loc)` | move a mapped chunk, same VA, data copied; prints and does nothing if already there | its address |
| `release(tok)` | free physical memory (must be unmapped) | chunk size |
| `free(va)` | free a reservation (nothing mapped inside) | its size |
| `va(tok)`, `ptr<T>(tok)` | mapped address, stable across remap | `CUdeviceptr`, `T*` |
| `loc(tok)`, `on_device(tok)` | residency now | `Loc`, `bool` |
| `info(tok)` | id, size, location, address | `ChunkInfo` |
| `print_state()` | reservations, chunks, free VRAM | |

- A `ChunkToken` is a copyable value. Tokens are never reused, so a stale or foreign token throws.
- Sizes round up to the granularity (2 MiB on the RTX 4050). Failures throw `vmem::Error`; `.code` holds the `CUresult` if a CUDA call failed.
- `Options{device, host_numa, verbose, debug, out}` sets the GPU (default 0), the NUMA node for host chunks (default -1: the node closest to the GPU, or 0 if unknown), one log line per call (on by default), a state dump after each call, and a stream that receives every printed line instead of stderr.
- The destructor unmaps, releases and frees whatever is left.
- The Manager is single-threaded. Never `unmap` or `remap` a chunk a kernel may touch: there is no fault handler, so the kernel crashes. `remap`'s copy is ordered after the legacy default stream only.

## Action runner

`bin/runner [-v] [-d] [--stable] [--pid] [--parse] [-o logdir] file.vm`

The runner checks the whole file first (syntax, unknown calls, argument count, undefined variables, wrong kinds) and runs nothing if anything is wrong. It then runs each line on one Manager, logs it, and continues after errors.

```python
# comments and blank lines are ignored; names are [A-Za-z_][A-Za-z0-9_]*
r = reserve(64M)              # sizes: bytes, or K M G (binary)
c = create(32M, device)       # device | host
map(c, r + 32M)               # address = reservation + offset (map only)
remap(c, host)
v = unmap(c)                  # assigning a result is optional
release(c)
free(r)
va(c)                         # also: loc(c), on_device(c), info(c), granularity(), print_state()
fill(c)                       # word i of chunk #id = (id + 1) * (i + 1), uint32
check(c)                      # the line fails if any word differs
sleep(10ms)                   # us | ms | s
```

- Calls return what the Manager returns (address, chunk, size). A variable takes the kind of its last assignment.
- `fill` and `check` synchronize, so each line is done before the next starts.
- The runner prints a header (file, start time, options, program size, log paths) and a `PASS` or `FAIL` result, on the terminal and in the log.
- The log `logs/<name>.log` has one block per line: line number, statement, `ok`/`ERROR`/`SKIP`, time, result or error, then the Manager's output indented. The `init` and `end` blocks cover the Manager's constructor and destructor.
- A broken CUDA context (for example an illegal address in a kernel) is reported on that line, and the rest is skipped.
- Exit code: 0 clean, 1 runtime errors, 2 bad file or options.

| Flag | Effect |
|---|---|
| `-v` | print the log while running |
| `-d` | also write `logs/<name>.debug.log`, with `print_state()` after every line |
| `--stable` | addresses become `va#1`, `va#2`, ...; times and free-VRAM numbers are dropped, so two runs diff cleanly |
| `--pid` | logs named `<name>.<pid>.log`, for many runners on one file |
| `--parse` | check the file only |
| `-o dir` | log folder (default `logs`) |

`actions/test2.vm` ends with exactly 7 errors. They replay `test2.cu`'s expected failures and are marked `# error:`.

## Fuzz test

`tests/fuzz.py` (AI-generated) writes random `.vm` programs and predicts, with a small model of the Manager's rules, which lines must fail (mapped or not, released, inside a reservation, overlap, data filled). It runs each program through the runner with `--stable` and compares ok/ERROR per line. It exits 0 when they all agree.

```
make fuzz                                    # 50 programs x 60 lines
tests/fuzz.py -n 300 -l 120 --seed 1000      # more, longer, other seeds
```

Programs and logs go to `logs/fuzz/`. A disagreement prints the seed, line and statement; rerun that seed and look at `logs/fuzz/fuzz<seed>.vm` and its log. Addresses past a reservation's end belong to the next one (reservations are contiguous), so the generator keeps offsets inside the reservation.

## Known issues

- `remap` releases the old backing before mapping the new one and does not roll back on failure. `map` does not unmap if setting access fails.
- `tests/test3.cu` calls `remap` right after launching `fill` on a non-blocking stream. `remap`'s copy is ordered only after the legacy default stream, so it can race the kernel; the stream should be synchronized first.
- `remap` is blocking. The copy could run asynchronously, with the swap done once it lands.
- Threads, asynchronous remap and parallel runner processes are not implemented.
