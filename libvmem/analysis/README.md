# analysis

Memory traces of the four-process workload tests, made with `make trace-all` from `libvmem/`. `WORKLOAD-BACKEND.csv` holds VRAM, DRAM and swap samples, `WORKLOAD-BACKEND.events.csv` the time of every hint, and `WORKLOAD-BACKEND.png` one plot per run; `gemm.png`, `image.png` and `mix.png` overlay the backends (`make plot-traces`). `repeat/` holds the output of `tests/repeat.sh`; only its `summary.md` is tracked. [`../tests/RESULTS.md`](../tests/RESULTS.md) explains the plots, and [`../../scripts/README.md`](../../scripts/README.md) the CSV columns.
