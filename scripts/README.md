# scripts

Two scripts record how much GPU and host memory a command uses over time and plot the result. The `libvmem` trace targets (`make trace-all`) use them, but they work for any program.

| Script | Does | Needs |
|---|---|---|
| `memtrace.py` | runs a command and samples VRAM, DRAM and swap into a CSV | Python 3, `nvidia-smi` |
| `memplot.py` | draws one or more of those CSVs on one chart (PNG) | Python 3, `matplotlib` |

## Usage

```
python3 scripts/memtrace.py -o analysis/myapp.csv --count "refusals=/tmp/vmemd.log:refused" \
    --event "moves=/tmp/myapp.log:^moved at ([0-9.]+)" -- ./myapp args
python3 scripts/memplot.py -o analysis/myapp.png --title "myapp" --right moves myapp=analysis/myapp.csv
```

## memtrace.py

`memtrace.py [-o CSV] [--interval S] [--gpu N] [--count LABEL=GLOB:REGEX ...] [--event LABEL=GLOB:REGEX ...] -- CMD [ARGS ...]`

It writes one row every `--interval` seconds (default 0.1) with these columns:

| Column | Source |
|---|---|
| `t_s` | seconds since the command started |
| `vram_mib` | used memory of GPU `--gpu` (default 0), from one `nvidia-smi` in loop mode; covers the whole GPU |
| `dram_mib` | `MemTotal - MemAvailable` from `/proc/meminfo`; covers the whole machine and includes pinned memory |
| `swap_mib` | `SwapTotal - SwapFree`; when DRAM falls while swap rises, the command pushed other programs out of RAM |
| one per `--count` | lines matching `REGEX` so far in the files matching `GLOB` that were written after the trace started |

The glob is read again at every sample, so it can name files the command creates later. A count only knows the sample in which a line appeared, so it is accurate to one interval. When the log lines carry their own time, use `--event` instead: the first group of `REGEX` must capture a Unix time in seconds, and every match goes to `NAME.events.csv` as a row of `event,t_s` on the same time axis as the samples. The default output is `analysis/memtrace.csv`, relative to the current directory. The script exits with the command's exit code.

## memplot.py

`memplot.py -o PNG [--title T] [--right NAME] [--right-for LABEL,...] LABEL=CSV [LABEL=CSV ...]`

Each `LABEL=CSV` is one run and gets its own color. The left axis shows VRAM (solid) and DRAM (dashed) in MiB above their values at the run's start, with a faint dotted line at each peak. `--right NAME` draws a running count on the right axis as a faint filled area. `NAME` is a `--count` column of the CSV or, if there is no such column, an event in the matching `.events.csv`, which then steps at each event's own time. `--right-for` limits the right axis to the named runs (default: every run that has the column or event).

## Caveats

VRAM and DRAM cover the whole GPU and the whole machine, so other programs show up in the traces. A peak shorter than one interval can fall between two samples.
