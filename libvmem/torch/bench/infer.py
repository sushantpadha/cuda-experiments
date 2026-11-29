#!/usr/bin/env python3
"""inference over a model bigger than VRAM: a chain of fp16 d x d matmuls (one weight per layer), swept forward
once per pass over a fixed batch of tokens. only the passes are timed; setup is not.

configs (one per process):
  torch       PyTorch's own allocator; layers that do not fit sit in pinned host memory, and a copy stream brings
              the next one into one of two GPU slots while the current one runs (what accelerate-style offload does)
  vmem-0, uvm torch-vmem with that backend, no hints: vmem leaves what does not fit on host for good (kernels read
              it over PCIe); uvm lets the driver migrate pages on fault
  vmem-0-hints, uvm-hints   same, plus per offloaded layer: prefetch before use, touch after, evict once done
  vmem-max[-hints]   as vmem-0[-hints], with a host pool (VMEM_HOST_POOL_MIB) of the offloaded bytes + 256 MiB,
              so freed pinned host memory is reused; vmem-0 has no pool, as in the first results (tag final,
              where these were called vmem and vmem-hints)

layers 0..R-1 stay resident; layers R.. are the offloaded ones that the torch and hint configs rotate through.
--vram-mib caps the memory this process can use on the GPU (a cudaMalloc ballast takes the rest) and fixes the
layer split; run.py sets it once per run set, so every config gets the same number of resident layers;
--dram-mib refuses to start if the host memory the config needs is larger.
last line: RESULT {"s": median seconds per pass, ...}"""
import argparse
import ctypes
import json
import os
import sys
import time
from statistics import median

MiB = 1 << 20
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, choices=["torch", "vmem-0", "vmem-0-hints", "vmem-max", "vmem-max-hints", "uvm", "uvm-hints"])
ap.add_argument("--model-mib", type=int, default=8192, help="total weight bytes")
ap.add_argument("--d", type=int, default=8192, help="layer width; one layer is d*d*2 bytes")
ap.add_argument("--tokens", type=int, default=4096, help="batch rows; more rows = more reads of each weight")
ap.add_argument("--warmup", type=int, default=1)
ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--vram-mib", type=int, default=0, help="0: all free VRAM")
ap.add_argument("--dram-mib", type=int, default=0, help="0: no check beyond MemAvailable")
ap.add_argument("--fresh", action="store_true", help="allocate each layer's output (eager PyTorch style) instead of reusing two buffers; exercises the allocator in the timed loop")
a = ap.parse_args()
backend = a.config.split("-")[0]
hints = a.config.endswith("-hints")

os.environ["VMEM_BACKEND"] = backend if backend != "torch" else "cuda"   # read at the first allocation
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torchvmem as tv  # noqa: E402

if backend != "torch":
    tv.install()


def log(msg):
    print(f"[{a.config}] {msg}", flush=True)


def ram_avail_mib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024


# ---- sizes and VRAM budget ----
d, T = a.d, a.tokens
layer_mib = d * d * 2 // MiB
L = a.model_mib // layer_mib
act_mib = 2 * T * d * 2 // MiB   # two ping-pong activation buffers
torch.cuda.init()
free_mib = torch.cuda.mem_get_info()[0] // MiB   # creates the context first, so free counts it; allocates nothing
vram_mib = a.vram_mib or free_mib
budget = vram_mib - 256   # 256 MiB margin: cuBLAS workspace, small slots
if free_mib < vram_mib:
    log(f"warning: {free_mib} MiB VRAM free, less than --vram-mib {vram_mib}")
ballast_mib = max(0, free_mib - vram_mib)   # run.py subtracts it from VRAM used
if ballast_mib:
    ballast = ctypes.c_void_p()
    cudart = ctypes.CDLL("libcudart.so.13")
    assert cudart.cudaMalloc(ctypes.byref(ballast), ctypes.c_size_t(ballast_mib * MiB)) == 0, "ballast"
R = max(0, min(L, (budget - act_mib - 3 * layer_mib) // layer_mib))   # 3 slots: evicting, running, prefetching
host_mib = (L - R) * layer_mib
log(f"{L} layers of {layer_mib} MiB ({L * layer_mib} MiB), {T} tokens, d {d}; VRAM free {free_mib} MiB, "
    f"budget {budget} MiB; resident {R}, offloaded {L - R} ({host_mib} MiB on host)")
avail = ram_avail_mib()
if host_mib > (a.dram_mib or avail) or host_mib > avail - 1024:
    sys.exit(f"needs {host_mib} MiB host memory: --dram-mib {a.dram_mib}, MemAvailable {avail} MiB")
pool_mib = host_mib + 256 if a.config.startswith("vmem-max") else 0
os.environ["VMEM_HOST_POOL_MIB"] = str(pool_mib)
log(f"VMEM_HOST_POOL_MIB {pool_mib}")
torch.zeros(1, device="cuda")   # first allocation: the backend opens here and reads VMEM_HOST_POOL_MIB

# ---- setup (untimed). activations and cuBLAS workspace first, so vmem places them on the device ----
torch.manual_seed(0)
x = torch.empty(T, d, dtype=torch.float16, device="cuda").uniform_(-1, 1)
y = torch.empty_like(x)
scale = (3 / d) ** 0.5   # weight variance 1/d keeps activations near unit size
torch.mm(x, torch.empty(d, d, dtype=torch.float16, device="cuda").uniform_(-scale, scale), out=y)
t0 = time.perf_counter()
if backend == "torch":
    ws = [torch.empty(d, d, dtype=torch.float16, device="cuda").uniform_(-scale, scale) for _ in range(R)]
    ws += [torch.empty(d, d, dtype=torch.float16, pin_memory=True).uniform_(-scale, scale) for _ in range(L - R)]
    slots = [torch.empty(d, d, dtype=torch.float16, device="cuda") for _ in range(2)]
    copy = torch.cuda.Stream()
    ready = [torch.cuda.Event() for _ in range(2)]
    done = [torch.cuda.Event() for _ in range(2)]
    for e in done:
        e.record()
else:
    ws = [torch.empty(d, d, dtype=torch.float16, device="cuda").uniform_(-scale, scale) for _ in range(L)]
    if hints:
        assert all(tv.evict(w) == tv.OK for w in ws[R:]), "setup evict failed"
torch.cuda.synchronize()
setup_s = time.perf_counter() - t0
if backend == "vmem":
    log(f"layers on host after setup: {sum(tv.block(w)['loc'] == 'host' for w in ws)}")
log(f"setup {setup_s:.1f} s")
moves = {"ok": 0, "failed": 0}


def move(f, w):
    moves["ok" if f(w) == tv.OK else "failed"] += 1


# --fresh: a new output tensor per layer, freed when the next layer replaces it
def mm(a_in, w, a_out):
    return torch.mm(a_in, w) if a.fresh else torch.mm(a_in, w, out=a_out)


# ---- one pass: y = x @ W0^T @ W1^T ... ; activations ping-pong between x and y ----
def run_pass():
    a_in, a_out = x, y
    main = torch.cuda.current_stream()
    for i in range(L):
        if backend == "torch":
            if i == 0 and R < L:    # first offloaded layer: copy it while the resident layers run
                with torch.cuda.stream(copy):
                    copy.wait_event(done[0])
                    slots[0].copy_(ws[R], non_blocking=True)
                    ready[0].record()
            if i >= R:
                k = (i - R) % 2
                if i + 1 < L:       # bring the next layer into the other slot once its last user is done
                    with torch.cuda.stream(copy):
                        copy.wait_event(done[1 - k])
                        slots[1 - k].copy_(ws[i + 1], non_blocking=True)
                        ready[1 - k].record()
                main.wait_event(ready[k])
                out = mm(a_in, slots[k].t(), a_out)
                done[k].record()
            else:
                out = mm(a_in, ws[i].t(), a_out)
        else:
            out = mm(a_in, ws[i].t(), a_out)
            if hints and i >= R:
                tv.touch(ws[i])
            # blocking moves: evict the previous layer and prefetch the next while this one runs on the GPU
            if hints and i - 1 >= R:
                move(tv.evict, ws[i - 1])
            if hints and i + 1 < L and i + 1 >= R:
                move(tv.prefetch, ws[i + 1])
        a_in, a_out = out, a_in
    if hints and L - 1 >= R:
        move(tv.evict, ws[L - 1])
    if hints and R < L:
        move(tv.prefetch, ws[R])   # ready for the next pass
    torch.cuda.synchronize()


times = []
for p in range(a.warmup + a.passes):
    t0 = time.perf_counter()
    run_pass()
    t = time.perf_counter() - t0
    if p >= a.warmup:
        times.append(t)
    log(f"pass {p}{' (warm-up)' if p < a.warmup else ''}: {t:.3f} s")

s = median(times)
tflops = 2 * T * d * d * L / s / 1e12
res = dict(s=round(s, 4), passes=[round(t, 4) for t in times], tflops=round(tflops, 2), setup_s=round(setup_s, 1),
           layers=L, resident=R, layer_mib=layer_mib, tokens=T, host_mib=host_mib, free_mib=free_mib, vram_mib=vram_mib, ballast_mib=ballast_mib,
           pool_mib=pool_mib, moves=moves,
           peak_reserved_mib=torch.cuda.max_memory_reserved() // MiB if backend == "torch" else None)
if backend != "torch":
    res["info_mib"] = {k: v // MiB if v >= 0 else v for k, v in tv.info().items()}
log(f"median {s:.3f} s/pass, {tflops:.1f} TFLOP/s, moves {moves}")
print("RESULT " + json.dumps(res), flush=True)
