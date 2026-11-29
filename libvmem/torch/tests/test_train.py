# training on torch-vmem: GPU loss matches CPU; a second run (served from the cache) matches the first exactly
# and leaks nothing; a run that evicts the first weight after every step and prefetches it before the next matches too
import gc

import torch

from common import MiB, backend, check_ours, log, train, tv

tv.install()


def held():
    torch.cuda.synchronize()
    gc.collect()
    return tv.info()


cpu, _ = train("cpu")
gpu1, w = train("cuda")
check_ours(w)
del w
after1 = held()   # live here = what PyTorch keeps for the process (cuBLAS workspace)
gpu2, w = train("cuda")
del w
after2 = held()

log(f"loss: cpu {cpu:.6f}, gpu run 1 {gpu1:.6f}, gpu run 2 {gpu2:.6f}")
log(f"live MiB after run 1 {after1['live'] / MiB:.1f}, after run 2 {after2['live'] / MiB:.1f}")
assert abs(cpu - gpu1) < 1e-3 * max(1.0, abs(cpu)), "GPU loss differs from CPU"
assert gpu2 == gpu1, "second GPU run differs"
assert after2["live"] == after1["live"], "live bytes grew: leak"

# ---- moves inside training: same GPU kernels, so the loss must match exactly ----
if backend == "cuda":
    log("cuda cannot move; PASS")
    raise SystemExit
results = []


def after(w):
    tv.touch(w)   # the step's last use of w is queued; evict waits for it
    results.append(tv.evict(w))


got, _ = train("cuda", lambda w: results.append(tv.prefetch(w)), after)
log(f"loss with the first weight moved every step {got:.6f}; move results {results}")
assert got == gpu1, "moves changed the result"
assert results == [tv.OK] * 10, "a move failed"
log("PASS")
