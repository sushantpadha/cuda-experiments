# evict and prefetch on one stream.
# part 1: a tensor goes to host, is read and written there, and comes back with its data.
# part 2: a move waits for writes still queued on the block, with no touch (waits for the whole GPU)
#         and with a touch (waits for the touch's event)
import torch

from common import MiB, N, backend, check_ours, log, slow_adds, tv

tv.install()

# ---- part 1: round trip by hand ----
x = check_ours(torch.arange(4 * MiB, device="cuda", dtype=torch.float32))   # 16 MiB: large, movable
small = check_ours(torch.ones(16, device="cuda"))                          # 64 B: small slot, never moves
want = x.sum().item()
assert tv.evict(small) == tv.UNSUPPORTED, "small tensors must not move"
if backend == "cuda":
    assert tv.evict(x) == tv.UNSUPPORTED, "cudaMalloc memory cannot move"
    log("cuda cannot move; PASS")
    raise SystemExit

r = tv.evict(x)
loc, got = tv.block(x)["loc"], x.sum().item()
log(f"evict 16 MiB: result {r}, now on {loc}, sum read on host {got} (want {want})")
assert r == tv.OK and loc == "host" and got == want
assert tv.evict(x) == tv.OK, "evict of a block already on host must be a no-op"
x.mul_(2)   # write while on host
r = tv.prefetch(x)
loc, got = tv.block(x)["loc"], x.sum().item()
log(f"prefetch after doubling on host: result {r}, now on {loc}, sum {got} (want {2 * want})")
assert r == tv.OK and loc == "device" and got == 2 * want

# ---- part 2: moves wait for queued writes ----
# adds on host memory run over PCIe, so the prefetch case queues only 100
for touched in (False, True):
    x = check_ours(torch.zeros(N, device="cuda"))
    slow_adds(x)
    if touched:
        tv.touch(x)
    r1 = tv.evict(x)
    bad1 = (x != 1000).sum().item()
    slow_adds(x, 100)
    if touched:
        tv.touch(x)
    r2 = tv.prefetch(x)
    bad2 = (x != 1100).sum().item()
    log(f"touch {touched}: evict {r1}, {bad1} writes lost; prefetch {r2}, {bad2} writes lost")
    assert r1 == r2 == tv.OK and bad1 == bad2 == 0, "a move ran before the queued writes"
log("PASS")
