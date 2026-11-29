# one stream, no moves: small slots do not overlap, a view finds its block, a touch counts a block once,
# a freed block is reused by the next tensor of its size, and running out of memory raises instead of aborting
import torch

from common import N, backend, check_ours, log, tv

tv.install()

# small slots: 200 tensors of 4 KiB share 2 MiB chunks; each must keep its own value
xs = [check_ours(torch.full((1024,), float(i), device="cuda")) for i in range(200)]
bad = [i for i, x in enumerate(xs) if not (x == i).all().item()]
log(f"200 small tensors: {len(bad)} overwritten by a neighbour")
assert not bad, "small slots overlap"
del xs

# views: an inner address finds the block; two views of one block in one touch count once
x = check_ours(torch.zeros(N, device="cuda"))
assert tv.block(x[1000:])["base"] == tv.block(x)["base"], "view did not find its block"
tv.touch(x, x[1000:])
assert tv.block(x)["uses"] == 1, "one touch counted twice"

# reuse: free, then the same size again gets the same block
old = x.data_ptr()
del x
x = torch.zeros(N, device="cuda")
log(f"same size after free reuses the block: {x.data_ptr() == old}")
assert x.data_ptr() == old, "freed block not reused"

# out of memory: 1 TiB fails with a Python error, and the allocator still works after.
# uvm skips: cudaMallocManaged only reserves addresses (64 TiB succeeds), so it runs out at first touch instead
if backend == "uvm":
    log("SKIP out of memory: managed memory never fails at allocation; PASS")
    raise SystemExit
try:
    torch.empty(1 << 40, dtype=torch.uint8, device="cuda")
    raise AssertionError("1 TiB allocation succeeded")
except torch.OutOfMemoryError:
    pass
y = check_ours(torch.ones(N, device="cuda"))
assert y.sum().item() == N, "allocator broken after out of memory"
log("1 TiB raises OutOfMemoryError; next allocation works")
log("PASS")
