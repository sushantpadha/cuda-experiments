# the cache gives memory back: freed large blocks above VMEM_CACHE_MIB are destroyed at free, tv.trim() drops the rest,
# and trim waits for work still queued on a block before destroying it
import os

os.environ.setdefault("VMEM_CACHE_MIB", "64")   # read at the first allocation, so set before any tensor

import torch  # noqa: E402

from common import MiB, N, check_ours, log, slow_adds, tv  # noqa: E402

tv.install()
cap = int(os.environ["VMEM_CACHE_MIB"]) * MiB

# twenty tensors of 16, 18, ..., 54 MiB (all different sizes, so none reuses another), freed at once
xs = [check_ours(torch.empty(16 * MiB + i * 2 * MiB, dtype=torch.uint8, device="cuda")) for i in range(20)]
total = sum(x.numel() for x in xs)
del xs
torch.cuda.synchronize()
cached = tv.info()["cached"]
log(f"freed {total // MiB} MiB in 20 tensors; cached {cached // MiB} MiB (cap {cap // MiB} MiB)")
# free trims down to the cap but skips blocks still busy; the one just freed may stay, so allow one block (54 MiB) over
assert cached <= cap + 54 * MiB, "cache grew past the cap"
tv.trim()
cached = tv.info()["cached"]
log(f"after trim: cached {cached / MiB:.1f} MiB (small slots only)")
assert cached < 4 * MiB, "trim left large blocks cached"

# trim of a busy block: freed while adds on it are still queued on a side stream; trim must wait before destroying it
side = torch.cuda.Stream()
with torch.cuda.stream(side):
    x = check_ours(torch.zeros(N, device="cuda"))
    slow_adds(x)
    del x
tv.trim()
torch.cuda.synchronize()   # a destroy under the adds shows up here as a CUDA error
y = check_ours(torch.ones(N, device="cuda"))
assert y.sum().item() == N, "allocator broken after trimming a busy block"
log("trim of a block busy on a side stream: no error")
log("PASS")
