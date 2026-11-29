# vmem only: a dead cached block holding most of the VRAM must not push a new tensor of another size to host.
# the cap is set huge so it cannot drop the block; the allocator must notice the host placement, trim, and retry
import os

os.environ["VMEM_CACHE_MIB"] = "1000000"

import torch  # noqa: E402

from common import MiB, backend, check_ours, log, tv  # noqa: E402

tv.install()
if backend != "vmem":
    log("SKIP: only vmem places chunks on host")
    raise SystemExit

free, _ = torch.cuda.mem_get_info()
big = (free - 512 * MiB) // (2 * MiB) * (2 * MiB)   # most of free VRAM, whole 2 MiB chunks
a = check_ours(torch.empty(big, dtype=torch.uint8, device="cuda"))
log(f"free VRAM {free // MiB} MiB; first tensor {big // MiB} MiB on {tv.block(a)['loc']}")
assert tv.block(a)["loc"] == "device"
del a   # cached: still holds the VRAM
b = check_ours(torch.empty(big - 2 * MiB, dtype=torch.uint8, device="cuda"))   # other size: cannot reuse a's block
log(f"after freeing it, a {(big - 2 * MiB) // MiB} MiB tensor lands on {tv.block(b)['loc']}")
assert tv.block(b)["loc"] == "device", "dead cached block kept the VRAM, new tensor went to host"
log("PASS")
