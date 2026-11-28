# vmem only: a dead cached block holding most of the VRAM must not push a new tensor of another size to host.
# the cache cap is set huge so the cap cannot drop the block; the allocator must notice the host placement and retry
# run: VMEM_BACKEND=vmem python test_spill.py
import os

import torch

import torchvmem as tv

os.environ["VMEM_CACHE_MIB"] = "1000000"
tv.install()
if os.environ.get("VMEM_BACKEND", "vmem") != "vmem":
    print("only vmem places chunks on host; skipped")
    raise SystemExit

free, _ = torch.cuda.mem_get_info()
big = (free - (512 << 20)) // (2 << 20) * (2 << 20)
a = torch.empty(big, dtype=torch.uint8, device="cuda")
assert tv.block(a)["loc"] == "device"
del a  # cached: still holds the VRAM
b = torch.empty(big - (2 << 20), dtype=torch.uint8, device="cuda")
print(f"vmem: new {(big >> 20) - 2} MiB tensor after freeing a {big >> 20} MiB one is on {tv.block(b)['loc']}")
assert tv.block(b)["loc"] == "device", "dead cached block kept the VRAM, new tensor went to host"
print("vmem: ok")
