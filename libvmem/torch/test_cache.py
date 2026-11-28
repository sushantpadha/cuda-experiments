# the cache gives memory back: freed blocks above VMEM_CACHE_MIB are destroyed at free, and tv.trim() drops the rest
# run: VMEM_BACKEND=vmem|uvm|cuda python test_cache.py
import os

import torch

import torchvmem as tv

os.environ.setdefault("VMEM_CACHE_MIB", "64")  # read at the first allocation
tv.install()
backend = os.environ.get("VMEM_BACKEND", "vmem")
cap = int(os.environ["VMEM_CACHE_MIB"]) << 20

# twenty 16 MiB tensors, each a different size, freed at once
xs = [torch.empty((16 << 20) + i * (2 << 20), dtype=torch.uint8, device="cuda") for i in range(20)]
del xs
torch.cuda.synchronize()
i = tv.info()
print(f"{backend}: after freeing 20 large tensors, cached {i['cached'] >> 20} MiB (cap {cap >> 20} MiB)")
assert i["cached"] <= cap + (54 << 20), "cache grew past the cap"  # the last block freed may sit above it until done
tv.trim()
assert tv.info()["cached"] < (4 << 20), "trim left large blocks cached"

print(f"{backend}: ok")
