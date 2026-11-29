# shared by the tests: import path for torchvmem, backend name, log, slow queued work, one deterministic training run
# tests call tv.install() themselves, after setting any VMEM_* variables
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402

import torchvmem as tv  # noqa: E402,F401

backend = os.environ.get("VMEM_BACKEND", "vmem")
MiB = 1 << 20
N = 8 * MiB   # float32 elements in 32 MiB: large, movable block


# queue n adds of 1 on the current stream; 1000 on 32 MiB in VRAM is a few hundred ms of GPU work.
# a race with the allocator shows up as x != its expected count
def slow_adds(x, n=1000):
    for _ in range(n):
        x.add_(1)


def log(msg):
    print(f"[{backend}] {msg}", flush=True)


# fail unless t is a CUDA tensor served by our allocator (install() has run and t's block is ours); returns t
def check_ours(t):
    assert tv._lib is not None, "tv.install() has not run"
    assert t.device.type == "cuda", f"tensor is on {t.device}, not cuda"
    assert tv.block(t) is not None, "tensor did not come from the torch-vmem allocator"
    return t


def train(device, before_step=None, after_step=None):
    """5 Adam steps of a 1024-1024-10 MLP on fixed data. returns (final loss, first-layer weight).
    the first weight is 4 MiB, so it takes the large, movable path; hooks get that weight"""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 10)).to(device)
    opt = torch.optim.Adam(model.parameters())
    x = torch.randn(256, 1024, generator=torch.Generator().manual_seed(1)).to(device)
    y = torch.randint(0, 10, (256,), generator=torch.Generator().manual_seed(2)).to(device)
    if device == "cuda":
        for t in (*model.parameters(), x, y):
            check_ours(t)
    w = model[0].weight
    for _ in range(5):
        if before_step:
            before_step(w)
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        if after_step:
            after_step(w)
    return loss.item(), w
