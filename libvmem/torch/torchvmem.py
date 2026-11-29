# torch-vmem: libvmem as PyTorch's CUDA allocator, plus manual evict/prefetch
# - install() before the first CUDA tensor; backend from VMEM_BACKEND=vmem|uvm|cuda
# - touch(ts) after the last queued use of ts; then evict(t) waits for that point only, not the whole GPU
# - evict/prefetch block until the move is done; tensors <= 1 MiB never move
import ctypes
import itertools
import os

import torch

SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin", "libtorchvmem.so")
OK, NO_MEMORY, UNSUPPORTED, FATAL = 0, 1, 2, 4
_lib = None
_mark = itertools.count()   # touch ids; the allocator counts each id once per block


def install(so=SO):
    global _lib
    torch.cuda.memory.change_current_allocator(
        torch.cuda.memory.CUDAPluggableAllocator(so, "vmem_alloc", "vmem_free"))
    _lib = ctypes.CDLL(so)  # same handle as PyTorch's, so same allocator state
    _lib.vmem_touch.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_longlong, ctypes.c_void_p]
    for f in (_lib.vmem_evict, _lib.vmem_prefetch):
        f.argtypes, f.restype = [ctypes.c_void_p], ctypes.c_int
    _lib.vmem_block.argtypes, _lib.vmem_block.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_bool


# ---- calls: p is a tensor or an address inside one ----

def _addr(p):
    return p.data_ptr() if isinstance(p, torch.Tensor) else p


# mark these tensors as last used here (an event on the current stream)
def touch(*ps):
    arr = (ctypes.c_void_p * len(ps))(*map(_addr, ps))
    _lib.vmem_touch(arr, len(ps), next(_mark), torch.cuda.current_stream().cuda_stream)


def evict(p):
    return _lib.vmem_evict(_addr(p))


def prefetch(p):
    return _lib.vmem_prefetch(_addr(p))


# the block holding p: base, size, loc ("device"/"host"), last touch id, touches; None if not ours
def block(p):
    out = (ctypes.c_longlong * 5)()
    if not _lib.vmem_block(_addr(p), out):
        return None
    return dict(base=out[0], size=out[1], loc=("device", "host")[out[2]], last_op=out[3], uses=out[4])


# give idle cached large chunks back to the backend (and vmemd); blocks until their last work is done
def trim():
    _lib.vmem_trim()


# bytes: live tensors, cached, backend on device, backend on host (-1 = unknown)
def info():
    out = (ctypes.c_longlong * 4)()
    _lib.vmem_info(out)
    return dict(zip(("live", "cached", "device", "host"), out))
