#!/usr/bin/env python3
"""Print environment/debug info and verify this venv can actually exercise
the CUDA caching allocator with expandable_segments.

    source <path-to-venv>/bin/activate
    python env_check.py
"""
import os
import sys


def line(label, value):
    print(f"  {label:<28} {value}")


def main():
    print("=== interpreter ===")
    line("python", sys.version.split()[0])
    line("executable", sys.executable)

    print("\n=== torch ===")
    try:
        import torch
    except ImportError as e:
        print(f"  FAILED to import torch: {e}")
        sys.exit(1)
    line("torch version", torch.__version__)
    line("torch location", torch.__file__)
    line("torch built with CUDA", torch.version.cuda or "None (CPU-only build)")

    ok = True

    if torch.version.cuda is None:
        print(
            "\n!! This is a CPU-only torch build (version ends in '+cpu').\n"
            "   expandable_segments / the caching allocator experiments need a\n"
            "   CUDA build. Reinstall in this venv, e.g.:\n"
            "     pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128\n"
            "   (check https://pytorch.org/get-started/locally/ for the tag that\n"
            "   matches your driver; driver reported by nvidia-smi below.)\n"
        )
        ok = False

    print("\n=== nvidia-smi (driver, independent of torch) ===")
    sys.stdout.flush()
    os.system(
        "nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free "
        "--format=csv,noheader 2>/dev/null | sed 's/^/  /'"
        " || echo '  nvidia-smi not found'"
    )

    print("\n=== CUDA availability (as seen by torch) ===")
    avail = torch.cuda.is_available()
    line("torch.cuda.is_available()", avail)
    if not avail:
        print("  -> GPU tensors will fail. Fix the install above before continuing.")
        ok = False
    else:
        n = torch.cuda.device_count()
        line("device_count", n)
        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            line(f"[{i}] name", props.name)
            line(f"[{i}] capability", f"{props.major}.{props.minor}")
            line(f"[{i}] total_memory", f"{props.total_memory / 2**30:.2f} GiB")
        torch.cuda.init()
        free, total = torch.cuda.mem_get_info()
        line("free / total (device 0)", f"{free/2**30:.2f} / {total/2**30:.2f} GiB")

    print("\n=== expandable_segments support ===")
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    line("PYTORCH_CUDA_ALLOC_CONF (env, at import time)", conf or "(unset)")
    has_get = hasattr(torch.cuda.memory, "get_allocator_backend")
    line("has get_allocator_backend()", has_get)
    if has_get and avail:
        try:
            line("current allocator backend", torch.cuda.memory.get_allocator_backend())
        except Exception as e:
            line("current allocator backend", f"query failed: {e}")

    has_set = hasattr(torch.cuda.memory, "_set_allocator_settings")
    has_new_set = hasattr(torch._C, "_accelerator_setAllocatorSettings")
    line("has _set_allocator_settings()", has_set)
    line("has _accelerator_setAllocatorSettings()", has_new_set)
    if avail and (has_set or has_new_set):
        try:
            if has_new_set:
                torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
            else:
                torch.cuda.memory._set_allocator_settings("expandable_segments:True")
            print("  -> expandable_segments:True accepted")
        except Exception as e:
            print(f"  -> rejected: {e}")
            ok = False

    has_hist = hasattr(torch.cuda.memory, "_record_memory_history")
    has_dump = hasattr(torch.cuda.memory, "_dump_snapshot")
    line("has _record_memory_history()", has_hist)
    line("has _dump_snapshot()", has_dump)
    ok = ok and has_hist and has_dump

    print("\n=== verdict ===")
    if ok:
        print("  OK — ready for testing")
    else:
        print("  NOT READY — fix the items flagged with '!!' or 'FAILED' above")
        sys.exit(1)


if __name__ == "__main__":
    main()
