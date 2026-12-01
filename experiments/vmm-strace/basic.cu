// vmm calls only, one device chunk then one host-numa chunk; "== step" markers on stderr
// so strace shows which ioctls each call issues
#include <cuda.h>
#include <cstdio>
#include <unistd.h>
#define CU(x) do { CUresult e = (x); if (e) { const char *n; cuGetErrorName(e, &n); fprintf(stderr, "%s -> %s\n", #x, n); return 1; } } while (0)
static void mark(const char *s) { dprintf(2, "== %s\n", s); }

int main() {
    CUdevice d; CUcontext c;
    CU(cuInit(0)); CU(cuDeviceGet(&d, 0)); CU(cuDevicePrimaryCtxRetain(&c, d)); CU(cuCtxSetCurrent(c));
    const size_t sz = 2 << 20;
    CUmemAccessDesc a = {};
    a.location.type = CU_MEM_LOCATION_TYPE_DEVICE; a.location.id = d;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (int host = 0; host < 2; ++host) {
        CUmemAllocationProp p = {};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = host ? CU_MEM_LOCATION_TYPE_HOST_NUMA : CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id = host ? 0 : d;
        mark(host ? "chunk: host numa" : "chunk: device");
        CUdeviceptr va; CUmemGenericAllocationHandle h;
        mark("reserve");    CU(cuMemAddressReserve(&va, sz, 0, 0, 0));
        mark("create");     CU(cuMemCreate(&h, sz, &p, 0));
        mark("map");        CU(cuMemMap(va, sz, 0, h, 0));
        mark("set access"); CU(cuMemSetAccess(va, sz, &a, 1));
        mark("memset");     CU(cuMemsetD8(va, 1, sz)); CU(cuCtxSynchronize());
        mark("unmap");      CU(cuMemUnmap(va, sz));
        mark("release");    CU(cuMemRelease(h));
        mark("addr free");  CU(cuMemAddressFree(va, sz));
    }
    mark("done");
    return 0;
}
