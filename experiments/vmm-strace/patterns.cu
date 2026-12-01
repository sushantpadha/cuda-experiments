// which ioctls each vmm call issues, across sizes and call patterns, repeated in one process
// "== label" markers on stderr; run.sh traces it
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#define CU(x) do { CUresult e = (x); if (e) { const char *n; cuGetErrorName(e, &n); fprintf(stderr, "%s -> %s\n", #x, n); exit(1); } } while (0)
static void mark(const char *s) { dprintf(2, "== %s\n", s); }

static CUdevice dev;
static CUmemAccessDesc acc(CUmemAccess_flags f) {
    CUmemAccessDesc a = {};
    a.location.type = CU_MEM_LOCATION_TYPE_DEVICE; a.location.id = dev; a.flags = f;
    return a;
}
static CUmemGenericAllocationHandle create(size_t sz, bool host) {
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = host ? CU_MEM_LOCATION_TYPE_HOST_NUMA : CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = host ? 0 : dev;
    CUmemGenericAllocationHandle h; CU(cuMemCreate(&h, sz, &p, 0)); return h;
}

int main(int argc, char **argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 3;
    CUcontext c;
    CU(cuInit(0)); CU(cuDeviceGet(&dev, 0)); CU(cuDevicePrimaryCtxRetain(&c, dev)); CU(cuCtxSetCurrent(c));
    const size_t MiB = 1 << 20;
    CUmemAccessDesc rw = acc(CU_MEM_ACCESS_FLAGS_PROT_READWRITE), ro = acc(CU_MEM_ACCESS_FLAGS_PROT_READ);

    for (int it = 0; it < iters; ++it) {
        dprintf(2, "== iter %d\n", it);

        // ---- A: one chunk, three sizes, device and host ----
        for (size_t mib : {2, 64, 1024})
            for (int host = 0; host < 2; ++host) {
                size_t sz = mib * MiB;
                dprintf(2, "== A %s %zuMiB\n", host ? "host" : "dev", mib);
                CUdeviceptr va; CUmemGenericAllocationHandle h;
                dprintf(2, "== A %s reserve\n", host ? "host" : "dev");    CU(cuMemAddressReserve(&va, sz, 0, 0, 0));
                dprintf(2, "== A %s create\n", host ? "host" : "dev");     h = create(sz, host);
                dprintf(2, "== A %s map\n", host ? "host" : "dev");        CU(cuMemMap(va, sz, 0, h, 0));
                dprintf(2, "== A %s set access\n", host ? "host" : "dev"); CU(cuMemSetAccess(va, sz, &rw, 1));
                dprintf(2, "== A %s memset\n", host ? "host" : "dev");     CU(cuMemsetD8(va, 1, sz)); CU(cuCtxSynchronize());
                dprintf(2, "== A %s unmap\n", host ? "host" : "dev");      CU(cuMemUnmap(va, sz));
                dprintf(2, "== A %s release\n", host ? "host" : "dev");    CU(cuMemRelease(h));
                dprintf(2, "== A %s addr free\n", host ? "host" : "dev");  CU(cuMemAddressFree(va, sz));
            }

        // ---- B: four 2 MiB handles behind one range, one set access for all ----
        {
            CUdeviceptr va; CUmemGenericAllocationHandle h[4];
            mark("B reserve");    CU(cuMemAddressReserve(&va, 8 * MiB, 0, 0, 0));
            mark("B create x4");  for (auto &x : h) x = create(2 * MiB, false);
            mark("B map x4");     for (int i = 0; i < 4; ++i) CU(cuMemMap(va + i * 2 * MiB, 2 * MiB, 0, h[i], 0));
            mark("B set access whole range"); CU(cuMemSetAccess(va, 8 * MiB, &rw, 1));
            mark("B set access again RO");    CU(cuMemSetAccess(va, 8 * MiB, &ro, 1));
            mark("B set access again RW");    CU(cuMemSetAccess(va, 8 * MiB, &rw, 1));
            mark("B memset");     CU(cuMemsetD8(va, 2, 8 * MiB)); CU(cuCtxSynchronize());
            mark("B unmap one");  CU(cuMemUnmap(va + 2 * MiB, 2 * MiB));
            mark("B unmap rest"); CU(cuMemUnmap(va, 2 * MiB)); CU(cuMemUnmap(va + 4 * MiB, 4 * MiB));
            mark("B release x4"); for (auto x : h) CU(cuMemRelease(x));
            mark("B addr free");  CU(cuMemAddressFree(va, 8 * MiB));
        }

        // ---- C: remap one address from device to host (what libvmem's move does) ----
        {
            const size_t sz = 4 * MiB;
            CUdeviceptr va, tmp;
            mark("C reserve x2"); CU(cuMemAddressReserve(&va, sz, 0, 0, 0)); CU(cuMemAddressReserve(&tmp, sz, 0, 0, 0));
            CUmemGenericAllocationHandle d = create(sz, false);
            CU(cuMemMap(va, sz, 0, d, 0)); CU(cuMemSetAccess(va, sz, &rw, 1)); CU(cuMemsetD8(va, 3, sz));
            mark("C create host");      CUmemGenericAllocationHandle h = create(sz, true);
            mark("C map host at tmp");  CU(cuMemMap(tmp, sz, 0, h, 0));
            mark("C set access tmp");   CU(cuMemSetAccess(tmp, sz, &rw, 1));
            mark("C copy");             CU(cuMemcpyDtoD(tmp, va, sz)); CU(cuCtxSynchronize());
            mark("C unmap both");       CU(cuMemUnmap(va, sz)); CU(cuMemUnmap(tmp, sz));
            mark("C release device");   CU(cuMemRelease(d));
            mark("C map host at va");   CU(cuMemMap(va, sz, 0, h, 0));
            mark("C set access va");    CU(cuMemSetAccess(va, sz, &rw, 1));
            mark("C memset");           CU(cuMemsetD8(va, 4, sz)); CU(cuCtxSynchronize());
            mark("C teardown");         CU(cuMemUnmap(va, sz)); CU(cuMemRelease(h));
            CU(cuMemAddressFree(va, sz)); CU(cuMemAddressFree(tmp, sz));
        }

        // ---- D: map without set access, then set access later ----
        {
            const size_t sz = 2 * MiB;
            CUdeviceptr va; CU(cuMemAddressReserve(&va, sz, 0, 0, 0));
            CUmemGenericAllocationHandle h = create(sz, false);
            mark("D map");              CU(cuMemMap(va, sz, 0, h, 0));
            mark("D unmap before access"); CU(cuMemUnmap(va, sz));
            mark("D map again");        CU(cuMemMap(va, sz, 0, h, 0));
            mark("D set access");       CU(cuMemSetAccess(va, sz, &rw, 1));
            mark("D teardown");         CU(cuMemUnmap(va, sz)); CU(cuMemRelease(h)); CU(cuMemAddressFree(va, sz));
        }
    }
    mark("done");
    return 0;
}
