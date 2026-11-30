// torch-vmem: libvmem backends as PyTorch CUDA allocator (CUDAPluggableAllocator)
// - backend: VMEM_BACKEND=vmem|uvm|cuda (default vmem); vmem asks vmemd at VMEM_DAEMON if one runs
// - large (> 1 MiB): own chunk, rounded to granularity; can move
// - small (<= 1 MiB): power-of-two slot in shared chunk; never moves
// - free: block to cache by size; large cache over VMEM_CACHE_MIB (default 512) destroyed once idle
// - new chunk on host while cache holds chunks: drop cache, retry for device
// events: one `ev` per block; `recorded` = ev covers all queued work on block
// - touch, free: stream waits old ev, records new ev; covers every stream
// - alloc from cache: stream waits old ev on GPU, then recorded = false (old owner's ev, not ours)
// - move, destroy: host waits ev if recorded, else whole device
// simplification: record_stream not seen (no C++ extension); touch on second stream covers it
// simplification: small slabs never destroyed; trim them too if small tensors ever pin real memory

#include "backends/cuda.h"
#include "backends/uvm.h"
#include "backends/vmem.h"

#include <c10/util/Exception.h>

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

using namespace vmem;

namespace {

constexpr size_t kSmallMax = 1 << 20, kMinObj = 512;

struct Block {
    Chunk c;                            // small: slot; large: whole chunk
    cudaEvent_t ev = nullptr;           // made on first record
    bool recorded = false;              // ev covers all queued work
    long long last_op = -1, uses = 0;   // last touch id, touch count; reset at alloc
    bool small() const { return c.size <= kSmallMax; }
};

std::mutex mu;
std::unique_ptr<Backend> be;
std::map<uintptr_t, Block> live;              // ordered: any inner address finds its block
std::map<size_t, std::vector<Block>> cache;   // free blocks by size
size_t live_bytes = 0, cached_bytes = 0, cached_large = 0, cache_cap = 512ull << 20;

[[noreturn]] void die(const char *what) {
    fprintf(stderr, "torch-vmem: %s\n", what);
    abort();
}

void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) die((std::string(what) + ": " + cudaGetErrorString(e)).c_str());
}

// touch, free: wait old ev first, so new ev covers every stream
void record(Block &b, cudaStream_t s) {
    if (b.recorded) check(cudaStreamWaitEvent(s, b.ev, 0), "cudaStreamWaitEvent");
    else if (!b.ev) check(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming), "cudaEventCreate");
    check(cudaEventRecord(b.ev, s), "cudaEventRecord");
    b.recorded = true;
}

// host waits block idle: ev if recorded, else whole device
void wait_idle(const Block &b) {
    if (b.recorded) check(cudaEventSynchronize(b.ev), "cudaEventSynchronize");
    else check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

void init() {
    const char *k = getenv("VMEM_BACKEND");
    if (!k || !strcmp(k, "vmem")) be = std::make_unique<VmemBackend>();
    else if (!strcmp(k, "uvm")) be = std::make_unique<UvmBackend>();
    else if (!strcmp(k, "cuda")) be = std::make_unique<CudaBackend>();
    else die("VMEM_BACKEND must be vmem, uvm or cuda");
    if (const char *m = getenv("VMEM_CACHE_MIB")) cache_cap = strtoull(m, nullptr, 10) << 20;
    const char *d = getenv("VMEM_DAEMON");
    if (be->open({0, d ? d : "/tmp/vmemd.sock", "torch-vmem", false}) != Status::Ok) die(be->last_error().c_str());
}

void destroy(Block &b) {
    wait_idle(b);
    cached_bytes -= b.c.size;
    cached_large -= b.c.size;
    be->destroy(b.c);
    if (b.ev) cudaEventDestroy(b.ev);
}

// destroy cached large blocks down to `keep` bytes. wait: block on busy ones, else skip. true if any went
bool trim(size_t keep = 0, bool wait = true) {
    bool any = false;
    for (auto it = cache.begin(); it != cache.end() && cached_large > keep;) {
        auto &list = it->second;
        for (size_t i = 0; it->first > kSmallMax && i < list.size() && cached_large > keep;) {
            Block &b = list[i];
            if (!wait && b.recorded && cudaEventQuery(b.ev) != cudaSuccess) { ++i; continue; }
            destroy(b);
            list.erase(list.begin() + i);
            any = true;
        }
        it = list.empty() ? cache.erase(it) : std::next(it);
    }
    return any;
}

bool create(size_t size, Chunk &c) {
    Status s = be->create(size, c);
    if (s == Status::NoMemory && trim()) s = be->create(size, c);
    // on host but cache holds memory: free cache, retry for device
    if (s == Status::Ok && c.loc == Loc::Host && cached_large && trim()) {
        be->destroy(c);
        s = be->create(size, c);
    }
    return s == Status::Ok;
}

void *alloc(size_t size, cudaStream_t stream) {
    if (!be) init();
    size_t g = be->granularity();
    bool small = size <= kSmallMax;
    size_t sz = small ? std::bit_ceil(std::max(size, kMinObj)) : (size + g - 1) / g * g;
    if (cache[sz].empty()) {
        Chunk c;
        if (!create(small ? g : sz, c)) return nullptr;   // vmem_alloc throws OutOfMemoryError
        auto &l = cache[sz];   // create() may trim, erasing map entries: look up again
        for (size_t off = 0; off < c.size; off += sz) l.push_back({{(char *)c.ptr + off, sz, c.loc}});
        cached_bytes += c.size;
        if (!small) cached_large += c.size;
    }
    auto &list = cache[sz];
    Block b = list.back();
    list.pop_back();
    // stream waits old owner on GPU; old ev then stale
    if (b.recorded) check(cudaStreamWaitEvent(stream, b.ev, 0), "cudaStreamWaitEvent");
    b.recorded = false;
    b.last_op = -1;
    b.uses = 0;
    live_bytes += sz;
    cached_bytes -= sz;
    if (!small) cached_large -= sz;
    live[(uintptr_t)b.c.ptr] = b;
    return b.c.ptr;
}

// live block holding p, or nullptr
Block *find(const void *p) {
    auto it = live.upper_bound((uintptr_t)p);
    if (it == live.begin()) return nullptr;
    --it;
    return (uintptr_t)p < it->first + it->second.c.size ? &it->second : nullptr;
}

int move(const void *p, Loc to) {
    Block *b = find(p);
    if (!b || b->small()) return (int)Status::Unsupported;
    if (b->c.loc == to) return (int)Status::Ok;
    wait_idle(*b);
    return (int)be->move(b->c, to);   // copy done on return: no new event
}

}  // namespace

// ---- C ABI: PyTorch ----

extern "C" void *vmem_alloc(ssize_t size, int device, cudaStream_t stream) {
    if (device != 0) die("only device 0 is supported");
    if (size <= 0) return nullptr;
    std::lock_guard<std::mutex> g(mu);
    void *p = nullptr;
    try {
        p = alloc(size, stream);
    } catch (const std::exception &e) {
        die(e.what());
    }
    // PyTorch does not check for null: throw, and Python sees torch.OutOfMemoryError
    if (!p) C10_THROW_ERROR(OutOfMemoryError, "torch-vmem: out of memory");
    return p;
}

extern "C" void vmem_free(void *p, ssize_t, int, cudaStream_t stream) {
    if (!p) return;
    std::lock_guard<std::mutex> g(mu);
    auto it = live.find((uintptr_t)p);
    if (it == live.end()) die("free of a pointer not from torch-vmem");
    Block b = it->second;
    live.erase(it);
    record(b, stream);
    live_bytes -= b.c.size;
    cached_bytes += b.c.size;
    if (!b.small()) cached_large += b.c.size;
    cache[b.c.size].push_back(b);
    if (cached_large > cache_cap) trim(cache_cap, false);   // free never blocks host
}

// give idle cached large chunks back to backend (and vmemd); blocks until their work done
extern "C" void vmem_trim() {
    std::lock_guard<std::mutex> g(mu);
    if (be) trim();
}

// ---- C ABI: touch and moves (torchvmem.py) ----

// mark ptrs last used here on `stream` (touch id `op`); unknown addresses skipped
extern "C" void vmem_touch(const void *const *ptrs, int n, long long op, cudaStream_t stream) {
    std::lock_guard<std::mutex> g(mu);
    for (int i = 0; i < n; i++) {
        Block *b = find(ptrs[i]);
        if (!b || b->last_op == op) continue;   // views of one block count once per touch
        record(*b, stream);
        b->last_op = op;
        b->uses++;
    }
}

// Status as int: 0 ok, 1 no memory (or vmemd refused), 2 unsupported (small, unknown, cuda backend), 4 fatal
extern "C" int vmem_evict(const void *p) {
    std::lock_guard<std::mutex> g(mu);
    return move(p, Loc::Host);
}

extern "C" int vmem_prefetch(const void *p) {
    std::lock_guard<std::mutex> g(mu);
    return move(p, Loc::Device);
}

// out: base, size, loc (0 device, 1 host), last_op, uses; false if p not in live block
extern "C" bool vmem_block(const void *p, long long out[5]) {
    std::lock_guard<std::mutex> g(mu);
    Block *b = find(p);
    if (!b) return false;
    out[0] = (long long)(uintptr_t)b->c.ptr;
    out[1] = b->c.size;
    out[2] = (int)b->c.loc;
    out[3] = b->last_op;
    out[4] = b->uses;
    return true;
}

// out: live bytes, cached bytes, backend bytes on device, on host (-1 if backend cannot tell)
extern "C" void vmem_info(long long out[4]) {
    std::lock_guard<std::mutex> g(mu);
    out[0] = live_bytes;
    out[1] = cached_bytes;
    out[2] = out[3] = -1;
    if (!be) return;
    try {
        out[2] = be->used(Loc::Device);
        out[3] = be->used(Loc::Host);
    } catch (const Error &) {}
}
