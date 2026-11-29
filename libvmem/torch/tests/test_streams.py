# work across streams.
# cases 1, 2: reused memory waits for the old owner's slow adds on a side stream. the block is freed while the adds
#             are queued, reused as y on the main stream and filled with -1; any late add leaves y != -1
# case 3: evict waits for adds queued on a side stream and touched there
# case 4: evict and prefetch wait for their own block only: main stays busy with work on another tensor
import torch

from common import N, backend, check_ours, log, slow_adds, tv

tv.install()
side = torch.cuda.Stream()
main = torch.cuda.current_stream()


def reuse_and_check(old, case):
    y = check_ours(torch.empty(N, device="cuda"))   # main stream
    y.fill_(-1)
    torch.cuda.synchronize()
    bad = (y != -1).sum().item()
    log(f"{case}: reused same block {y.data_ptr() == old}, elements != -1: {bad}")
    assert y.data_ptr() == old, "block was not reused, test proves nothing"
    assert bad == 0, "old owner's adds landed in the reused block"


# case 1: allocated, used and freed on side. free records the event on side; alloc on main waits for it
with torch.cuda.stream(side):
    x = check_ours(torch.zeros(N, device="cuda"))
    slow_adds(x)
    old = x.data_ptr()
    del x
reuse_and_check(old, "freed on side")

# case 2: allocated and freed on main (PyTorch frees on the allocation stream), used on side.
# the touch on side is the only thing that tells the allocator about the side work
x = check_ours(torch.zeros(N, device="cuda"))
side.wait_stream(main)   # zeros before adds
with torch.cuda.stream(side):
    slow_adds(x)
    tv.touch(x)
old = x.data_ptr()
del x
reuse_and_check(old, "used on side, touched, freed on main")

if backend == "cuda":
    log("cuda cannot move; PASS")
    raise SystemExit

# case 3: adds on side, touched there; evict from the host must wait for them
x = check_ours(torch.zeros(N, device="cuda"))
side.wait_stream(main)
with torch.cuda.stream(side):
    slow_adds(x)
    tv.touch(x)
r = tv.evict(x)
bad = (x != 1000).sum().item()
log(f"evict after touch on side: result {r}, {bad} writes lost")
assert r == tv.OK and bad == 0, "evict ran before the side stream's adds"

# case 4: x idle (touched, done); main busy with adds on y. the moves must not wait for main
tv.touch(x)
torch.cuda.synchronize()
y = torch.zeros(N, device="cuda")
slow_adds(y)
r1 = tv.prefetch(x)
busy1 = not main.query()
r2 = tv.evict(x)
busy2 = not main.query()
log(f"moves of an idle block while main is busy: prefetch {r1}, main still busy {busy1}; "
    f"evict {r2}, main still busy {busy2}")
assert r1 == r2 == tv.OK
assert busy1 and busy2, "a move waited for unrelated work on main"
log("PASS")
