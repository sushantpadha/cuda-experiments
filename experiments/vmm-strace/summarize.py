#!/usr/bin/env python3
# per "== label" marker: the ioctls (device, number) issued until the next marker
# usage: summarize.py trace.txt [trace2.txt ...]   (several traces: also checks they agree)
import re, sys

UVM = {33: "MAP_EXTERNAL_ALLOCATION", 34: "FREE", 66: "UNMAP_EXTERNAL", 73: "CREATE_EXTERNAL_RANGE"}
mark_re = re.compile(r'write\(2<[^>]*>, "== ([^"\\]*)')
ioctl_re = re.compile(r'ioctl\(\d+</dev/([a-z0-9-]+)>, _IOC\([^,]*, (0x[0-9a-f]+|0), (0x[0-9a-f]+)')

def name(devname, nr):
    if devname == "nvidia-uvm":
        return "uvm:" + UVM.get(nr, str(nr))
    return f"{devname}:0x{nr:02x}"

def parse(path):
    rows, cur = [], None
    for line in open(path):
        m = mark_re.search(line)
        if m:
            cur = [m.group(1), []]; rows.append(cur); continue
        m = ioctl_re.search(line)
        if m and cur is not None:
            cur[1].append(name(m.group(1), int(m.group(3), 16)))
    return rows

traces = [parse(p) for p in sys.argv[1:]]
for label, calls in traces[0]:
    print(f"{label:28s} {' '.join(calls) or '-'}")
for p, t in zip(sys.argv[2:], traces[1:]):
    print(f"{p.rsplit('/', 1)[-1]}: {'same' if t == traces[0] else 'DIFFERS'}")

# same label across iterations within the first trace
seen = {}
for label, calls in traces[0]:
    if label.startswith("iter"): continue
    seen.setdefault(label, set()).add(tuple(calls))
diff = {k: v for k, v in seen.items() if len(v) > 1}
print("labels that differ across iterations:", diff or "none")
