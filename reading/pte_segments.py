#!/usr/bin/env python3
"""N2 (12/03, reading assistant): map an ExecuTorch .pte's file byte ranges to what they hold.
Prints the extended header, every data segment (file offset range) and what uses it (constant
segment = non-delegated constants, delegate blobs, named data), and every constant tensor of the
forward plan with its file offset range and the op that reads it. Pure Python, read-only (mmap).
Optional: --smaps FILE (a saved /proc/<pid>/smaps) prints the Locked/Rss of each mapping of the .pte
and which segments/tensors those file ranges cover.
Usage: python3 -I pte_segments.py MODEL.pte [--smaps smaps.txt]
"""
import struct, sys, mmap, argparse, collections, re, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pte_planned_dump import FB, ELSIZE, STNAME

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pte"); ap.add_argument("--smaps"); ap.add_argument("--method", default="forward")
    a = ap.parse_args()
    f = open(a.pte, "rb"); b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); fb = FB(b)
    assert bytes(b[4:8]) == b"ET12"
    seg_base = 0
    if bytes(b[8:12]) == b"eh00":
        hlen = fb.u32(12); prog_size = fb.u64(16); seg_base = fb.u64(24)
        print(f"extended header: length={hlen} program_size={prog_size} segment_base_offset={seg_base}")
    root = fb.u32(0)
    segs = [(fb.scalar(s, 0, "u64"), fb.scalar(s, 1, "u64")) for s in fb.tables(root, 4)]
    users = collections.defaultdict(list)
    cs = fb.table(root, 5)
    cs_idx = None; cs_offs = []
    if cs is not None:
        cs_idx = fb.scalar(cs, 0, "u32"); s0, n = fb.vec(cs, 1); cs_offs = [fb.u64(s0 + 8*i) for i in range(n)] if s0 else []
        users[cs_idx].append(f"constant_segment ({len(cs_offs)} sub-buffers)")
    for k, nd in enumerate(fb.tables(root, 7)):
        users[fb.scalar(nd, 1, "u32")].append(f"named_data:{fb.string(nd, 0)}")
    plans = fb.tables(root, 1)
    target = None
    for ep in plans:
        name = fb.string(ep, 0)
        for d in fb.tables(ep, 7):
            ref = fb.table(d, 1)
            loc = fb.scalar(ref, 0, "i8"); idx = fb.scalar(ref, 1, "u32")
            if loc == 1: users[idx].append(f"delegate:{fb.string(d,0)}@{name}")
        if name == a.method: target = ep
    print(f"program flatbuffer: file [0, {seg_base}) = {seg_base/2**20:.3f} MiB")
    print(f"segments: {len(segs)}")
    tot = collections.Counter()
    seg_rows = []
    for i, (o, sz) in enumerate(segs):
        lo = seg_base + o; hi = lo + sz; u = ", ".join(users.get(i, ["?"]))
        seg_rows.append((lo, hi, i, u))
        kind = u.split(":")[0].split(" ")[0]; tot[kind] += sz
        print(f"  seg {i:3d} file [{lo}, {hi}) {sz/2**20:9.3f} MiB  {u[:80]}")
    print("bytes by kind:", {k: f"{v/2**20:.3f} MiB" for k, v in tot.items()})
    # constant tensors of the target plan
    trows = []
    if target is not None and cs_idx is not None:
        ops = [(fb.string(o, 0) or "") + ("." + fb.string(o, 1) if fb.string(o, 1) else "") for o in fb.tables(target, 6)]
        reader = {}
        for ch in fb.tables(target, 5):
            for ins in fb.tables(ch, 2):
                if fb.scalar(ins, 0, "u8") == 1:
                    it = fb.table(ins, 1); op = ops[fb.scalar(it, 0, "i32")]
                    for v in fb.ints(it, 1): reader.setdefault(v, op)
                elif fb.scalar(ins, 0, "u8") == 2:
                    it = fb.table(ins, 1)
                    for v in fb.ints(it, 1): reader.setdefault(v, "delegate")
        seg_lo = seg_base + segs[cs_idx][0]
        for i, ev in enumerate(fb.tables(target, 2)):
            if fb.scalar(ev, 0, "u8") != 5: continue
            t = fb.table(ev, 1)
            dbi = fb.scalar(t, 5, "u32")
            if dbi == 0 or fb.table(t, 6) is not None or dbi >= len(cs_offs): continue
            st = fb.scalar(t, 0, "i8"); sizes = fb.ints(t, 2); n = 1
            for x in sizes: n *= x
            nb = n * ELSIZE.get(st, 1); lo = seg_lo + cs_offs[dbi]
            trows.append((lo, lo + nb, i, STNAME.get(st, st), sizes, reader.get(i, "-")))
        trows.sort(key=lambda r: -(r[1] - r[0]))
        tsum = sum(r[1] - r[0] for r in trows)
        print(f"constant tensors in {a.method}: {len(trows)}, sum {tsum/2**20:.3f} MiB; largest:")
        for lo, hi, i, st, sz, rd in trows[:25]:
            print(f"  v{i:<5} {st:<5} {str(sz):<20} {(hi-lo)/2**20:9.3f} MiB file [{lo}, {hi})  read by {rd}")
    if a.smaps:
        base = os.path.basename(a.pte); cur = None; maps = []
        for line in open(a.smaps):
            m = re.match(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) ([0-9a-f]+) \S+ \d+\s*(.*)$", line)
            if m:
                cur = None
                if m.group(5).endswith(base):
                    cur = dict(len=int(m.group(2), 16) - int(m.group(1), 16), off=int(m.group(4), 16), perm=m.group(3)); maps.append(cur)
                continue
            if cur is not None:
                k = line.split(":")[0]
                if k in ("Rss", "Locked"): cur[k] = int(line.split()[1]) * 1024
        print(f"smaps mappings of {base}: {len(maps)}, Rss {sum(m.get('Rss',0) for m in maps)/2**20:.1f} MiB, Locked {sum(m.get('Locked',0) for m in maps)/2**20:.1f} MiB")
        for m in sorted(maps, key=lambda m: -m.get("Locked", 0))[:30]:
            lo, hi = m["off"], m["off"] + m["len"]
            what = [f"seg{i}({u.split(':')[0].split(' ')[0]})" for (slo, shi, i, u) in seg_rows if slo < hi and shi > lo]
            if lo < seg_base: what.insert(0, "program")
            tens = [f"v{r[2]}" for r in trows if r[0] < hi and r[1] > lo][:5]
            print(f"  file [{lo}, {hi}) {m['len']/2**20:8.3f} MiB Rss {m.get('Rss',0)/2**20:8.3f} Locked {m.get('Locked',0)/2**20:8.3f}  {' '.join(what)[:70]} {' '.join(tens)}")

if __name__ == "__main__":
    main()
