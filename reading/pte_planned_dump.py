#!/usr/bin/env python3
"""T1 (11/26, reading assistant): list memory-planned tensors of an ExecuTorch .pte.
Pure Python, no dependencies (reads the flatbuffer directly, schema/program.fbs field order).
Usage: python3 pte_planned_dump.py MODEL.pte [--top 40] [--method forward]
Read-only: it only reads the file.
"""
import struct, sys, argparse, collections, mmap

ELSIZE = {0:1,1:1,2:2,3:4,4:8,5:2,6:4,7:8,11:1,12:1,13:1,14:4,15:2,16:1,17:1,22:2,23:1,24:1,25:1,26:1,27:2,28:4,29:8}
STNAME = {0:"u8",1:"i8",2:"i16",3:"i32",4:"i64",5:"f16",6:"f32",7:"f64",11:"bool",12:"qi8",13:"qu8",14:"qi32",15:"bf16",27:"u16",28:"u32",29:"u64"}

class FB:
    def __init__(self, b): self.b = b
    def u8(self, o): return struct.unpack_from("<B", self.b, o)[0]
    def i8(self, o): return struct.unpack_from("<b", self.b, o)[0]
    def u32(self, o): return struct.unpack_from("<I", self.b, o)[0]
    def i32(self, o): return struct.unpack_from("<i", self.b, o)[0]
    def i64(self, o): return struct.unpack_from("<q", self.b, o)[0]
    def u64(self, o): return struct.unpack_from("<Q", self.b, o)[0]
    def field(self, t, slot):
        vt = t - self.i32(t)
        vlen = struct.unpack_from("<H", self.b, vt)[0]
        p = 4 + 2 * slot
        if p >= vlen: return None
        off = struct.unpack_from("<H", self.b, vt + p)[0]
        return t + off if off else None
    def ref(self, o): return o + self.u32(o)
    def table(self, t, slot):
        f = self.field(t, slot); return self.ref(f) if f is not None else None
    def vec(self, t, slot):
        f = self.field(t, slot)
        if f is None: return None, 0
        v = self.ref(f); return v + 4, self.u32(v)
    def string(self, t, slot):
        s, n = self.vec(t, slot); return bytes(self.b[s:s+n]).decode("utf-8", "replace") if s else None
    def tables(self, t, slot):
        s, n = self.vec(t, slot); return [self.ref(s + 4*i) for i in range(n)] if s else []
    def ints(self, t, slot, w=4):
        s, n = self.vec(t, slot)
        if not s: return []
        fmt = {4:"<i", 8:"<q", 1:"<B"}[w]
        return [struct.unpack_from(fmt, self.b, s + w*i)[0] for i in range(n)]
    def scalar(self, t, slot, kind, default=0):
        f = self.field(t, slot)
        if f is None: return default
        return {"u8":self.u8,"i8":self.i8,"u32":self.u32,"i32":self.i32,"i64":self.i64,"u64":self.u64}[kind](f)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pte"); ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--method", default="forward")
    ap.add_argument("--touch", default="", help="comma list of L:P (prompt tokens, KV positions) to estimate touched pages")
    ap.add_argument("--all", action="store_true", help="print every planned tensor")
    a = ap.parse_args()
    f = open(a.pte, "rb"); b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); fb = FB(b)  # mmap: no 1 GB copy
    assert bytes(b[4:8]) == b"ET12", f"not an ET12 flatbuffer: {b[4:8]!r}"
    root = fb.u32(0)
    plans = fb.tables(root, 1)
    print(f"file={a.pte} size={len(b)} B, methods={len(plans)}")
    target = None
    for ep in plans:
        name = fb.string(ep, 0); nbs = fb.ints(ep, 8, 8)
        vals = fb.tables(ep, 2); outs = fb.ints(ep, 4)
        line = f"  method {name}: values={len(vals)} non_const_buffer_sizes={nbs}"
        if len(outs) == 1:  # constant methods: print the returned value
            ev = vals[outs[0]]; ty = fb.scalar(ev, 0, "u8"); vt = fb.table(ev, 1)
            if ty == 2: line += f"  -> Int {fb.scalar(vt, 0, 'i64')}"
            elif ty == 3: line += f"  -> Bool {fb.scalar(vt, 0, 'u8')}"
            elif ty == 4: line += f"  -> Double {struct.unpack_from('<d', b, fb.field(vt,0))[0] if fb.field(vt,0) else 0.0}"
        print(line)
        if name == a.method: target = ep
    if target is None: print("method not found"); return
    ep = target
    ops = [(fb.string(o, 0) or "") + ("." + fb.string(o, 1) if fb.string(o, 1) else "") for o in fb.tables(ep, 6)]
    dels = [fb.string(d, 0) for d in fb.tables(ep, 7)]
    vals = fb.tables(ep, 2)
    # instruction references per value
    refs = collections.defaultdict(list)
    ins_desc = []
    for ch in fb.tables(ep, 5):
        for ins in fb.tables(ch, 2):
            ty = fb.scalar(ins, 0, "u8"); it = fb.table(ins, 1); k = len(ins_desc)
            if ty == 1:
                desc = ops[fb.scalar(it, 0, "i32")]; args = fb.ints(it, 1)
            elif ty == 2:
                desc = "delegate:" + (dels[fb.scalar(it, 0, "i32")] or "?"); args = fb.ints(it, 1)
            elif ty == 3:
                desc = "move"; args = [fb.scalar(it, 0, "i32"), fb.scalar(it, 1, "i32")]
            else:
                desc = f"instr{ty}"; args = []
            ins_desc.append(desc)
            for ai, v in enumerate(args): refs[v].append((k, ai, len(args)))
    inputs = set(fb.ints(ep, 3)); outputs = set(fb.ints(ep, 4))
    rows = []
    for i, ev in enumerate(vals):
        if fb.scalar(ev, 0, "u8") != 5: continue
        t = fb.table(ev, 1); al = fb.table(t, 6)
        if al is None: continue
        st = fb.scalar(t, 0, "i8"); sizes = fb.ints(t, 2)
        n = 1
        for s in sizes: n *= s
        nbytes = n * ELSIZE.get(st, 1)
        mid = fb.scalar(al, 0, "u32"); off = fb.scalar(al, 1, "u32") | (fb.scalar(al, 2, "u32") << 32)
        dbi = fb.scalar(t, 5, "u32"); dyn = fb.scalar(t, 8, "i8")
        eti = fb.table(t, 9); fqn = fb.string(eti, 1) if eti else None
        r = refs.get(i, [])
        first = r[0][0] if r else -1; last = r[-1][0] if r else -1
        prod = ins_desc[first] if r else ("input" if i in inputs else "-")
        is_kv = any(ins_desc[k].startswith("llama::update_cache") for k, _, _ in r)
        kind = "mutable" if (fqn or dbi) else ("kv" if is_kv and i not in inputs else ("input" if i in inputs else ("output" if i in outputs else "act")))
        rows.append(dict(idx=i, mem=mid, off=off, nbytes=nbytes, st=STNAME.get(st, st), sizes=sizes, dyn=dyn,
                         kind=kind, fqn=fqn or "", first=first, last=last, prod=prod, nref=len(r)))
    print(f"planned tensors: {len(rows)}, instructions: {len(ins_desc)}")
    bymem = collections.defaultdict(list)
    for r in rows: bymem[r["mem"]].append(r)
    for mid, rs in sorted(bymem.items()):
        end = max(r["off"] + r["nbytes"] for r in rs)
        # union of byte ranges
        iv = sorted((r["off"], r["off"] + r["nbytes"]) for r in rs if r["nbytes"])
        cov = 0; cs = ce = None
        for s, e in iv:
            if cs is None or s > ce:
                if cs is not None: cov += ce - cs
                cs, ce = s, e
            else: ce = max(ce, e)
        if cs is not None: cov += ce - cs
        mut = [r for r in rs if r["kind"] in ("mutable", "kv")]
        mut_b = sum(r["nbytes"] for r in mut)
        print(f"mem_id {mid}: tensors={len(rs)} max_end={end} B ({end/2**20:.3f} MiB) union={cov/2**20:.3f} MiB "
              f"mutable(KV etc.)={len(mut)} sum={mut_b/2**20:.3f} MiB")
        # region not used by mutable buffers
        mut_iv = sorted((r["off"], r["off"] + r["nbytes"]) for r in mut)
        if mut_iv:
            print(f"  mutable range: {min(s for s,_ in mut_iv)} .. {max(e for _,e in mut_iv)} B")
        print(f"  top {a.top} by size (idx, kind, dtype, shape, MiB, offset, first..last instr, producer, fqn):")
        for r in sorted(rs, key=lambda r: -r["nbytes"])[:a.top]:
            print(f"   v{r['idx']:<5} {r['kind']:<7} {r['st']:<5} {str(r['sizes']):<26} {r['nbytes']/2**20:9.3f} "
                  f"off={r['off']:<11} i{r['first']}..i{r['last']} {r['prod'][:40]:<40} {r['fqn'][:50]}")
        # non-mutable tensors live at the same time as the peak? report max concurrent non-mutable bytes per instruction
        act = [r for r in rs if r["kind"] not in ("mutable", "kv") and r["first"] >= 0]
        if act:
            peak = 0; peak_k = -1
            for k in range(len(ins_desc)):
                s = sum(r["nbytes"] for r in act if r["first"] <= k <= r["last"])
                if s > peak: peak, peak_k = s, k
            print(f"  non-mutable live peak: {peak/2**20:.3f} MiB at instr {peak_k} ({ins_desc[peak_k]})")
    if a.all:
        print("ALL planned tensors (idx kind dtype sizes bytes offset first last producer):")
        for r in sorted(rows, key=lambda r: (r["off"], -r["nbytes"])):
            print(f"  v{r['idx']} {r['kind']} {r['st']} {r['sizes']} {r['nbytes']} {r['off']} i{r['first']} i{r['last']} {r['prod']}")
    if a.touch:
        smax = max((d for r in rows for d in r["sizes"]), default=0)
        ctx = None; sl = None
        for ep2 in plans:
            if fb.string(ep2, 0) == "get_max_context_len":
                ev = fb.tables(ep2, 2)[fb.ints(ep2, 4)[0]]; ctx = fb.scalar(fb.table(ev, 1), 0, "i64")
            if fb.string(ep2, 0) == "get_max_seq_len":
                ev = fb.tables(ep2, 2)[fb.ints(ep2, 4)[0]]; sl = fb.scalar(fb.table(ev, 1), 0, "i64")
        dyn_max = (sl - 1) if sl else -1  # dynamic token dim upper bound used by the export (observed 2047 for max_seq_len 2048)
        PAGE = 4096
        for spec in a.touch.split(","):
            L, P = (int(x) for x in spec.split(":"))
            pages = {}
            for r in rows:
                if r["nbytes"] == 0: continue
                es = ELSIZE.get({v: k for k, v in STNAME.items()}.get(r["st"], r["st"]), 1)
                sizes = list(r["sizes"])
                if r["kind"] == "kv" and ctx in sizes:
                    d = sizes.index(ctx); new = P
                elif dyn_max in sizes:
                    d = sizes.index(dyn_max); new = L
                else:
                    d = None
                if d is None:
                    ivs = [(r["off"], r["off"] + r["nbytes"])]
                else:
                    outer = 1
                    for x in sizes[:d]: outer *= x
                    inner = es
                    for x in sizes[d+1:]: inner *= x
                    blk = sizes[d] * inner
                    ivs = [(r["off"] + o * blk, r["off"] + o * blk + min(new, sizes[d]) * inner) for o in range(outer)]
                tag = "kv" if r["kind"] == "kv" else "act"
                for s0, e0 in ivs:
                    for pg in range(s0 // PAGE, (e0 - 1) // PAGE + 1):
                        pages.setdefault(pg, set()).add(tag)
            n_all = len(pages); n_kv_only = sum(1 for v in pages.values() if v == {"kv"})
            print(f"touch L={L} P={P}: planned pages touched {n_all*PAGE/2**20:.1f} MiB "
                  f"(kv-only {n_kv_only*PAGE/2**20:.1f}, act/shared {(n_all-n_kv_only)*PAGE/2**20:.1f}); dyn_max={dyn_max} ctx={ctx}")
    c = collections.Counter(ins_desc)
    print("instruction kinds:", ", ".join(f"{k}x{v}" for k, v in c.most_common(15)))

if __name__ == "__main__":
    main()
