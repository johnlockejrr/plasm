#!/usr/bin/env python3
"""emu_attn_pf.py - instruction-level emulator of the machine code of k_attn_pf_wmma (gfx1151, wave32), no GPU needed.

It disassembles build/k_attn_pf_wmma.bin with llvm-objdump (through toolchain/rdna.py), then EXECUTES that disassembly lane by lane
for a whole workgroup (4 waves, random wave interleaving, real s_barrier semantics, LDS shared between the waves) on the very job file
that the hardware test uses (build/gqa_job.bin from `verify_attn_pf.py --gen`) and writes build/gqa_out.bin.  Then
`verify_attn_pf.py --check` compares with the float64 reference.

Besides the arithmetic it checks what the hardware would punish:
  * loads complete only at s_waitcnt: reading (or overwriting) a VGPR with a load in flight is an error (missing wait),
  * WMMA operands of lanes 16..31 must duplicate lanes 0..15, ds_load_b128/ds_store_b128 must be 16-byte aligned,
  * LDS accesses stay inside the group segment and global accesses inside the job image,
  * every wave must reach s_barrier together.

    python3 emu_attn_pf.py [--cases 0,1,2] [--seed N]
"""
import argparse
import os
import random
import re
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
BUILD = os.path.join(HERE, "build")
KBIN = os.path.join(BUILD, "k_attn_pf_wmma.bin")
JOB = os.path.join(BUILD, "gqa_job.bin")
OUT = os.path.join(BUILD, "gqa_out.bin")
LDS_BYTES = 54528
BASE = 0x10000          # address of the job image inside the emulated memory
M32 = 0xFFFFFFFF

np.seterr(all="ignore")


def disassemble():
    objdump = "/usr/bin/llvm-objdump-18" if os.path.exists("/usr/bin/llvm-objdump-18") else "llvm-objdump"
    txt = subprocess.run([sys.executable, os.path.join(ROOT, "toolchain", "rdna.py"), "--objdump", objdump, "--arch", "gfx1151",
                          "--skip-desc", "256", KBIN], capture_output=True, text=True, check=True).stdout
    prog, addr2idx = [], {}
    for line in txt.splitlines():
        m = re.match(r"^\t(\S+)\s*(.*?)\s*//\s*([0-9A-Fa-f]+):", line)
        if not m:
            continue
        op, args, addr = m.group(1), m.group(2), int(m.group(3), 16)
        if op in ("RDNA",):
            continue
        # strip trailing target comment of branches:  "s_cbranch_scc0 1  <k_attn...>"
        args = re.sub(r"<.*$", "", args).strip()
        addr2idx[addr] = len(prog)
        prog.append((op, args, addr))
    return prog, addr2idx


def split_args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def reg_range(tok):
    m = re.match(r"^([vs])\[(\d+):(\d+)\]$", tok)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3)) - int(m.group(2)) + 1
    m = re.match(r"^([vs])(\d+)$", tok)
    if m:
        return m.group(1), int(m.group(2)), 1
    raise ValueError(tok)


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


class Wave:
    def __init__(self, prog, tid0):
        self.prog = prog
        self.pc = 0
        self.v = np.zeros((256, 32), np.uint32)
        self.s = np.zeros(128, np.uint32)
        self.vcc = 0
        self.exec = M32
        self.scc = 0
        self.v[0] = tid0 + np.arange(32, dtype=np.uint32)
        self.vmq, self.lgq = [], []            # in-flight loads: (list of (reg, data[32]))
        self.pending = set()
        self.at_barrier = False
        self.done = False
        self.ninstr = 0


class Emu:
    def __init__(self, mem, prog, addr2idx):
        self.mem = mem
        self.prog = prog
        self.a2i = addr2idx
        self.lds = np.zeros(LDS_BYTES, np.uint8)
        self.laneidx = np.arange(32, dtype=np.uint32)
        # pre-split args
        self.offs = [int((re.search(r"offset:(-?\d+)", a) or [0, 0])[1]) for (_, a, _) in prog]
        self.pargs = [split_args(re.sub(r"\s*offset:-?\d+", "", a)) for (_, a, _) in prog]

    # ----- operand helpers -----
    def val(self, w, tok):
        if re.match(r"^v\d+$", tok):
            r = int(tok[1:])
            if r in w.pending:
                raise RuntimeError(f"pc={w.prog[w.pc][2]:#x}: read of v{r} with a load in flight (missing s_waitcnt)")
            return w.v[r].copy()
        if re.match(r"^s\d+$", tok):
            return np.full(32, w.s[int(tok[1:])], np.uint32)
        if tok == "vcc_lo":
            return np.full(32, w.vcc, np.uint32)
        if tok == "exec_lo":
            return np.full(32, w.exec, np.uint32)
        if tok == "null":
            return np.zeros(32, np.uint32)
        if re.match(r"^-?\d+\.\d+$", tok):
            return np.full(32, f32bits(float(tok)), np.uint32)
        if tok.startswith("0x") or tok.startswith("-0x"):
            return np.full(32, int(tok, 16) & M32, np.uint32)
        if re.match(r"^-?\d+$", tok):
            return np.full(32, int(tok) & M32, np.uint32)
        raise ValueError(f"operand {tok}")

    def sval(self, w, tok):
        return int(self.val(w, tok)[0])

    def setv(self, w, tok, data):
        r = int(tok[1:])
        if r in w.pending:
            raise RuntimeError(f"pc={w.prog[w.pc][2]:#x}: write of v{r} with a load in flight")
        m = np.array([(w.exec >> i) & 1 for i in range(32)], bool)
        w.v[r] = np.where(m, np.asarray(data, np.uint32), w.v[r])

    @staticmethod
    def f(x):
        return x.view(np.float32)

    @staticmethod
    def u(x):
        return np.asarray(x, np.float32).view(np.uint32)

    def setsgpr(self, w, tok, x):
        if tok == "vcc_lo":
            w.vcc = int(x) & M32
        elif tok == "exec_lo":
            w.exec = int(x) & M32
        else:
            w.s[int(tok[1:])] = int(x) & M32

    def complete(self, w, q, keep):
        while len(q) > keep:
            for r, data in q.pop(0):
                w.v[r] = data
                w.pending.discard(r)

    def lane_mask(self, w):
        return np.array([(w.exec >> i) & 1 for i in range(32)], bool)

    def gaddr(self, w, vtok, stok, off):
        vo = self.val(w, vtok).astype(np.uint64)
        lo, hi = int(w.s[int(stok[2:].split(":")[0])]), int(w.s[int(stok[2:].split(":")[0]) + 1])
        return (hi << 32 | lo) + vo + off

    # ----- one instruction -----
    def step(self, w):
        op, _, addr = w.prog[w.pc]
        a = self.pargs[w.pc]
        w.ninstr += 1
        npc = w.pc + 1
        o = op[:-4] if op.endswith("_e32") else op
        V = self.val
        F = self.f
        U = self.u
        if o == "s_endpgm":
            w.done = True
            return
        if o in ("s_waitcnt", "s_waitcnt_vscnt"):
            if o == "s_waitcnt":
                for name, q in (("vmcnt", w.vmq), ("lgkmcnt", w.lgq)):
                    m = re.search(name + r"\((\d+)\)", a[0] if a else "")
                    if m:
                        self.complete(w, q, int(m.group(1)))
            w.pc = npc
            return
        if o == "s_barrier":
            w.at_barrier = True
            w.pc = npc
            return
        if o == "s_branch" or o.startswith("s_cbranch"):
            n = int(a[0])
            if n >= 1 << 15:
                n -= 1 << 16
            tgt = addr + 4 + 4 * n
            take = True
            if o == "s_cbranch_scc0":
                take = w.scc == 0
            elif o == "s_cbranch_scc1":
                take = w.scc == 1
            elif o == "s_cbranch_vccz":
                take = (w.vcc & M32) == 0
            elif o == "s_cbranch_vccnz":
                take = (w.vcc & M32) != 0
            elif o != "s_branch":
                raise NotImplementedError(o)
            w.pc = self.a2i[tgt] if take else npc
            return
        # ---- scalar ALU ----
        if o.startswith("s_"):
            if o.startswith("s_load_"):
                n = {"b32": 1, "b64": 2, "b128": 4, "b256": 8}[o.split("_")[-1]]
                kind, lo, _ = reg_range(a[0])
                base = int(w.s[int(a[1][2:].split(":")[0])]) | int(w.s[int(a[1][2:].split(":")[0]) + 1]) << 32
                off = 0 if a[2] == "null" else int(a[2], 0)
                data = np.frombuffer(self.mem[base + off: base + off + 4 * n].tobytes(), np.uint32)
                w.s[lo:lo + n] = data
                w.pc = npc
                return
            sv = self.sval
            if o == "s_mov_b32":
                self.setsgpr(w, a[0], sv(w, a[1]))
            elif o == "s_add_u32":
                r = sv(w, a[1]) + sv(w, a[2])
                w.scc = int(r > M32)
                self.setsgpr(w, a[0], r)
            elif o == "s_sub_u32":
                r = sv(w, a[1]) - sv(w, a[2])
                w.scc = int(r < 0)
                self.setsgpr(w, a[0], r)
            elif o == "s_lshl_b32":
                self.setsgpr(w, a[0], sv(w, a[1]) << (sv(w, a[2]) & 31))
            elif o == "s_lshr_b32":
                self.setsgpr(w, a[0], sv(w, a[1]) >> (sv(w, a[2]) & 31))
            elif o == "s_and_b32":
                self.setsgpr(w, a[0], sv(w, a[1]) & sv(w, a[2]))
            elif o == "s_cmp_lt_u32":
                w.scc = int(sv(w, a[0]) < sv(w, a[1]))
            elif o == "s_cmp_ge_u32":
                w.scc = int(sv(w, a[0]) >= sv(w, a[1]))
            elif o == "s_and_saveexec_b32":
                old = w.exec
                self.setsgpr(w, a[0], old)
                w.exec = old & sv(w, a[1])
            else:
                raise NotImplementedError(o)
            w.pc = npc
            return
        # ---- vector ALU ----
        if o == "v_readfirstlane_b32":
            self.setsgpr(w, a[0], int(V(w, a[1])[0]))
        elif o == "v_mov_b32":
            self.setv(w, a[0], V(w, a[1]))
        elif o == "v_lshrrev_b32":
            self.setv(w, a[0], V(w, a[2]) >> (V(w, a[1]) & 31))
        elif o == "v_lshlrev_b32":
            self.setv(w, a[0], V(w, a[2]) << (V(w, a[1]) & 31))
        elif o == "v_and_b32":
            self.setv(w, a[0], V(w, a[1]) & V(w, a[2]))
        elif o == "v_add_nc_u32":
            self.setv(w, a[0], V(w, a[1]) + V(w, a[2]))
        elif o == "v_sub_nc_u32":
            self.setv(w, a[0], V(w, a[1]) - V(w, a[2]))
        elif o == "v_mul_lo_u32":
            self.setv(w, a[0], (V(w, a[1]).astype(np.uint64) * V(w, a[2]).astype(np.uint64)) & M32)
        elif o == "v_mad_u32_u24":
            self.setv(w, a[0], (V(w, a[1]) & 0xFFFFFF).astype(np.uint64) * (V(w, a[2]) & 0xFFFFFF) + V(w, a[3]))
        elif o in ("v_mul_f32", "v_add_f32", "v_sub_f32", "v_max_f32"):
            x, y = F(V(w, a[1])), F(V(w, a[2]))
            r = {"v_mul_f32": x * y, "v_add_f32": x + y, "v_sub_f32": x - y, "v_max_f32": np.maximum(x, y)}[o]
            self.setv(w, a[0], U(r))
        elif o == "v_exp_f32":
            self.setv(w, a[0], U(np.exp2(F(V(w, a[1])).astype(np.float64)).astype(np.float32)))
        elif o == "v_rcp_f32":
            self.setv(w, a[0], U(np.float32(1) / F(V(w, a[1]))))
        elif o.startswith("v_cmp_"):
            _, _, rel, ty = o.split("_")
            x, y = V(w, a[1]), V(w, a[2])
            if ty == "f32":
                x, y = F(x), F(y)
            r = {"lt": x < y, "gt": x > y, "eq": x == y, "ge": x >= y, "le": x <= y}[rel]
            m = self.lane_mask(w)
            w.vcc = int(sum(int(b) << i for i, b in enumerate(r & m)))
        elif o == "v_cndmask_b32":
            c = np.array([(w.vcc >> i) & 1 for i in range(32)], bool)
            self.setv(w, a[0], np.where(c, V(w, a[2]), V(w, a[1])))
        elif o == "v_perm_b32":
            s0, s1, sel = V(w, a[1]), V(w, a[2]), V(w, a[3])
            res = np.zeros(32, np.uint32)
            for b in range(4):
                sb = (sel >> (8 * b)) & 0xFF
                byte = np.where(sb < 4, (s1 >> (8 * np.minimum(sb, 3))) & 0xFF, (s0 >> (8 * np.minimum(sb - 4, 3))) & 0xFF)
                res |= (byte.astype(np.uint32) << (8 * b))
            self.setv(w, a[0], res)
        elif o == "v_permlanex16_b32":
            src = w.v[int(a[1][1:])]
            if int(a[1][1:]) in w.pending:
                raise RuntimeError("permlane source pending")
            sel = (int(w.s[int(a[2][1:])]) | int(w.s[int(a[3][1:])]) << 32)
            res = np.zeros(32, np.uint32)
            for l in range(32):
                nib = (sel >> (4 * (l % 16))) & 15
                res[l] = src[(l // 16 ^ 1) * 16 + nib]
            self.setv(w, a[0], res)
        elif o == "v_cvt_pk_rtz_f16_f32":
            def rtz(x):
                x = F(x)
                h = x.astype(np.float16)
                over = np.abs(h.astype(np.float32)) > np.abs(x)
                h = np.where(over, np.nextafter(h, np.float16(0)), h).astype(np.float16)
                return h.view(np.uint16).astype(np.uint32)
            self.setv(w, a[0], rtz(V(w, a[1])) | (rtz(V(w, a[2])) << 16))
        elif o == "v_wmma_f32_16x16x16_f16":
            def frag(tok):
                _, r, n = reg_range(tok)
                assert n == 8
                for rr in range(r, r + 8):
                    if rr in w.pending:
                        raise RuntimeError("WMMA operand pending (missing wait)")
                x = w.v[r:r + 8].T.copy()                       # [32 lanes][8 dwords]
                return x.view(np.float16).reshape(32, 16)      # lo, hi per dword
            A, B = frag(a[1]), frag(a[2])
            if not (np.array_equal(A[:16], A[16:]) and np.array_equal(B[:16], B[16:])):
                raise RuntimeError(f"pc={addr:#x}: WMMA operands of lanes 16..31 do not duplicate lanes 0..15")
            _, rd, _ = reg_range(a[0])
            if a[3] in ("0",):
                C = np.zeros((8, 32), np.float32)
            else:
                _, rc, _ = reg_range(a[3])
                C = w.v[rc:rc + 8].view(np.float32).copy()
            Dm = A[:16].astype(np.float32) @ B[:16].astype(np.float32).T       # [m][n]
            D = np.zeros((8, 32), np.float32)
            for i in range(8):
                for l in range(32):
                    D[i, l] = C[i, l] + Dm[2 * i + l // 16, l % 16]
            w.v[rd:rd + 8] = D.view(np.uint32)
        # ---- memory ----
        elif o.startswith("ds_"):
            off = self.offs[w.pc]
            m_ = self.lane_mask(w)
            if o == "ds_load_b128":
                _, rd, _ = reg_range(a[0])
                addrs = V(w, a[1]).astype(np.int64) + off
                data = np.zeros((4, 32), np.uint32)
                for l in range(32):
                    if m_[l]:
                        assert addrs[l] % 16 == 0 and 0 <= addrs[l] and addrs[l] + 16 <= LDS_BYTES, f"ds_load_b128 {addrs[l]}"
                        data[:, l] = self.lds[addrs[l]:addrs[l] + 16].view(np.uint32)
                self.queue(w, w.lgq, [(rd + i, data[i]) for i in range(4)], data_regs=True)
            elif o in ("ds_store_b32", "ds_store_b128"):
                n = 1 if o.endswith("b32") else 4
                _, rs, _ = reg_range(a[1])
                addrs = V(w, a[0]).astype(np.int64) + off
                for i in range(n):
                    if rs + i in w.pending:
                        raise RuntimeError("ds store data pending")
                for l in range(32):
                    if m_[l]:
                        assert addrs[l] % (4 * n) == 0 and 0 <= addrs[l] and addrs[l] + 4 * n <= LDS_BYTES, f"{o} {addrs[l]}"
                        self.lds[addrs[l]:addrs[l] + 4 * n].view(np.uint32)[:] = w.v[rs:rs + n, l]
                w.lgq.append([])
            else:
                raise NotImplementedError(o)
        elif o.startswith("global_"):
            off = self.offs[w.pc]
            m_ = self.lane_mask(w)
            if o in ("global_load_b128", "global_load_b32"):
                n = 4 if o.endswith("b128") else 1
                _, rd, _ = reg_range(a[0])
                addrs = self.gaddr(w, a[1], a[2], off)
                data = np.zeros((n, 32), np.uint32)
                for l in range(32):
                    if m_[l]:
                        ad = int(addrs[l])
                        assert BASE <= ad and ad + 4 * n <= len(self.mem), f"global load out of image {ad:#x}"
                        data[:, l] = np.frombuffer(self.mem[ad:ad + 4 * n].tobytes(), np.uint32)
                self.queue(w, w.vmq, [(rd + i, data[i]) for i in range(n)], data_regs=True, lanes=m_)
            elif o == "global_store_b32":
                addrs = self.gaddr(w, a[0], a[2], off)
                data = V(w, a[1])
                for l in range(32):
                    if m_[l]:
                        ad = int(addrs[l])
                        assert BASE <= ad and ad + 4 <= len(self.mem), f"global store out of image {ad:#x}"
                        self.mem[ad:ad + 4] = np.frombuffer(np.uint32(data[l]).tobytes(), np.uint8)
            else:
                raise NotImplementedError(o)
        else:
            raise NotImplementedError(op)
        w.pc = npc

    def queue(self, w, q, items, data_regs, lanes=None):
        for r, _ in items:
            if r in w.pending:
                raise RuntimeError(f"pc={w.prog[w.pc][2]:#x}: load into v{r} with a load in flight")
        keep = []
        for r, d in items:
            if lanes is not None:                      # exec-masked lanes keep their old value
                d = np.where(lanes, d, w.v[r])
            keep.append((r, d))
            w.pending.add(r)
        q.append(keep)

    # ----- workgroup -----
    def run_wg(self, tgid, kernarg_addr, nthreads, rng):
        self.lds[:] = 0
        waves = []
        for wi in range(nthreads // 32):
            w = Wave(self.prog, 32 * wi)
            w.s[0], w.s[1] = kernarg_addr & M32, kernarg_addr >> 32
            w.s[2] = tgid
            waves.append(w)
        while True:
            live = [w for w in waves if not w.done]
            if not live:
                break
            run = [w for w in live if not w.at_barrier]
            if not run:
                if len(live) != len(waves):
                    raise RuntimeError("barrier with finished waves")
                for w in live:
                    w.at_barrier = False
                continue
            w = rng.choice(run)
            self.step(w)
        for w in waves:
            if w.vmq or w.lgq:
                pass
        return sum(w.ninstr for w in waves)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="", help="comma separated case indices to run (default: all small ones)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if not os.path.exists(KBIN):
        sys.exit(f"{KBIN} missing: run `make build/k_attn_pf_wmma.bin` first")
    prog, a2i = disassemble()
    job = open(JOB, "rb").read()
    ndisp, nreloc, fbytes, out_off, out_len, img_start = struct.unpack_from("<IIQQQQ", job, 0)
    tab = [struct.unpack_from("<IIIIQQ", job, 0x40 + 32 * i) for i in range(ndisp)]
    relocs = [struct.unpack_from("<Q", job, 0x40 + 32 * ndisp + 8 * i)[0] for i in range(nreloc)]
    img = np.frombuffer(job[img_start:], np.uint8).copy()
    mem = np.zeros(BASE + len(img), np.uint8)
    mem[BASE:] = img
    for r in relocs:
        v = struct.unpack_from("<Q", mem.tobytes(), BASE + r)[0] + BASE
        mem[BASE + r: BASE + r + 8] = np.frombuffer(struct.pack("<Q", v), np.uint8)
    emu = Emu(mem, prog, a2i)
    want = set(int(x) for x in args.cases.split(",") if x != "")
    rng = random.Random(args.seed)
    for di, (kidx, grid, block, lds, karg_off, _) in enumerate(tab):
        if want and di not in want:
            continue
        nwg = grid // block
        n = 0
        for wg in range(nwg):
            n += emu.run_wg(wg, BASE + karg_off, block, rng)
        print(f"dispatch {di}: {nwg} workgroups, {n} wave-instructions executed", flush=True)
    with open(OUT, "wb") as f:
        f.write(mem[BASE + out_off: BASE + out_off + out_len].tobytes())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
