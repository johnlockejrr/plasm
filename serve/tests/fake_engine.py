"""Protocol-v1 stand-in for qwen4_kfd --serve.  The 'model' is a fixed pseudo-random
next-token distribution; drafts are right ~70% of the time.  Greedy/sampled flows follow main.asm."""
import os, struct, sys, hashlib
import numpy as np

VOCAB, MAXCTX = 1000, 4096
rf, wf = os.fdopen(3, "rb", buffering=0), os.fdopen(4, "wb", buffering=0)
def rx(n):
    b = b""
    while len(b) < n:
        c = rf.read(n - len(b))
        if not c: sys.exit(0)
        b += c
    return b
def recv(): t, n = struct.unpack("<II", rx(8)); return t, rx(n)
def send(t, p=b""): wf.write(struct.pack("<II", t, len(p)) + p)
def logits(ctx):  # deterministic per context
    h = int.from_bytes(hashlib.sha256(struct.pack("<%dI" % len(ctx), *ctx)).digest()[:8], "little")
    return np.random.default_rng(h).normal(0, 2, VOCAB).astype(np.float32)
def cands(ctx, K):
    lg = logits(ctx); idx = np.argsort(-lg, kind="stable")[:K]
    return b"".join(struct.pack("<If", int(i), float(lg[i])) for i in idx)

send(10, struct.pack("<5I", 1, VOCAB, 64, MAXCTX, 1))
snaps = {}
cancel = False
def poll_cancel():
    import select
    global cancel
    if select.select([rf], [], [], 0)[0]:
        t, _ = recv()
        if t == 3: cancel = True
        if t == 4: sys.exit(0)
while True:
    t, p = recv()
    if t == 4: break
    if t != 1: continue
    flags, max_new, K, n = struct.unpack("<4I", p[:16]); off = 16; snap_req = []
    if flags & 2:
        ns = struct.unpack("<I", p[16:20])[0]; snap_req = list(struct.unpack("<%dI" % ns, p[20:20 + 4 * ns])); off = 20 + 4 * ns
    ctx = list(struct.unpack("<%dI" % n, p[off:off + 4 * n])); flags &= 1
    prompt = list(ctx)
    # fake prefix cache: longest stored snapshot L < n whose tokens [0, L] match; positions asked for are stored
    cached = max([L for L in snaps if L < n and snaps[L] == tuple(prompt[:L + 1])], default=0)
    for L in [L for L in snaps if L > cached]: del snaps[L]
    cancel = False; out = []; reason = 0
    if not flags:
        while len(out) < max_new and not cancel:
            lg = logits(ctx); tk = int(np.argmax(lg)); ctx.append(tk); out.append(tk); send(12, struct.pack("<I", tk)); poll_cancel()
        reason = 2 if cancel else 1
    else:
        send(11, struct.pack("<3I", 1, K, 0) + cands(ctx, K)); t, p = recv()
        if t != 2 or struct.unpack("<I", p[:4])[0] != 1: reason = 2
        else:
            ctx.append(struct.unpack("<I", p[4:8])[0]); out.append(ctx[-1])
            while reason == 0 and len(out) < max_new:
                # drafts: 3 guesses, each right with prob .7 per the true greedy chain
                drafts = []; c = list(ctx)
                for i in range(3):
                    g = int(np.argmax(logits(c))); 
                    if (g * 7 + i) % 10 >= 7: g = (g + 1) % VOCAB
                    drafts.append(g); c.append(g)
                body = struct.pack("<3I", 4, K, 3) + struct.pack("<3I", *drafts)
                c = list(ctx)
                for i in range(4):
                    body += cands(c, K)
                    if i < 3: c.append(drafts[i])
                send(11, body); t, p = recv()
                if t != 2: reason = 2; break
                m = struct.unpack("<I", p[:4])[0]
                if m == 0: reason = 2; break
                toks = list(struct.unpack("<%dI" % m, p[4:4 + 4 * m]))
                assert toks[:-1] == drafts[:m - 1], "accepted drafts must equal the verified drafts"
                ctx += toks; out += toks
            if reason == 0: reason = 1
    for L in snap_req:
        if cached < L < n: snaps[L] = tuple(prompt[:L + 1])
    snaps = {L: t for L, t in list(snaps.items())[-6:]}
    send(13, struct.pack("<5I", reason, len(out), n, 0, cached))
