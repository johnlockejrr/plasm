"""Client for the resident qwen4 engine (`qwen4_kfd --serve`), protocol v1.

The engine stays alive between requests; the model is loaded once.  Frames are
`u32 type, u32 len, payload` on fd 3 (to the engine) and fd 4 (from the engine).
"""
import os
import struct
import subprocess
import threading

from .sampler import SamplerState, SamplingParams, accept_drafts, sample

FR_REQUEST, FR_ACCEPT, FR_CANCEL, FR_SHUTDOWN = 1, 2, 3, 4
FR_READY, FR_CANDS, FR_TOKEN, FR_DONE, FR_ERROR = 10, 11, 12, 13, 14
REASONS = {0: "stop", 1: "length", 2: "cancel"}


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, cmd, cwd=None, log=None):
        """cmd: e.g. ['./build/qwen4_kfd', '--serve', '--model-dir', DIR]."""
        self.lock = threading.Lock()  # one request at a time
        import fcntl
        r0, w_to_eng = os.pipe()
        r_from_eng, w0 = os.pipe()
        # move the child's ends out of the 3/4 range so dup2 in the child cannot clobber them
        r_to_eng = fcntl.fcntl(r0, fcntl.F_DUPFD, 10)
        w_from_eng = fcntl.fcntl(w0, fcntl.F_DUPFD, 10)
        os.close(r0)
        os.close(w0)

        def prep():
            os.dup2(r_to_eng, 3)   # dup2 results are inheritable; everything else in the parent is CLOEXEC
            os.dup2(w_from_eng, 4)

        self.proc = subprocess.Popen(cmd, cwd=cwd, preexec_fn=prep, stdout=log, stderr=subprocess.STDOUT, close_fds=False)
        os.close(r_to_eng)
        os.close(w_from_eng)
        self._w = os.fdopen(w_to_eng, "wb", buffering=0)
        self._r = os.fdopen(r_from_eng, "rb", buffering=0)
        t, p = self._recv()
        if t != FR_READY:
            raise EngineError("engine did not send READY (got frame %d)" % t)
        ver, self.vocab, self.max_k, self.max_ctx = struct.unpack("<4I", p[:16])
        self.features = struct.unpack("<I", p[16:20])[0] if len(p) >= 20 else 0  # bit 0: prefix cache
        if ver != 1:
            raise EngineError("unsupported serve protocol version %d" % ver)

    # -- framing ---------------------------------------------------------
    def _read_exact(self, n):
        b = b""
        while len(b) < n:
            c = self._r.read(n - len(b))
            if not c:
                raise EngineError("engine exited (rc=%s)" % self.proc.poll())
            b += c
        return b

    def _recv(self):
        t, n = struct.unpack("<II", self._read_exact(8))
        return t, self._read_exact(n)

    def _send(self, t, payload=b""):
        self._w.write(struct.pack("<II", t, len(payload)) + payload)

    # -- API -------------------------------------------------------------
    def cancel(self):
        try:
            self._send(FR_CANCEL)
        except (BrokenPipeError, ValueError):
            pass

    def close(self):
        try:
            self._send(FR_SHUTDOWN)
            self._w.close()
        except (BrokenPipeError, ValueError):
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()

    def generate(self, prompt_ids, params: SamplingParams, max_new, stop_ids=(), top_k_cands=64, stats=None, trace=None,
                 snap_positions=()):
        """Yield token ids.  Stops at max_new, a stop id (not yielded) or on GeneratorExit
        (cancels the engine).  `stats` (dict) receives engine DONE info.
        `snap_positions`: prompt positions at which the engine should keep a prefix-cache snapshot (the engine
        restores the longest snapshot whose tokens match the start of a later prompt)."""
        params.validate()
        n = len(prompt_ids)
        if n < 1:
            raise ValueError("empty prompt")
        if n + max_new + 8 > self.max_ctx:
            raise ValueError("context length exceeded: prompt %d + max_new %d > limit %d" % (n, max_new, self.max_ctx - 8))
        stop = set(stop_ids)
        sampled = not (params.greedy and params.presence_penalty == 0 and params.frequency_penalty == 0
                       and params.repetition_penalty == 1.0)
        K = max(1, min(top_k_cands, self.max_k))
        with self.lock:
            pos = sorted({int(x) for x in snap_positions if 0 < int(x) < n})[:8] if self.features & 1 else []
            if pos:
                head = struct.pack("<4I", (1 if sampled else 0) | 2, max_new, K, n) + struct.pack("<I%dI" % len(pos), len(pos), *pos)
            else:
                head = struct.pack("<4I", 1 if sampled else 0, max_new, K, n)
            self._send(FR_REQUEST, head + struct.pack("<%dI" % n, *prompt_ids))
            state = SamplerState(params, prompt_ids) if sampled else None
            finished = False
            produced = 0
            try:
                while True:
                    t, p = self._recv()
                    if t == FR_TOKEN and sampled:
                        continue  # sampled requests: tokens come from our own draws
                    if t == FR_TOKEN:  # greedy free-run
                        tok = struct.unpack("<I", p[:4])[0]
                        if tok in stop:
                            self.cancel(); finished = True
                            self._drain(stats)
                            if stats is not None:
                                stats["reason"] = "stop"
                            return
                        produced += 1
                        yield tok
                    elif t == FR_CANDS:
                        npos, k, nd = struct.unpack("<3I", p[:12])
                        drafts = list(struct.unpack("<%dI" % nd, p[12:12 + 4 * nd]))
                        off = 12 + 4 * nd
                        cands = []
                        for _ in range(npos):
                            raw = struct.unpack("<%dI" % (2 * k), p[off:off + 8 * k])
                            ids = raw[0::2]
                            lg = struct.unpack("<%df" % k, struct.pack("<%dI" % k, *raw[1::2]))
                            cands.append((ids, lg))
                            off += 8 * k
                        if trace is not None:
                            trace(drafts, cands)
                        if nd == 0:
                            emitted = [sample(cands[0][0], cands[0][1], state).token]
                        else:
                            emitted = accept_drafts(cands, drafts, state)
                        out = []
                        hit_stop = False
                        for tk in emitted:
                            if tk in stop:
                                hit_stop = True
                                break
                            out.append(tk)
                        room = max_new - produced
                        if len(out) > room:
                            out = out[:room]
                        if hit_stop or produced + len(out) >= max_new:
                            # end of generation: stop the engine first, then hand out the final tokens
                            self._send(FR_CANCEL)
                            finished = True
                            self._drain(stats)
                            if stats is not None and hit_stop:
                                stats["reason"] = "stop"
                            yield from out
                            return
                        self._send(FR_ACCEPT, struct.pack("<I%dI" % len(emitted), len(emitted), *emitted))
                        produced += len(out)
                        yield from out
                    elif t == FR_DONE:
                        self._done(p, stats); finished = True; return
                    elif t == FR_ERROR:
                        finished = True
                        raise EngineError("engine rejected request (code %d)" % struct.unpack("<I", p[:4])[0])
                    else:
                        raise EngineError("unexpected frame %d" % t)
            finally:
                if not finished:  # consumer went away: cancel and resynchronise
                    self.cancel()
                    self._drain(stats)

    def _done(self, p, stats):
        if stats is not None:
            reason, n_dec, aux, mtp = struct.unpack("<4I", p[:16])
            stats.update(reason=REASONS.get(reason, str(reason)), n_decoded=n_dec, mtp_steps=mtp)
            stats["cached_tokens"] = struct.unpack("<I", p[16:20])[0] if len(p) >= 20 else 0

    def _drain(self, stats):
        """Read frames until DONE (after a cancel), answering CANDS with an empty ACCEPT."""
        while True:
            t, p = self._recv()
            if t == FR_DONE:
                self._done(p, stats); return
            if t == FR_CANDS:
                self._send(FR_ACCEPT, struct.pack("<I", 0))
            # TOKEN frames are discarded
