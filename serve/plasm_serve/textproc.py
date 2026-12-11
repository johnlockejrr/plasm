"""Streaming text helpers: stop-string filter and <think> reasoning splitter."""


class StopFilter:
    """Cuts the stream at the first stop string; holds back a tail that could still become one."""

    def __init__(self, stops):
        self.stops = [s for s in (stops or []) if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""
        self.done = False

    def push(self, text):
        """Return (emit_text, stopped)."""
        if self.done:
            return "", True
        self.buf += text
        cut = -1
        for s in self.stops:
            i = self.buf.find(s)
            if i != -1 and (cut == -1 or i < cut):
                cut = i
        if cut != -1:
            out, self.buf, self.done = self.buf[:cut], "", True
            return out, True
        if self.hold and len(self.buf) > self.hold:
            out, self.buf = self.buf[:-self.hold], self.buf[-self.hold:]
            return out, False
        if not self.hold:
            out, self.buf = self.buf, ""
            return out, False
        return "", False

    def flush(self):
        out, self.buf = self.buf, ""
        return out


class ReasoningSplitter:
    """Splits generated text into (reasoning, content) around </think>.

    starts_in_think: the rendered prompt ended inside an open <think> block (thinking mode), so the
    output is reasoning until </think>.  Otherwise everything is content (a stray </think> is dropped)."""

    TAG = "</think>"

    def __init__(self, starts_in_think):
        self.in_think = starts_in_think
        self.buf = ""
        self.lead = True  # strip the newlines the template puts after <think> / </think>

    def push(self, text):
        self.buf += text
        return self._drain(final=False)

    def flush(self):
        return self._drain(final=True)

    def _drain(self, final):
        r = c = ""
        while True:
            if self.in_think:
                i = self.buf.find(self.TAG)
                if i != -1:
                    r += self.buf[:i]
                    self.buf = self.buf[i + len(self.TAG):]
                    self.in_think = False
                    self.lead = True
                    continue
                keep = 0 if final else len(self.TAG) - 1
                if len(self.buf) > keep:
                    r += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                break
            else:
                if self.lead:
                    self.buf = self.buf.lstrip("\n")
                    if self.buf or final:
                        self.lead = False
                keep = 0 if final else len(self.TAG) - 1
                i = self.buf.find(self.TAG)
                if i != -1:
                    c += self.buf[:i] + ""
                    self.buf = self.buf[i + len(self.TAG):]
                    continue
                if not self.lead and len(self.buf) > keep:
                    c += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                break
        if final:
            if self.in_think:
                r += self.buf
            elif not self.lead or self.buf:
                c += self.buf
            self.buf = ""
        return r, c
