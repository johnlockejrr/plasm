"""Tiny dependency-free Prometheus metrics registry."""
import threading

LAT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300)
TOK_BUCKETS = (1, 5, 10, 20, 40, 60, 80, 100, 120, 150, 200)


class Hist:
    def __init__(self, buckets):
        self.b, self.counts, self.sum, self.n = buckets, [0] * len(buckets), 0.0, 0

    def observe(self, v):
        self.sum += v
        self.n += 1
        for i, b in enumerate(self.b):
            if v <= b:
                self.counts[i] += 1


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.counters = {}      # (name, labels tuple) -> value
        self.gauges = {}        # name -> callable or value
        self.hists = {}         # name -> Hist
        self.help = {}

    def describe(self, name, text):
        self.help[name] = text

    def inc(self, name, value=1, **labels):
        k = (name, tuple(sorted(labels.items())))
        with self.lock:
            self.counters[k] = self.counters.get(k, 0) + value

    def gauge(self, name, fn):
        self.gauges[name] = fn

    def observe(self, name, value, buckets=LAT_BUCKETS):
        with self.lock:
            self.hists.setdefault(name, Hist(buckets)).observe(value)

    @staticmethod
    def _lbl(labels, extra=()):
        items = list(labels) + list(extra)
        return "{" + ",".join('%s="%s"' % (k, str(v).replace('"', "'")) for k, v in items) + "}" if items else ""

    def render(self):
        out, seen = [], set()
        with self.lock:
            for (name, labels), v in sorted(self.counters.items()):
                if name not in seen:
                    seen.add(name)
                    out.append("# HELP %s %s\n# TYPE %s counter" % (name, self.help.get(name, name), name))
                out.append("%s%s %s" % (name, self._lbl(labels), v))
            for name, fn in sorted(self.gauges.items()):
                v = fn() if callable(fn) else fn
                out.append("# HELP %s %s\n# TYPE %s gauge\n%s %s" % (name, self.help.get(name, name), name, name, v))
            for name, h in sorted(self.hists.items()):
                out.append("# HELP %s %s\n# TYPE %s histogram" % (name, self.help.get(name, name), name))
                for b, c in zip(h.b, h.counts):
                    out.append('%s_bucket{le="%s"} %d' % (name, b, c))
                out.append('%s_bucket{le="+Inf"} %d\n%s_sum %.6f\n%s_count %d' % (name, h.n, name, h.sum, name, h.n))
        return "\n".join(out) + "\n"
