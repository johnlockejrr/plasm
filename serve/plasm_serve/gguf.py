"""Minimal GGUF reader: metadata key/values and the tensor table (names, shapes, types); tensor data is never read."""
import struct

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _R:
    def __init__(self, f):
        self.f = f

    def unpack(self, fmt):
        n = struct.calcsize(fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF")
        return struct.unpack(fmt, b)[0]

    def string(self):
        n = self.unpack("<Q")
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF")
        return b.decode("utf-8")

    def value(self, t):
        if t in _SCALAR:
            return self.unpack(_SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            et = self.unpack("<I")
            n = self.unpack("<Q")
            if et in _SCALAR:  # fast path for numeric arrays
                fmt = _SCALAR[et]
                sz = struct.calcsize(fmt)
                raw = self.f.read(sz * n)
                return list(struct.unpack("<%d%s" % (n, fmt[1]), raw))
            return [self.value(et) for _ in range(n)]
        raise ValueError("unknown GGUF value type %d" % t)


def read_metadata(path):
    """Return dict of GGUF key -> value."""
    with open(path, "rb") as f:
        r = _R(f)
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file: %s" % path)
        version = r.unpack("<I")
        if version < 2:
            raise ValueError("GGUF v%d unsupported" % version)
        r.unpack("<Q")  # tensor count
        n_kv = r.unpack("<Q")
        md = {}
        for _ in range(n_kv):
            k = r.string()
            t = r.unpack("<I")
            md[k] = r.value(t)
        return md


def read_tensor_infos(path):
    """Return a list of (name, dims, ggml_type) from the tensor table of one GGUF file."""
    with open(path, "rb") as f:
        r = _R(f)
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file: %s" % path)
        version = r.unpack("<I")
        if version < 2:
            raise ValueError("GGUF v%d unsupported" % version)
        n_tensors = r.unpack("<Q")
        n_kv = r.unpack("<Q")
        for _ in range(n_kv):
            r.string()
            r.value(r.unpack("<I"))
        out = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.unpack("<I")
            dims = [r.unpack("<Q") for _ in range(nd)]
            t = r.unpack("<I")
            r.unpack("<Q")  # data offset
            out.append((name, dims, t))
        return out
