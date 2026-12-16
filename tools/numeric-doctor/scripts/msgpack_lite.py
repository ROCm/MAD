"""A pure-Python msgpack decoder, for images without the `msgpack` package.

Tensile's *.dat solution libraries are msgpack; kernel_name_for_index (replay_hipblaslt_log_with_nan.py)
reads them to map a solution index to its kernel name, and an image without `msgpack` left the other
solutions of a model unnamed (2026-12-01).  Decoding only: nil, bool, ints, floats, str, bin, array, map,
ext (returned as (type, bytes)).  Same call shape as msgpack.unpackb(data, raw=False).
"""
import struct


class _Reader(object):
    __slots__ = ("b", "i")

    def __init__(self, b):
        self.b, self.i = memoryview(b), 0

    def take(self, n):
        if self.i + n > len(self.b):
            raise ValueError("msgpack_lite: truncated data at offset %d" % self.i)
        v = self.b[self.i:self.i + n]
        self.i += n
        return v

    def u(self, fmt, n):
        return struct.unpack(fmt, self.take(n))[0]


def _obj(r, raw):
    t = r.u(">B", 1)
    if t <= 0x7f:
        return t
    if t >= 0xe0:
        return t - 0x100
    if 0x80 <= t <= 0x8f:
        return _map(r, t & 0x0f, raw)
    if 0x90 <= t <= 0x9f:
        return [_obj(r, raw) for _ in range(t & 0x0f)]
    if 0xa0 <= t <= 0xbf:
        return _str(r, t & 0x1f, raw)
    if t == 0xc0:
        return None
    if t == 0xc2:
        return False
    if t == 0xc3:
        return True
    if t in (0xc4, 0xc5, 0xc6):                                  # bin 8/16/32
        return bytes(r.take(r.u(*{0xc4: (">B", 1), 0xc5: (">H", 2), 0xc6: (">I", 4)}[t])))
    if t in (0xc7, 0xc8, 0xc9):                                  # ext 8/16/32
        n = r.u(*{0xc7: (">B", 1), 0xc8: (">H", 2), 0xc9: (">I", 4)}[t])
        typ = r.u(">b", 1)
        return (typ, bytes(r.take(n)))
    if t == 0xca:
        return r.u(">f", 4)
    if t == 0xcb:
        return r.u(">d", 8)
    ints = {0xcc: (">B", 1), 0xcd: (">H", 2), 0xce: (">I", 4), 0xcf: (">Q", 8),
            0xd0: (">b", 1), 0xd1: (">h", 2), 0xd2: (">i", 4), 0xd3: (">q", 8)}
    if t in ints:
        return r.u(*ints[t])
    if 0xd4 <= t <= 0xd8:                                        # fixext 1/2/4/8/16
        typ = r.u(">b", 1)
        return (typ, bytes(r.take(1 << (t - 0xd4))))
    if t in (0xd9, 0xda, 0xdb):
        return _str(r, r.u(*{0xd9: (">B", 1), 0xda: (">H", 2), 0xdb: (">I", 4)}[t]), raw)
    if t in (0xdc, 0xdd):
        return [_obj(r, raw) for _ in range(r.u(*{0xdc: (">H", 2), 0xdd: (">I", 4)}[t]))]
    if t in (0xde, 0xdf):
        return _map(r, r.u(*{0xde: (">H", 2), 0xdf: (">I", 4)}[t]), raw)
    raise ValueError("msgpack_lite: unknown type byte 0x%02x at offset %d" % (t, r.i - 1))


def _str(r, n, raw):
    b = bytes(r.take(n))
    return b if raw else b.decode("utf-8", errors="surrogateescape")


def _map(r, n, raw):
    out = {}
    for _ in range(n):
        k = _obj(r, raw)
        out[k if not isinstance(k, list) else tuple(k)] = _obj(r, raw)
    return out


def unpackb(data, raw=False, **_ignored):
    """The first msgpack object in `data` (msgpack.unpackb's raw / strict_map_key are accepted)."""
    return _obj(_Reader(data), raw)
