"""MCAP, Zstandard and Protobuf decoding used by the Newton audit."""

import collections
import ctypes
import ctypes.util
import io
import math
import struct
import zlib


def rotation_distance(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na * nb == 0:
        return float("inf")
    return math.degrees(2 * math.acos(min(1, abs(sum(x * y for x, y in zip(a, b))) / (na * nb))))


def string(f):
    n = struct.unpack("<I", f.read(4))[0]
    return f.read(n).decode("utf-8")


def protobuf(data):
    def vi(pos):
        v = s = 0
        while True:
            b = data[pos]
            pos += 1
            v |= (b & 127) << s
            if b < 128:
                return v, pos
            s += 7
            if s > 70:
                raise ValueError("invalid varint")

    pos = 0
    out = collections.defaultdict(list)
    while pos < len(data):
        tag, pos = vi(pos)
        field = tag >> 3
        wire = tag & 7
        if wire == 0:
            v, pos = vi(pos)
        elif wire == 1:
            v = data[pos : pos + 8]
            pos += 8
        elif wire == 2:
            n, pos = vi(pos)
            v = data[pos : pos + n]
            pos += n
        elif wire == 5:
            v = data[pos : pos + 4]
            pos += 4
        else:
            raise ValueError("unsupported protobuf wire")
        out[field].append(v)
    return out


def mcap(path):
    z = ctypes.CDLL(ctypes.util.find_library("zstd"))
    z.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    z.ZSTD_decompress.restype = ctypes.c_size_t
    channels = {}

    def records(f, limit=None):
        while limit is None or f.tell() < limit:
            h = f.read(9)
            if not h:
                return
            if len(h) != 9:
                raise ValueError("truncated record")
            op, n = struct.unpack("<BQ", h)
            if n > 512 << 20:
                raise ValueError("record too large")
            b = f.read(n)
            if len(b) != n:
                raise ValueError("truncated payload")
            q = io.BytesIO(b)
            if op == 4:
                cid, _sid = struct.unpack("<HH", q.read(4))
                channels[cid] = (string(q), string(q))
            elif op == 5:
                cid, _seq, lt, pt = struct.unpack("<HIQQ", q.read(22))
                topic, enc = channels[cid]
                yield topic, enc, lt, pt, q.read()
            elif op == 6:
                _, _, size, crc = struct.unpack("<QQQI", q.read(28))
                comp = string(q)
                length = struct.unpack("<Q", q.read(8))[0]
                data = q.read(length)
                if size > 512 << 20:
                    raise ValueError("chunk too large")
                if comp == "zstd":
                    dst = ctypes.create_string_buffer(size)
                    n = z.ZSTD_decompress(dst, size, data, len(data))
                    if n != size:
                        raise ValueError("zstd length mismatch")
                    data = dst.raw
                elif comp:
                    raise ValueError("unsupported compression " + comp)
                if crc and zlib.crc32(data) != crc:
                    raise ValueError("chunk CRC mismatch")
                yield from records(io.BytesIO(data))

    with path.open("rb") as f:
        magic = b"\x89MCAP0\r\n"
        if f.read(8) != magic:
            raise ValueError("bad start magic")
        f.seek(-8, 2)
        if f.read(8) != magic:
            raise ValueError("bad end magic")
        end = f.tell() - 8
        f.seek(8)
        yield from records(f, end)
