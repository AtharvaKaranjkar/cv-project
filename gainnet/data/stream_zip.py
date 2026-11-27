"""Extract members of a zip read front to back, without storing the zip.

Used for Inria: the .7z parts hold one large zip. Piping it through here avoids
needing disk space for that zip.
"""
import struct
import zlib
from pathlib import Path

from gainnet.utils import atomic_write

LOCAL, CENTRAL, END64 = b"PK\x03\x04", b"PK\x01\x02", b"PK\x06\x06"
CHUNK = 1 << 20


class _Reader:
    def __init__(self, stream):
        self.stream, self.buffer = stream, b""

    def some(self) -> bytes:
        if self.buffer:
            data, self.buffer = self.buffer, b""
        else:
            data = self.stream.read(CHUNK)
        if not data:
            raise EOFError("zip stream ended early")
        return data

    def exact(self, n: int) -> bytes:
        parts, have = [], 0
        while have < n:
            data = self.some()
            parts.append(data)
            have += len(data)
        data = b"".join(parts)
        self.buffer = data[n:] + self.buffer
        return data[:n]


def _zip64_sizes(extra: bytes, usize: int, csize: int):
    while len(extra) >= 4:
        tag, size = struct.unpack("<HH", extra[:4])
        if tag == 1:
            values = list(struct.unpack(f"<{size // 8}Q", extra[4:4 + size // 8 * 8]))
            if usize == 0xFFFFFFFF:
                usize = values.pop(0)
            if csize == 0xFFFFFFFF:
                csize = values.pop(0)
            return usize, csize, True
        extra = extra[4 + size:]
    return usize, csize, False


def _member_data(reader, method, csize, has_descriptor):
    """Yield the decompressed chunks of one member."""
    if method == 8:
        inflate = zlib.decompressobj(-15)
        while not inflate.eof:
            yield inflate.decompress(reader.some())
        reader.buffer = inflate.unused_data + reader.buffer
    elif method == 0 and not has_descriptor:
        left = csize
        while left:
            data = reader.some()
            reader.buffer = data[left:] + reader.buffer
            data = data[:left]
            left -= len(data)
            yield data
    else:
        raise ValueError(f"cannot stream zip method {method} (descriptor={has_descriptor})")


def extract_stream(stream, target_for) -> list:
    """target_for(member_name) -> output Path, or None to skip. Returns paths written."""
    reader, written = _Reader(stream), []
    while True:
        signature = reader.exact(4)
        if signature in (CENTRAL, END64):
            return written
        if signature != LOCAL:
            raise ValueError("not a zip local header; unsupported layout")
        header = struct.unpack("<HHHHHIIIHH", reader.exact(26))
        _, flags, method, _, _, crc, csize, usize, name_len, extra_len = header
        name = reader.exact(name_len).decode("utf-8" if flags & 0x800 else "cp437")
        usize, csize, zip64 = _zip64_sizes(reader.exact(extra_len), usize, csize)
        has_descriptor = bool(flags & 0x08)

        target = None if name.endswith("/") else target_for(name)
        chunks = _member_data(reader, method, csize, has_descriptor)
        check = [0]

        def consume(sink):
            for chunk in chunks:
                check[0] = zlib.crc32(chunk, check[0])
                if sink:
                    sink.write(chunk)

        def finish():
            expected = crc
            if has_descriptor:
                word = reader.exact(4)
                if word == b"PK\x07\x08":
                    word = reader.exact(4)
                expected = struct.unpack("<I", word)[0]
                reader.exact(16 if zip64 else 8)
            if check[0] != expected:
                raise ValueError(f"CRC mismatch in {name}")

        if target is None:
            consume(None)
            finish()
        else:
            with atomic_write(Path(target)) as tmp:     # renamed only if the CRC matches
                with open(tmp, "wb") as sink:
                    consume(sink)
                finish()
            written.append(Path(target))


def inria_train_target(root: Path):
    """Keep only .../train/{images,gt}/<name>.tif, flattened under root."""
    def target_for(name: str):
        parts = name.replace("\\", "/").split("/")
        if (len(parts) >= 3 and parts[-3] == "train" and parts[-2] in ("images", "gt")
                and parts[-1].endswith(".tif") and parts[-1] != ".tif"):
            return Path(root) / parts[-2] / parts[-1]
        return None
    return target_for
