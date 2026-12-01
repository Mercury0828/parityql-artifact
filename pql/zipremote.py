"""Read a remote zip's central directory with HTTP range requests and extract single members.

Stdlib only. Never downloads a whole archive: it fetches the end-of-central-directory records, the central
directory, and then exactly the byte range of each requested member (local header + compressed data). Every
extracted member is checked against the CRC32 and uncompressed size listed in the central directory.

Usage:
  python -I zipremote.py list <url> [--json out.json]
  python -I zipremote.py get  <url> <member> <dest_path>
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
import urllib.request
import zlib

try:
    from pql import split_guard
except ImportError:  # run as a script with python -I
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pql import split_guard

UA = "parityql-zipremote/0.1"


def _range(url: str, start: int, end: int, tries: int = 8) -> bytes:
    """Fetch bytes [start, end] inclusive."""
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"expected 206 Partial Content, got {r.status}")
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short range read {len(data)} != {end - start + 1}")
            return data
        except Exception as e:  # network retry; HTTP 429 (Zenodo rate limit) backs off much longer
            last = e
            time.sleep((30 if "429" in str(e) else 2) * (k + 1))
    raise IOError(f"range {start}-{end} failed: {last}")


def _size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
    if n is None:
        # fall back: a 1-byte range read reports the total in Content-Range
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            n = r.headers["Content-Range"].split("/")[-1]
    return int(n)


def central_directory(url: str) -> list[dict]:
    total = _size(url)
    tail_len = min(total, 1 << 16)
    tail = _range(url, total - tail_len, total - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("no EOCD record")
    (_, _, _, n_this, n_total, cd_size, cd_off, _) = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or n_total == 0xFFFF:
        j = tail.rfind(b"PK\x06\x07")  # zip64 EOCD locator
        if j < 0:
            raise ValueError("zip64 needed but no locator")
        (_, _, z64_off, _) = struct.unpack("<IIQI", tail[j:j + 20])
        z = _range(url, z64_off, z64_off + 56 - 1)
        if z[:4] != b"PK\x06\x06":
            raise ValueError("bad zip64 EOCD")
        (_, _, _, _, _, _, n_this, n_total, cd_size, cd_off) = struct.unpack("<IQHHIIQQQQ", z[:56])
    cd = _range(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while p < len(cd):
        if cd[p:p + 4] != b"PK\x01\x02":
            raise ValueError(f"bad central header at {p}")
        (_, _, _, flag, method, _, _, crc, csize, usize, nlen, xlen, clen, _, _, _, lho) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        # zip64 extended information extra field
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            body = extra[q + 4:q + 4 + hlen]
            if hid == 0x0001:
                k = 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", body[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", body[k:k + 8])[0]; k += 8
                if lho == 0xFFFFFFFF:
                    lho = struct.unpack("<Q", body[k:k + 8])[0]; k += 8
            q += 4 + hlen
        out.append(dict(name=name, method=method, flag=flag, crc32=f"{crc:08x}", csize=csize, usize=usize,
                        offset=lho))
        p += 46 + nlen + xlen + clen
    if len(out) != n_total:
        raise ValueError(f"entry count {len(out)} != EOCD {n_total}")
    return out


def extract(url: str, entry: dict, dest: str, chunk: int = 16 << 20) -> dict:
    split_guard.check(entry["name"])
    split_guard.check(dest)
    hdr = _range(url, entry["offset"], entry["offset"] + 30 - 1)
    if hdr[:4] != b"PK\x03\x04":
        raise ValueError("bad local header")
    nlen, xlen = struct.unpack("<HH", hdr[26:30])
    data_start = entry["offset"] + 30 + nlen + xlen
    if entry["flag"] & 0x1:
        raise ValueError("encrypted member")
    if entry["method"] not in (0, 8):
        raise ValueError(f"unsupported compression method {entry['method']}")
    dec = zlib.decompressobj(-15) if entry["method"] == 8 else None
    crc, n = 0, 0
    tmp = dest + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(tmp, "wb") as f:
        pos, end = data_start, data_start + entry["csize"] - 1
        while pos <= end:
            hi = min(end, pos + chunk - 1)
            raw = _range(url, pos, hi)
            buf = dec.decompress(raw) if dec else raw
            crc = zlib.crc32(buf, crc); n += len(buf); f.write(buf)
            pos = hi + 1
        if dec:
            buf = dec.flush(); crc = zlib.crc32(buf, crc); n += len(buf); f.write(buf)
    if n != entry["usize"] or f"{crc & 0xFFFFFFFF:08x}" != entry["crc32"]:
        os.remove(tmp)
        raise ValueError(f"CRC/size mismatch for {entry['name']}: got {crc & 0xFFFFFFFF:08x}/{n}, "
                         f"want {entry['crc32']}/{entry['usize']}")
    os.replace(tmp, dest)
    return dict(name=entry["name"], crc32=entry["crc32"], usize=n, dest=dest)


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "list":
        cd = central_directory(argv[1])
        if "--json" in argv:
            with open(argv[argv.index("--json") + 1], "w", encoding="utf-8") as f:
                json.dump(cd, f)
        print(f"{len(cd)} entries; {sum(e['usize'] for e in cd)} bytes uncompressed")
        return 0
    if len(argv) == 4 and argv[0] == "get":
        cd = {e["name"]: e for e in central_directory(argv[1])}
        print(json.dumps(extract(argv[1], cd[argv[2]], argv[3])))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
