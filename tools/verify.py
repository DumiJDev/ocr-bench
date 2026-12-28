"""Checks a running service against corpus/golden.json. Standard library only."""
import argparse
import concurrent.futures as cf
import json
import pathlib
import struct
import sys
import threading
import urllib.error
import urllib.request
import zlib

CORPUS = pathlib.Path(__file__).resolve().parent.parent / "corpus"


def post(url, body, timeout=60):
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/ocr", body, {"Content-Type": "image/png"}), timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        e.read()
        return e.code, None


def diff(got, want):
    """The first difference from the reference, or None."""
    a, b = got["lines"], want["lines"]
    if len(a) != len(b):
        return f"{len(a)} lines, want {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        if x["text"] != y["text"]:
            return f"line {i}: {x['text']!r}, want {y['text']!r}"
        if max(abs(p - q) for p, q in zip(x["box"], y["box"])) > 1.0:
            return f"line {i}: box {x['box']}, want {y['box']}"
        if abs(x["score"] - y["score"]) > 0.01:
            return f"line {i}: score {x['score']}, want {y['score']}"
    t = got["timing"]
    if set(t) != {"decode_us", "pre_us", "infer_us", "post_us", "total_us"} or not 0 < t["infer_us"] <= t["total_us"]:
        return f"timing {t}"
    return None


def png(w, h, depth=8, color=0, interlace=0, raw=None):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    raw = bytes(64) if raw is None else raw
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, color, 0, 0, interlace)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def strict(url, golden):
    pages = {n.split("-")[1].split(".")[0]: n for n in sorted(golden)}
    small, dense, sparse = ((CORPUS / pages[k]).read_bytes() for k in ("small", "dense", "sparse"))
    bad = {
        "empty body": b"", "garbage": b"not a png" * 50, "signature only": small[:8], "truncated": small[: len(small) // 2],
        "short pixel data": png(100, 100), "rgb": png(4, 4, color=2, raw=bytes(52)), "16 bit": png(4, 4, depth=16, raw=bytes(36)),
        "interlaced": png(4, 4, interlace=1, raw=bytes(20)), "zero width": png(0, 10), "huge": png(100_000, 100_000),
        "bad filter": png(4, 4, raw=b"\x09\0\0\0\0" * 4),
    }
    fails = []
    for name, body in bad.items():
        code, _ = post(url, body)
        if code != 400:
            fails.append(f"{name}: HTTP {code}, want 400")
        code, got = post(url, small)
        if code != 200 or diff(got, golden[pages["small"]]):
            fails.append(f"valid page after {name}: HTTP {code}")
    code, got = post(url, (CORPUS / pages["blank"]).read_bytes())
    if code != 200 or got["lines"] != []:
        fails.append(f"blank page: HTTP {code}")
    with cf.ThreadPoolExecutor(8) as ex:  # every worker sees a large page, then a small one
        for name, body in (("dense", dense), ("small", small)):
            for code, got in ex.map(lambda _: post(url, body), range(16)):
                if code != 200 or diff(got, golden[pages[name]]):
                    fails.append(f"{name} on reused buffers: HTTP {code} {got and diff(got, golden[pages[name]])}")
    n, gate = 250, threading.Barrier(250)

    def burst(_):
        gate.wait()
        try:
            return post(url, sparse, 120)[0]
        except OSError as e:
            return repr(e)

    with cf.ThreadPoolExecutor(n) as ex:
        codes = list(ex.map(burst, range(n)))
    if set(codes) != {200, 503}:
        fails.append(f"overload: {({c: codes.count(c) for c in set(codes)})}, want only 200 and 503")
    code, got = post(url, small)
    if code != 200 or diff(got, golden[pages["small"]]):
        fails.append(f"after overload: HTTP {code}")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--strict-errors", action="store_true")
    a = ap.parse_args()
    golden = json.loads((CORPUS / "golden.json").read_text(encoding="utf-8"))

    def check(name):
        code, got = post(a.url, (CORPUS / name).read_bytes())
        d = f"HTTP {code}" if code != 200 else diff(got, golden[name])
        return d and f"{name}: {d}"

    with cf.ThreadPoolExecutor(4) as ex:
        fails = [f for f in ex.map(check, golden) if f]
    if a.strict_errors:
        fails += strict(a.url, golden)
    for f in fails:
        print("FAIL", f)
    print(f"{len(golden)} pages, {len(fails)} failures")
    sys.exit(bool(fails))


if __name__ == "__main__":
    main()
