# /// script
# requires-python = ">=3.10"
# dependencies = ["indra-ocr==1.2.0", "onnxruntime==1.32.0", "pillow"]
# ///
"""Reference results (corpus/golden.json) and unit fixtures (testdata/), made with
the indra-ocr 1.2.0 functions limited to this project's pipeline."""
import argparse
import json
import os
import pathlib
import sys

os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before onnxruntime loads

import cv2
import numpy as np
import onnxruntime as ort
from indra_ocr.ctc import peak_prob
from indra_ocr.det_post import decode, page_to_input
from indra_ocr.rec_preproc import crop_line, is_dark_line, pad_batch, width_batches
from indra_ocr.vocab import Vocab
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
MIN_CONF = 0.5
MAX_AREA = 4096  # indra-ocr batches up to 40960: on a CPU that is half as fast and holds more memory


def order(boxes):
    idx = sorted(range(len(boxes)), key=lambda i: ((float(boxes[i][1]) + float(boxes[i][3])) / 2, float(boxes[i][0]), float(boxes[i][1])))
    rows = []
    for i in idx:
        if rows:
            a, b = boxes[rows[-1][0]], boxes[i]
            ov = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
            if ov > 0.5 * min(float(a[3]) - float(a[1]), float(b[3]) - float(b[1])):
                rows[-1].append(i)
                continue
        rows.append([i])
    return [i for row in rows for i in sorted(row, key=lambda i: (float(boxes[i][0]), float(boxes[i][1])))]


def ctc(ids, logits, vocab):
    keep = (ids != 0) & np.concatenate([[True], ids[1:] != ids[:-1]])
    if not keep.any():
        return "", 0.0
    conf = float(peak_prob(logits[keep]).mean())
    return (vocab.decode(ids[keep].tolist()) if conf >= MIN_CONF else ""), conf


class Ref:
    def __init__(self, models):
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        self.det, self.rec = (ort.InferenceSession(str(models / f"{n}.onnx"), so, providers=["CPUExecutionProvider"]) for n in ("det", "rec"))
        meta = json.loads((models / "meta.json").read_text(encoding="utf-8"))
        self.long, self.vocab, self.adaptive = meta["det_long_side"], Vocab.from_json(meta["vocab"]), 0

    def detect_at(self, gray, long):
        x, s = page_to_input(gray, long)
        self.det_out = self.det.run(None, {"x": x[None, None]})[0][0]
        return decode(self.det_out), s

    def detect(self, gray):
        boxes, s = self.detect_at(gray, self.long)
        if len(boxes) >= 8:
            med = float(np.median(boxes[:, 3] - boxes[:, 1]))
            ls = int(min(2048, self.long * 12.0 / max(med, 1.0))) // 32 * 32
            if med < 9.0 and ls > self.long:
                self.adaptive += 1
                boxes, s = self.detect_at(gray, ls)
        if len(boxes):
            boxes[:, :4] /= s
            h, w = gray.shape
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return boxes[order(boxes)] if len(boxes) else boxes

    def page(self, gray):
        boxes = self.detect(gray)
        crops = [crop_line(gray, b, window=3, dark=is_dark_line(gray, b)) for b in boxes]
        res = [None] * len(crops)
        for part in width_batches([c.shape[1] for c in crops], max_area=MAX_AREA):
            x, widths = pad_batch([crops[i] for i in part])
            ids, lengths, logits = self.rec.run(["ids", "lengths", "logits"], {"x": x, "widths": widths})
            for k, i in enumerate(part):
                n = int(lengths[k])
                res[i] = (*ctc(ids[k, :n], logits[k, :n], self.vocab), ids[k, :n], logits[k, :n])
        self.res = res
        return [{"text": r[0], "box": [round(float(v), 3) for v in b[:4]], "score": round(r[1], 5)} for r, b in zip(res, boxes)]


class Cases:
    def __init__(self):
        self.dir, self.items, self.n = ROOT / "testdata", [], 0
        self.dir.mkdir(exist_ok=True)

    def file(self, a):
        a = np.ascontiguousarray(a)
        name = f"{self.n:03d}.bin"
        self.n += 1
        a.tofile(self.dir / name)
        return {"file": name, "dtype": a.dtype.name, "shape": list(a.shape)}

    def add(self, op, ins, outs, tol=0.0, **params):
        self.items.append({"op": op, "in": [self.file(a) for a in ins], "out": [self.file(a) for a in outs], "params": params, "tol": tol})


def resize_cases(c, page):
    """(name, source, nh, nw): shrinks, exact halves, growth, and a narrow crop kept 8 wide."""
    for src, nh, nw in [(page, 273, 410), (page, 200, 300), (page, 133, 200), (page, 100, 599), (page[:40, :200], 96, 480), (page[:33, :57], 96, 166),
                        (page[:300, 40:52], 96, 8), (page[:97, :10], 96, 10), (page[:120, 100:103], 96, 8)]:
        h, w = src.shape
        interp = cv2.INTER_AREA if h > nh else cv2.INTER_LINEAR
        c.add("resize", [src], [cv2.resize(src, (nw, nh), interpolation=interp)], float(h > nh), area=h > nh)  # area sums may tie differently


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=pathlib.Path, required=True)
    ref, golden, cases = Ref(ap.parse_args().models), {}, Cases()
    tol = 1e-5  # the same pixels as OpenCV, up to float rounding of p / 255
    seen = set()
    for f in sorted((ROOT / "corpus").glob("*.png")):
        gray, kind = np.asarray(Image.open(f)), f.stem.split("-")[1]
        before = ref.adaptive
        golden[f.name] = {"lines": ref.page(gray)}
        n = len(golden[f.name]["lines"])
        if (n == 0) != (kind == "blank"):
            sys.exit(f"{f.name}: {n} lines")
        if (ref.adaptive > before) != (kind == "fineprint"):
            sys.exit(f"{f.name}: adaptive pass {'ran' if ref.adaptive > before else 'did not run'}")
        if kind in seen or kind == "blank":
            continue
        seen.add(kind)
        boxes = ref.detect(gray)
        if kind in ("small", "dark"):
            view = gray if kind == "small" else gray[:480]
            for b in [b for b in boxes if b[3] < view.shape[0]][:4]:
                bb = [float(v) for v in b[:4]]
                dark = is_dark_line(view, b)
                cases.add("crop", [view], [crop_line(view, b, window=3, dark=dark)], tol, box=bb, dark=dark)
        if kind == "small":
            resize_cases(cases, gray)
            for long in (1024, 320):
                x, s = page_to_input(gray, long)
                cases.add("det_input", [gray], [x], tol, long=long, scale=s)
            cases.add("decode", [ref.det_out], [decode(ref.det_out)], 0.01)
        if kind in ("small", "mixed"):
            for text, conf, ids, logits in ref.res[:6 if kind == "mixed" else 2]:
                cases.add("ctc", [ids, logits], [], 1e-4, text=text, conf=conf)
        shuffled = boxes[np.random.default_rng(7).permutation(len(boxes))]
        cases.add("order", [shuffled], [], order=order(shuffled))
    # two boxes side by side on one row, the right one a little higher
    rows = np.array([[400, 98, 700, 128, 1], [10, 100, 300, 130, 1], [10, 150, 300, 180, 1]], np.float32)
    cases.add("order", [rows], [], order=order(rows))
    noise = np.full((2, 1698), -4.0, np.float32)
    noise[:, 5] = -3.9
    cases.add("ctc", [np.array([5, 0], np.int64), noise], [], 1e-4, text="", conf=ctc(np.array([5, 0]), noise, ref.vocab)[1])
    # "\alpha" then "x" needs a space between
    ids = np.array([ref.vocab.index["\\alpha"], ref.vocab.index["x"]], np.int64)
    sure = np.zeros((2, 1698), np.float32)
    sure[[0, 1], ids] = 30
    cases.add("ctc", [ids, sure], [], 1e-4, text="\\alpha x", conf=ctc(ids, sure, ref.vocab)[1])
    for widths in ([8, 9, 500, 510, 700, 640, 64, 80, 90, 4096, 1300, 1290], [600] * 90, [40] * 130):
        cases.add("batches", [], [], widths=widths, batches=width_batches(widths, max_area=MAX_AREA))
    (ROOT / "corpus" / "golden.json").write_text(json.dumps(golden, ensure_ascii=False, indent=1), encoding="utf-8")
    (cases.dir / "cases.json").write_text(json.dumps(cases.items, ensure_ascii=False, indent=1), encoding="utf-8")
    nl = [ln for p in golden.values() for ln in p["lines"]]
    print(f"{len(golden)} pages, {len(nl)} lines, {sum(not ln['text'] for ln in nl)} empty, {ref.adaptive} adaptive, {len(cases.items)} cases")


if __name__ == "__main__":
    main()
