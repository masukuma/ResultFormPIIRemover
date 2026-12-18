"""Stage A, the shadow (NEURAL.md §7): run M1 and M2 beside the pipeline on
the pages it read, and record what they answer. Nothing they answer is
used for anything; `disagree` compares it with the teacher's.

    python3 -I nn/run.py rfpii_nn.shadow --models RUN --dataset TEACHER [--dataset T2 ...] --out SHADOW.jsonl [--workers 4]
    python3 -I nn/run.py rfpii_nn.shadow --models RUN --dataset TEACHER --out AGAIN.jsonl --only SHADOW.jsonl --limit 300   # repeatability
    python3 -I nn/run.py rfpii_nn.shadow --compare SHADOW.jsonl AGAIN.jsonl

The models are the ONNX files of a run (`m1.onnx`, `m2.onnx`, and M2's
class thresholds from `run.json`), each an ONNX Runtime session on the CPU,
one thread per page and pages in parallel (§4), with graph optimisations
fixed. Each page as stored is read by M1; M2 reads it stood up by M1's
turn, and its boxes are put back on the page as stored. Every box at or
above `--low` (0.1) is recorded with its score; the class thresholds are
applied when comparing. Per page: M1's answer, M2's boxes, and the time of
each step. Real pages are personal data, so is this file: keep it with them.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

from . import models, pre
from .dataset import Dataset

LOW = 0.1
_S = {}


def sessions(run_dir, threads=1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    m1 = ort.InferenceSession(os.path.join(run_dir, "m1.onnx"), so, providers=["CPUExecutionProvider"])
    m2 = ort.InferenceSession(os.path.join(run_dir, "m2.onnx"), so, providers=["CPUExecutionProvider"])
    run = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))
    return m1, m2, run["m2"]["thresholds"], run["m2"]["recipe"].get("side", pre.M2_SIDE)


def read_page(rgb, s, low=LOW):
    """M1 and M2 on one page (RGB as stored): their answers and times (ms)."""
    m1, m2, thresholds, side = s
    t0 = time.perf_counter()
    x1 = pre.m1_input(rgb)
    o1 = m1.run(None, {"image": x1})
    a1 = models.m1_answer(o1[0][0], o1[1][0], o1[2][0])
    t1 = time.perf_counter()
    up = pre.turn_upright(rgb, a1["turn"])
    x2, scale = pre.m2_input(up, side)
    hm, ltrb = m2.run(None, {"image": x2})
    t2 = time.perf_counter()
    uh, uw = up.shape[:2]
    boxes = models.decode(hm[0], ltrb[0], [min(low, t) for t in thresholds], scale=scale, size=(uw, uh))
    if a1["turn"]:
        back = pre.boxes_upright([b["box"] for b in boxes], uw, uh, (360 - a1["turn"]) % 360)
        for b, nb in zip(boxes, back):
            b["box"] = [round(float(v), 1) for v in nb]
    t3 = time.perf_counter()
    return a1, boxes, {"m1": round((t1 - t0) * 1000, 1), "m2": round((t2 - t1) * 1000, 1), "decode": round((t3 - t2) * 1000, 1)}


def _init(run_dir):
    import cv2
    cv2.setNumThreads(1)
    _S["s"] = sessions(run_dir, 1)


def _one(job):
    path, meta = job
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        rgb = pre.decode(f.read())
    td = time.perf_counter()
    a1, boxes, ms = read_page(rgb, _S["s"])
    ms["read"] = round((td - t0) * 1000, 1)
    ms["total"] = round((time.perf_counter() - t0) * 1000, 1)
    out = dict(meta)
    out.update({"w": int(rgb.shape[1]), "h": int(rgb.shape[0]), "m1": a1, "m2": boxes, "ms": ms})
    return out


def jobs(datasets, only=None, limit=None):
    out = []
    for d in datasets:
        ds = Dataset(d)
        name = os.path.basename(os.path.normpath(d))
        for e in ds.index:
            pid = "%s:%s" % (name, e["id"])
            if only is not None and pid not in only:
                continue
            out.append((ds.image_path(e), {"id": pid, "dataset": name, "page": e["id"], "image_sha256": e["image_sha256"],
                                           "held": bool(e.get("held")), "split": e.get("split"), "split_key": e.get("split_key")}))
    out.sort(key=lambda j: j[1]["id"])
    if limit:
        out = out[:limit]
    return out


def run(run_dir, datasets, out, workers=4, only=None, limit=None):
    import multiprocessing as mp
    js = jobs(datasets, only, limit)
    t0 = time.time()
    n = 0
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f, mp.get_context("fork").Pool(workers, _init, (run_dir,)) as pool:
        for r in pool.imap(_one, js, chunksize=4):
            f.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
            n += 1
    wall = time.time() - t0
    return {"pages": n, "workers": workers, "seconds": round(wall, 1), "pages_per_second": round(n / wall, 3) if wall else None}


def answers_hash(line):
    """The hash of a page's answers (M1's and M2's), times left out."""
    return hashlib.sha256(json.dumps({"m1": line["m1"], "m2": line["m2"]}, sort_keys=True).encode()).hexdigest()


def compare(a, b):
    """Repeatability: pages whose answers are the same in two runs."""
    ra = {l["id"]: answers_hash(l) for l in read(a)}
    rb = {l["id"]: answers_hash(l) for l in read(b)}
    both = sorted(set(ra) & set(rb))
    same = sum(1 for k in both if ra[k] == rb[k])
    return {"pages_in_both": len(both), "identical": same, "different": len(both) - same}


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def timing(lines):
    """Time per page (ms), one thread per page: median and 95th percentile
    of each step."""
    out = {}
    for k in ("read", "m1", "m2", "decode", "total"):
        v = np.array([l["ms"][k] for l in lines if k in l.get("ms", {})], np.float64)
        if v.size:
            out[k] = {"median": round(float(np.median(v)), 1), "p95": round(float(np.percentile(v, 95)), 1), "mean": round(float(v.mean()), 1)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.shadow", description=__doc__.split("\n\n")[0])
    ap.add_argument("--models")
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", help="a shadow file: only its pages")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--timing", help="a shadow file: its times")
    a = ap.parse_args(argv)
    if a.compare:
        print(json.dumps(compare(*a.compare)))
        return 0
    if a.timing:
        print(json.dumps(timing(read(a.timing))))
        return 0
    only = {l["id"] for l in read(a.only)} if a.only else None
    r = run(a.models, a.dataset, a.out, a.workers, only, a.limit)
    r["time_per_page_ms"] = timing(read(a.out))
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
