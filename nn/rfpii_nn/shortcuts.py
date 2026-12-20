"""The shortcut tests of a round (NEURAL.md §5: "shortcut tests run every
round whatever the reading says"): does M1 or M2 lean on something it
shouldn't? Each test covers one thing on every page of the gold set's
synthetic pages (never trained on, every label exact) with the paper's
colour, reads the page again, and compares with the same page uncovered:

- **qr**: the KIEMS QR code (Form 34A's header, where the template's
  reference has it, placed by the page's own transform);
- **header**: the header band (the top 7% of the template's reference:
  the form's title, serial, logo and QR code);
- **border**: the page's border (4% of its short side on every edge: the
  paper's edge, a photograph's background);
- **stamps**: every stamp (its box, grown by a tenth).

A test passes when M1's page class and turn stay right on as many pages
(at most `CLASS_DROP` fewer right) and M2's recall of each field class at
IoU 0.3 drops by at most `RECALL_DROP`, fields under the cover left out of
both counts (a covered field can't be found). The county test (pages of a
county the round kept out of its training, `train --hold-out-county`)
reads the round's disagreement report (made with `--held-out-county`):
the field recall against the teacher, by the boxes' matching, and the
teacher's blocks inside the student's field boxes, on those pages
(`held_out_county`) against constituencies the round didn't train on
(`held_out_constituency`), within `COUNTY_DROP`.

    python3 -I nn/run.py rfpii_nn.shortcuts --models RUN --gold G --templates T [--report RUN/report] --out RUN/shortcuts.json

Prints and writes counts only.
"""

import argparse
import json
import os
import sys
import multiprocessing as mp

import cv2
import numpy as np

from . import models, pre, shadow
from .dataset import Dataset

FIELDS = ("signature", "id_number", "phone_number")
TESTS = ("qr", "header", "border", "stamps")
MATCH = 0.3
RECALL_DROP = 0.01
CLASS_DROP = 1  # pages: at most one more page wrong of the gold set's
COUNTY_DROP = 0.02
HEADER_SHARE = 0.07
BORDER_SHARE = 0.04
# where Form 34A's reference (1,654 x 2,340) has its QR code
QR = {"form34a_2022": [1265, 20, 1450, 180]}
_S = {}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0.0


def warp_rect(rect, H):
    """A reference rect [x0, y0, x1, y1] as the page's polygon (H: reference
    to page)."""
    x0, y0, x1, y1 = rect
    pts = np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], np.float64)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)


def reference_size(templates, name):
    p = os.path.join(templates, name, "reference.png")
    im = cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_2) if os.path.exists(p) else None
    return None if im is None else (im.shape[1] * 2, im.shape[0] * 2)


def cover(rgb, labels, test, ref_sizes):
    """The page with `test`'s area covered by the paper's colour, and the
    area as a boolean image; None where the test has nothing to cover on
    this page."""
    h, w = rgb.shape[:2]
    area = np.zeros((h, w), np.uint8)
    syn = labels.get("synthetic") or {}
    tname = (labels.get("page") or {}).get("template")
    H = syn.get("H")
    if test in ("qr", "header"):
        if not H or tname not in ref_sizes:
            return None
        if test == "qr":
            if tname not in QR:
                return None
            poly = warp_rect(QR[tname], H)
        else:
            rw, rh = ref_sizes[tname]
            poly = warp_rect([0, 0, rw, HEADER_SHARE * rh], H)
        cv2.fillPoly(area, [np.round(poly).astype(np.int32)], 1)
    elif test == "border":
        b = max(1, int(round(BORDER_SHARE * min(h, w))))
        area[:b, :] = 1
        area[-b:, :] = 1
        area[:, :b] = 1
        area[:, -b:] = 1
    elif test == "stamps":
        st = [b["box"] for b in labels.get("boxes", []) if b.get("class") == "stamp"]
        if not st:
            return None
        for x0, y0, x1, y1 in st:
            gx, gy = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
            cv2.rectangle(area, (int(x0 - gx), int(y0 - gy)), (int(x1 + gx), int(y1 + gy)), 1, -1)
    else:
        raise ValueError(test)
    a = area > 0
    if not a.any():
        return None
    paper = np.median(rgb.reshape(-1, 3), axis=0).astype(np.uint8)
    out = rgb.copy()
    out[a] = paper
    return out, a


def _init(run_dir):
    cv2.setNumThreads(1)
    _S["s"] = shadow.sessions(run_dir, 1)


def _page(job):
    path, labels, ref_sizes = job
    with open(path, "rb") as f:
        rgb = pre.decode(f.read())
    out = {"plain": shadow.read_page(rgb, _S["s"])[:2]}
    for t in TESTS:
        c = cover(rgb, labels, t, ref_sizes)
        if c is None:
            continue
        img, area = c
        a1, boxes = shadow.read_page(img, _S["s"])[:2]
        # the share of each field under the cover
        under = []
        for b in labels.get("boxes", []):
            x0, y0, x1, y1 = (int(round(v)) for v in b["box"])
            sub = area[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
            under.append(float(sub.mean()) if sub.size else 0.0)
        out[t] = (a1, boxes, under)
    return out


def tally(labels, a1, boxes, thresholds, skip):
    """(class and turn right or None, {class: [found, of]}) on a page,
    fields in `skip` (indices) left out."""
    page = labels["page"]
    tk, tt, tp = page.get("kind"), int(page.get("turn") or 0) % 360, page.get("template")
    want = tp if tp in models.PRINTINGS else ("none" if tk in ("blank", "not_form") else None)
    ct = (a1["printing"] == want and (a1["turn"] == tt or tk != "form")) if want else None
    th = dict(zip(models.CLASSES, thresholds))
    pred = [b for b in boxes if b["class"] in FIELDS and b["score"] >= th.get(b["class"], 2.0)]
    rec = {c: [0, 0] for c in FIELDS}
    for i, b in enumerate(labels.get("boxes", [])):
        if b.get("class") not in FIELDS or b.get("empty") or i in skip:
            continue
        rec[b["class"]][1] += 1
        if any(p["class"] == b["class"] and iou(p["box"], b["box"]) >= MATCH for p in pred):
            rec[b["class"]][0] += 1
    return ct, rec


def run(models_dir, gold, templates, workers=4, limit=None):
    cv2.setNumThreads(1)
    ds = Dataset(os.path.join(gold, "synthetic"))
    thresholds = json.load(open(os.path.join(models_dir, "run.json"), encoding="utf-8"))["m2"]["thresholds"]
    ref_sizes = {}
    for n in models.PRINTINGS:
        s = reference_size(templates, n)
        if s:
            ref_sizes[n] = s
    entries = ds.index[:limit] if limit else ds.index
    jobs = [(ds.image_path(e), ds.labels(e), ref_sizes) for e in entries]
    # the workers are forked before any thread starts here (as shadow's):
    # an executor's threads, or OpenCV's pool in this process, held across
    # a fork left every worker waiting on a lock
    with mp.get_context("fork").Pool(workers, _init, (models_dir,)) as pool:
        got = pool.map(_page, jobs, chunksize=4)
    res = {"pages": len(jobs), "tests": {}}
    for t in TESTS:
        r = {"pages": 0, "class_and_turn": {"plain": [0, 0], "covered": [0, 0]}, "recall": {c: {"plain": [0, 0], "covered": [0, 0]} for c in FIELDS},
             "printing_changed": 0, "turn_changed": 0}
        for (path, labels, _), g in zip(jobs, got):
            if t not in g:
                continue
            r["pages"] += 1
            a0, b0 = g["plain"]
            a1, b1, under = g[t]
            skip = {i for i, u in enumerate(under) if u > 0.0}
            for key, (a, b) in (("plain", (a0, b0)), ("covered", (a1, b1))):
                ct, rec = tally(labels, a, b, thresholds, skip)
                if ct is not None:
                    r["class_and_turn"][key][0] += int(ct)
                    r["class_and_turn"][key][1] += 1
                for c in FIELDS:
                    r["recall"][c][key][0] += rec[c][0]
                    r["recall"][c][key][1] += rec[c][1]
            r["printing_changed"] += int(a0["printing"] != a1["printing"])
            r["turn_changed"] += int(a0["turn"] != a1["turn"])
        checks = {}
        ctp, ctc = r["class_and_turn"]["plain"], r["class_and_turn"]["covered"]
        checks["class_and_turn"] = {"plain": ctp[0], "covered": ctc[0], "of": ctc[1], "pass": ctc[0] >= ctp[0] - CLASS_DROP}
        for c in FIELDS:
            p, q = r["recall"][c]["plain"], r["recall"][c]["covered"]
            rp = p[0] / p[1] if p[1] else None
            rq = q[0] / q[1] if q[1] else None
            ok = rp is None or rq >= rp - RECALL_DROP
            checks[c + "_recall"] = {"plain": round(rp, 4) if rp is not None else None, "covered": round(rq, 4) if rq is not None else None,
                                     "fields": p[1], "pass": ok}
        r["checks"] = checks
        r["pass"] = r["pages"] > 0 and all(x["pass"] for x in checks.values())
        if r["pages"] == 0:
            r["why"] = "nothing to cover on the gold set"
        res["tests"][t] = r
    return res


def county(report_summary):
    """The county test from a disagreement report's groups: the field
    recall against the teacher (boxes matched) of the pages of the county
    kept out (`held_out_county`) against constituencies never trained on."""
    g = report_summary.get("by_group") or {}
    out = {}
    for name in ("held_out_county", "held_out_constituency", "trained", "not_trained"):
        x = g.get(name)
        if not x:
            continue
        out[name] = {"pages": x["pages"], "teacher_fields": x["teacher_fields"], "fields_matched": x["fields_matched"],
                     "field_recall": round(x["fields_matched"] / x["teacher_fields"], 4) if x["teacher_fields"] else None,
                     "teacher_mask_recall_by_boxes": (round(x["teacher_blocks_in_student_fields"] / x["teacher_blocks"], 4)
                                                      if x.get("teacher_blocks") else None),
                     "flagged_per_page": round(sum(x.get("flagged", {}).values()) / x["pages"], 4) if x["pages"] else None}
    a, b = out.get("held_out_county"), out.get("held_out_constituency")
    if not a or not b or a["field_recall"] is None or b["field_recall"] is None:
        return {"groups": out, "pass": False, "why": "no pages of a county kept out of training in the report"}
    ok = a["field_recall"] >= b["field_recall"] - COUNTY_DROP and (a["teacher_mask_recall_by_boxes"] or 0) >= (b["teacher_mask_recall_by_boxes"] or 0) - COUNTY_DROP
    return {"groups": out, "limit": COUNTY_DROP, "pass": ok}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.shortcuts", description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--templates", required=True)
    ap.add_argument("--report", help="the round's disagreement report folder (summary.json): the county test")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(a.models, a.gold, a.templates, a.workers, a.limit)
    if a.report:
        with open(os.path.join(a.report, "summary.json"), encoding="utf-8") as f:
            res["tests"]["county"] = county(json.load(f))
    else:
        res["tests"]["county"] = {"pass": False, "why": "not measured (--report)"}
    res["passes"] = all(t["pass"] for t in res["tests"].values())
    res["failing"] = sorted(k for k, t in res["tests"].items() if not t["pass"])
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"passes": res["passes"], "failing": res["failing"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
