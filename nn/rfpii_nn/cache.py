"""A compact page cache for training and scoring M1 and M2 (NEURAL.md §6.4):
each page of one or more datasets stood upright and made at most 1,280 px
on its long side, as a JPEG, with its targets in one index.

    python3 -I nn/run.py rfpii_nn.cache --dataset D [--dataset D2 ...] --out CACHE [--side 1280]

`index.jsonl` has one line per page: `id`, `dataset` (its folder's name),
`source_kind` (teacher or synthetic), `split`, `split_key`, `image_sha256`
(the dataset's image, so the gold set's exclusion applies), `held`, `turn`
(how the page stood), `w`, `h` (cached, upright), `m1` (the printing, turn
and kind as class numbers, -1 where unknown), `known` (the classes labelled
completely on the page, as numbers: a class not known is not trained on
there) and `boxes` ([class, x0, y0, x1, y1, ignore] in cached px; `ignore`
marks an area whose class isn't known, such as a cell read as empty whose
band across a stamp was blacked).

From the teacher's labels: fields with writing are boxes, cells read as
empty are background; stamps, results regions, the agents table, comments
and declaration as labelled; names are never labelled, so never known, and
neither is the comments box's writing (`comment_text`). A held page has no
labels: it is cached (for the shadow run) but has no targets. From
synthetic labels: every box but empty cells; every class known, and the
comments box's handwritten words as `comment_text` boxes (from the exact pen
mask: the pen inside the comments box outside every labelled field,
letters joined into words and lines), so that comment writing has a class
of its own and is not read as a signature (milestone 4).

Real pages are personal data: the cache stays with the datasets, outside
the repository, owner-only.
"""

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

from . import pre
from .dataset import Dataset, seed_of
from .models import CLASSES, KINDS, PRINTINGS, TURNS

CACHE_SCHEMA = "rfpii/nn-cache/1"
SIDE = 1280
QUALITY = 90


def teacher_turn(labels):
    """How a teacher page stands: from where its template zones landed (a
    zone's top edge is the template's x axis on the page), else the
    label's own turn."""
    for b in labels.get("boxes", []):
        poly = b.get("polygon")
        if b.get("source") in ("template_zone", "blocks") and poly and len(poly) == 4:
            dx, dy = poly[1][0] - poly[0][0], poly[1][1] - poly[0][1]
            if math.hypot(dx, dy) > 1:
                ang = math.degrees(math.atan2(dy, dx))
                return int(round(ang / 90.0)) % 4 * 90
    t = labels["page"].get("turn") or 0
    return int(t) % 360


COMMENT_FIELDS = ("signature", "id_number", "phone_number", "name", "stamp")


def comment_text_boxes(labels, mask):
    """The handwritten words of a synthetic page's comments box, as boxes
    (x0, y0, x1, y1, page px): pen pixels (mask bit 2) inside the comments
    box and outside every labelled field (grown by 3 px), joined across
    gaps of about 1.5% of the page's width, each group at least 0.8% of the
    page's long side high (10 px at 1,280), 12 px wide and 30 ink pixels
    (smaller pieces are the edges of the agents' last row)."""
    com = [b["box"] for b in labels.get("boxes", []) if b.get("class") == "comments"]
    if not com or mask is None:
        return []
    h, w = mask.shape[:2]
    pen = (mask & 2) > 0
    other = np.zeros((h, w), bool)
    for b in labels.get("boxes", []):
        if b.get("class") in COMMENT_FIELDS and not b.get("empty"):
            x0, y0, x1, y1 = (int(round(v)) for v in b["box"])
            other[max(0, y0 - 3):min(h, y1 + 3), max(0, x0 - 3):min(w, x1 + 3)] = True
    k = max(5, int(round(0.015 * w)))
    min_h = max(6, int(round(0.008 * max(h, w))))
    out = []
    for cb in com:
        x0, y0, x1, y1 = (int(round(v)) for v in cb)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        ink = (pen[y0:y1, x0:x1] & ~other[y0:y1, x0:x1]).astype(np.uint8)
        if not ink.any():
            continue
        joined = cv2.dilate(ink, np.ones((3, k), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for i in range(1, n):
            sel = (lab == i) & (ink > 0)
            if int(sel.sum()) < 30:
                continue
            ys, xs = np.nonzero(sel)
            bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            if min(by1 - by0, bx1 - bx0) < min_h or max(by1 - by0, bx1 - bx0) < 12:
                continue
            out.append([x0 + bx0, y0 + by0, x0 + bx1, y0 + by1])
    return out


def targets(labels, source_kind, mask=None):
    """(m1, known, boxes on the page as stored, turn) from a page's labels
    (and, for a synthetic page, its mask: the comments' words)."""
    page = labels["page"]
    held = bool(page.get("held"))
    if source_kind == "synthetic":
        turn = int(page.get("turn") or 0) % 360
        tmpl = page.get("template")
        kind = page.get("kind")
        printing = PRINTINGS.index(tmpl) if tmpl in PRINTINGS else (PRINTINGS.index("none") if kind in ("blank", "not_form") else -1)
        m1 = {"printing": printing, "turn": TURNS.index(turn) if turn in TURNS else -1,
              "kind": KINDS.index(kind) if kind in KINDS else -1}
        known = list(range(len(CLASSES)))
    else:
        if held:
            return {"printing": -1, "turn": -1, "kind": -1}, [], [], 0
        turn = teacher_turn(labels)
        tmpl = page.get("template")
        m1 = {"printing": PRINTINGS.index(tmpl) if tmpl in PRINTINGS else -1,
              "turn": TURNS.index(turn), "kind": KINDS.index("form")}
        known = [CLASSES.index(c) for c in labels.get("exhaustive", []) if c in CLASSES]
    boxes = []
    for b in labels.get("boxes", []):
        c = b.get("class")
        if c not in CLASSES or b.get("empty"):
            continue
        x0, y0, x1, y1 = b["box"]
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        ignore = bool(b.get("stamp_band"))
        boxes.append([CLASSES.index(c), x0, y0, x1, y1, ignore])
    if source_kind == "synthetic":
        for x0, y0, x1, y1 in comment_text_boxes(labels, mask):
            boxes.append([CLASSES.index("comment_text"), x0, y0, x1, y1, False])
    return m1, known, boxes, turn


def build(datasets, out, side=SIDE, quality=QUALITY, append=False):
    os.makedirs(os.path.join(out, "pages"), mode=0o700, exist_ok=True)
    os.chmod(out, 0o700)
    idx_path = os.path.join(out, "index.jsonl")
    have = set()
    if append and os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            have = {json.loads(l)["id"] for l in f if l.strip()}
    elif os.path.exists(idx_path):
        raise SystemExit("%s exists (use --append)" % idx_path)
    n = 0
    with open(idx_path, "a", encoding="utf-8") as idx:
        for dpath in datasets:
            ds = Dataset(dpath)
            name = os.path.basename(os.path.normpath(dpath))
            for e in ds.index:
                cid = "%s:%s" % (name, e["id"])
                if cid in have:
                    continue
                labels = ds.labels(e)
                mask = None
                if ds.kind == "synthetic" and ds.mask_path(e) and os.path.exists(ds.mask_path(e)):
                    mask = cv2.imread(ds.mask_path(e), cv2.IMREAD_UNCHANGED)
                m1, known, boxes, turn = targets(labels, ds.kind, mask)
                rgb = pre.read(ds.image_path(e))
                h0, w0 = rgb.shape[:2]
                up = pre.turn_upright(rgb, turn)
                ub = pre.boxes_upright([b[1:5] for b in boxes], w0, h0, turn)
                small, s = pre.resize_long(up, min(side, max(up.shape[:2])))
                fn = "pages/%s__%s.jpg" % (name, e["id"])
                ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise RuntimeError("could not encode a page")
                fd = os.open(os.path.join(out, fn), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(jpg.tobytes())
                line = {"id": cid, "dataset": name, "page": e["id"], "source_kind": ds.kind, "split": e.get("split"),
                        "split_key": e.get("split_key"), "seed": seed_of(e), "image_sha256": e["image_sha256"],
                        "held": bool(e.get("held")), "template": e.get("template"), "turn": turn,
                        "w": int(small.shape[1]), "h": int(small.shape[0]), "orig_w": int(w0), "orig_h": int(h0),
                        "scale": s, "image": fn, "m1": m1, "known": known,
                        "boxes": [[b[0]] + [round(v * s, 1) for v in u] + [b[5]] for b, u in zip(boxes, ub)]}
                idx.write(json.dumps(line, separators=(",", ":")) + "\n")
                n += 1
    meta = {"schema": CACHE_SCHEMA, "side": side, "quality": quality, "datasets": [os.path.abspath(d) for d in datasets],
            "classes": CLASSES, "printings": PRINTINGS, "turns": TURNS, "kinds": KINDS}
    with open(os.path.join(out, "cache.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return n


def read(cache):
    with open(os.path.join(cache, "index.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def image(cache, line):
    return pre.read(os.path.join(cache, line["image"]))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.cache", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", type=int, default=SIDE)
    ap.add_argument("--quality", type=int, default=QUALITY)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    n = build(a.dataset, a.out, a.side, a.quality, a.append)
    print(json.dumps({"pages_cached": n}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
