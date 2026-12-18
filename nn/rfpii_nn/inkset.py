"""Ink sets (``rfpii dataset ink``): pages and the pipeline's own ink masks,
and how a stem's masks are scored against them.

An ink set is a folder: ``inkset.json`` (``rfpii/nn-inkset/1``),
``pages/<id>.png``, ``masks/<id>.png`` (bits: 1 dark ink, 2 rules, 4 stamp
ink), ``index.jsonl`` and ``SHA256SUMS``. Pages are split by their split
key (by constituency for real forms, by seed for synthetic ones) with the
datasets' rule: ``train`` is the training pages, ``val`` and ``test``
together the held-out ones.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import numpy as np
from PIL import Image

from .stem import OUTPUT_BITS, OUTPUTS

SCHEMA = "rfpii/nn-inkset/1"


class InkSet:
    def __init__(self, root):
        self.root = Path(root)
        meta = json.loads((self.root / "inkset.json").read_text())
        if meta.get("schema") != SCHEMA:
            raise ValueError(f"{self.root}: not an ink set ({meta.get('schema')!r})")
        self.meta = meta
        self.index = [json.loads(l) for l in (self.root / "index.jsonl").read_text().splitlines() if l.strip()]

    def __len__(self):
        return len(self.index)

    def pages(self, side=None, exclude=()):
        """Index lines: side "train", "held" (val and test) or None (all)."""
        ex = set(exclude)
        out = []
        for l in self.index:
            if l["id"] in ex:
                continue
            if side == "train" and l["split"] != "train":
                continue
            if side == "held" and l["split"] == "train":
                continue
            out.append(l)
        return out

    def image(self, line):
        """(H, W, 3) uint8, R, G, B."""
        return np.asarray(Image.open(self.root / line["image"]).convert("RGB"))

    def mask(self, line):
        """(H, W) uint8 bits."""
        return np.asarray(Image.open(self.root / line["mask"]))


def open_sets(paths):
    return [InkSet(p) for p in paths]


def pages_of(sets, side=None, exclude=()):
    """[(set, line)] over several ink sets."""
    return [(s, l) for s in sets for l in s.pages(side, exclude)]


# --- scoring ------------------------------------------------------------------------------


def counts(pred, bits):
    """{output: [tp, fp, fn, tn]} of predicted probabilities against a mask.

    pred: {output: (H, W) probability}; a pixel is marked above 0.5.
    """
    out = {}
    for n in OUTPUTS:
        p = np.asarray(pred[n]) > 0.5
        t = (bits & OUTPUT_BITS[n]) != 0
        tp = int(np.count_nonzero(p & t))
        fp = int(np.count_nonzero(p & ~t))
        fn = int(np.count_nonzero(~p & t))
        out[n] = [tp, fp, fn, int(p.size) - tp - fp - fn]
    return out


def add(total, c):
    for n, v in c.items():
        total[n] = [a + b for a, b in zip(total.get(n, [0, 0, 0, 0]), v)]
    return total


def summary(total):
    """Agreement (share of pixels where the stem and the pipeline agree) and
    IoU of the ink class, per output, from summed counts; plus recall and
    precision of the ink class, and the pipeline's ink share."""
    s = {}
    for n in OUTPUTS:
        tp, fp, fn, tn = total.get(n, [0, 0, 0, 0])
        px = tp + fp + fn + tn
        s[n] = {
            "agreement": (tp + tn) / px if px else 1.0,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            "recall": tp / (tp + fn) if tp + fn else 1.0,
            "precision": tp / (tp + fp) if tp + fp else 1.0,
            "ink_share": (tp + fn) / px if px else 0.0,
            "ink": tp + fn,
            "pixels": px,
        }
    s["min_agreement"] = min(s[n]["agreement"] for n in OUTPUTS)
    s["mean_iou"] = sum(s[n]["iou"] for n in OUTPUTS) / len(OUTPUTS)
    return s


# The milestone's test (NEURAL.md §11.2): each output's IoU with the pipeline's mask, over the pages scored, at
# least this. Dark ink and rules are rules a convolution can follow almost exactly (written by hand from the
# source, 0.99 on every group of pages; OpenCV's own operations, 0.97 or more on a test card), so 0.95 leaves room
# for padding and rounding and none for a mask off by a pixel. Stamp ink rests on a 31x31 median, which no
# convolution computes: with exact Lab and a mean in its place this architecture reaches 0.59 on the training
# pages, so its threshold is below that, at 0.5, the usual bar for "the same region" (half of the union shared).
# Agreement (the share of pixels where the two agree) is no test: stamp ink is half a per cent of the pixels, so a
# blank output agrees on 99.5% of them.
THRESHOLDS = {"stamp": 0.5, "dark": 0.95, "rule": 0.95}


def passes(s, thresholds=None):
    """The milestone's test: every output's IoU at least its threshold, on
    pages that have ink of that kind (an output with no ink to find can't
    pass)."""
    t = thresholds or THRESHOLDS
    return all(s[n].get("ink", 1) > 0 and s[n]["iou"] >= t[n] for n in OUTPUTS)


def test_text(thresholds=None):
    t = thresholds or THRESHOLDS
    return "IoU at least " + ", ".join(f"{n} {t[n]:g}" for n in OUTPUTS)


def score(forward, pages, per_page=False):
    """Score ``forward(rgb) -> {output: prob}`` on [(set, line)] pages."""
    total, rows = {}, []
    for st, line in pages:
        c = counts(forward(st.image(line)), st.mask(line))
        add(total, c)
        if per_page:
            rows.append({"id": line["id"], "group": line.get("group"), "split": line["split"], **summary(c)})
    out = summary(total)
    out["pages"] = len(pages)
    if per_page:
        out["per_page"] = rows
    return out


def fmt(s):
    """One line per output: IoU (and its threshold), then agreement."""
    lines = []
    for n in OUTPUTS:
        v = s[n]
        lines.append(f"{n:6s} IoU {v['iou']:.3f} (test {THRESHOLDS[n]:g})  recall {v['recall']:.3f}  precision {v['precision']:.3f}"
                     f"  agreement {v['agreement']*100:7.3f}%  ink {v['ink_share']*100:5.2f}%")
    return "\n".join(lines)


# --- folders of pages -----------------------------------------------------------------------


def owner_only(path):
    """Make a folder (and its parents) and leave it readable by its owner
    alone (0700), as every folder of pages, labels, ink sets and session
    logs should be: the sandbox's user must not be able to read it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)
    return path


def open_to_others(path):
    """Whether a user other than the owner (the sandbox's ``nobody``) could
    reach what is in ``path``: it and every folder on the way let others
    through (files with known names, as ``index.jsonl``, need no listing)."""
    p = Path(path).resolve()
    return all(os.stat(q).st_mode & stat.S_IXOTH for q in [p, *p.parents])


def check_private(sets):
    """Refuse ink sets of personal data that other users can reach (the
    sandbox's user among them): they must be owner-only."""
    for st in sets:
        if st.meta.get("personal_data") and open_to_others(st.root):
            raise PermissionError(f"{st.root} holds personal data and other users can read it: chmod 700 {st.root} "
                                  "(or the folder of pages it is in) first")
