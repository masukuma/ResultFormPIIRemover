"""The disagreement report of a round (NEURAL.md §6, steps 5 and 6; §6.3):
every place the student and the teacher disagree on a page the teacher
read, by kind, ranked by risk (kind 1 first), each settled by a rule where
a rule can settle it and flagged otherwise.

    python3 -I nn/run.py rfpii_nn.disagree --shadow SHADOW.jsonl --dataset TEACHER [--dataset T2] \
        --manifests RUN/public [--manifests RUN2/public] --templates templates --models RUN --out REPORT_DIR \
        [--stage-stamps teacher-a=STAMPS.jsonl ...] [--stamp-rule real_misses|all]
    python3 -I nn/run.py rfpii_nn.disagree --rescore REPORT_DIR --stage-stamps ... --out OUT_DIR
        the gates of an existing report again, under a stamp rule

A stamp M2 misses counts against stages D and E only where the stage's own
stamp finder misses it too (the owner's decision of 19 December 2026,
`stamp_rule`): `rfpii dataset stamps` runs the finder on each page as the
stages run it, and `--stamp-rule all` counts every one (milestone 5).

Kinds (§6.3), on pages the teacher published:

1. **the student finds PII the teacher left visible**: a student box of a
   field class (signature, ID number, phone number), at its class's
   threshold, that matches no teacher field and has nothing blacked under
   it (under 2% of its area);
2. **the teacher masks what the student doesn't see**: a teacher field with
   writing (blacked blocks under it, or hidden whole) that no student box
   of a field class overlaps;
3. **they differ on a protected region, a stamp, or the page's class or
   turn**: M1's printing or turn against the template the teacher aligned;
   a teacher stamp or results region no student box of its class matches,
   or a student one the teacher doesn't have;
4. **masks that overlap but differ in extent**: a teacher field and a
   student box that overlap but don't match (IoU under 0.3, or another
   field class), or a student field box over blacked blocks that are no
   teacher field's.

The rules that settle (each named in the report):

- *results region*: a student field box at least 20% inside a region the
  template protects: no mask may touch it (the pipeline's gate), so it is
  not a field to hide (kind 1, settled: the student is wrong);
- *stamp*: a student field box at least half inside a stamp the teacher
  protects: the stamp rule decides what is hidden there (bands across it),
  and the stamp's own print reads as writing (kind 1, settled);
- *leak check*: the writing left visible in a student field box, read as
  the leak check reads it: the page's dark ink (`stamps::dark_ink`) less the
  template's print (its reference, placed by the page's alignment) and less
  the blacked blocks; a number with 5 or more characters in a row showing
  (8 for a phone number), or a signature with more than a stray mark of
  ink, is a possible leak (kind 1, flagged); less is settled (nothing the
  rules would hide shows). For kind 2, a teacher field with no writing
  under it (hidden whole, or a column hidden for safety) is settled: the
  student is right not to see a field there;
- *the comments box* (the owner's decision of 19 December 2026: mask
  signatures only; comment text stays readable): a student signature box
  with writing showing, at least half inside the student's comments box or
  the template's comments area, is read twice. The model takes it for a
  signature unless the comments rule reads it as the comments' writing (at
  least half covered by `comment_text` boxes, the best scoring higher than
  the signature); the rules take it for a signature when the writing
  showing in it has the pipeline's shape of a signature in the comments
  (DESIGN.md, "Comments on a templated form": a joined stroke at least 1.4
  text heights wide that isn't a straight line, and fewer than 8
  letter-sized pieces; `rules_signature`). Both: a signature, masked as any
  other (kind 1, settled for the student: stage B adds it, and today's
  output shows it). Neither: the comments' writing (kind 1, settled).
  One only: flagged (kind 1), and stage B leaves it as it is;
- *alignment*: the template the teacher aligned passed the alignment gate
  (score, inliers) and fixes the page's printing and turn: an M1 answer
  that differs is the student's error (kind 3, settled);
- *stamp ring*: a stamp the student finds and the teacher doesn't is
  settled when no blacked block crosses its ring in the published page; a
  teacher stamp the student misses is settled when it is the IEBC logo in
  the protected header;
- *extent*: a field both see (kind 4) is settled when the student's box,
  grown by one block, covers every block the teacher blacked in it.

Everything else is flagged. Nothing goes to a person or a cloud model
(§6.3). Pages the teacher held are not compared (nothing of them was
published); the student's field boxes there are counted apart.

The full report (`disagreements.jsonl`, per page and box) stays local with
the pages; `summary.json` holds the counts by kind, which go in the
write-up.
"""

import argparse
import base64
import json
import os
import sys

import cv2
import numpy as np

from . import models, pre
from .dataset import Dataset

FIELDS = ("signature", "id_number", "phone_number")
MATCH = 0.3      # IoU at which two boxes are the same field (the scoring bar, §12 milestone 1)
OVERLAP = 0.05   # IoU at which they are about the same place
NOTHING = 0.02   # share of a box blacked under which nothing is masked there
BLOCK = 8
MARGIN = 0.05   # §0: no more than 5% more blacked blocks on a page
GATE_SHARE = 0.005  # §6: disagreements below 0.5% of fields
TEXT_H = 34.6       # Form 34A's printed text height in its reference (template.yaml `text_h`)


def dark_ink(rgb):
    """`stamps::dark_ink`: the 3x3 Gaussian, an adaptive mean threshold
    (block 25, C 12) inverted, a 2x2 opening."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    b = cv2.GaussianBlur(g, (3, 3), 0)
    ink = cv2.adaptiveThreshold(b, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0


def unpack(blocks):
    rows, cols = int(blocks["rows"]), int(blocks["cols"])
    raw = np.frombuffer(base64.b64decode(blocks.get("bits", "")), np.uint8)
    bits = np.unpackbits(raw)[: rows * cols] if raw.size else np.zeros(rows * cols, np.uint8)
    if bits.size < rows * cols:
        bits = np.pad(bits, (0, rows * cols - bits.size))
    return bits.reshape(rows, cols).astype(bool)


def iou(a, b):
    return float(models.box_iou([a], [b])[0, 0])


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


class Page:
    """What the teacher published on one page: its blacked blocks, protected
    regions and stamps, its alignment; the page's ink, read lazily."""

    def __init__(self, mp, labels, image_path, mask_path, refs):
        self.mp = mp
        self.labels = labels
        self.w, self.h = int(labels["page"]["width"]), int(labels["page"]["height"])
        self.grid = unpack(mp["blocks"]) if mp and mp.get("blocks") else np.zeros((self.h // BLOCK + 1, self.w // BLOCK + 1), bool)
        self.image_path, self.mask_path, self.refs = image_path, mask_path, refs
        self.regions, self.stamps, self.excepts = [], [], []
        for p in (mp or {}).get("protected", []):
            poly = np.array(p.get("polygon") or [], np.float64)
            if p.get("kind") == "stamp":
                self.stamps.append({"circle": p.get("circle"), "name": p.get("name"), "found_by": p.get("found_by")})
                for e in p.get("except_blocks") or []:
                    self.excepts.append(e)
            elif poly.size:
                self.regions.append({"name": p.get("name"), "polygon": poly})
        self._prot = None
        self._pen = None

    def blacked_frac(self, b):
        x0, y0, x1, y1 = b
        c0, c1 = int(max(0, x0 // BLOCK)), int(min(self.grid.shape[1], -(-x1 // BLOCK)))
        r0, r1 = int(max(0, y0 // BLOCK)), int(min(self.grid.shape[0], -(-y1 // BLOCK)))
        if c1 <= c0 or r1 <= r0:
            return 0.0
        return float(self.grid[r0:r1, c0:c1].mean())

    def blacked_blocks(self, b):
        x0, y0, x1, y1 = b
        c0, c1 = int(max(0, x0 // BLOCK)), int(min(self.grid.shape[1], -(-x1 // BLOCK)))
        r0, r1 = int(max(0, y0 // BLOCK)), int(min(self.grid.shape[0], -(-y1 // BLOCK)))
        if c1 <= c0 or r1 <= r0:
            return set()
        rr, cc = np.nonzero(self.grid[r0:r1, c0:c1])
        return {(int(r) + r0, int(c) + c0) for r, c in zip(rr, cc)}

    def protected_mask(self):
        if self._prot is None:
            s = 4
            m = np.zeros((self.h // s + 1, self.w // s + 1), np.uint8)
            for r in self.regions:
                cv2.fillPoly(m, [np.round(r["polygon"] / s).astype(np.int32)], 1)
            self._prot = m
        return self._prot

    def in_regions(self, b):
        """Share of a box inside the protected results regions."""
        s = 4
        m = self.protected_mask()
        x0, y0, x1, y1 = (int(round(v / s)) for v in b)
        sub = m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        return float(sub.mean()) if sub.size else 0.0

    def region_named(self, b, name):
        for r in self.regions:
            if r["name"] == name:
                p = r["polygon"]
                rb = [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
                ix = max(0, min(b[2], rb[2]) - max(b[0], rb[0]))
                iy = max(0, min(b[3], rb[3]) - max(b[1], rb[1]))
                return ix * iy / max(area(b), 1e-6)
        return 0.0

    def in_stamp(self, b):
        """Share of a box inside the teacher's stamps (circles)."""
        best = 0.0
        for s in self.stamps:
            c = s.get("circle")
            if not c or len(c) != 3:
                continue
            cx, cy, r = c
            xs = np.linspace(b[0], b[2], 9)
            ys = np.linspace(b[1], b[3], 9)
            gx, gy = np.meshgrid(xs, ys)
            best = max(best, float(((gx - cx) ** 2 + (gy - cy) ** 2 <= r * r).mean()))
        return best

    def _ink(self):
        """Writing on the original page: dark ink less the template's print
        where the alignment puts it."""
        dark = None
        if self.mask_path and os.path.exists(self.mask_path):
            m = cv2.imread(self.mask_path, cv2.IMREAD_UNCHANGED)
            if m is not None and m.shape[:2] == (self.h, self.w):
                dark = (m & 1) > 0
        if dark is None:
            dark = dark_ink(pre.read(self.image_path))
        printed = np.zeros_like(dark)
        tname = (self.mp or {}).get("template")
        H = (((self.mp or {}).get("alignment") or {}).get("H"))
        if tname in self.refs and H:
            ref = self.refs[tname]
            warped = cv2.warpPerspective(ref.astype(np.uint8) * 255, np.array(H, np.float64), (self.w, self.h), flags=cv2.INTER_NEAREST)
            printed = cv2.dilate(warped, np.ones((7, 7), np.uint8)) > 0
        return dark & ~printed

    def pen(self, visible=True):
        """Writing on the page: on the original (`visible=False`), or left
        visible in the published page (less the blacked blocks)."""
        if self._pen is None:
            ink = self._ink()
            black = np.zeros_like(ink)
            g = np.kron(self.grid, np.ones((BLOCK, BLOCK), bool))
            hh, ww = min(g.shape[0], self.h), min(g.shape[1], self.w)
            black[:hh, :ww] = g[:hh, :ww]
            self._pen = (ink, ink & ~black)
        return self._pen[1] if visible else self._pen[0]

    def writing(self, b, visible=True):
        """What the leak check would read in a box: ink pixels, and the
        character-sized marks (8-connected, at least a quarter of the box's
        height or 8 px tall, over 30 px) left to right."""
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.w, x1), min(self.h, y1)
        if x1 <= x0 or y1 <= y0:
            return 0, 0
        sub = self.pen(visible)[y0:y1, x0:x1].astype(np.uint8)
        px = int(sub.sum())
        if px == 0:
            return 0, 0
        n, _, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        tall = max(8, 0.25 * (y1 - y0))
        glyphs = [s for s in st[1:] if s[3] >= tall and s[4] > 30]
        return px, len(glyphs)

    def _scale(self):
        H = (((self.mp or {}).get("alignment") or {}).get("H"))
        if not H:
            return None
        A = np.array(H, np.float64)
        return float(abs(np.linalg.det(A[:2, :2] / A[2, 2])) ** 0.5)

    def text_height(self):
        """The comments' text height on this page, px: the template's
        `text_h` at the alignment's scale (Form 34A's at 1:1 otherwise)."""
        tname = (self.mp or {}).get("template")
        th = getattr(self.refs, "text_h", {}).get(tname, TEXT_H)
        s = self._scale()
        return th * (s if s else 1.0)

    def comments_area(self):
        """The template's comments area placed by the alignment (x0, y0,
        x1, y1), or None."""
        tname = (self.mp or {}).get("template")
        r = getattr(self.refs, "comments", {}).get(tname)
        H = (((self.mp or {}).get("alignment") or {}).get("H"))
        if not r or not H:
            return None
        c = np.array([[r[0], r[1], 1], [r[0] + r[2], r[1], 1], [r[0], r[1] + r[3], 1], [r[0] + r[2], r[1] + r[3], 1]], np.float64).T
        p = np.array(H, np.float64) @ c
        p = p[:2] / p[2]
        return [float(p[0].min()), float(p[1].min()), float(p[0].max()), float(p[1].max())]

    def rules_signature(self, b, visible=True):
        """`rules_signature` on the writing showing in box `b`."""
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.w, x1), min(self.h, y1)
        if x1 <= x0 or y1 <= y0:
            return False, 0.0, 0
        return rules_signature(self.pen(visible)[y0:y1, x0:x1], self.text_height())

    def ring_intact(self, circle):
        """No blacked block crosses the ring (radius 0.8 to 1.05), other than
        the field bands the stamp rule hides across a stamp."""
        cx, cy, r = circle
        x0, y0, x1, y1 = cx - 1.05 * r, cy - 1.05 * r, cx + 1.05 * r, cy + 1.05 * r
        for (rr, cc) in self.blacked_blocks([x0, y0, x1, y1]):
            px, py = cc * BLOCK + BLOCK / 2, rr * BLOCK + BLOCK / 2
            d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
            if 0.8 * r <= d <= 1.05 * r:
                if not any(e[0] <= px < e[0] + e[2] and e[1] <= py < e[1] + e[3] for e in self.excepts):
                    return False
        return True


def teacher_fields(labels):
    out = []
    for b in labels.get("boxes", []):
        if b.get("class") in FIELDS and not b.get("empty") and not b.get("stamp_band"):
            out.append(b)
    return out


def teacher_boxes(labels, cls):
    return [b for b in labels.get("boxes", []) if b.get("class") == cls]


def student_boxes(line, thresholds, classes):
    th = dict(zip(models.CLASSES, thresholds))
    return [b for b in line["m2"] if b["class"] in classes and b["score"] >= th.get(b["class"], 2.0)]


def inside(b, o):
    """Share of box `b` inside box `o`."""
    ix = max(0.0, min(b[2], o[2]) - max(b[0], o[0]))
    iy = max(0.0, min(b[3], o[3]) - max(b[1], o[1]))
    return ix * iy / max(area(b), 1e-6)


def in_comments(sig, boxes, area=None):
    """Is a signature box in the comments box: at least half inside one of
    the student's comments boxes, or inside the template's comments area
    (`area`, x0, y0, x1, y1, as the alignment places it)?"""
    if sig["class"] != "signature":
        return False
    if area is not None and inside(sig["box"], area) >= 0.5:
        return True
    return any(b["class"] == "comments" and inside(sig["box"], b["box"]) >= 0.5 for b in boxes)


def comment_writing(sig, boxes, area=None):
    """The model's reading in the comments box (milestone 4; `nn::comment_writing`
    in Rust): a signature box in the comments box (`in_comments`), at least
    half covered by the student's `comment_text` boxes, the best of which
    scores higher than the signature, is the comments' writing: the model
    doesn't take it for a signature. Comment text stays readable (the
    owner's decision); a signature is masked when the rules take it for one
    too (`rules_signature`)."""
    if not in_comments(sig, boxes, area):
        return False
    texts = [b for b in boxes if b["class"] == "comment_text" and inside(sig["box"], b["box"]) > 0]
    covered = min(1.0, sum(inside(sig["box"], t["box"]) for t in texts))
    best = max([t["score"] for t in texts], default=0.0)
    return covered >= 0.5 and best > sig["score"]


def match(tb, sb, same_class=True):
    """Greedy one-to-one matching at IoU MATCH, best pairs first."""
    pairs = []
    for i, t in enumerate(tb):
        for j, s in enumerate(sb):
            if same_class and t["class"] != s["class"]:
                continue
            v = iou(t["box"], s["box"])
            if v >= MATCH:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    ut, us = {}, {}
    for v, i, j in pairs:
        if i not in ut and j not in us:
            ut[i], us[j] = j, i
    return ut, us


def compare_page(line, labels, page, thresholds):
    """Every disagreement on one published page, settled or flagged."""
    out = []
    agree = {"fields_matched": 0, "stage_b_agreed_signatures": 0}

    def add(kind, sub, settled, rule, **kw):
        d = {"kind": kind, "type": sub, "settled": bool(settled), "rule": rule}
        d.update(kw)
        out.append(d)

    # page class and turn (M1) against the template the teacher aligned
    tmpl = labels["page"].get("template")
    from .cache import teacher_turn
    tturn = teacher_turn(labels)
    a1 = line["m1"]
    al = (page.mp or {}).get("alignment") or {}
    aligned = bool(al.get("H"))
    if tmpl in models.PRINTINGS and a1["printing"] != tmpl:
        add(3, "page_class", aligned, "alignment" if aligned else None, student=a1["printing"], teacher=tmpl, p=a1["printing_p"])
    if a1["turn"] != tturn:
        add(3, "turn", aligned, "alignment" if aligned else None, student=a1["turn"], teacher=tturn, p=a1["turn_p"])
    if a1["kind"] != "form":
        add(3, "page_kind", aligned, "alignment" if aligned else None, student=a1["kind"], teacher="form", p=a1["kind_p"])

    # fields
    tf = teacher_fields(labels)
    sf = student_boxes(line, thresholds, FIELDS)
    sb_all = student_boxes(line, thresholds, ("signature", "comments", "comment_text"))
    com_area = page.comments_area()
    for k in ("both", "neither", "model_only", "rules_only"):
        agree["comments_" + k] = 0
    ut, us = match(tf, sf)
    agree["fields_matched"] = len(ut)
    agree["teacher_fields"] = len(tf)
    agree["student_fields"] = len(sf)
    for i, t in enumerate(tf):
        if i in ut:
            continue
        ov = [(iou(t["box"], s["box"]), j) for j, s in enumerate(sf)]
        ov = [(v, j) for v, j in ov if v >= OVERLAP]
        tblocks = page.blacked_blocks(t["box"])
        if ov:
            v, j = max(ov)
            s = sf[j]
            grown = [s["box"][0] - BLOCK, s["box"][1] - BLOCK, s["box"][2] + BLOCK, s["box"][3] + BLOCK]
            inside = page.blacked_blocks(grown)
            covered = (len(tblocks & inside) / len(tblocks)) if tblocks else 1.0
            sub = "class" if s["class"] != t["class"] else "extent"
            ok = covered >= 0.999 and sub == "extent"
            add(4, sub, ok, "extent" if ok else None, cls=t["class"], student_class=s["class"], teacher_box=t["box"], student_box=s["box"],
                score=s["score"], iou=round(v, 3), teacher_blocks=len(tblocks), covered=round(covered, 3), zone=t.get("zone"))
            continue
        px, glyphs = page.writing(t["box"], visible=False)
        if px < 40:
            add(2, "teacher_field_no_writing", True, "leak check", cls=t["class"], teacher_box=t["box"], ink_px=px, teacher_blocks=len(tblocks),
                zone=t.get("zone"), mode=t.get("mode"))
        else:
            add(2, "student_miss", False, None, cls=t["class"], teacher_box=t["box"], teacher_blocks=len(tblocks), zone=t.get("zone"),
                approximate=bool(t.get("approximate")), source=t.get("source"))
    for j, s in enumerate(sf):
        if j in us:
            continue
        if any(iou(t["box"], s["box"]) >= OVERLAP for t in tf):
            continue  # counted from the teacher's side (kind 4)
        frac = page.blacked_frac(s["box"])
        if frac >= NOTHING:
            add(4, "student_box_over_other_masks", False, None, cls=s["class"], student_box=s["box"], score=s["score"], blacked=round(frac, 3))
            continue
        reg = page.in_regions(s["box"])
        if reg >= 0.2:
            add(1, "on_results_region", True, "results region", cls=s["class"], student_box=s["box"], score=s["score"], in_region=round(reg, 3))
            continue
        st = page.in_stamp(s["box"])
        if st >= 0.5:
            add(1, "on_stamp", True, "stamp", cls=s["class"], student_box=s["box"], score=s["score"], in_stamp=round(st, 3))
            continue
        px, glyphs = page.writing(s["box"])
        a = area(s["box"])
        if s["class"] == "signature":
            leak = px >= max(60, 0.01 * a)
        else:
            leak = glyphs >= (8 if s["class"] == "phone_number" else 5)
        empty_cell = any(b.get("empty") and b.get("class") == s["class"] and iou(b["box"], s["box"]) >= OVERLAP for b in labels.get("boxes", []))
        if leak and in_comments(s, sb_all, com_area):
            # the comments box: a signature is masked when the model and
            # the rules both take it for one; comment text stays readable
            model = not comment_writing(s, sb_all, com_area)
            rules, stroke, letters = page.rules_signature(s["box"])
            kw = dict(cls=s["class"], student_box=s["box"], score=s["score"], ink_px=px, model_signature=model, rules_signature=rules,
                      stroke_text_heights=stroke, letters=letters)
            if model and rules:
                add(1, "comments_signature", True, "signature in the comments (model and rules)", for_student=True, **kw)
            elif not model and not rules:
                add(1, "comment_writing", True, "comments' writing", **kw)
            else:
                add(1, "comments_one_reading", False, None, **kw)
            agree["comments_" + ("both" if model and rules else "neither" if not (model or rules) else "model_only" if model else "rules_only")] += 1
            continue
        add(1, "possible_leak" if leak else "no_writing_by_leak_check", not leak, None if leak else "leak check",
            cls=s["class"], student_box=s["box"], score=s["score"], ink_px=px, marks=glyphs, on_empty_cell=empty_cell)

    # stamps
    ts = teacher_boxes(labels, "stamp")
    ss = student_boxes(line, thresholds, ("stamp",))
    ut2, us2 = match(ts, ss)
    for i, t in enumerate(ts):
        if i in ut2:
            continue
        logo = page.region_named(t["box"], "header_and_qr") >= 0.5
        add(3, "stamp_missed", logo, "stamp ring (the logo in the protected header)" if logo else None, cls="stamp", teacher_box=t["box"],
            found_by=t.get("found_by"))
    for j, s in enumerate(ss):
        if j in us2:
            continue
        b = s["box"]
        circle = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, min(b[2] - b[0], b[3] - b[1]) / 2]
        ok = page.ring_intact(circle)
        add(3, "stamp_extra", ok, "stamp ring" if ok else None, cls="stamp", student_box=b, score=s["score"])
    # results regions
    tr = teacher_boxes(labels, "results_region")
    sr = student_boxes(line, thresholds, ("results_region",))
    ut3, us3 = match(tr, sr)
    for i, t in enumerate(tr):
        if i not in ut3:
            add(3, "results_region_missed", True, "results region (the template protects it)", cls="results_region", teacher_box=t["box"], zone=t.get("zone"))
    for j, s in enumerate(sr):
        if j in us3:
            continue
        inside = page.in_regions(s["box"])
        black = page.blacked_frac(s["box"])
        ok = inside >= 0.7 or black < NOTHING
        add(3, "results_region_extra", ok, "results region" if ok else None, cls="results_region", student_box=s["box"], score=s["score"],
            inside_protected=round(inside, 3), blacked=round(black, 3))
    agree["stamps_matched"], agree["teacher_stamps"], agree["student_stamps"] = len(ut2), len(ts), len(ss)
    agree["regions_matched"], agree["teacher_regions"], agree["student_regions"] = len(ut3), len(tr), len(sr)
    # the same-results test, as far as boxes say it: the teacher's blacked
    # blocks inside the student's field boxes grown by a block
    tb = page.blacked_blocks([0, 0, page.w, page.h])
    cov = set()
    for s in sf:
        cov |= page.blacked_blocks([s["box"][0] - BLOCK, s["box"][1] - BLOCK, s["box"][2] + BLOCK, s["box"][3] + BLOCK])
    stamp_bands = set()
    for e in page.excepts:
        stamp_bands |= page.blacked_blocks([e[0], e[1], e[0] + e[2], e[1] + e[3]])
    agree["teacher_blocks"] = len(tb)
    agree["teacher_blocks_in_student_fields"] = len(tb & cov)
    # stage B adds the student's kind-1 boxes as masks: the flagged ones
    # outside the comments box and the comments' signatures both readings
    # take for one; the blocks they would black at most (each box whole),
    # against §0's margin. A whole signature the model and the rules both
    # take for one (DESIGN.md's shape test, as in the comments box) doesn't
    # count toward the margin (the owner's decision of 19 December 2026);
    # every other addition does
    extra, exempt = set(), set()
    for d in out:
        if d["kind"] == 1 and d["type"] in ("possible_leak", "comments_signature"):
            b = d["student_box"]
            c0, c1 = int(b[0] // BLOCK), int(-(-b[2] // BLOCK))
            r0, r1 = int(b[1] // BLOCK), int(-(-b[3] // BLOCK))
            blocks = {(r, c) for r in range(r0, r1) for c in range(c0, c1)}
            if agreed_signature(d, page):
                exempt |= blocks
                agree["stage_b_agreed_signatures"] += 1
            else:
                extra |= blocks
    every = (extra | exempt) - tb
    extra -= tb
    extra -= exempt
    agree["stage_b_extra_blocks_all"] = len(every)
    agree["pages_over_margin_all"] = 1 if every and len(every) > MARGIN * max(len(tb), 1) else 0
    agree["stage_b_extra_blocks"] = len(extra)
    agree["pages_over_margin"] = 1 if extra and len(extra) > MARGIN * max(len(tb), 1) else 0
    return out, agree


def agreed_signature(d, page):
    """Is a kind-1 disagreement stage B adds a whole signature the model
    and the rules both take for one? In the comments box both readings were
    asked already (`comments_signature`); elsewhere the model's box is a
    signature and the rules' shape test (`Page.rules_signature`) is asked
    of the writing showing in it."""
    if d["type"] == "comments_signature":
        return True
    if d["type"] != "possible_leak" or d.get("cls") != "signature":
        return False
    sig, stroke, letters = page.rules_signature(d["student_box"])
    d["rules_signature"], d["stroke_text_heights"], d["letters"] = sig, stroke, letters
    return bool(sig)


RISK = {1: 0, 2: 1, 3: 2, 4: 3}


def _plain(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(type(o).__name__)


def risk_key(d):
    return (RISK[d["kind"]], d["settled"], -(d.get("score") or 0), -(d.get("ink_px") or 0), -(d.get("teacher_blocks") or 0))


def manifests_by_source(dirs):
    out = {}
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                if not f.endswith(".manifest.json"):
                    continue
                with open(os.path.join(root, f), encoding="utf-8") as fh:
                    m = json.load(fh)
                src = m.get("source") or {}
                for i, p in enumerate(m.get("pages", [])):
                    k = src.get("page") or (i + 1)
                    out[(src.get("sha256"), int(k))] = p
    return out


class Refs(dict):
    """Each template's print (its reference's dark ink), with its text
    height (`text_h`) and its comments area (`free_text` named comments,
    x, y, w, h), both in the reference's pixels."""

    def __init__(self):
        super().__init__()
        self.text_h, self.comments = {}, {}


def template_values(path):
    """`text_h` and the comments area from a template.yaml, read as plain
    text (two keys of a known shape; no YAML library needed)."""
    import re
    text_h, comments = None, None
    try:
        s = open(path, encoding="utf-8").read()
    except OSError:
        return None, None
    m = re.search(r"^text_h:\s*([0-9.]+)", s, re.M)
    if m:
        text_h = float(m.group(1))
    m = re.search(r"^free_text:\s*\n(?:\s+-.*\n|\s+\w.*\n)*?\s+-\s*name:\s*comments\s*\n\s+rect:\s*\[([^\]]+)\]", s, re.M)
    if m:
        comments = [float(v) for v in m.group(1).split(",")]
    return text_h, comments


def references(templates, names):
    refs = Refs()
    for n in names:
        p = os.path.join(templates, n, "reference.png")
        if os.path.exists(p):
            refs[n] = dark_ink(pre.read(p))
        th, com = template_values(os.path.join(templates, n, "template.yaml"))
        if th:
            refs.text_h[n] = th
        if com:
            refs.comments[n] = com
    return refs


def rules_signature(sub, h):
    """Do the rules take the writing `sub` (a box's visible writing, bool)
    for a signature? The pipeline's test for a signature in the comments
    (DESIGN.md, "Comments on a templated form"; `generic::free_signatures`
    in strict mode), on the box: after a 2x2 opening, its pieces (8-
    connected, at least 20 px at a 34 px text height) hold a joined stroke
    at least 1.4 text heights wide that isn't a straight line (a straight
    line: its rotated box at most a quarter of a text height thick and at
    least two long), and fewer than 8 letter-sized pieces (at most one text
    height wide and 1.4 tall). OCR's reading, which the pipeline also asks,
    is not repeated. Returns (signature, widest stroke in text heights,
    letters)."""
    sub = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if not sub.any():
        return False, 0.0, 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    min_px = 20.0 * (h / 34.0) ** 2
    stroke, letters = 0, 0
    for j in range(1, n):
        x, y, w, hh, a = (int(v) for v in st[j])
        if a < min_px:
            continue
        if w <= 1.0 * h and hh <= 1.4 * h:
            letters += 1
        if w <= stroke:
            continue
        ys, xs = np.nonzero(lab[y:y + hh, x:x + w] == j)
        if len(xs) >= 10:
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            if min(rw, rh) <= 0.25 * h and max(rw, rh) >= 2.0 * h:
                continue
        stroke = w
    return bool(stroke >= 1.4 * h and letters < 8), round(stroke / h, 2), letters


def run(shadow, datasets, manifest_dirs, templates, run_dir, out_dir, trained=None, held_out_counties=()):
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    os.chmod(out_dir, 0o700)
    run_meta = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))
    thresholds = run_meta["m2"]["thresholds"]
    mans = manifests_by_source(manifest_dirs)
    refs = references(templates, models.PRINTINGS)
    dss = {}
    for d in datasets:
        ds = Dataset(d)
        dss[os.path.basename(os.path.normpath(d))] = ds
    trained = trained or set()
    lines = []
    with open(shadow, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines.append(json.loads(l))
    report = []
    tot = {"pages": 0, "published": 0, "held": 0, "no_manifest": 0}
    agg = {}
    held_fields = {"pages": 0, "pages_with_student_fields": 0, "student_fields": 0}
    pages_k1 = {"published_with_kind1": 0, "published_with_kind1_flagged": 0, "published_with_comments_signature": 0}
    by_group = {}
    for line in lines:
        ds = dss.get(line["dataset"])
        if ds is None or line["page"] not in ds.by_id:
            continue
        e = ds.by_id[line["page"]]
        labels = ds.labels(e)
        tot["pages"] += 1
        if labels["page"].get("held"):
            tot["held"] += 1
            sf = student_boxes(line, thresholds, FIELDS)
            held_fields["pages"] += 1
            held_fields["student_fields"] += len(sf)
            held_fields["pages_with_student_fields"] += 1 if sf else 0
            continue
        src = labels["page"]["source"]
        mp = mans.get((src.get("sha256"), int(src.get("page") or 1)))
        if mp is None:
            tot["no_manifest"] += 1
            continue
        tot["published"] += 1
        page = Page(mp, labels, ds.image_path(e), ds.mask_path(e), refs)
        ds_list, ag = compare_page(line, labels, page, thresholds)
        if any((line.get("split_key") or "").startswith("county:%s/" % c) for c in held_out_counties):
            group = "held_out_county"  # a county the round kept out of training (§5's shortcut test)
        else:
            group = "trained" if line["id"] in trained else ("held_out_constituency" if line.get("split") in ("val", "test") else "not_trained")
        g = by_group.setdefault(group, {"pages": 0, "kinds": {}, "flagged": {}, "teacher_fields": 0, "student_fields": 0, "fields_matched": 0,
                                        "teacher_blocks": 0, "teacher_blocks_in_student_fields": 0, "pages_all_blocks_covered": 0,
                                        "pages_over_margin": 0, "pages_over_margin_all": 0, "pages_with_kind1_flagged": 0})
        g["pages"] += 1
        g["pages_over_margin"] += ag["pages_over_margin"]
        g["pages_over_margin_all"] = g.get("pages_over_margin_all", 0) + ag["pages_over_margin_all"]
        g["pages_with_kind1_flagged"] += 1 if any(d["kind"] == 1 and not d["settled"] for d in ds_list) else 0
        for k in ("teacher_fields", "student_fields", "fields_matched", "teacher_blocks", "teacher_blocks_in_student_fields"):
            g[k] += ag[k]
        g["pages_all_blocks_covered"] += 1 if ag["teacher_blocks"] == ag["teacher_blocks_in_student_fields"] else 0
        for k, v in ag.items():
            agg[k] = agg.get(k, 0) + v
        k1 = [d for d in ds_list if d["kind"] == 1]
        if k1:
            pages_k1["published_with_kind1"] += 1
            if any(not d["settled"] for d in k1):
                pages_k1["published_with_kind1_flagged"] += 1
            if any(d["type"] == "comments_signature" for d in k1):
                pages_k1["published_with_comments_signature"] += 1
        station = ((labels["page"].get("kiems") or {}).get("station"))
        for d in ds_list:
            d.update({"page": line["id"], "station": station, "group": group, "split": line.get("split")})
            report.append(d)
            key = str(d["kind"])
            g["kinds"][key] = g["kinds"].get(key, 0) + 1
            if not d["settled"]:
                g["flagged"][key] = g["flagged"].get(key, 0) + 1
    report.sort(key=risk_key)
    fd = os.open(os.path.join(out_dir, "disagreements.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for d in report:
            f.write(json.dumps(d, sort_keys=True, default=_plain) + "\n")
    summary = summarise(report, tot, agg, held_fields, pages_k1, by_group, thresholds)
    fd = os.open(os.path.join(out_dir, "summary.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=_plain)
    return summary


def summarise(report, tot, agg, held_fields, pages_k1, by_group, thresholds):
    kinds = {}
    for d in report:
        k = kinds.setdefault(str(d["kind"]), {"all": 0, "settled": 0, "flagged": 0, "by_type": {}, "by_rule": {}, "by_class": {}})
        k["all"] += 1
        k["settled" if d["settled"] else "flagged"] += 1
        t = k["by_type"].setdefault(d["type"], {"all": 0, "flagged": 0})
        t["all"] += 1
        t["flagged"] += 0 if d["settled"] else 1
        if d["settled"]:
            k["by_rule"][d["rule"]] = k["by_rule"].get(d["rule"], 0) + 1
        c = d.get("cls")
        if c:
            cc = k["by_class"].setdefault(c, {"all": 0, "flagged": 0})
            cc["all"] += 1
            cc["flagged"] += 0 if d["settled"] else 1
    fields = agg.get("fields_matched", 0) + sum(1 for d in report if d["kind"] in (1, 2, 4))
    flagged_fields = sum(1 for d in report if d["kind"] in (1, 2, 4) and not d["settled"])
    return {"pages": tot, "thresholds": dict(zip(models.CLASSES, thresholds)), "kinds": dict(sorted(kinds.items())),
            "fields": {"union_of_both_sides": fields, "matched": agg.get("fields_matched", 0), "teacher": agg.get("teacher_fields", 0),
                       "student": agg.get("student_fields", 0), "flagged_field_disagreements": flagged_fields,
                       "flagged_share_of_fields": round(flagged_fields / fields, 5) if fields else None},
            "stamps": {k: agg.get(k, 0) for k in ("stamps_matched", "teacher_stamps", "student_stamps")},
            "results_regions": {k: agg.get(k, 0) for k in ("regions_matched", "teacher_regions", "student_regions")},
            "teacher_mask_recall_by_boxes": {"teacher_blocks": agg.get("teacher_blocks", 0), "in_student_field_boxes": agg.get("teacher_blocks_in_student_fields", 0),
                                             "share": round(agg.get("teacher_blocks_in_student_fields", 0) / agg["teacher_blocks"], 4) if agg.get("teacher_blocks") else None},
            "kind1_pages": pages_k1, "held_pages_student_fields": held_fields, "by_group": by_group,
            "stage_b_extra_blocks": agg.get("stage_b_extra_blocks", 0), "pages_over_margin": agg.get("pages_over_margin", 0),
            "margin_without_signature_exemption": {"stage_b_extra_blocks": agg.get("stage_b_extra_blocks_all", 0),
                                                   "pages_over_margin": agg.get("pages_over_margin_all", 0),
                                                   "agreed_signatures_exempt": agg.get("stage_b_agreed_signatures", 0)},
            "comments": {k: agg.get("comments_" + k, 0) for k in ("both", "neither", "model_only", "rules_only")}}


STAGES = ("B", "C", "D", "E")
# How a teacher stamp M2 misses counts against stages D and E (kind 3).
# The owner's decision of 19 December 2026: only a real miss, a stamp the
# stage itself would leave unplaced on the page it publishes: neither M2 nor
# the pipeline's stamp finder, which stages D and E run on every page they
# read, places it. "all" counts every stamp M2 misses (milestone 5's rule).
STAMP_RULES = ("real_misses", "all")
STAMP_RULE = "real_misses"


def load_stage_stamps(specs):
    """`rfpii dataset stamps` outputs, as NAME=FILE (NAME a dataset's folder
    name, as the shadow names it): {"NAME:id": [[cx, cy, r], ...]}."""
    out = {}
    for spec in specs or ():
        name, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    d = json.loads(l)
                    out["%s:%s" % (name, d["id"])] = d["stamps"]
    return out


def ring_places(rings, box):
    """Does a stamp the stage's stamp finder found place the teacher's stamp
    (`box`): the ring's square matches it at IoU MATCH, as an M2 box must."""
    return any(iou([cx - r, cy - r, cx + r, cy + r], box) >= MATCH for cx, cy, r in rings)


def stamp_rule(report, stage_stamps):
    """The owner's stamp rule on a report: of the flagged stamps M2 misses
    (kind 3, `stamp_missed`), those the stage's own stamp finder places on
    the same page (`rfpii dataset stamps`: rings, as stages D and E run the
    finder before any mask) are not real misses. Stamps the finder finds
    only round masks (`near`) depend on the stage's masks and are not
    credited here, so the count of real misses is an upper bound. Counts
    by group (as `by_group`) and by how the teacher found the stamp."""
    out = {"pages_measured": len(stage_stamps), "stamp_missed_flagged": 0, "placed_by_stage_finder": 0, "real_misses": 0, "not_measured": 0,
           "pages_with_real_misses": 0, "by_found_by": {}, "by_group": {}}
    pages = set()
    for d in report:
        if d.get("type") != "stamp_missed" or d.get("settled"):
            continue
        out["stamp_missed_flagged"] += 1
        g = out["by_group"].setdefault(d.get("group") or "all", {"stamp_missed_flagged": 0, "placed_by_stage_finder": 0})
        g["stamp_missed_flagged"] += 1
        fb = out["by_found_by"].setdefault(str(d.get("found_by")), {"flagged": 0, "placed_by_stage_finder": 0})
        fb["flagged"] += 1
        rings = stage_stamps.get(d["page"])
        if rings is None:
            out["not_measured"] += 1
            out["real_misses"] += 1
            pages.add(d["page"])
            continue
        if ring_places(rings, d["teacher_box"]):
            out["placed_by_stage_finder"] += 1
            g["placed_by_stage_finder"] += 1
            fb["placed_by_stage_finder"] += 1
        else:
            out["real_misses"] += 1
            pages.add(d["page"])
    out["pages_with_real_misses"] = len(pages)
    return out


def kind3_check(summary, stamps=STAMP_RULE):
    """§6.3's kind-3 check for stages D and E: flagged kind-3 disagreements
    under 0.5% of published pages, a stamp M2 misses counted as `stamps`
    says (`STAMP_RULES`)."""
    if stamps not in STAMP_RULES:
        raise ValueError("stamp rule %r" % stamps)
    pages = summary["pages"]["published"] or 1
    n = ((summary["kinds"].get("3") or {}).get("flagged", 0))
    sr = summary.get("stamp_rule")
    if stamps == "real_misses" and sr:
        n -= sr["placed_by_stage_finder"]
        rule = stamps
    elif stamps == "real_misses":
        rule = "all (the stage's stamp finder was not measured on these pages: disagree --stage-stamps)"
    else:
        rule = stamps
    return {"value": round(n / pages, 5), "limit": GATE_SHARE, "flagged": n, "stamp_rule": rule, "pass": n / pages < GATE_SHARE}


def gate(summary, stage, previous=None, stamps=STAMP_RULE):
    """How the flagged disagreements of a round count against a stage's
    gate (NEURAL.md §6.3, §7: milestone 3's rule). A flagged disagreement
    is one no rule settled, and no person or cloud model will, so each is
    counted against the student as the error that would do the most harm
    at that stage:

    - kind 1, from stage B (the student's boxes are added as masks): a
      false find. Flagged kind-1 boxes must be under 0.5% of the student's
      field boxes, and on no page may the blocks stage B would add (the
      flagged boxes outside the comments box and the comments' signatures
      both readings take for one, each box whole) exceed §0's 5% margin,
      a whole signature the model and the rules both take for one not
      counted (the owner's decision of 19 December 2026); a
      kind-1 box settled against the student by the results-region or
      stamp rule is never masked (the protected-region gate drops it) and
      is reported as collateral;
    - kind 3, from stage D (M1 classifies held pages): a wrong page class,
      turn, stamp or region, under 0.5% of pages; a stamp M2 misses counts
      only where the stage's own stamp finder misses it too (`stamps`,
      the owner's decision of 19 December 2026: `stamp_rule`);
    - kinds 2 and 4, at stage E (a miss is a leak): misses; the same-results
      test (teacher-mask recall 1.0) allows none flagged;
    - at every stage, the share of fields with a flagged disagreement of a
      kind the stage counts is under 0.5% (§6's stopping rule) and is not
      above the previous round's on the same pages.

    Returns the checks and whether all pass. Kind-1 pages are reported to
    the owner as possible leaks in today's output at every stage, apart
    from any gate."""
    if stage not in STAGES:
        raise ValueError("stage %r" % stage)
    k = summary["kinds"]
    flagged = lambda n: (k.get(str(n)) or {}).get("flagged", 0)
    fields = summary["fields"]["union_of_both_sides"] or 1
    student = summary["fields"]["student"] or 1
    counted = [1] + ([3] if stage in ("D", "E") else []) + ([2, 4] if stage == "E" else [])
    checks = {}
    checks["kind1_false_finds"] = {"value": round(flagged(1) / student, 5), "limit": GATE_SHARE, "pass": flagged(1) / student < GATE_SHARE}
    checks["pages_over_margin"] = {"value": summary.get("pages_over_margin", 0), "limit": 0, "pass": summary.get("pages_over_margin", 0) == 0}
    if 3 in counted:
        checks["kind3_flagged_share_of_pages"] = kind3_check(summary, stamps)
    if stage == "E":
        checks["misses_flagged"] = {"value": flagged(2) + flagged(4), "limit": 0, "pass": flagged(2) + flagged(4) == 0}
    share = sum(flagged(n) for n in counted if n in (1, 2, 4)) / fields
    checks["flagged_share_of_fields"] = {"value": round(share, 5), "limit": GATE_SHARE, "pass": share < GATE_SHARE}
    if previous is not None:
        prev = sum((previous["kinds"].get(str(n)) or {}).get("flagged", 0) for n in counted if n in (1, 2, 4)) / (previous["fields"]["union_of_both_sides"] or 1)
        checks["not_worse_than_last_round"] = {"value": round(share, 5), "limit": round(prev, 5), "pass": share <= prev}
    return {"stage": stage, "kinds_counted": counted, "checks": checks, "pass": all(c["pass"] for c in checks.values())}


def group_summary(summary, groups):
    """The counts a gate reads, over some of the report's page groups
    (`trained`, `held_out_constituency`, `not_trained`): the gate on the
    pages a round did not train on."""
    out = {"kinds": {}, "fields": {"union_of_both_sides": 0, "student": 0}, "pages": {"published": 0}, "pages_over_margin": 0}
    sr = summary.get("stamp_rule")
    if sr:
        out["stamp_rule"] = {"placed_by_stage_finder": sum((sr["by_group"].get(n) or {}).get("placed_by_stage_finder", 0) for n in groups)}
    for name in groups:
        g = (summary.get("by_group") or {}).get(name)
        if not g:
            continue
        out["pages"]["published"] += g["pages"]
        out["pages_over_margin"] += g.get("pages_over_margin", 0)
        out["fields"]["union_of_both_sides"] += g["teacher_fields"] + g["student_fields"] - g["fields_matched"]
        out["fields"]["student"] += g["student_fields"]
        for k, v in g["flagged"].items():
            out["kinds"].setdefault(k, {"flagged": 0})["flagged"] += v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.disagree", description=__doc__.split("\n\n")[0])
    ap.add_argument("--shadow")
    ap.add_argument("--dataset", action="append")
    ap.add_argument("--manifests", action="append")
    ap.add_argument("--templates")
    ap.add_argument("--models", help="the run whose M2 thresholds apply")
    ap.add_argument("--trained", help="a data list (m2_data_list.txt): its pages are marked as trained on")
    ap.add_argument("--previous", help="the previous round's summary.json: the gates' not-worse-than-last-round check")
    ap.add_argument("--held-out-county", action="append", default=[], metavar="CODE",
                    help="a county the round kept out of training: its pages are the group held_out_county")
    ap.add_argument("--stage-stamps", action="append", metavar="NAME=FILE",
                    help="`rfpii dataset stamps` of a dataset (NAME its folder's name): the stage's stamp finder, for the stamp rule")
    ap.add_argument("--stamp-rule", choices=STAMP_RULES, default=STAMP_RULE,
                    help="how a stamp M2 misses counts against D and E (default the owner's: real misses only)")
    ap.add_argument("--rescore", metavar="REPORT_DIR", help="gate an existing report again (its disagreements.jsonl and summary.json) in place of running one")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    previous = None
    if a.previous:
        with open(a.previous, encoding="utf-8") as f:
            previous = json.load(f)
    if a.rescore:
        with open(os.path.join(a.rescore, "summary.json"), encoding="utf-8") as f:
            s = json.load(f)
        report = []
        with open(os.path.join(a.rescore, "disagreements.jsonl"), encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    report.append(json.loads(l))
        os.makedirs(a.out, mode=0o700, exist_ok=True)
    else:
        if not (a.shadow and a.dataset and a.manifests and a.templates and a.models):
            ap.error("--shadow, --dataset, --manifests, --templates and --models are needed (or --rescore)")
        trained = set()
        if a.trained:
            with open(a.trained, encoding="utf-8") as f:
                for l in f:
                    parts = l.split()
                    if len(parts) == 2:
                        trained.add(parts[1])
        s, report = run(a.shadow, a.dataset, a.manifests, a.templates, a.models, a.out, trained, a.held_out_county), None
    if a.stage_stamps:
        if report is None:
            report = []
            with open(os.path.join(a.out, "disagreements.jsonl"), encoding="utf-8") as f:
                for l in f:
                    if l.strip():
                        report.append(json.loads(l))
        s["stamp_rule"] = stamp_rule(report, load_stage_stamps(a.stage_stamps))
    s["stamp_rule_applied"] = a.stamp_rule
    s["gates"] = {st: gate(s, st, previous, a.stamp_rule) for st in STAGES}
    untrained = [g for g in (s.get("by_group") or {}) if g != "trained"]
    if untrained and (a.trained or (a.rescore and "gates_untrained" in s)):
        gs = group_summary(s, untrained)
        s["gates_untrained"] = {"groups": untrained, "pages": gs["pages"]["published"], "gates": {st: gate(gs, st, None, a.stamp_rule) for st in STAGES}}
    fd = os.open(os.path.join(a.out, "summary.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1, default=_plain)
    print(json.dumps({"pages": s["pages"], "kinds": {k: {"all": v.get("all"), "flagged": v["flagged"]} for k, v in s["kinds"].items()},
                      "fields": s["fields"], "kind1_pages": s.get("kind1_pages"), "stamp_rule": s.get("stamp_rule_applied"),
                      "stage_finder_places": (s.get("stamp_rule") or {}).get("placed_by_stage_finder"),
                      "gates": {st: g["pass"] for st, g in s["gates"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
