"""The measures of §6.2 that apply to M1 and M2, for the student and for the
teacher T0, on the gold set (NEURAL.md §6.1, §6.2).

    python3 -I nn/run.py rfpii_nn.score --gold GOLD --models RUN \
        --student-synthetic GOLD_SHADOW.jsonl --teacher-synthetic T0_GOLD_DATASET --t0-manifests T0_GOLD_RUN/public \
        --student-reference SHADOW.jsonl --out SCORES.json

- **field recall by class** (signature, ID, phone), on the synthetic gold
  set, against its exact labels, at IoU 0.3 (the teacher's boxes are
  coarse: §12, milestone 1) and 0.5: the teacher on the pages it published,
  the student on the same pages and on every page. Boxes are matched one to
  one, best pairs first, as `rfpii dataset compare` does;
- **page class and turn**: on the synthetic gold set, M1's printing, turn
  and kind against the truth; the teacher's are the template it aligned and
  the turn of that alignment, and a page it held counts as right only when
  it is not a form (blank, not a form);
- **collateral**: the names and results regions of the synthetic gold set
  that a mask would touch (a quarter of their area): the teacher's blacked
  blocks, and the student's field boxes (what stage B would add);
- **agreement with the teacher** on the reference set: the student's field
  boxes against the teacher's labels (recall and precision at IoU 0.3), M1
  against the template and turn the teacher aligned.

Scores are aggregates; no page is named in them.
"""

import argparse
import base64
import json
import os
import sys

import numpy as np

from . import gold as gold_mod
from . import models
from .cache import teacher_turn
from .dataset import Dataset

FIELDS = ("signature", "id_number", "phone_number")


def greedy(truth, pred, bar):
    if not truth or not pred:
        return 0
    iou = models.box_iou(truth, pred)
    pairs = sorted(((iou[i, j], i, j) for i in range(len(truth)) for j in range(len(pred)) if iou[i, j] >= bar), reverse=True)
    ut, up, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in ut and j not in up:
            ut.add(i)
            up.add(j)
            n += 1
    return n


def tally(pairs, classes, bars=(0.3, 0.5)):
    """pairs: (truth labels, predicted boxes [{class, box}], complete classes or None)."""
    out = {}
    for c in classes:
        t_n = p_n = 0
        m = {b: 0 for b in bars}
        for tl, pb, complete in pairs:
            t = [b["box"] for b in tl.get("boxes", []) if b.get("class") == c and not b.get("empty")]
            p = [b["box"] for b in pb if b["class"] == c]
            if not t and not p:
                continue
            if not p and complete is not None and c not in complete:
                continue
            t_n += len(t)
            p_n += len(p)
            for bar in bars:
                m[bar] += greedy(t, p, bar)
        out[c] = {"truth": t_n, "predicted": p_n}
        for bar in bars:
            out[c]["recall@%.1f" % bar] = round(m[bar] / t_n, 4) if t_n else None
            out[c]["precision@%.1f" % bar] = round(m[bar] / p_n, 4) if p_n else None
    return out


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def student_boxes(line, thresholds):
    th = dict(zip(models.CLASSES, thresholds))
    return [b for b in line["m2"] if b["score"] >= th[b["class"]]]


def teacher_answer(labels):
    """The teacher's page class and turn: (printing or None if held, turn)."""
    if labels["page"].get("held"):
        return None, None
    return labels["page"].get("template"), teacher_turn(labels)


def unpack(blocks):
    rows, cols = int(blocks["rows"]), int(blocks["cols"])
    raw = np.frombuffer(base64.b64decode(blocks.get("bits", "")), np.uint8)
    bits = np.unpackbits(raw)[: rows * cols] if raw.size else np.zeros(rows * cols, np.uint8)
    if bits.size < rows * cols:
        bits = np.pad(bits, (0, rows * cols - bits.size))
    return bits.reshape(rows, cols).astype(bool)


def touched_by_blocks(box, grid, share=0.25):
    x0, y0, x1, y1 = box
    c0, c1 = int(max(0, x0 // 8)), int(min(grid.shape[1], -(-x1 // 8)))
    r0, r1 = int(max(0, y0 // 8)), int(min(grid.shape[0], -(-y1 // 8)))
    if c1 <= c0 or r1 <= r0:
        return False
    return float(grid[r0:r1, c0:c1].mean()) >= share


def touched_by_boxes(box, boxes, share=0.25):
    a = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    for b in boxes:
        ix = max(0, min(box[2], b[2]) - max(box[0], b[0]))
        iy = max(0, min(box[3], b[3]) - max(box[1], b[1]))
        if ix * iy / a >= share:
            return True
    return False


def manifests_by_source(dirs):
    from .disagree import manifests_by_source as m
    return m(dirs)


def synthetic_scores(gold_ds, student_lines, teacher_ds, t0_manifests, thresholds):
    truth = {e["image_sha256"]: e for e in gold_ds.index}
    st = {l["image_sha256"]: l for l in student_lines}
    te = {e["image_sha256"]: e for e in teacher_ds.index} if teacher_ds else {}
    mans = manifests_by_source(t0_manifests) if t0_manifests else {}
    pairs_t0, pairs_s_pub, pairs_s_all = [], [], []
    m1 = {"student": {"printing": [0, 0], "turn": [0, 0], "kind": [0, 0], "class_and_turn": [0, 0]},
          "teacher": {"class_and_turn": [0, 0], "published": [0, 0]}}
    coll = {"names": 0, "results_regions": 0, "pages": 0,
            "teacher_names_touched": 0, "teacher_regions_touched": 0, "student_names_touched": 0, "student_regions_touched": 0,
            "student_names_touched_published": 0, "student_regions_touched_published": 0, "names_published": 0, "regions_published": 0}
    for sha, e in sorted(truth.items()):
        tl = gold_ds.labels(e)
        page = tl["page"]
        s = st.get(sha)
        if s is None:
            continue
        sb = student_boxes(s, thresholds)
        pairs_s_all.append((tl, sb, None))
        # M1
        tk, tt, tp = page.get("kind"), int(page.get("turn") or 0) % 360, page.get("template")
        want_printing = tp if tp in models.PRINTINGS else ("none" if tk in ("blank", "not_form") else None)
        a = s["m1"]
        for k, ok in (("printing", a["printing"] == want_printing if want_printing else None), ("turn", a["turn"] == tt),
                      ("kind", a["kind"] == tk if tk in models.KINDS else None)):
            if ok is not None:
                m1["student"][k][0] += int(ok)
                m1["student"][k][1] += 1
        sct = (a["printing"] == want_printing and (a["turn"] == tt or tk != "form")) if want_printing else None
        if sct is not None:
            m1["student"]["class_and_turn"][0] += int(sct)
            m1["student"]["class_and_turn"][1] += 1
        # the teacher
        t_e = te.get(sha)
        published = False
        grid = None
        if t_e is not None:
            tlab = teacher_ds.labels(t_e)
            printing, turn = teacher_answer(tlab)
            published = printing is not None
            if published:
                pairs_t0.append((tl, [{"class": b["class"], "box": b["box"]} for b in tlab["boxes"] if not b.get("empty")], tlab.get("exhaustive")))
                pairs_s_pub.append((tl, sb, None))
                src = tlab["page"]["source"]
                mp = mans.get((src.get("sha256"), int(src.get("page") or 1)))
                if mp and mp.get("blocks"):
                    grid = unpack(mp["blocks"])
            if want_printing:
                if published:
                    ok = printing == tp and (turn == tt or tk != "form")
                else:
                    ok = tk in ("blank", "not_form")
                m1["teacher"]["class_and_turn"][0] += int(ok)
                m1["teacher"]["class_and_turn"][1] += 1
            m1["teacher"]["published"][0] += int(published)
            m1["teacher"]["published"][1] += 1
        # collateral
        coll["pages"] += 1
        fields = [b["box"] for b in sb if b["class"] in FIELDS]
        for b in tl.get("boxes", []):
            if b.get("class") == "name" and not b.get("empty"):
                key = "names"
            elif b.get("class") == "results_region":
                key = "results_regions"
            else:
                continue
            short = "names" if key == "names" else "regions"
            coll[key] += 1
            hit_s = touched_by_boxes(b["box"], fields)
            coll["student_%s_touched" % short] += int(hit_s)
            if published:
                coll["%s_published" % short] += 1
                coll["student_%s_touched_published" % short] += int(hit_s)
                if grid is not None:
                    coll["teacher_%s_touched" % short] += int(touched_by_blocks(b["box"], grid))
    acc = lambda v: {"right": v[0], "of": v[1], "accuracy": round(v[0] / v[1], 4) if v[1] else None}
    return {
        "pages": len(pairs_s_all), "teacher_published": len(pairs_t0),
        "fields_teacher_on_its_published_pages": tally(pairs_t0, FIELDS),
        "fields_student_on_the_same_pages": tally(pairs_s_pub, FIELDS),
        "fields_student_on_every_page": tally(pairs_s_all, FIELDS),
        "other_classes_teacher": tally(pairs_t0, ("stamp", "results_region", "agents_table", "declaration", "comments")),
        "other_classes_student_same_pages": tally(pairs_s_pub, ("name", "stamp", "results_region", "agents_table", "declaration", "comments")),
        "page_class_and_turn": {"student": {k: acc(v) for k, v in m1["student"].items()},
                                "teacher": {k: acc(v) for k, v in m1["teacher"].items()}},
        "collateral": coll,
        # the real corpus is Form 34A: the same, on the synthetic gold set's Form 34A pages
        "form34a": {"pages": len(only34a(pairs_s_all)), "teacher_published": len(only34a(pairs_t0)),
                    "fields_teacher_on_its_published_pages": tally(only34a(pairs_t0), FIELDS),
                    "fields_student_on_the_same_pages": tally(only34a(pairs_s_pub), FIELDS),
                    "fields_student_on_every_page": tally(only34a(pairs_s_all), FIELDS)},
    }


def only34a(pairs):
    return [p for p in pairs if p[0]["page"].get("template") == "form34a_2022"]


def reference_scores(gold, student_lines, thresholds):
    plan = gold_mod.load_plan(gold)
    want = {p["image_sha256"]: p for p in plan["reference"]["pages"]}
    st = {l["image_sha256"]: l for l in student_lines}
    dss = {}
    pairs, held_pairs = [], 0
    m1 = {"printing": [0, 0], "turn": [0, 0]}
    missing = 0
    for sha, p in sorted(want.items()):
        ds = dss.get(p["dataset"])
        if ds is None:
            ds = dss[p["dataset"]] = Dataset(p["dataset"])
        e = ds.by_id.get(p["id"])
        s = st.get(sha)
        if e is None or s is None:
            missing += 1
            continue
        tl = ds.labels(e)
        if tl["page"].get("held"):
            held_pairs += 1
            continue
        sb = [b for b in student_boxes(s, thresholds) if b["class"] != "name"]
        pairs.append((tl, sb, tl.get("exhaustive")))
        printing, turn = teacher_answer(tl)
        if printing in models.PRINTINGS:
            m1["printing"][0] += int(s["m1"]["printing"] == printing)
            m1["printing"][1] += 1
        m1["turn"][0] += int(s["m1"]["turn"] == turn)
        m1["turn"][1] += 1
    acc = lambda v: {"right": v[0], "of": v[1], "accuracy": round(v[0] / v[1], 4) if v[1] else None}
    return {"pages_planned": len(want), "pages_scored": len(pairs), "held_by_teacher": held_pairs, "missing": missing,
            "fields_student_vs_teacher": tally(pairs, FIELDS),
            "other_classes_student_vs_teacher": tally(pairs, ("stamp", "results_region", "agents_table", "declaration", "comments")),
            "m1_vs_teacher": {k: acc(v) for k, v in m1.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.score", description=__doc__.split("\n\n")[0])
    ap.add_argument("--gold", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--student-synthetic", required=True, help="the shadow file of the synthetic gold set")
    ap.add_argument("--teacher-synthetic", help="T0's teacher dataset of the synthetic gold set")
    ap.add_argument("--t0-manifests", action="append", default=[])
    ap.add_argument("--student-reference", action="append", default=[], help="shadow files holding the reference pages")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run = json.load(open(os.path.join(a.models, "run.json"), encoding="utf-8"))
    th = run["m2"]["thresholds"]
    plan = gold_mod.load_plan(a.gold)
    gds = Dataset(os.path.join(a.gold, plan["synthetic"]["dataset"]))
    tds = Dataset(a.teacher_synthetic) if a.teacher_synthetic else None
    out = {"gold_plan_version": plan["version"], "thresholds": dict(zip(models.CLASSES, th)),
           "synthetic": synthetic_scores(gds, read_jsonl(a.student_synthetic), tds, a.t0_manifests, th)}
    if a.student_reference:
        lines = []
        for p in a.student_reference:
            lines += read_jsonl(p)
        out["reference"] = reference_scores(a.gold, lines, th)
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
