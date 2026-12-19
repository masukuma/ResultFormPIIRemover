"""Stage D's and stage E's gates (NEURAL.md §7; the owner's decision of 19
December 2026: degraded-copy tests in place of a person's check), scored
from `rfpii redact --nn-stage-d` or `--nn-stage-e` runs (the stage is read
from each page's manifest). Prints and writes JSON counts only (no page,
station or id); `promote --stage-d` and `--stage-e` read the three outputs.

    python3 -I nn/run.py rfpii_nn.stage_d [--pages-needed N] [--stamp-rule R] degraded OUT.json DS:RUN [DS:RUN ...]
        degraded copies of held-out published pages (`rfpii dataset
        degrade`), read as held pages: every block the teacher blacked
        (moved with the page) black on what stage D publishes, no page
        missed, no results region touched, on >= 600 published pages
        (stage D) or >= 5,000 (stage E: `--pages-needed 5000`); the stamps
        the stage leaves unplaced on what it publishes, counted by the
        stamp rule (`--stamp-rule real_misses|all`, the owner's decision
        of 19 December 2026: a stamp neither M2 nor the stage's stamp
        finder places); at stage E, the networks alone (before the
        templates' blocks are added) and the flagged misses by kind
    python3 -I nn/run.py rfpii_nn.stage_d synthetic OUT.json DS:RUN [DS:RUN ...]
        synthetic held-like pages (`dataset synth --profile held`): field
        recall (no field's writing left showing, as the review's planted
        leaks count it) on every page stage D publishes
    python3 -I nn/run.py rfpii_nn.stage_d plant OUT.json MODELS KIND:DS:RUN [...]
        leaks planted on stage D's own published pages (a field it masked
        undone or cut back where writing then shows; KIND degraded or
        synthetic), each looked for by the local reviewer (M1, M2, R1 of
        MODELS): all found, >= 199
    python3 -I nn/run.py rfpii_nn.stage_d [--pages-needed N] [--stamp-rule R] merge OUT.json WHAT PART.json [...]
        the outputs of one test (WHAT: degraded, synthetic or plant) over
        several runs as one, e.g. stage E's batches, each scored before its
        pages and outputs are deleted: counts added, shares and gate again
"""
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

from . import disagree, pre, review

FIELDS = ("signature", "id_number", "phone_number")
KINDS = [  # a held page's reason, at stage D or E ("stage D: ..." or "stage E: ...")
    ("the page is not the size", "size_mismatch"),
    ("M1 reads the page as", "m1_not_a_form"),
    ("M1 names no printing", "no_template_for_printing"),
    ("M2 places no results region", "no_results_region"),
    ("M2 places no field", "no_fields"),
    ("a mask would touch a protected results region", "would_touch_results_region"),
    (": leak check", "leak_check"),
    ("networks don't (flagged misses", "templates_blocks_missed_held"),
    ("would be left visible", "templates_blocks_left_visible"),
    ("still finds PII after", "review_unresolved"),
    ("self-check failed", "self_check"),
    ("which is always reviewed", "no_review"),
    ("(expected exactly", "document_structure"),
]
LOOKS = ("photo", "turn", "fold", "blur", "faint")
PAGES_NEEDED = 600  # degraded copies stage D publishes, from constituencies no round trained on
PAGES_NEEDED_E = 5000  # stage E's (NEURAL.md §7: at least 5,000 held-out real pages)
PLANTED_NEEDED = 199  # as stages B and C (`promote.PLANTED_NEEDED`)
STAMP_SHARE = disagree.GATE_SHARE  # §6.3: kind 3 (stamps the stage misses) under 0.5% of pages


def stage_of(mp):
    """The stage that read a published page, its networks' read and (at
    E) the templates' check: ("D" | "E" | None, read, check)."""
    for st, key in (("E", "nn_stage_e"), ("D", "nn_stage_d")):
        r = mp.get(key)
        if r:
            return st, r.get("read") or {}, r.get("check") or {}
    return None, {}, {}


def stamps_placed(mp, read, box):
    """Does the stage place a teacher stamp (`box`) on the page it publishes
    (IoU 0.3, as `disagree.match`)? (by M2, by M2 or the stage's stamp
    finder: every stamp the manifest protects)."""
    sq = lambda c: [c[0] - c[2], c[1] - c[2], c[0] + c[2], c[1] + c[2]]
    by_m2 = any(iou(b, box) >= disagree.MATCH for b in read.get("stamps") or [])
    circles = [p["circle"] for p in mp.get("protected") or [] if p.get("circle")]
    return by_m2, by_m2 or any(iou(sq(c), box) >= disagree.MATCH for c in circles)


def kinds_of(reason):
    out = [k for s, k in KINDS if s in (reason or "")]
    return out or ["other"]


def results(run):
    """Each input's outcome in a run, by its file name less extension:
    ("published", manifest) or ("held", report line)."""
    out = {}
    for root, _, files in os.walk(os.path.join(run, "public")):
        for f in files:
            if f.endswith(".manifest.json"):
                with open(os.path.join(root, f), encoding="utf-8") as fh:
                    m = json.load(fh)
                out[os.path.splitext(os.path.basename(m["source"]["path"]))[0]] = ("published", m)
    rp = os.path.join(run, "review", "report.jsonl")
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("ok") is not True:
                        out.setdefault(os.path.splitext(os.path.basename(r["file"]))[0], ("held", r))
    return out


def entries(ds):
    with open(os.path.join(ds, "index.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def share(mask, rows, cols):
    """Each 8 x 8 block's share of `mask` (bool, h x w)."""
    m = np.zeros((rows * 8, cols * 8), np.float32)
    h, w = min(rows * 8, mask.shape[0]), min(cols * 8, mask.shape[1])
    m[:h, :w] = mask[:h, :w]
    return m.reshape(rows, 8, cols, 8).mean(axis=(1, 3))


def raster(shape, polys=(), circles=()):
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p, np.float64)).astype(np.int32)], 1)
    for c in circles:
        cv2.circle(m, (int(round(c[0])), int(round(c[1]))), int(round(c[2])), 1, -1)
    return m > 0


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0.0


def box_poly(b):
    return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]


def blocks_in(b, rows, cols):
    c0, c1 = review.block_span(b[0], b[2], cols)
    r0, r1 = review.block_span(b[1], b[3], rows)
    return r0, r1, c0, c1


def dilate(g):
    return cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def held_tally(res, r):
    res["held"] += 1
    pages = r.get("pages") or []
    reason = (pages[0].get("reason") if pages and not pages[0].get("ok") else "") or r.get("reason") or ""
    for k in kinds_of(reason):
        res["held_by"][k] = res["held_by"].get(k, 0) + 1


def looks_of(e):
    return [k for k in LOOKS if (e.get(k) if k != "turn" else e.get("turn"))]


# --- degraded copies ------------------------------------------------------------------------------

def degraded(out_path, pairs, pages_needed=PAGES_NEEDED, stamp_rule=disagree.STAMP_RULE):
    if stamp_rule not in disagree.STAMP_RULES:
        raise ValueError("stamp rule %r" % stamp_rule)
    res = {"pages": 0, "published": 0, "held": 0, "held_by": {}, "not_run": 0, "stages": {},
           "teacher_blocks": 0, "covered": 0, "uncovered": 0, "uncovered_next_to_stage_d_black": 0, "uncovered_away": 0,
           "uncovered_in_stage_d_stamps": 0, "pages_all_covered": 0, "pages_missed": 0, "pages_without_teacher_blocks": 0,
           "teacher_fields": 0, "fields_covered": 0, "fields_partly_covered": 0, "fields_missed_whole": 0, "fields_missed_by_class": {},
           "stage_d_blocks": 0, "stage_d_blocks_outside_teacher": 0,
           "results_region_pages_touched": 0, "results_region_blocks_touched": 0, "teacher_results_region_blocks_touched": 0,
           "by_look": {k: {"pages": 0, "published": 0, "missed": 0} for k in LOOKS},
           "stamps": {"teacher_stamps": 0, "placed_by_m2": 0, "placed_by_the_stage": 0, "missed_by_m2": 0, "real_misses": 0,
                      "pages_missed_by_m2": 0, "pages_with_real_misses": 0},
           "stage_e": {"pages_templates_read": 0, "pages_networks_alone": 0, "networks_teacher_blocks": 0, "networks_covered": 0,
                       "networks_pages_missed": 0, "pages_with_flagged_misses": 0, "kind2": {"regions": 0, "blocks": 0},
                       "kind4": {"regions": 0, "blocks": 0}, "numbers_hidden_as_the_templates_hid": 0}}
    for pair in pairs:
        ds, run = pair.split(":")
        got = results(run)
        for e in entries(ds):
            res["pages"] += 1
            looks = looks_of(e)
            for k in looks:
                res["by_look"][k]["pages"] += 1
            o = got.get(e["id"])
            if o is None:
                res["not_run"] += 1
                continue
            if o[0] == "held":
                held_tally(res, o[1])
                continue
            m = o[1]
            res["published"] += 1
            for k in looks:
                res["by_look"][k]["published"] += 1
            mp = m["pages"][0]
            stage, read, check = stage_of(mp)
            res["stages"][str(stage)] = res["stages"].get(str(stage), 0) + 1
            sb = disagree.unpack(mp["blocks"])
            rows, cols = sb.shape
            mask = cv2.imread(os.path.join(ds, e["mask"]), cv2.IMREAD_UNCHANGED)
            t = (mask & 8) > 0
            tb = share(t, rows, cols) >= 0.5
            tany = share(t, rows, cols) > 0
            with open(os.path.join(ds, e["labels"]), encoding="utf-8") as f:
                lab = json.load(f)
            # the stamps the stage places on the page it publishes
            ts = [b["box"] for b in lab.get("boxes", []) if b.get("class") == "stamp"]
            pm, pr = 0, 0
            for b in ts:
                by_m2, by_stage = stamps_placed(mp, read, b)
                res["stamps"]["teacher_stamps"] += 1
                res["stamps"]["placed_by_m2"] += 1 if by_m2 else 0
                res["stamps"]["placed_by_the_stage"] += 1 if by_stage else 0
                pm += 0 if by_m2 else 1
                pr += 0 if by_stage else 1
            res["stamps"]["missed_by_m2"] += pm
            res["stamps"]["real_misses"] += pr
            res["stamps"]["pages_missed_by_m2"] += 1 if pm else 0
            res["stamps"]["pages_with_real_misses"] += 1 if pr else 0
            if stage == "E":
                se = res["stage_e"]
                tread = (check.get("templates") or {}).get("ok") is True
                se["pages_templates_read" if tread else "pages_networks_alone"] += 1
                own = disagree.unpack(check["networks_grid"]) if check.get("networks_grid") else (None if tread else sb)
                if own is not None and own.shape == tb.shape:
                    se["networks_teacher_blocks"] += int(tb.sum())
                    se["networks_covered"] += int((tb & own).sum())
                    se["networks_pages_missed"] += 1 if (tb & ~own).any() else 0
                se["pages_with_flagged_misses"] += 1 if check.get("missed_blocks") else 0
                for k in ("kind2", "kind4"):
                    for q in ("regions", "blocks"):
                        se[k][q] += int((check.get(k) or {}).get(q, 0))
                se["numbers_hidden_as_the_templates_hid"] += int(check.get("numbers_hidden_as_the_templates_hid") or 0)
            unc = tb & ~sb
            near = dilate(sb)
            stamps = [p["circle"] for p in mp.get("protected") or [] if p.get("circle")]
            st = share(raster(t.shape, circles=stamps), rows, cols) >= 0.5 if stamps else np.zeros_like(sb)
            res["teacher_blocks"] += int(tb.sum())
            res["pages_without_teacher_blocks"] += 0 if tb.any() else 1
            res["covered"] += int((tb & sb).sum())
            res["uncovered"] += int(unc.sum())
            res["uncovered_next_to_stage_d_black"] += int((unc & near).sum())
            res["uncovered_away"] += int((unc & ~near).sum())
            res["uncovered_in_stage_d_stamps"] += int((unc & st).sum())
            res["stage_d_blocks"] += int(sb.sum())
            res["stage_d_blocks_outside_teacher"] += int((sb & ~tany).sum())
            if unc.any():
                res["pages_missed"] += 1
                for k in looks:
                    res["by_look"][k]["missed"] += 1
            else:
                res["pages_all_covered"] += 1
            for b in lab.get("boxes", []):
                if b.get("class") not in FIELDS or b.get("mode") == "empty":
                    continue
                r0, r1, c0, c1 = blocks_in(b["box"], rows, cols)
                ft = tb[r0:r1, c0:c1]
                if not ft.any():
                    continue
                res["teacher_fields"] += 1
                fu = unc[r0:r1, c0:c1]
                if not fu.any():
                    res["fields_covered"] += 1
                elif not (ft & sb[r0:r1, c0:c1]).any():
                    res["fields_missed_whole"] += 1
                    res["fields_missed_by_class"][b["class"]] = res["fields_missed_by_class"].get(b["class"], 0) + 1
                else:
                    res["fields_partly_covered"] += 1
            regions = [b.get("polygon") or box_poly(b["box"]) for b in lab.get("boxes", []) if b.get("class") == "results_region"]
            if regions:
                rb = share(raster(t.shape, polys=regions), rows, cols) >= 0.5
                touched = int((sb & rb).sum())
                res["results_region_blocks_touched"] += touched
                res["results_region_pages_touched"] += 1 if touched else 0
                res["teacher_results_region_blocks_touched"] += int((tb & rb).sum())
    return degraded_finish(res, pages_needed, stamp_rule)


def degraded_finish(res, pages_needed, stamp_rule):
    """The shares and the gate of a degraded-copy count (one run's, or the
    sum of several: `merge`)."""
    res["block_recall"] = round(res["covered"] / res["teacher_blocks"], 6) if res["teacher_blocks"] else None
    res["field_recall"] = round(res["fields_covered"] / res["teacher_fields"], 6) if res["teacher_fields"] else None
    se = res.get("stage_e")
    if se is not None:
        se["networks_block_recall"] = round(se["networks_covered"] / se["networks_teacher_blocks"], 6) if se["networks_teacher_blocks"] else None
        if not res["stages"].get("E"):
            del res["stage_e"]
    st = res["stamps"]
    counted = st["pages_with_real_misses"] if stamp_rule == "real_misses" else st["pages_missed_by_m2"]
    pub = res["published"] or 1
    st["rule"] = stamp_rule
    st["pages_counted"] = counted
    st["share_of_pages"] = round(counted / pub, 5)
    res["gate"] = {"pages_needed": pages_needed, "published": res["published"], "block_recall_1": res["teacher_blocks"] > 0 and res["covered"] == res["teacher_blocks"],
                   "no_page_missed": res["pages_missed"] == 0, "no_results_region_touched": res["results_region_pages_touched"] == 0,
                   "stamps_missed_under_limit": counted / pub < STAMP_SHARE, "stamp_rule": stamp_rule}
    res["gate"]["passes"] = bool(res["published"] >= pages_needed and res["gate"]["block_recall_1"] and res["gate"]["no_page_missed"]
                                 and res["gate"]["no_results_region_touched"] and res["gate"]["stamps_missed_under_limit"])
    return res


# --- synthetic held-like pages --------------------------------------------------------------------

def synthetic(out_path, pairs):
    res = {"pages": 0, "published": 0, "held": 0, "held_by": {}, "not_run": 0, "fields": 0, "fields_recalled": 0,
           "fields_left_showing_by_class": {}, "fields_showing_only_on_kept_stamps": 0, "fields_detected": 0, "pen_px": 0, "pen_px_covered": 0,
           "results_region_pages_touched": 0, "results_region_blocks_touched": 0}
    for pair in pairs:
        ds, run = pair.split(":")
        got = results(run)
        for e in entries(ds):
            res["pages"] += 1
            o = got.get(e["id"])
            if o is None:
                res["not_run"] += 1
                continue
            if o[0] == "held":
                held_tally(res, o[1])
                continue
            m = o[1]
            res["published"] += 1
            sb = disagree.unpack(m["pages"][0]["blocks"])
            rows, cols = sb.shape
            mask = cv2.imread(os.path.join(ds, e["mask"]), cv2.IMREAD_UNCHANGED)
            pen = (mask & 2) > 0
            with open(os.path.join(ds, e["labels"]), encoding="utf-8") as f:
                lab = json.load(f)
            g = np.kron(sb, np.ones((8, 8), bool))[: pen.shape[0], : pen.shape[1]]
            circles = [p["circle"] for p in m["pages"][0].get("protected") or [] if p.get("circle")]
            on_stamps = raster(pen.shape, circles=circles) > 0 if circles else np.zeros_like(pen)
            placed = [f for f in (stage_of(m["pages"][0])[1].get("fields") or [])]
            for b in lab.get("boxes", []):
                if b.get("class") not in FIELDS:
                    continue
                x0, y0, x1, y1 = (int(round(v)) for v in b["box"])
                x0, y0 = max(0, x0), max(0, y0)
                sub = pen[y0:max(y0, y1), x0:max(x0, x1)]
                if int(sub.sum()) < 30:
                    continue  # no writing in the field
                res["fields"] += 1
                res["pen_px"] += int(sub.sum())
                res["pen_px_covered"] += int((sub & g[y0:max(y0, y1), x0:max(x0, x1)]).sum())
                # M2's detection as section 6.2 counts it: a box of the class at IoU 0.3
                res["fields_detected"] += 1 if any(f["class"] == b["class"] and iou(f["box"], b["box"]) >= 0.3 for f in placed) else 0
                px, glyphs = review.writing(pen.astype(np.uint8) > 0, sb, b["box"])
                if review.shows(b["class"], px, glyphs, b["box"]):
                    res["fields_left_showing_by_class"][b["class"]] = res["fields_left_showing_by_class"].get(b["class"], 0) + 1
                    # writing that shows only where the stamp rule keeps a stamp clear
                    px2, glyphs2 = review.writing((pen & ~on_stamps).astype(np.uint8) > 0, sb, b["box"])
                    res["fields_showing_only_on_kept_stamps"] += 0 if review.shows(b["class"], px2, glyphs2, b["box"]) else 1
                else:
                    res["fields_recalled"] += 1
            regions = [b.get("polygon") or box_poly(b["box"]) for b in lab.get("boxes", []) if b.get("class") == "results_region"]
            if regions:
                rb = share(raster(pen.shape, polys=regions), rows, cols) >= 0.5
                touched = int((sb & rb).sum())
                res["results_region_blocks_touched"] += touched
                res["results_region_pages_touched"] += 1 if touched else 0
    return synthetic_finish(res)


def synthetic_finish(res):
    res["field_recall"] = round(res["fields_recalled"] / res["fields"], 6) if res["fields"] else None
    res["field_recall_stamps_kept"] = (round((res["fields_recalled"] + res["fields_showing_only_on_kept_stamps"]) / res["fields"], 6)
                                       if res["fields"] else None)
    res["detection_recall"] = round(res["fields_detected"] / res["fields"], 6) if res["fields"] else None
    res["pen_px_share_covered"] = round(res["pen_px_covered"] / res["pen_px"], 6) if res["pen_px"] else None
    res["gate"] = {"field_recall_1": res["fields"] > 0 and res["fields_recalled"] == res["fields"]}
    res["gate"]["passes"] = res["gate"]["field_recall_1"] and res["results_region_pages_touched"] == 0
    return res


# --- planted leaks on stage D's output ------------------------------------------------------------

def plant(out_path, models, triples):
    review.PLANT_P = 1.0  # every page gets one to three
    rv = review.Reviewer(models, models)
    res = {"pages": 0, "pages_planted": 0, "leaks": 0, "found": 0, "found_by_find_step": 0, "by_kind": {}, "by_class": {}, "by_how": {},
           "clean_pages": 0, "clean_pages_with_finds": 0, "clean_finds": 0, "seconds": 0.0}
    t0 = time.time()

    def tally(key, sub, hit):
        d = res[key].setdefault(sub, {"leaks": 0, "found": 0})
        d["leaks"] += 1
        d["found"] += 1 if hit else 0

    for tr in triples:
        kind, ds, run = tr.split(":")
        got = results(run)
        for e in entries(ds):
            o = got.get(e["id"])
            if o is None or o[0] != "published":
                continue
            mp = o[1]["pages"][0]
            rec = stage_of(mp)[1]
            if not rec:
                continue
            res["pages"] += 1
            sb = disagree.unpack(mp["blocks"])
            rgb = pre.read(os.path.join(ds, e["image"]))
            mask = cv2.imread(os.path.join(ds, e["mask"]), cv2.IMREAD_UNCHANGED)
            if kind == "synthetic":
                ink = (mask & 2) > 0
            else:
                # what the teacher hid: dark ink under its (moved) masks
                ink = disagree.dark_ink(rgb) & ((mask & 8) > 0)
            # the fields stage D masked (at least a third of the box black)
            fields = []
            rows, cols = sb.shape
            for f in rec.get("fields") or []:
                b = f.get("extent") or f["box"]
                r0, r1, c0, c1 = blocks_in(b, rows, cols)
                if r1 > r0 and c1 > c0 and sb[r0:r1, c0:c1].mean() >= 0.3:
                    fields.append({"class": f["class"], "box": b})
            # the page as published: every find is a false find
            _, out = rv.review(review.blacked(rgb, sb))
            kept = [x for x in out if x["kept"]]
            res["clean_pages"] += 1
            res["clean_finds"] += len(kept)
            res["clean_pages_with_finds"] += 1 if kept else 0
            prng = np.random.default_rng(int(hashlib.sha256(("plant-d:" + e["id"]).encode()).hexdigest()[:16], 16))
            grid, planted = review.plant(sb, ink, fields, prng)
            if not planted:
                continue
            res["pages_planted"] += 1
            _, out = rv.review(review.blacked(rgb, grid))
            finds = [x["box"] for x in out if x["kept"]]
            boxes = [x["box"] for x in out]
            for k, how in planted:
                b = fields[k]
                hit = review.found(b["box"], finds)
                res["leaks"] += 1
                res["found"] += 1 if hit else 0
                res["found_by_find_step"] += 1 if review.found(b["box"], boxes) else 0
                tally("by_kind", kind, hit)
                tally("by_class", b["class"], hit)
                tally("by_how", how, hit)
    res["seconds"] = round(time.time() - t0, 1)
    return plant_finish(res)


def plant_finish(res):
    res["recall"] = round(res["found"] / res["leaks"], 4) if res["leaks"] else None
    res["gate"] = {"leaks_needed": PLANTED_NEEDED, "all_found": res["leaks"] > 0 and res["found"] == res["leaks"]}
    res["gate"]["passes"] = bool(res["gate"]["all_found"] and res["leaks"] >= PLANTED_NEEDED)
    return res


# --- several runs' counts as one --------------------------------------------------------------------

DERIVED = {"block_recall", "field_recall", "networks_block_recall", "rule", "pages_counted", "share_of_pages", "gate", "recall",
           "field_recall_stamps_kept", "detection_recall", "pen_px_share_covered"}


def add(a, b):
    """`b`'s counts added into `a` (nested; the shares and the gate left
    out, to be worked out again)."""
    for k, v in b.items():
        if k in DERIVED:
            continue
        if isinstance(v, dict):
            add(a.setdefault(k, {}), v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            a[k] = round(a.get(k, 0) + v, 1) if isinstance(v, float) else a.get(k, 0) + v
    return a


def merge(what, parts, pages_needed=PAGES_NEEDED, stamp_rule=disagree.STAMP_RULE):
    """The counts of several outputs of one test (`degraded`, `synthetic`
    or `plant`, e.g. a stage's batches, each scored and its pages then
    deleted) as one, its shares and gate worked out again (a degraded
    part keeps both stamp counts, so the merge may apply either rule)."""
    res = {}
    for p in parts:
        with open(p, encoding="utf-8") as f:
            part = json.load(f)
        add(res, part)
    res["parts"] = len(parts)
    if what == "degraded":
        res.setdefault("stages", {})
        return degraded_finish(res, pages_needed, stamp_rule)
    if what == "synthetic":
        return synthetic_finish(res)
    if what == "plant":
        return plant_finish(res)
    raise ValueError(what)


def main():
    args = sys.argv[1:]
    opts = {}
    while args and args[0].startswith("--"):
        if len(args) < 2:
            sys.exit(__doc__)
        opts[args[0][2:]] = args[1]
        args = args[2:]
    if len(args) < 2 or set(opts) - {"pages-needed", "stamp-rule"}:
        sys.exit(__doc__)
    what, out = args[0], args[1]
    sys.argv = [sys.argv[0]] + args
    if what == "degraded":
        res = degraded(out, sys.argv[3:], int(opts.get("pages-needed", PAGES_NEEDED)), opts.get("stamp-rule", disagree.STAMP_RULE))
    elif what == "synthetic":
        res = synthetic(out, sys.argv[3:])
    elif what == "plant":
        res = plant(out, sys.argv[3], sys.argv[4:])
    elif what == "merge":
        res = merge(sys.argv[3], sys.argv[4:], int(opts.get("pages-needed", PAGES_NEEDED)), opts.get("stamp-rule", disagree.STAMP_RULE))
    else:
        sys.exit(__doc__)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
