"""Milestone 7, the field trial (NEURAL.md §11 item 7, §12): the readers
side by side on the same originals, each a `rfpii redact` run of them:

- P, the pipeline as the product runs it (templates only);
- E, stage E (`--nn-stage-e MODELS --nn-unpromoted`), as the setting in
  force runs it with no review: a page the networks alone read is held
  for want of one; with `--er`, those pages' outcomes in a run with the
  local review (`--vlm-audit --local-review MODELS`) in their place;
- N, the networks alone: what stage E's own read hides before the
  templates' blocks are added (`nn_stage_e.check.networks_grid`), on every
  page E publishes; measured, never published;
- T0, optionally, the fixed teacher of milestone 3.

Counts only: no page, station, constituency or county, no id or file
name, no text of a page. Real pages are read with `python3 -I`.

    python3 -I nn/run.py rfpii_nn.trial compare OUT.json --p RUN --e RUN [--er RUN] [--t0 RUN]
            [--dataset DS --templates T] [--gold] [--workers 4]
        outcomes (published, held, reasons grouped) and how they cross;
        on the pages two readers publish, the blocks each hides and how
        they agree each way; with a dataset of the pages (P's teacher
        dataset: `rfpii dataset build` of P's run with `--review`), the
        blocks one reader hides and another doesn't, by what lies under
        them (writing by M3's pen or the rules' ink, or print and paper),
        the characters of P's ID and phone fields each reader hides, the
        results regions and stamp rings each touches; with `--gold` (DS a
        synthetic gold dataset), the fields whose writing still shows on
        each reader's page, the names and results regions touched
    python3 -I nn/run.py rfpii_nn.trial review OUT.json --p RUN --e RUN [--er RUN] [--t0 RUN]
            --dataset DS --templates T --models MODELS [--workers 4]
        the local reviewer (M1, M2 and R1 of MODELS, as stage C runs it) on
        each reader's published pages: its finds by class, and on the
        pages both publish what it finds on one that the other hides;
        leaks planted on each reader's output (a field it masked undone or
        cut back where writing then shows, as `stage_d plant`) and how
        many the reviewer finds; M2's name boxes on the originals and how
        many each reader touches
    python3 -I nn/run.py rfpii_nn.trial job OUT.json JOB_OUT
        a job's report and journal counted (`live.summarise`, the pages
        the review read and why, its requests, findings, patterns)
    python3 -I nn/run.py rfpii_nn.trial merge OUT.json PART.json [...]
        several batches' counts as one, the shares worked out again
"""
import argparse
import base64
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np

from . import disagree, live, stage_d

NO_REVIEW = "which is always reviewed, and this run has no review"
FIELDS = ("signature", "id_number", "phone_number")
WRITING_PX = 4      # writing pixels in an 8 x 8 block for the block to hold writing
SLOT_SHARE = 0.5    # a character is hidden when half its box is blacked
REGION_SHARE = 0.5  # a block touches a region when half of it lies inside (stage_d.synthetic)
NAME_SHARE = 0.25   # a name is touched at a quarter of its box blacked (score.touched_by_blocks, §6.2)
FIELD_SHARE = 0.3   # a field a reader masked: at least 0.3 of its box black (stage_d.plant)
MARGIN = disagree.MARGIN


# --- outcomes ---------------------------------------------------------------------------------------

def reason_group(reason):
    """A held page's reason as a group: its first clause with every number,
    quoted word and path taken out, so no group names a page."""
    r = (reason or "").strip()
    r = re.sub(r"^page \d+:\s*", "", r)
    r = re.sub(r"\"[^\"]*\"|`[^`]*`", "_", r)
    r = re.sub(r"[^\s:;,()]*[/\\][^\s:;,()]*", "_", r)
    r = re.sub(r"\d+(\.\d+)?", "#", r)
    r = re.split(r"[:;(]", r)[0].strip()
    return r[:90] or "unknown"


def outcomes(run):
    """{(sha256, page): ("published", manifest page, run) | ("held", reason, run)}"""
    out = {}
    pub = os.path.join(run, "public")
    if os.path.isdir(pub):
        for k, p in disagree.manifests_by_source([pub]).items():
            out[k] = ("published", p, run)
    rp = os.path.join(run, "review", "report.jsonl")
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("ok") is True:
                    continue
                pages = r.get("pages") or [{}]
                for i, pg in enumerate(pages):
                    reason = (pg.get("reason") if isinstance(pg, dict) and not pg.get("ok") else None) or r.get("reason") or ""
                    out.setdefault((r.get("sha256"), i + 1), ("held", reason, run))
    return out


def final(e, er):
    """Stage E with a review: the pages E held for want of one, as the run
    with the local review decided them."""
    out = dict(e)
    for k, o in er.items():
        if k in out and out[k][0] == "held" and NO_REVIEW in out[k][1]:
            out[k] = o
    return out


def e_way(o):
    """How stage E decided a page: "templates_read" (the templates read
    it: E's blocks are at least theirs), "networks_alone", or None."""
    if o is None or o[0] != "published":
        return None
    c = ((o[1].get("nn_stage_e") or {}).get("check")) or {}
    if not c:
        return None
    return "templates_read" if (c.get("templates") or {}).get("ok") is True else "networks_alone"


def grid_of(o):
    return disagree.unpack(o[1]["blocks"]) if o is not None and o[0] == "published" and o[1].get("blocks") else None


def n_grid(o):
    if o is None or o[0] != "published":
        return None
    c = ((o[1].get("nn_stage_e") or {}).get("check")) or {}
    g = c.get("networks_grid")
    return disagree.unpack(g) if g else None


def pack(grid):
    """`disagree.unpack`'s inverse (for tests and tools)."""
    g = np.asarray(grid, bool)
    return {"rows": int(g.shape[0]), "cols": int(g.shape[1]), "bits": base64.b64encode(np.packbits(g.reshape(-1)).tobytes()).decode()}


def numbers(mp_, acc):
    """A reader's own ID and phone masks (`masks`, rule id or phone):
    fields, fields hidden whole, characters and characters hidden."""
    for z in mp_.get("masks") or []:
        rule = z.get("rule")
        if rule not in ("id", "phone"):
            continue
        a = acc.setdefault(rule, {"fields": 0, "whole": 0, "chars": 0, "chars_hidden": 0})
        a["fields"] += 1
        if z.get("mode") == "full":
            a["whole"] += 1
            continue
        for ln in z.get("lines") or []:
            a["chars"] += int(ln.get("slots") or 0)
            a["chars_hidden"] += len(ln.get("hidden") or [])


def inc(d, *path, by=1):
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = d.get(path[-1], 0) + by


def pixel_grid(grid, h, w):
    g = np.kron(grid, np.ones((8, 8), bool))
    out = np.zeros((h, w), bool)
    hh, ww = min(g.shape[0], h), min(g.shape[1], w)
    out[:hh, :ww] = g[:hh, :ww]
    return out


def block_px(mask, rows, cols):
    """Pixels of `mask` (bool, h x w) in each 8 x 8 block."""
    m = np.zeros((rows * 8, cols * 8), np.int32)
    h, w = min(rows * 8, mask.shape[0]), min(cols * 8, mask.shape[1])
    m[:h, :w] = mask[:h, :w]
    return m.reshape(rows, 8, cols, 8).sum(axis=(1, 3))


def slot_hidden(px, box, share=SLOT_SHARE):
    """Is a character's box (x0, y0, x1, y1) at least `share` blacked on a
    page whose blacked pixels are `px` (`pixel_grid`)?"""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(px.shape[1], x1), min(px.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return False
    return float(px[y0:y1, x0:x1].mean()) >= share


def region_blocks(shape, polys):
    """The blocks of a grid of `shape` at least REGION_SHARE inside `polys`."""
    rows, cols = shape
    return stage_d.share(stage_d.raster((rows * 8, cols * 8), polys=polys), rows, cols) >= REGION_SHARE


# --- compare: one page ------------------------------------------------------------------------------

_G = {}


def _readers(key):
    """The readers' outcomes on one page: {name: outcome or None}."""
    return {n: _G["runs"][n].get(key) for n in _G["runs"]}


def _dataset_entry(key):
    return (_G.get("index") or {}).get(key)


def _page_obj(o, labels, image, mask):
    """A `disagree.Page` of the page with `o`'s manifest page (its template,
    alignment, protected regions and stamps)."""
    return disagree.Page(o[1] if o and o[0] == "published" else None, labels, image, mask, _G["refs"])


def compare_page(key):
    import cv2
    cv2.setNumThreads(1)
    o = _readers(key)
    c = {"pages": 1}
    gold = _G.get("gold")
    names = [n for n in ("t0", "p", "e_run", "e") if n in _G["runs"]]
    grids = {}
    for n in names:
        x = o.get(n)
        if x is None:
            inc(c, n, "not_run")
            continue
        if x[0] == "published":
            inc(c, n, "published")
            g = grid_of(x)
            grids[n] = g
            inc(c, n, "blocks", by=int(g.sum()) if g is not None else 0)
            numbers(x[1], c.setdefault(n, {}).setdefault("numbers", {}))
            if n in ("e", "e_run"):
                w = e_way(x)
                if w:
                    inc(c, n, "published_by", w + ("_reviewed" if x[2] == _G.get("er_dir") else ""))
                    ck = ((x[1].get("nn_stage_e") or {}).get("check")) or {}
                    rd = ((x[1].get("nn_stage_e") or {}).get("read")) or {}
                    inc(c, n, "read_ms", by=float(rd.get("ms") or 0.0))
                    inc(c, n, "templates_ms", by=float((ck.get("templates") or {}).get("ms") or 0.0))
                    inc(c, n, "flagged", "pages_with_misses", by=1 if ck.get("missed_blocks") else 0)
                    inc(c, n, "flagged", "missed_blocks", by=int(ck.get("missed_blocks") or 0))
                    for kk in ("kind2", "kind4"):
                        for q in ("regions", "blocks"):
                            inc(c, n, "flagged", kk + "_" + q, by=int((ck.get(kk) or {}).get(q, 0)))
                    if w == "networks_alone":
                        inc(c, n, "flagged", "networks_alone_pages_with_misses", by=1 if ck.get("missed_blocks") else 0)
        else:
            inc(c, n, "held")
            inc(c, n, "held_by", reason_group(x[1]))
            if n in ("e", "e_run"):
                for k in stage_d.kinds_of(x[1]):
                    inc(c, n, "held_kinds", k)
    if "e" in grids:
        ng = n_grid(o["e"])
        if ng is not None:
            grids["n"] = ng
            inc(c, "n", "pages", by=1)
            inc(c, "n", "blocks", by=int(ng.sum()))
    pub = lambda n: n in grids  # noqa: E731
    for a, b in (("p", "e"), ("t0", "p"), ("t0", "e"), ("e_run", "e")):
        if a in _G["runs"] and b in _G["runs"] and o.get(a) is not None and o.get(b) is not None:
            inc(c, "cross", a + "_" + b, ("published" if pub(a) else "held") + "_" + ("published" if pub(b) else "held"))
    if o.get("p") is not None and o.get("e") is not None:
        if not pub("p") and pub("e"):
            inc(c, "p_held_e_published", "pages")
            inc(c, "p_held_e_published", "by_p_reason", reason_group(o["p"][1]))
            inc(c, "p_held_e_published", "by_e_way", (e_way(o["e"]) or "other") + ("_reviewed" if o["e"][2] == _G.get("er_dir") else ""))
        if pub("p") and not pub("e"):
            inc(c, "e_held_p_published", "pages")
            inc(c, "e_held_p_published", "by_e_reason", reason_group(o["e"][1]))
    # what lies under the blocks, the characters, regions and rings (needs the page)
    ent = _dataset_entry(key)
    page, labels, m3pen, pen_rules = None, None, None, None
    if ent is not None:
        ds = _G["dataset"]
        with open(os.path.join(ds, ent["labels"]), encoding="utf-8") as f:
            labels = json.load(f)
        mask_path = os.path.join(ds, ent["mask"]) if ent.get("mask") else None
        image = os.path.join(ds, ent["image"])
        ref = o.get("p") if pub("p") else (o.get("e") if pub("e") else None)
        page = _page_obj(ref, labels, image, None if gold else mask_path)
        if gold:
            m = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            pen_rules = (m & 2) > 0
        else:
            pen_rules = page.pen(visible=False)
        if pub("e"):
            m3 = ((o["e"][1].get("nn_stage_e") or {}).get("m3_mask")) or {}
            if m3.get("file"):
                mpth = os.path.join(o["e"][2], "review", m3["file"])
                mm = cv2.imread(mpth, cv2.IMREAD_UNCHANGED) if os.path.exists(mpth) else None
                if mm is not None:
                    if mm.ndim == 3:
                        mm = mm[..., 0]
                    m3pen = (mm & 2) > 0
                    if m3pen.shape != pen_rules.shape:
                        m3pen = cv2.resize(m3pen.astype(np.uint8), (pen_rules.shape[1], pen_rules.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if pub("p") and pub("e") and grids["p"].shape == grids["e"].shape:
        bp = c.setdefault("both_publish", {})
        inc(bp, "pages")
        P, E = grids["p"], grids["e"]
        inc(bp, "p_blocks", by=int(P.sum()))
        inc(bp, "e_blocks", by=int(E.sum()))
        inc(bp, "p_not_e", by=int((P & ~E).sum()))
        inc(bp, "e_not_p", by=int((E & ~P).sum()))
        inc(bp, "pages_e_covers_p", by=0 if (P & ~E).any() else 1)
        inc(bp, "pages_e_within_margin", by=1 if E.sum() <= (1 + MARGIN) * P.sum() else 0)
        inc(bp, "by_e_way", e_way(o["e"]) or "other")
        N = grids.get("n")
        if N is not None and N.shape == P.shape:
            inc(bp, "n_pages")
            inc(bp, "n_blocks", by=int(N.sum()))
            inc(bp, "p_not_n", by=int((P & ~N).sum()))
            inc(bp, "n_not_p", by=int((N & ~P).sum()))
            inc(bp, "pages_n_covers_p", by=0 if (P & ~N).any() else 1)
            inc(bp, "pages_n_within_margin", by=1 if N.sum() <= (1 + MARGIN) * P.sum() else 0)
            ck = ((o["e"][1].get("nn_stage_e") or {}).get("check")) or {}
            inc(bp, "check_missed_blocks", by=int(ck.get("missed_blocks") or 0))
        if page is not None:
            rows, cols = P.shape
            wr = block_px(pen_rules, rows, cols) >= WRITING_PX
            w3 = block_px(m3pen, rows, cols) >= WRITING_PX if m3pen is not None else np.zeros_like(wr)
            # P's fields (its labels: every field cell it read, a block around)
            fb = np.zeros((rows, cols), bool)
            for b in labels.get("boxes", []):
                if b.get("class") in FIELDS:
                    r0, r1, c0, c1 = stage_d.blocks_in(b["box"], rows, cols)
                    fb[max(0, r0 - 1):r1 + 1, max(0, c0 - 1):c1 + 1] = True
            sets = {"e_not_p": E & ~P, "p_not_e": P & ~E}
            if N is not None and N.shape == P.shape:
                sets.update({"n_not_p": N & ~P, "p_not_n": P & ~N})
            for nm, s in sets.items():
                u = bp.setdefault("under_" + nm, {})
                inc(u, "blocks", by=int(s.sum()))
                ws = s & (w3 | wr)
                inc(u, "writing_in_p_fields", by=int((ws & fb).sum()))
                inc(u, "writing_outside_p_fields", by=int((ws & ~fb).sum()))
                inc(u, "pages_with_writing_outside_p_fields", by=1 if (ws & ~fb).any() else 0)
                inc(u, "writing_m3_and_rules", by=int((s & w3 & wr).sum()))
                inc(u, "writing_m3_only", by=int((s & w3 & ~wr).sum()))
                inc(u, "writing_rules_only", by=int((s & ~w3 & wr).sum()))
                inc(u, "print_or_paper", by=int((s & ~w3 & ~wr).sum()))
                inc(u, "pages_with_blocks", by=1 if s.any() else 0)
                inc(u, "pages_with_writing", by=1 if (s & (w3 | wr)).any() else 0)
                inc(u, "m3_read", by=1 if m3pen is not None else 0)
    if page is not None:
        _page_measures(c, o, grids, page, labels, pen_rules)
    return c


def _page_measures(c, o, grids, page, labels, pen):
    """Characters, regions, rings, names and (gold) fields showing, per
    reader, on the page's labels."""
    gold = _G.get("gold")
    h, w = pen.shape
    readers = [n for n in ("t0", "p", "e", "n") if n in grids]
    # the characters of the ID and phone fields (P's labels, or the truth)
    pxg = {}
    for b in labels.get("boxes", []):
        if b.get("class") not in ("id_number", "phone_number") or b.get("empty") or not b.get("slots"):
            continue
        if not pxg:
            pxg = {n: pixel_grid(grids[n], h, w) for n in readers}
        y0, y1 = b["box"][1], b["box"][3]
        for s in b["slots"]:
            sb = [s[0], y0, s[1], y1]
            hid = {n: slot_hidden(pxg[n], sb) for n in readers}
            for n in readers:
                inc(c, "chars", b["class"], n, "chars")
                inc(c, "chars", b["class"], n, "hidden", by=int(hid[n]))
            for z in ("e", "n"):
                if "p" in hid and z in hid:
                    d = c.setdefault("chars", {}).setdefault(b["class"], {}).setdefault("on_both_p_" + z, {})
                    inc(d, "chars")
                    inc(d, "p_hidden", by=int(hid["p"]))
                    inc(d, z + "_hidden", by=int(hid[z]))
                    inc(d, "p_not_" + z, by=int(hid["p"] and not hid[z]))
                    inc(d, z + "_not_p", by=int(hid[z] and not hid["p"]))
    # results regions: P's protected regions (or the truth's), E's own (M2's)
    regions = []
    if gold:
        regions = [b.get("polygon") or stage_d.box_poly(b["box"]) for b in labels.get("boxes", []) if b.get("class") == "results_region"]
    elif o.get("p") is not None and o["p"][0] == "published":
        regions = [r["polygon"].tolist() for r in page.regions]
    cache = {}

    def rblocks(key, shape, polys):
        if (key, shape) not in cache:
            cache[(key, shape)] = region_blocks(shape, polys)
        return cache[(key, shape)]

    if regions:
        for n in readers:
            g = grids[n]
            t = int((g & rblocks("p", g.shape, regions)).sum())
            inc(c, "regions", n, "pages")
            inc(c, "regions", n, "pages_touched", by=1 if t else 0)
            inc(c, "regions", n, "blocks_touched", by=t)
    if "e" in grids:
        rd = ((o["e"][1].get("nn_stage_e") or {}).get("read")) or {}
        er = [stage_d.box_poly(b) for b in rd.get("results_regions") or []]
        if er:
            for n in readers:
                g = grids[n]
                t = int((g & rblocks("e", g.shape, er)).sum())
                inc(c, "m2_regions", n, "pages")
                inc(c, "m2_regions", n, "pages_touched", by=1 if t else 0)
                inc(c, "m2_regions", n, "blocks_touched", by=t)
    # stamp rings: P's stamps (as now), under each reader's blocks
    if o.get("p") is not None and o["p"][0] == "published" and page.stamps:
        for n in readers:
            saved, excepts = page.grid, page.excepts
            # the reader's own field bands across a stamp (the stamp rule's,
            # in its manifest) beside P's
            own = o.get("e" if n == "n" else n)
            own_bands = [b for pr in ((own[1].get("protected") or []) if own and own[0] == "published" else [])
                         if pr.get("kind") == "stamp" for b in (pr.get("except_blocks") or [])]
            page.grid = grids[n]
            for s in page.stamps:
                if not s.get("circle") or len(s["circle"]) != 3:
                    continue
                inc(c, "rings", n, "stamps")
                inc(c, "rings", n, "intact", by=1 if page.ring_intact(s["circle"]) else 0)
                page.excepts = excepts + own_bands
                inc(c, "rings", n, "intact_but_own_bands", by=1 if page.ring_intact(s["circle"]) else 0)
                page.excepts = excepts
            page.grid = saved
    if not gold:
        return
    # the gold set: fields whose writing shows, names touched
    from . import review
    for b in labels.get("boxes", []):
        cls = b.get("class")
        if cls in FIELDS:
            x0, y0, x1, y1 = (int(round(v)) for v in b["box"])
            x0, y0 = max(0, x0), max(0, y0)
            if int(pen[y0:max(y0, y1), x0:max(x0, x1)].sum()) < 30:
                continue  # no writing in the field (stage_d.synthetic)
            shows = {}
            for n in readers:
                px, glyphs = review.writing(pen, grids[n], b["box"])
                shows[n] = review.shows(cls, px, glyphs, b["box"])
                inc(c, "gold", n, "fields", cls)
                inc(c, "gold", n, "showing", cls, by=1 if shows[n] else 0)
            # the same field on two readers' pages: what shows on one only
            for a, z in (("p", "e"), ("p", "n"), ("t0", "p")):
                if a in shows and z in shows:
                    inc(c, "gold_cross", a + "_" + z, cls, "fields")
                    inc(c, "gold_cross", a + "_" + z, cls, "shows_on_" + a + "_only", by=1 if shows[a] and not shows[z] else 0)
                    inc(c, "gold_cross", a + "_" + z, cls, "shows_on_" + z + "_only", by=1 if shows[z] and not shows[a] else 0)
        elif cls == "name" and not b.get("empty"):
            for n in readers:
                inc(c, "gold", n, "names")
                inc(c, "gold", n, "names_touched", by=1 if _touched(b["box"], grids[n]) else 0)


def _touched(box, grid, share=NAME_SHARE):
    x0, y0, x1, y1 = box
    c0, c1 = int(max(0, x0 // 8)), int(min(grid.shape[1], -(-x1 // 8)))
    r0, r1 = int(max(0, y0 // 8)), int(min(grid.shape[0], -(-y1 // 8)))
    if c1 <= c0 or r1 <= r0:
        return False
    return float(grid[r0:r1, c0:c1].mean()) >= share


def dataset_index(ds, gold=False):
    """{(source sha256, page): index entry} of a dataset (a gold set's pages
    are their own sources: (image sha256, 1))."""
    out = {}
    with open(os.path.join(ds, "index.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            if gold:
                out[(e["image_sha256"], 1)] = e
                continue
            with open(os.path.join(ds, e["labels"]), encoding="utf-8") as g:
                src = (json.load(g).get("page") or {}).get("source") or {}
            out[(src.get("sha256"), int(src.get("page") or 1))] = e
    return out


def load_runs(a):
    runs = {}
    if a.t0:
        runs["t0"] = outcomes(a.t0)
    runs["p"] = outcomes(a.p)
    e = outcomes(a.e)
    runs["e_run"] = e
    runs["e"] = final(e, outcomes(a.er)) if a.er else e
    return runs


def _refs_init(templates):
    """A worker's start: OpenCV on one thread, the templates' print read
    (here, not before the fork: OpenCV's pool held across a fork left the
    workers waiting, `shortcuts.run`)."""
    import cv2
    cv2.setNumThreads(1)
    names = sorted(n for n in os.listdir(templates) if os.path.isdir(os.path.join(templates, n))) if templates else []
    _G["refs"] = disagree.references(templates, names) if templates else disagree.Refs()


def run_pages(fn, keys, workers, init=None, initargs=(), chunksize=4):
    """`fn` on every key, in workers forked before any thread or OpenCV
    call in this process; their counts added."""
    res = {}
    if workers <= 1:
        if init:
            init(*initargs)
        for k in keys:
            stage_d.add(res, fn(k))
        return res
    with mp.get_context("fork").Pool(workers, init, initargs) as pool:
        for part in pool.imap_unordered(fn, keys, chunksize=chunksize):
            stage_d.add(res, part)
    return res


def compare(a):
    t = time.time()
    _G.clear()
    _G["runs"] = load_runs(a)
    _G["er_dir"] = a.er
    _G["gold"] = bool(a.gold)
    if a.dataset:
        _G["dataset"] = a.dataset
        _G["index"] = dataset_index(a.dataset, gold=a.gold)
    keys = sorted(set().union(*[set(r) for r in _G["runs"].values()]), key=str)
    res = run_pages(compare_page, keys, a.workers, _refs_init, (a.templates,))
    res["seconds"] = round(time.time() - t, 1)
    return finish_compare(res)


def ratio(a, b, nd=6):
    return round(a / b, nd) if b else None


def finish_compare(res):
    """The shares, worked out from the counts (again after a merge)."""
    sh = res.setdefault("shares", {})
    for n in ("t0", "p", "e_run", "e"):
        x = res.get(n)
        if x:
            pages = x.get("published", 0) + x.get("held", 0)
            sh[n + "_published"] = ratio(x.get("published", 0), pages, 4)
    bp = res.get("both_publish") or {}
    if bp.get("p_blocks"):
        sh["e_recall_of_p_blocks"] = ratio(bp["p_blocks"] - bp.get("p_not_e", 0), bp["p_blocks"])
        sh["e_blocks_over_p"] = ratio(bp.get("e_blocks", 0), bp["p_blocks"], 4)
    if bp.get("n_pages"):
        nb = bp.get("n_blocks", 0)
        # P's blocks on the pages N was read on are not kept apart: the
        # recall is over P's blocks on every page both publish, which N
        # was read on (every page E publishes)
        sh["n_recall_of_p_blocks"] = ratio(bp["p_blocks"] - bp.get("p_not_n", 0), bp["p_blocks"])
        sh["n_precision_against_p"] = ratio(nb - bp.get("n_not_p", 0), nb)
        sh["n_blocks_over_p"] = ratio(nb, bp["p_blocks"], 4)
    for nm in ("n_not_p", "p_not_n", "e_not_p", "p_not_e"):
        u = bp.get("under_" + nm)
        if u and u.get("blocks"):
            sh["under_" + nm + "_writing"] = ratio(u["blocks"] - u.get("print_or_paper", 0), u["blocks"], 4)
    for cls, d in (res.get("chars") or {}).items():
        for n, x in d.items():
            if "chars" in x and "hidden" in x:
                sh["chars_%s_%s_hidden" % (cls, n)] = ratio(x["hidden"], x["chars"], 4)
    for n, x in ((res.get("gold") or {}).items()):
        if x.get("names"):
            sh["gold_names_touched_" + n] = ratio(x.get("names_touched", 0), x["names"], 4)
        f = sum((x.get("fields") or {}).values())
        if f:
            sh["gold_field_recall_" + n] = ratio(f - sum((x.get("showing") or {}).values()), f, 4)
    return res


# --- the local reviewer on each reader's pages -----------------------------------------------------

def _review_init(models, templates):
    _refs_init(templates)
    from . import review
    review.PLANT_P = 1.0  # every page gets one to three, as stage_d.plant
    _G["rv"] = _G.get("reviewer") or review.Reviewer(models, models)


def _fields_masked(reader, o, labels, grid):
    """The fields `reader` masked on its page (at least FIELD_SHARE of the
    box black): P's from its dataset labels, E's from its read."""
    rows, cols = grid.shape
    out = []
    if reader == "p":
        src = [b for b in labels.get("boxes", []) if b.get("class") in FIELDS and not b.get("empty")]
    else:
        src = [{"class": f["class"], "box": f.get("extent") or f["box"]} for f in (((o[1].get("nn_stage_e") or {}).get("read")) or {}).get("fields") or []]
    for b in src:
        r0, r1, c0, c1 = stage_d.blocks_in(b["box"], rows, cols)
        if r1 > r0 and c1 > c0 and grid[r0:r1, c0:c1].mean() >= FIELD_SHARE:
            out.append({"class": b["class"], "box": b["box"]})
    return out


def review_page(key):
    import cv2
    from . import pre, review
    rv = _G["rv"]
    o = _readers(key)
    ent = _dataset_entry(key)
    c = {"pages": 1}
    if ent is None:
        inc(c, "no_image")
        return c
    grids = {n: grid_of(o.get(n)) for n in ("p", "e", "t0")}
    grids = {n: g for n, g in grids.items() if g is not None}
    if "e" in grids:
        ng = n_grid(o["e"])
        if ng is not None and ng.shape == grids["e"].shape:
            grids["n"] = ng
    if not grids:
        inc(c, "no_reader_published")
        return c
    ds = _G["dataset"]
    with open(os.path.join(ds, ent["labels"]), encoding="utf-8") as f:
        labels = json.load(f)
    rgb = pre.read(os.path.join(ds, ent["image"]))
    mask_path = os.path.join(ds, ent["mask"]) if ent.get("mask") else None
    ref = o.get("p") if "p" in grids else o.get("e")
    page = disagree.Page(ref[1] if ref and ref[0] == "published" else None, labels, os.path.join(ds, ent["image"]), mask_path, _G["refs"])
    ink_rules = page.pen(visible=False)
    # M2's names (and every class) on the original, at its own thresholds
    a1, up, every = rv.read(rgb, rv.thresholds, every=True)
    uh, uw = up.shape[:2]
    boxes = [b["box"] for b in every]
    back = pre.boxes_upright(boxes, uw, uh, (360 - a1["turn"]) % 360) if a1["turn"] else boxes
    names = [list(bx) for b, bx in zip(every, back) if b["class"] == "name"]
    for n, g in grids.items():
        for bx in names:
            inc(c, "m2_names", n, "names")
            inc(c, "m2_names", n, "touched", by=1 if _touched(bx, g) else 0)
    finds = {}
    for n in ("p", "e"):
        if n not in grids:
            continue
        g = grids[n]
        _, out = rv.review(review.blacked(rgb, g), page=page, grid=g)
        kept = [x for x in out if x["kept"]]
        finds[n] = kept
        inc(c, "r1", n, "pages")
        inc(c, "r1", n, "pages_with_finds", by=1 if kept else 0)
        for x in kept:
            inc(c, "r1", n, "finds", x["class"])
        if n == "e":
            w = e_way(o["e"]) or "other"
            inc(c, "r1", "e_by_way", w, "pages")
            inc(c, "r1", "e_by_way", w, "pages_with_finds", by=1 if kept else 0)
        # leaks planted on this reader's output: the writing under its own
        # blocks (dark ink less the template's print where P's alignment
        # places it; all dark ink on a page P held)
        fields = _fields_masked(n, o[n], labels, g)
        ink = ink_rules & pixel_grid(g, ink_rules.shape[0], ink_rules.shape[1])
        prng = np.random.default_rng(int(hashlib.sha256(("plant-m7:%s:%s:%d" % (n, key[0], key[1])).encode()).hexdigest()[:16], 16))
        pg, planted = review.plant(g, ink, fields, prng)
        inc(c, "plant", n, "pages")
        inc(c, "plant", n, "pages_with_fields", by=1 if fields else 0)
        if not planted:
            continue
        inc(c, "plant", n, "pages_planted")
        _, out2 = rv.review(review.blacked(rgb, pg), page=page, grid=pg)
        f2 = [x["box"] for x in out2 if x["kept"]]
        b2 = [x["box"] for x in out2]
        for k, how in planted:
            b = fields[k]
            hit = review.found(b["box"], f2)
            inc(c, "plant", n, "leaks")
            inc(c, "plant", n, "found", by=1 if hit else 0)
            inc(c, "plant", n, "found_by_find_step", by=1 if review.found(b["box"], b2) else 0)
            for sub, v in (("by_class", b["class"]), ("by_how", how)):
                inc(c, "plant", n, sub, v, "leaks")
                inc(c, "plant", n, sub, v, "found", by=1 if hit else 0)
            if n == "e":
                w = e_way(o["e"]) or "other"
                inc(c, "plant", n, "by_way", w, "leaks")
                inc(c, "plant", n, "by_way", w, "found", by=1 if hit else 0)
    # on the pages both publish: what the reviewer finds on one that the other hides
    if "p" in finds and "e" in finds and grids["p"].shape == grids["e"].shape:
        inc(c, "r1_both", "pages")
        for a in ("p", "e"):
            inc(c, "r1_both", a + "_pages_with_finds", by=1 if finds[a] else 0)
            inc(c, "r1_both", a + "_finds", by=len(finds[a]))
        for a, b in (("p", "e"), ("e", "p")):
            for x in finds[a]:
                d = c.setdefault("r1_cross", {}).setdefault(a + "_finds", {})
                inc(d, "finds")
                inc(d, "also_found_on_" + b, by=1 if review.found(x["box"], [y["box"] for y in finds[b]]) else 0)
                # writing the rules read in the find's box, on this page and on the other's
                px, gl = review.writing(ink_rules, grids[a], x["box"])
                if not review.shows(x["class"], px, gl, x["box"]):
                    continue
                inc(d, "writing_shows")
                px, gl = review.writing(ink_rules, grids[b], x["box"])
                inc(d, "writing_shows_hidden_on_" + b, by=0 if review.shows(x["class"], px, gl, x["box"]) else 1)
    return c


def review_cmd(a, reviewer=None):
    t = time.time()
    _G.clear()
    _G["reviewer"] = reviewer
    _G["runs"] = load_runs(a)
    _G["er_dir"] = a.er
    _G["dataset"] = a.dataset
    _G["index"] = dataset_index(a.dataset)
    keys = sorted(k for k in _G["index"] if any(_G["runs"][n].get(k) is not None for n in _G["runs"]))
    res = run_pages(review_page, keys, a.workers, _review_init, (a.models, a.templates), chunksize=2)
    res["seconds"] = round(time.time() - t, 1)
    return finish_review(res)


def finish_review(res):
    sh = res.setdefault("shares", {})
    for n, x in (res.get("plant") or {}).items():
        if x.get("leaks"):
            sh["planted_found_" + n] = ratio(x.get("found", 0), x["leaks"], 4)
    for n, x in (res.get("r1") or {}).items():
        if n in ("p", "e") and x.get("pages"):
            sh["pages_with_finds_" + n] = ratio(x.get("pages_with_finds", 0), x["pages"], 4)
    for n, x in (res.get("m2_names") or {}).items():
        if x.get("names"):
            sh["m2_names_touched_" + n] = ratio(x.get("touched", 0), x["names"], 4)
    return res


# --- a job ---------------------------------------------------------------------------------------------

def job(out_dir):
    """A job's report.json and journal counted: `live.summarise`, the
    report's held reasons grouped, its model requests and usage, the
    journal's events by tool and decision (no names, no ids)."""
    with open(os.path.join(out_dir, "report.json"), encoding="utf-8") as f:
        r = json.load(f)
    res = {"summary": live.summarise(r)}
    reasons = ((r.get("held") or {}).get("reasons")) or {}
    grouped = {}
    for k, v in reasons.items():
        n = v if isinstance(v, int) else (v.get("count") if isinstance(v, dict) else len(v) if isinstance(v, list) else 1)
        grouped[reason_group(k)] = grouped.get(reason_group(k), 0) + int(n or 0)
    res["held_by"] = grouped
    res["held_categories"] = {k: int(v) for k, v in (((r.get("held") or {}).get("categories")) or {}).items() if isinstance(v, int)}
    res["model_requests"] = r.get("model_requests")
    res["model_usage"] = [{k: u.get(k) for k in ("model", "requests", "input_tokens", "output_tokens")} for u in r.get("model_usage") or [] if isinstance(u, dict)]
    res["plan"] = _numbers_only(r.get("plan") or {})
    try:
        from datetime import datetime
        t = lambda s: datetime.fromisoformat(str(s).replace("Z", "+00:00"))  # noqa: E731
        res["elapsed_s"] = round((t(r["finished"]) - t(r["started"])).total_seconds(), 1)
    except (KeyError, ValueError, TypeError):
        res["elapsed_s"] = None
    ev = {"events": 0}
    path = os.path.join(out_dir, "journal.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    x = json.loads(line)
                except ValueError:
                    continue
                ev["events"] += 1
                kind, phase = str(x.get("kind"))[:20], str(x.get("phase"))[:20]
                inc(ev, "by_kind", kind)
                if kind == "tool":
                    inc(ev, "tools", phase + ": " + str(x.get("tool"))[:40])
                elif kind == "decision":
                    inc(ev, "decisions", phase + ": " + str(x.get("choice"))[:40])
                    if x.get("choice") == "finding":
                        inc(ev, "findings_by_label", str(x.get("label"))[:20])
                elif kind == "model":
                    inc(ev, "models", str(x.get("model"))[:40])
    res["journal"] = ev
    return res


def _numbers_only(v):
    """Counts of a nested value, with keys that are not names kept (keys of
    letters, digits, `_`, `-`, `.`, `:` and spaces, up to 40)."""
    if isinstance(v, dict):
        return {k: _numbers_only(x) for k, x in v.items() if isinstance(k, str) and re.fullmatch(r"[\w .:-]{1,40}", k) and _numbers_only(x) is not None}
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    return None


# --- merge --------------------------------------------------------------------------------------------

def merge(parts):
    res = {}
    for p in parts:
        with open(p, encoding="utf-8") as f:
            x = json.load(f)
        x.pop("shares", None)
        stage_d.add(res, x)
    res["parts"] = len(parts)
    finish_compare(res)
    finish_review(res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("compare", "review"):
        s = sub.add_parser(name)
        s.add_argument("out")
        s.add_argument("--p", required=True)
        s.add_argument("--e", required=True)
        s.add_argument("--er")
        s.add_argument("--t0")
        s.add_argument("--dataset", required=name == "review")
        s.add_argument("--templates")
        s.add_argument("--workers", type=int, default=4)
        if name == "compare":
            s.add_argument("--gold", action="store_true", help="DATASET is a synthetic gold dataset: its labels are the truth")
        else:
            s.add_argument("--models", required=True)
    s = sub.add_parser("job")
    s.add_argument("out")
    s.add_argument("job_out")
    s = sub.add_parser("merge")
    s.add_argument("out")
    s.add_argument("parts", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        if a.gold and not a.dataset:
            ap.error("--gold needs --dataset")
        res = compare(a)
    elif a.cmd == "review":
        res = review_cmd(a)
    elif a.cmd == "job":
        res = job(a.job_out)
    else:
        res = merge(a.parts)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)} | {"shares": res.get("shares")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
