"""Milestone 7's field trial: the readers' outcomes and blocks side by side,
what lies under the blocks one hides and another doesn't, the characters,
regions and rings, the local reviewer's counts, a job counted, and
batches merged (`rfpii_nn.trial`)."""

import io
import json
import os
import unittest

import numpy as np
from PIL import Image

from rfpii_nn import trial

from .helpers import TempDir

H, W = 64, 96  # an 8 x 12 block page


def grid(*cells):
    g = np.zeros((H // 8, W // 8), bool)
    for r, c in cells:
        g[r, c] = True
    return g


def manifest(run, name, sha, page, **kw):
    os.makedirs(os.path.join(run, "public"), exist_ok=True)
    pg = {"blocks": trial.pack(page)}
    pg.update(kw)
    with open(os.path.join(run, "public", name + ".manifest.json"), "w") as f:
        json.dump({"source": {"sha256": sha, "path": name + ".pdf"}, "pages": [pg]}, f)


def held(run, sha, reason):
    os.makedirs(os.path.join(run, "review"), exist_ok=True)
    with open(os.path.join(run, "review", "report.jsonl"), "a") as f:
        f.write(json.dumps({"sha256": sha, "file": "x.pdf", "ok": False, "reason": reason, "pages": [{"ok": False, "reason": reason}]}) + "\n")


def stage_e(ok, net, missed=0, m3=None):
    d = {"read": {"fields": [], "results_regions": [], "ms": 10.0},
         "check": {"templates": {"ok": ok, "ms": 5.0}, "networks_grid": trial.pack(net), "missed_blocks": missed,
                   "kind2": {"regions": 1 if missed else 0, "blocks": missed}, "kind4": {"regions": 0, "blocks": 0}}}
    if m3:
        d["m3_mask"] = {"file": m3}
    return d


class Args:
    def __init__(self, **kw):
        self.t0 = self.er = self.dataset = self.templates = None
        self.gold = False
        self.workers = 1
        self.__dict__.update(kw)


def runs(d):
    """Three pages: a and b published by P; c held by P (no template).
    E publishes a (templates read) and c (networks alone, after the local
    review); b it holds."""
    p, e, er = (os.path.join(d, n) for n in ("p", "e", "er"))
    pa = grid((1, 1), (1, 2), (2, 2))
    manifest(p, "a", "A", pa, protected=[{"kind": "region", "name": "results", "polygon": [[0, 40], [96, 40], [96, 64], [0, 64]]}],
             masks=[{"rule": "id", "mode": "partial", "lines": [{"slots": 8, "hidden": [2, 3, 4]}]}])
    manifest(p, "b", "B", grid((3, 3)))
    held(p, "C", "page 1: no template matched \"x/y\" (score 0.12)")
    ea = grid((1, 1), (1, 2), (2, 2), (2, 3), (6, 0))   # P's blocks and two more, one in the results region
    na = grid((1, 1), (2, 3), (6, 0))                   # the networks alone: two of P's three missed
    os.makedirs(os.path.join(e, "review", "nn"), exist_ok=True)
    m3 = np.zeros((H, W), np.uint8)
    m3[16:24, 24:32] = 2   # pen under block (2, 3)
    Image.fromarray(m3).save(os.path.join(e, "review", "nn", "a.m3.png"))
    manifest(e, "a", "A", ea, nn_stage_e=stage_e(True, na, missed=2, m3="nn/a.m3.png"))
    held(e, "B", "page 1: stage E: the templates' check found a field the networks missed")
    held(e, "C", "page 1: read by stage E's networks alone (the templates can't read it), " + trial.NO_REVIEW + " (--vlm-audit, or the job's)")
    manifest(er, "c", "C", grid((4, 4)), nn_stage_e=stage_e(False, grid((4, 4))))
    return p, e, er


class OutcomesTest(unittest.TestCase):
    def test_reason_group_names_nothing(self):
        g = trial.reason_group("page 2: no template matched \"Kisumu/North 12.pdf\" (score 0.31); 3 tries")
        self.assertEqual(g, "no template matched _")
        self.assertNotIn("Kisumu", g)
        self.assertEqual(trial.reason_group(""), "unknown")
        self.assertEqual(trial.reason_group("a path /home/x/y.pdf: bad"), "a path _")

    def test_pack_is_unpack_inverse(self):
        g = np.random.default_rng(1).random((13, 7)) < 0.4
        self.assertTrue((trial.disagree.unpack(trial.pack(g)) == g).all())

    def test_final_takes_the_reviewed_outcome_only_for_pages_held_for_want_of_review(self):
        with TempDir() as d:
            p, e, er = runs(d)
            eo, ero = trial.outcomes(e), trial.outcomes(er)
            f = trial.final(eo, ero)
            self.assertEqual(f[("C", 1)][0], "published")
            self.assertEqual(f[("B", 1)][0], "held")
            self.assertEqual(trial.e_way(f[("A", 1)]), "templates_read")
            self.assertEqual(trial.e_way(f[("C", 1)]), "networks_alone")


class CompareTest(unittest.TestCase):
    def test_counts_side_by_side(self):
        with TempDir() as d:
            p, e, er = runs(d)
            res = trial.compare(Args(p=p, e=e, er=er))
            self.assertEqual(res["pages"], 3)
            self.assertEqual((res["p"]["published"], res["p"]["held"]), (2, 1))
            self.assertEqual((res["e"]["published"], res["e"]["held"]), (2, 1))
            self.assertEqual((res["e_run"]["published"], res["e_run"]["held"]), (1, 2))
            self.assertEqual(res["p"]["held_by"], {"no template matched _": 1})
            self.assertEqual(res["e"]["published_by"], {"templates_read": 1, "networks_alone_reviewed": 1})
            self.assertEqual(res["cross"]["p_e"], {"published_published": 1, "published_held": 1, "held_published": 1})
            self.assertEqual(res["p_held_e_published"]["by_e_way"], {"networks_alone_reviewed": 1})
            self.assertEqual(res["e_held_p_published"]["pages"], 1)
            bp = res["both_publish"]
            self.assertEqual((bp["pages"], bp["p_blocks"], bp["e_blocks"]), (1, 3, 5))
            self.assertEqual((bp["p_not_e"], bp["e_not_p"], bp["pages_e_covers_p"], bp["pages_e_within_margin"]), (0, 2, 1, 0))
            self.assertEqual((bp["n_blocks"], bp["p_not_n"], bp["n_not_p"], bp["check_missed_blocks"]), (3, 2, 2, 2))
            self.assertEqual(res["shares"]["e_recall_of_p_blocks"], 1.0)
            self.assertAlmostEqual(res["shares"]["n_recall_of_p_blocks"], 1 / 3, places=5)
            self.assertEqual(res["e"]["flagged"]["kind2_blocks"], 2)
            self.assertEqual(res["p"]["numbers"]["id"], {"fields": 1, "whole": 0, "chars": 8, "chars_hidden": 3})

    def test_under_the_blocks_chars_regions_rings(self):
        with TempDir() as d:
            p, e, er = runs(d)
            ds = os.path.join(d, "ds")
            for sub in ("pages", "labels", "masks"):
                os.makedirs(os.path.join(ds, sub))
            img = np.full((H, W, 3), 245, np.uint8)
            img[16:24, 24:32] = 20   # writing under (2, 3): the rules' ink and M3's pen
            img[48:56, 0:8] = 20     # dark ink under (6, 0), in the results region
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, "PNG")
            with open(os.path.join(ds, "pages", "a.png"), "wb") as f:
                f.write(buf.getvalue())
            mask = np.zeros((H, W), np.uint8)
            mask[16:24, 24:32] = 1
            mask[48:56, 0:8] = 1
            Image.fromarray(mask).save(os.path.join(ds, "masks", "a.png"))
            labels = {"page": {"width": W, "height": H, "source": {"sha256": "A", "page": 1}},
                      "boxes": [{"class": "id_number", "box": [8, 8, 32, 16], "slots": [[8, 16], [16, 24], [24, 32]]}]}
            with open(os.path.join(ds, "labels", "a.json"), "w") as f:
                json.dump(labels, f)
            with open(os.path.join(ds, "index.jsonl"), "w") as f:
                f.write(json.dumps({"id": "a", "image": "pages/a.png", "labels": "labels/a.json", "mask": "masks/a.png", "image_sha256": "x"}) + "\n")
            res = trial.compare(Args(p=p, e=e, er=er, dataset=ds))
            bp = res["both_publish"]
            u = bp["under_e_not_p"]
            self.assertEqual(u["blocks"], 2)
            self.assertEqual(u["writing_m3_and_rules"], 1)
            self.assertEqual(u["writing_rules_only"], 1)
            self.assertEqual(u["print_or_paper"], 0)
            # (2, 3) lies beside P's ID field, (6, 0) far from any field of P's
            self.assertEqual((u["writing_in_p_fields"], u["writing_outside_p_fields"], u["pages_with_writing_outside_p_fields"]), (1, 1, 1))
            self.assertEqual(bp["under_p_not_n"]["print_or_paper"], 2)
            # P hides (1, 1) and (1, 2): the 2nd and 3rd characters; N only (1, 1)
            ch = res["chars"]["id_number"]
            self.assertEqual((ch["p"]["chars"], ch["p"]["hidden"], ch["e"]["hidden"], ch["n"]["hidden"]), (3, 2, 2, 1))
            self.assertEqual(ch["on_both_p_n"]["p_not_n"], 1)
            # E's extra block (6, 0) lies in P's results region; P's own none
            self.assertEqual(res["regions"]["e"]["blocks_touched"], 1)
            self.assertEqual(res["regions"]["p"]["blocks_touched"], 0)


class RingsTest(unittest.TestCase):
    def test_a_ring_crossed_by_the_readers_own_band_across_the_stamp(self):
        with TempDir() as d:
            p, e = os.path.join(d, "p"), os.path.join(d, "e")
            stamp = {"kind": "stamp", "name": "stamp", "circle": [60, 24, 12]}
            manifest(p, "a", "A", grid((1, 1)), protected=[stamp])
            # E's block (4, 7), centre (60, 36), lies on the ring: across it,
            # its own field band (the stamp rule's) on the first page, none on the second
            manifest(e, "a", "A", grid((1, 1), (4, 7)), nn_stage_e=stage_e(True, grid((1, 1))),
                     protected=[dict(stamp, except_blocks=[[56, 32, 8, 8]])])
            manifest(p, "b", "B", grid((1, 1)), protected=[stamp])
            manifest(e, "b", "B", grid((1, 1), (4, 7)), nn_stage_e=stage_e(True, grid((1, 1))), protected=[stamp])
            ds = os.path.join(d, "ds")
            for sub in ("pages", "labels", "masks"):
                os.makedirs(os.path.join(ds, sub))
            lines = []
            for pid, sha in (("a", "A"), ("b", "B")):
                Image.fromarray(np.full((H, W, 3), 245, np.uint8)).save(os.path.join(ds, "pages", pid + ".png"))
                Image.fromarray(np.zeros((H, W), np.uint8)).save(os.path.join(ds, "masks", pid + ".png"))
                with open(os.path.join(ds, "labels", pid + ".json"), "w") as f:
                    json.dump({"page": {"width": W, "height": H, "source": {"sha256": sha, "page": 1}}, "boxes": []}, f)
                lines.append({"id": pid, "image": "pages/%s.png" % pid, "labels": "labels/%s.json" % pid, "mask": "masks/%s.png" % pid})
            with open(os.path.join(ds, "index.jsonl"), "w") as f:
                f.write("".join(json.dumps(x) + "\n" for x in lines))
            res = trial.compare(Args(p=p, e=e, dataset=ds))
            self.assertEqual(res["rings"]["p"], {"stamps": 2, "intact": 2, "intact_but_own_bands": 2})
            self.assertEqual(res["rings"]["e"], {"stamps": 2, "intact": 0, "intact_but_own_bands": 1})


class GoldTest(unittest.TestCase):
    def test_fields_showing_and_names_on_the_truth(self):
        with TempDir() as d:
            p, e, er = runs(d)
            ds = os.path.join(d, "gold")
            for sub in ("pages", "labels", "masks"):
                os.makedirs(os.path.join(ds, sub))
            Image.fromarray(np.full((H, W, 3), 245, np.uint8)).save(os.path.join(ds, "pages", "a.png"))
            mask = np.zeros((H, W), np.uint8)
            mask[9:24, 9:24] = 2   # pen: a signature in (8, 8, 24, 24)
            Image.fromarray(mask).save(os.path.join(ds, "masks", "a.png"))
            labels = {"page": {"width": W, "height": H},
                      "boxes": [{"class": "signature", "box": [8, 8, 24, 24]}, {"class": "name", "box": [40, 0, 56, 8]},
                                {"class": "name", "box": [8, 8, 24, 16]}]}
            with open(os.path.join(ds, "labels", "a.json"), "w") as f:
                json.dump(labels, f)
            with open(os.path.join(ds, "index.jsonl"), "w") as f:
                f.write(json.dumps({"id": "a", "image": "pages/a.png", "labels": "labels/a.json", "mask": "masks/a.png", "image_sha256": "A"}) + "\n")
            res = trial.compare(Args(p=p, e=e, er=er, dataset=ds, gold=True))
            # P and E leave 56 px of the pen showing (under 60: not showing); N leaves more
            self.assertEqual(res["gold"]["p"]["showing"], {"signature": 0})
            self.assertEqual(res["gold"]["n"]["showing"], {"signature": 1})
            self.assertEqual(res["gold_cross"]["p_n"]["signature"], {"fields": 1, "shows_on_p_only": 0, "shows_on_n_only": 1})
            self.assertEqual((res["gold"]["p"]["names"], res["gold"]["p"]["names_touched"]), (2, 1))


class JobAndMergeTest(unittest.TestCase):
    def test_job_counts_names_nothing(self):
        with TempDir() as d:
            rep = {"started": "2026-12-20T10:00:00Z", "finished": "2026-12-20T11:00:30Z", "stopped": False,
                   "plan": {"groups": 1, "documents": 10, "pages": 10, "workers": 4, "reader": "x"},
                   "groups": [{"documents": 10, "published": 8, "held": 2, "verified": 8, "reviewed": {"risk": 3, "sample": 5},
                               "leak_rate": {"population": 8, "sampled": 5, "leaks": 1, "met": False}, "patterns": [{"x": 1}], "gate": []}],
                   "held": {"documents": 2, "reasons": {"page #: no template matched": 2}, "categories": {"template": 2},
                            "pages": [{"document": "Some Station.pdf"}]},
                   "model_requests": 0, "model_usage": []}
            with open(os.path.join(d, "report.json"), "w") as f:
                json.dump(rep, f)
            with open(os.path.join(d, "journal.jsonl"), "w") as f:
                for x in ({"kind": "tool", "phase": "qa", "tool": "local review", "args": {"document": "Some Station.pdf"}},
                          {"kind": "decision", "phase": "qa", "choice": "finding", "label": "signature", "document": "Some Station.pdf"},
                          {"kind": "decision", "phase": "qa", "choice": "sample"}):
                    f.write(json.dumps(x) + "\n")
            res = trial.job(d)
            self.assertEqual(res["summary"]["published"], 8)
            self.assertEqual(res["summary"]["patterns"], 1)
            self.assertEqual(res["held_by"], {"page #": 2})
            self.assertEqual(res["elapsed_s"], 3630.0)
            self.assertEqual(res["journal"]["tools"], {"qa: local review": 1})
            self.assertEqual(res["journal"]["findings_by_label"], {"signature": 1})
            self.assertNotIn("Station", json.dumps(res))

    def test_merge_adds_and_works_out_the_shares_again(self):
        with TempDir() as d:
            parts = []
            for i, (pb, pne) in enumerate(((100, 10), (300, 0))):
                x = {"pages": 5, "both_publish": {"pages": 5, "p_blocks": pb, "p_not_e": pne, "e_blocks": pb}, "shares": {"e_recall_of_p_blocks": 0.0}}
                parts.append(os.path.join(d, "%d.json" % i))
                with open(parts[-1], "w") as f:
                    json.dump(x, f)
            res = trial.merge(parts)
            self.assertEqual(res["pages"], 10)
            self.assertEqual(res["parts"], 2)
            self.assertAlmostEqual(res["shares"]["e_recall_of_p_blocks"], 390 / 400)


class FakeReviewer:
    """M2 finds a name at the top left; R1 keeps a signature find where the
    page shows dark writing in the box (8, 8, 56, 24)."""
    thresholds = [0.5]

    def read(self, rgb, thresholds, every=False):
        return {"turn": 0}, rgb, [{"class": "name", "box": [0, 0, 16, 8], "score": 0.9}]

    def review(self, rgb, page=None, grid=None):
        v = rgb[8:24, 8:56].mean(axis=2)
        dark = int(((v > 5) & (v < 100)).sum())   # writing, not the black of a mask
        return {"turn": 0}, [{"class": "signature", "box": [8.0, 8.0, 56.0, 24.0], "kept": dark >= 10}]


class ReviewTest(unittest.TestCase):
    def test_planted_leaks_on_each_reader_found(self):
        with TempDir() as d:
            p, e = os.path.join(d, "p"), os.path.join(d, "e")
            g = np.zeros((H // 8, W // 8), bool)
            g[1:3, 1:7] = True   # a signature field (8, 8, 56, 24), masked by both
            manifest(p, "a", "A", g)
            se = stage_e(True, g)
            se["read"]["fields"] = [{"class": "signature", "box": [8, 8, 56, 24]}]
            manifest(e, "a", "A", g, nn_stage_e=se)
            ds = os.path.join(d, "ds")
            for sub in ("pages", "labels", "masks"):
                os.makedirs(os.path.join(ds, sub))
            img = np.full((H, W, 3), 245, np.uint8)
            img[9:23, 9:55] = 10   # the signature's ink, under the mask
            Image.fromarray(img).save(os.path.join(ds, "pages", "a.png"))
            mask = np.zeros((H, W), np.uint8)
            mask[9:23, 9:55] = 1   # the rules' dark ink (a teacher dataset's bit 1)
            Image.fromarray(mask).save(os.path.join(ds, "masks", "a.png"))
            labels = {"page": {"width": W, "height": H, "source": {"sha256": "A", "page": 1}},
                      "boxes": [{"class": "signature", "box": [8, 8, 56, 24]}]}
            with open(os.path.join(ds, "labels", "a.json"), "w") as f:
                json.dump(labels, f)
            with open(os.path.join(ds, "index.jsonl"), "w") as f:
                f.write(json.dumps({"id": "a", "image": "pages/a.png", "labels": "labels/a.json", "mask": "masks/a.png"}) + "\n")
            res = trial.review_cmd(Args(p=p, e=e, dataset=ds, models=None), reviewer=FakeReviewer())
            for n in ("p", "e"):
                self.assertEqual(res["r1"][n]["pages"], 1)
                self.assertEqual(res["r1"][n].get("pages_with_finds"), 0)   # the published page shows nothing
                self.assertGreaterEqual(res["plant"][n]["leaks"], 1)
                self.assertEqual(res["plant"][n]["found"], res["plant"][n]["leaks"])
                self.assertEqual(res["m2_names"][n], {"names": 1, "touched": 0})
            self.assertEqual(res["r1_cross"], {}) if "r1_cross" in res else None
            self.assertEqual(res["shares"]["planted_found_e"], 1.0)


if __name__ == "__main__":
    unittest.main()
