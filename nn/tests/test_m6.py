"""Milestone 6: the owner's stamp rule (19 December 2026: a stamp M2 misses
counts against stages D and E only where the stage's own stamp finder
misses it too), and stage E's gate."""

import contextlib
import io
import json
import os
import unittest

from rfpii_nn import disagree, live, promote, stage_d

from .helpers import TempDir


def report_and_summary():
    report = [
        # found by the ring finder on the same page: not a real miss
        {"kind": 3, "type": "stamp_missed", "settled": False, "page": "teacher-a:p1", "teacher_box": [100, 100, 300, 300],
         "found_by": "ring", "group": "trained"},
        # the finder's ring is elsewhere: a real miss
        {"kind": 3, "type": "stamp_missed", "settled": False, "page": "teacher-a:p2", "teacher_box": [100, 100, 300, 300],
         "found_by": "text", "group": "held_out_constituency"},
        # a page the finder was not run on: counted
        {"kind": 3, "type": "stamp_missed", "settled": False, "page": "teacher-b:p9", "teacher_box": [0, 0, 50, 50],
         "found_by": "near-mask", "group": "trained"},
        # settled (the logo): never counted
        {"kind": 3, "type": "stamp_missed", "settled": True, "page": "teacher-a:p1", "teacher_box": [0, 0, 50, 50], "group": "trained"},
        {"kind": 3, "type": "stamp_extra", "settled": False, "page": "teacher-a:p1", "student_box": [5, 5, 9, 9], "group": "trained"},
    ]
    summary = {"pages": {"published": 400}, "kinds": {"1": {"flagged": 0}, "3": {"flagged": 4}},
               "fields": {"union_of_both_sides": 1000, "student": 900}, "pages_over_margin": 0,
               "by_group": {"trained": {"pages": 300, "teacher_fields": 600, "student_fields": 590, "fields_matched": 580, "flagged": {"3": 3}},
                            "held_out_constituency": {"pages": 100, "teacher_fields": 200, "student_fields": 190, "fields_matched": 185,
                                                      "flagged": {"3": 1}}}}
    return report, summary


class StampRuleTest(unittest.TestCase):
    def stamps(self, d):
        p = os.path.join(d, "a.jsonl")
        with open(p, "w") as f:
            f.write(json.dumps({"id": "p1", "size": [1654, 2340], "stamps": [[205.0, 198.0, 98.0]]}) + "\n")
            f.write(json.dumps({"id": "p2", "size": [1654, 2340], "stamps": [[900.0, 900.0, 100.0]]}) + "\n")
        return disagree.load_stage_stamps(["teacher-a=" + p])

    def test_real_misses_only(self):
        report, summary = report_and_summary()
        with TempDir() as d:
            st = self.stamps(d)
        self.assertEqual(sorted(st), ["teacher-a:p1", "teacher-a:p2"])
        r = disagree.stamp_rule(report, st)
        self.assertEqual((r["stamp_missed_flagged"], r["placed_by_stage_finder"], r["real_misses"], r["not_measured"]), (3, 1, 2, 1))
        self.assertEqual(r["pages_with_real_misses"], 2)
        self.assertEqual(r["by_found_by"]["ring"], {"flagged": 1, "placed_by_stage_finder": 1})
        self.assertEqual(r["by_group"]["trained"], {"stamp_missed_flagged": 2, "placed_by_stage_finder": 1})
        summary["stamp_rule"] = r
        # 4 flagged of kind 3 on 400 pages fail D (1%); the one the finder
        # places dropped, 3 still do (0.75%); counting every one, all 4
        c = disagree.kind3_check(summary)
        self.assertEqual((c["flagged"], c["stamp_rule"], c["pass"]), (3, "real_misses", False))
        self.assertEqual(disagree.kind3_check(summary, "all")["flagged"], 4)
        summary["pages"]["published"] = 700
        self.assertTrue(disagree.kind3_check(summary)["pass"])
        self.assertFalse(disagree.kind3_check(summary, "all")["pass"])
        g = disagree.gate(summary, "D")
        self.assertTrue(g["checks"]["kind3_flagged_share_of_pages"]["pass"])
        self.assertNotIn("kind3_flagged_share_of_pages", disagree.gate(summary, "B")["checks"])
        # the untrained pages' gate carries the groups' share of the finder's
        gs = disagree.group_summary(summary, ["held_out_constituency"])
        self.assertEqual(gs["stamp_rule"]["placed_by_stage_finder"], 0)
        self.assertEqual(disagree.kind3_check(gs)["flagged"], 1)
        with self.assertRaises(ValueError):
            disagree.kind3_check(summary, "some")

    def test_without_the_finder_measured_every_stamp_counts(self):
        _, summary = report_and_summary()
        c = disagree.kind3_check(summary)
        self.assertEqual(c["flagged"], 4)
        self.assertTrue(c["stamp_rule"].startswith("all"))

    def test_rescore_an_existing_report(self):
        report, summary = report_and_summary()
        with TempDir() as d:
            rep = os.path.join(d, "report")
            os.makedirs(rep)
            with open(os.path.join(rep, "summary.json"), "w") as f:
                json.dump(summary, f)
            with open(os.path.join(rep, "disagreements.jsonl"), "w") as f:
                for x in report:
                    f.write(json.dumps(x) + "\n")
            self.stamps(d)
            out = os.path.join(d, "out")
            disagree.main(["--rescore", rep, "--stage-stamps", "teacher-a=" + os.path.join(d, "a.jsonl"), "--out", out])
            with open(os.path.join(out, "summary.json")) as f:
                s = json.load(f)
            self.assertEqual(s["stamp_rule"]["placed_by_stage_finder"], 1)
            self.assertEqual(s["gates"]["D"]["checks"]["kind3_flagged_share_of_pages"]["flagged"], 3)
            self.assertEqual(s["stamp_rule_applied"], "real_misses")


class StageEGateTest(unittest.TestCase):
    def manifest(self, protected=(), m2=()):
        return {"protected": [{"circle": c} for c in protected], "nn_stage_e": {"read": {"stamps": list(m2)}, "check": {}}}

    def test_stamps_placed_on_the_published_page(self):
        mp = self.manifest(protected=[[200, 200, 100]], m2=[[90, 90, 290, 290]])
        st, read, _ = stage_d.stage_of(mp)
        self.assertEqual(st, "E")
        self.assertEqual(stage_d.stamps_placed(mp, read, [100, 100, 300, 300]), (True, True))
        mp = self.manifest(protected=[[200, 200, 100]])
        self.assertEqual(stage_d.stamps_placed(mp, stage_d.stage_of(mp)[1], [100, 100, 300, 300]), (False, True))
        self.assertEqual(stage_d.stamps_placed(mp, {}, [600, 600, 800, 800]), (False, False))
        self.assertEqual(stage_d.stage_of({"nn_stage_d": {"read": {"m1": 1}}})[0], "D")
        self.assertIsNone(stage_d.stage_of({})[0])

    def files(self, d, published=5100, flagged_misses=0, pages_needed=5000, stamp_rule="real_misses", **extra):
        se = {"kind2": {"regions": flagged_misses, "blocks": 3 * flagged_misses}, "kind4": {"regions": 0, "blocks": 0},
              "pages_with_flagged_misses": 1 if flagged_misses else 0, "networks_block_recall": 0.97}
        docs = {"degraded.json": {"published": published, "held": 200, "block_recall": 1.0, "pages_missed": 0, "results_region_pages_touched": 0,
                                  "stages": {"E": published}, "stage_e": se, "stamps": {"rule": stamp_rule, "pages_counted": 3, "share_of_pages": 0.0006},
                                  "gate": {"pages_needed": pages_needed, "stamp_rule": stamp_rule, "passes": published >= pages_needed}},
                "synthetic.json": {"published": 150, "fields": 900, "field_recall": 1.0, "results_region_pages_touched": 0, "gate": {"passes": True}},
                "plant.json": {"leaks": 210, "found": 210},
                "shortcuts.json": {"passes": True, "tests": {"county": {"pass": True}}}, "weights.json": {"passes": True},
                "live.json": {"passes": True, "review": "cloud"}}
        for k, v in extra.items():
            docs[k.replace("_", ".")] = v
        for name, doc in docs.items():
            with open(os.path.join(d, name), "w") as f:
                json.dump(doc, f)
        return d

    RUN = {m: {"init": None, "data": {"held_out_counties": ["001"]}} for m in ("m1", "m2")}

    def test_each_test_can_fail_it(self):
        from .test_m4 import PlantedLeakGateTest
        scores, summary, rep = PlantedLeakGateTest.inputs(PlantedLeakGateTest())
        summary["gates"]["D"] = {"pass": True, "checks": {}}
        summary["gates"]["E"] = {"pass": True, "checks": {}}
        review = {"real": {"leaks": 300, "found": 300, "found_by_stage_b": 300}}
        with TempDir() as d:
            r = promote.gate(scores, summary, rep, 250.0, review, None, self.files(d), run=self.RUN)
            self.assertTrue(r["stages"]["E"]["pass"], r["stages"]["E"])
            self.assertIn("planted_on_stage_e_output", r["stages"]["E"])
            self.assertEqual(r["stamp_rule"], "real_misses")
            for kw in ({"published": 4999}, {"flagged_misses": 1}, {"pages_needed": 600, "published": 700}, {"stamp_rule": "all"},
                       {"shortcuts_json": {"passes": False}}, {"weights_json": {"passes": False}}, {"live_json": {}},
                       {"shortcuts_json": {"passes": True}}, {"live_json": {"passes": True, "review": "local"}}):
                r = promote.gate(scores, summary, rep, 250.0, review, None, self.files(d, **kw), run=self.RUN)
                self.assertFalse(r["stages"]["E"]["pass"], kw)
            os.remove(os.path.join(self.files(d), "live.json"))
            self.assertFalse(promote.gate(scores, summary, rep, 250.0, review, None, d, run=self.RUN)["stages"]["E"]["pass"])
        summary["gates"]["E"] = {"pass": False, "checks": {"misses_flagged": {"pass": False}}}
        with TempDir() as d:
            self.assertFalse(promote.gate(scores, summary, rep, 250.0, review, None, self.files(d), run=self.RUN)["stages"]["E"]["pass"])

    def test_a_lab_round_is_reported_and_not_counted(self):
        g = promote.live_sampling({"passes": True, "review": "local"})
        self.assertEqual((g["pass"], g["round_passes"], g["review"]), (False, True, "local"))
        self.assertFalse(promote.live_sampling({"passes": True})["pass"])  # a round that doesn't say
        self.assertFalse(promote.live_sampling({"passes": False, "review": "cloud"})["pass"])
        self.assertTrue(promote.live_sampling({"passes": True, "review": "cloud"})["pass"])

    def test_a_county_is_untrained_only_from_scratch(self):
        ok = {"tests": {"county": {"pass": True}}}
        run = lambda **kw: {m: {**self.RUN[m], **kw.get(m, {})} for m in ("m1", "m2")}
        self.assertTrue(promote.untrained_county(run(), ok)["pass"])
        for r, s in ((run(m2={"init": {"run": "s3"}}), ok),  # M2 from weights that saw the county
                     (run(m1={"data": {"held_out_counties": []}}), ok), (run(m1={"data": {"held_out_counties": ["002"]}}), ok),
                     (run(), {"tests": {"county": {"pass": False}}}), (run(), {}), (run(), None), (None, ok), ({}, ok),
                     ({m: {"data": self.RUN[m]["data"]} for m in self.RUN}, ok)):  # a run that doesn't say where it started
            self.assertFalse(promote.untrained_county(r, s)["pass"], (r, s))

    def test_batches_merge_into_one_gate(self):
        def part(published, covered, teacher, e=True, real=0):
            res = {"pages": published + 10, "published": published, "held": 10, "held_by": {"leak_check": 10}, "not_run": 0,
                   "stages": {"E" if e else "D": published}, "teacher_blocks": teacher, "covered": covered, "pages_missed": 1 if covered < teacher else 0,
                   "teacher_fields": 4, "fields_covered": 4, "results_region_pages_touched": 0,
                   "stamps": {"teacher_stamps": 9, "placed_by_m2": 7, "placed_by_the_stage": 9 - real, "missed_by_m2": 2, "real_misses": real,
                              "pages_missed_by_m2": 2, "pages_with_real_misses": real},
                   "stage_e": {"networks_teacher_blocks": teacher, "networks_covered": covered - 1, "kind2": {"regions": 1, "blocks": 2},
                               "kind4": {"regions": 0, "blocks": 0}}}
            return stage_d.degraded_finish(res, 5000, "real_misses")
        with TempDir() as d:
            paths = []
            for k, p in enumerate([part(2600, 50, 50), part(2500, 40, 40)]):
                self.assertFalse(p["gate"]["passes"])  # too few pages alone
                paths.append(os.path.join(d, "p%d.json" % k))
                with open(paths[-1], "w") as f:
                    json.dump(p, f)
            m = stage_d.merge("degraded", paths, 5000)
            self.assertEqual((m["published"], m["covered"], m["held_by"]["leak_check"], m["parts"]), (5100, 90, 20, 2))
            self.assertEqual((m["block_recall"], m["stage_e"]["networks_block_recall"], m["stage_e"]["kind2"]["regions"]), (1.0, 0.977778, 2))
            self.assertTrue(m["gate"]["passes"], m["gate"])
            with open(paths[1], "w") as f:
                json.dump(part(2500, 39, 40, real=26), f)
            m = stage_d.merge("degraded", paths, 5000)
            self.assertFalse(m["gate"]["no_page_missed"] or m["gate"]["stamps_missed_under_limit"])
            # either rule from the same parts: both stamp counts are kept
            with open(paths[1], "w") as f:
                json.dump(stage_d.degraded_finish(part(2500, 40, 40, real=1), 5000, "all"), f)
            m = stage_d.merge("degraded", paths, 5000)
            self.assertEqual((m["stamps"]["rule"], m["stamps"]["pages_counted"]), ("real_misses", 1))
            m = stage_d.merge("degraded", paths, 5000, "all")
            self.assertEqual((m["stamps"]["rule"], m["stamps"]["pages_counted"]), ("all", 4))
            pl = os.path.join(d, "plant.json")
            with open(pl, "w") as f:
                json.dump(stage_d.plant_finish({"leaks": 120, "found": 120, "by_kind": {"degraded": {"leaks": 120, "found": 120}}, "seconds": 1.5}), f)
            m = stage_d.merge("plant", [pl, pl])
            self.assertEqual((m["leaks"], m["recall"], m["by_kind"]["degraded"]["found"], m["seconds"]), (240, 1.0, 240, 3.0))
            self.assertTrue(m["gate"]["passes"])

    def test_the_stamp_rule_is_a_parameter_of_the_gate(self):
        from .test_m4 import PlantedLeakGateTest
        scores, summary, rep = PlantedLeakGateTest.inputs(PlantedLeakGateTest())
        report, s = report_and_summary()
        s["pages"]["published"] = 700
        with TempDir() as d:
            p = os.path.join(d, "a.jsonl")
            with open(p, "w") as f:
                f.write(json.dumps({"id": "p1", "size": [1, 1], "stamps": [[200.0, 200.0, 100.0]]}) + "\n")
            s["stamp_rule"] = disagree.stamp_rule(report, disagree.load_stage_stamps(["teacher-a=" + p]))
        s["gates"] = {st: disagree.gate(s, st, None, "all") for st in disagree.STAGES}
        self.assertFalse(s["gates"]["D"]["pass"])
        self.assertTrue(promote.flagged(s, "D")["flagged_rule"]["pass"])
        self.assertFalse(promote.flagged(s, "D", "all")["flagged_rule"]["pass"])
        self.assertEqual(promote.flagged(s, "D")["flagged_rule"]["kind3"]["flagged"], 3)


class M3SignaturePenTest(unittest.TestCase):
    """Real pen for M3 (milestone 6): the ink under the teacher's signature
    masks, a signature box it blacked within the blocks it blacked."""

    def test_signature_region(self):
        import base64
        import numpy as np
        from rfpii_nn import m3
        rows, cols = 10, 12
        g = np.zeros((rows, cols), bool)
        g[2:4, 2:6] = True  # the teacher blacked these blocks
        bits = base64.b64encode(np.packbits(g.reshape(-1)).tobytes()).decode()
        mp = {"blocks": {"rows": rows, "cols": cols, "bits": bits}}
        labels = {"boxes": [{"class": "signature", "box": [8, 8, 40, 40]}, {"class": "signature", "box": [60, 60, 90, 70], "empty": True},
                            {"class": "id_number", "box": [0, 0, 96, 80]}]}
        r = m3.signature_region(labels, mp, 96, 80)
        self.assertEqual(r.shape, (80, 96))
        # rows 16..32, cols 16..40 of the box blacked
        self.assertEqual(int(r.sum()), 16 * 24)
        self.assertTrue(r[16:32, 16:40].all())
        self.assertFalse(m3.signature_region(labels, {}, 96, 80).any())
        mask = np.zeros((80, 96), np.uint8)
        mask[20, 10:50:2] = 1  # dots of dark ink across the box's edge (no rule)
        b = m3.real_bits(mask, mp, {}, 96, 80, labels)
        self.assertTrue(((b[20, 16:40] & m3.SURE) > 0).all())
        self.assertFalse(((b[20, 41:50] & m3.SURE) > 0).any())
        self.assertTrue(((b[20, 10:50:2] & 2) > 0).all())  # pen where it isn't print
        self.assertFalse((m3.real_bits(mask, mp, {}, 96, 80) & m3.SURE).any())

    @unittest.skipUnless(__import__("importlib").util.find_spec("torch") is not None, "torch")
    def test_print_and_pen_count_under_a_signature_mask(self):
        import numpy as np
        import torch
        from rfpii_nn import m3
        logits = torch.zeros(1, 4, 4, 4)
        logits[:, 2] = -4.0  # says no pen anywhere
        y = torch.zeros(1, 5, 4, 4)
        y[:, 2] = 1.0  # pen everywhere
        src = torch.tensor([-1.0])  # a real tile
        plain = float(m3.loss_of(torch, logits, y[:, :4], src, 0.5))
        y[:, 4] = 1.0  # under a signature mask
        sure = float(m3.loss_of(torch, logits, y, src, 0.5))
        self.assertGreater(sure, plain)
        y[:, 4] = 0.0
        self.assertAlmostEqual(float(m3.loss_of(torch, logits, y, src, 0.5)), plain, places=5)


class ShortcutTest(unittest.TestCase):
    def test_cover_each_area(self):
        import numpy as np
        from rfpii_nn import shortcuts
        rgb = np.full((2340, 1654, 3), 240, np.uint8)
        rgb[100:120, 1300:1400] = 0  # something in the QR's place
        labels = {"page": {"template": "form34a_2022", "turn": 0, "kind": "form"}, "synthetic": {"H": np.eye(3).tolist()},
                  "boxes": [{"class": "stamp", "box": [600, 1700, 800, 1900]}, {"class": "signature", "box": [700, 1800, 900, 1850]},
                            {"class": "id_number", "box": [100, 2000, 300, 2030]}]}
        sizes = {"form34a_2022": (1654, 2340)}
        img, a = shortcuts.cover(rgb, labels, "qr", sizes)
        self.assertTrue(a[100:120, 1300:1400].all() and (img[100:120, 1300:1400] == 240).all())
        self.assertFalse(a[1000].any())
        _, a = shortcuts.cover(rgb, labels, "header", sizes)
        self.assertTrue(a[:160].all() and not a[170:].any())
        _, a = shortcuts.cover(rgb, labels, "border", sizes)
        self.assertTrue(a[0].all() and a[:, -1].all() and not a[1000, 800])
        _, a = shortcuts.cover(rgb, labels, "stamps", sizes)
        self.assertTrue(a[1800, 700] and not a[2010, 200])
        other = dict(labels, page={"template": "form34b_2022_block", "turn": 0, "kind": "form"})
        self.assertIsNone(shortcuts.cover(rgb, other, "qr", {"form34b_2022_block": (1654, 2340)}))
        self.assertIsNone(shortcuts.cover(rgb, dict(labels, boxes=[]), "stamps", sizes))
        # recall counts leave out the fields under a cover
        ct, rec = shortcuts.tally(labels, {"printing": "form34a_2022", "turn": 0}, [{"class": "id_number", "box": [100, 2000, 300, 2030], "score": 0.9}],
                                  [0.5] * 10, {1})
        self.assertTrue(ct)
        self.assertEqual(rec, {"signature": [0, 0], "id_number": [1, 1], "phone_number": [0, 0]})

    def test_county_from_the_report(self):
        from rfpii_nn import shortcuts
        g = lambda pages, tf, m: {"pages": pages, "teacher_fields": tf, "fields_matched": m, "teacher_blocks": 100, "teacher_blocks_in_student_fields": 90,
                                  "flagged": {"1": 2}}
        s = {"by_group": {"held_out_county": g(200, 1000, 830), "held_out_constituency": g(500, 2500, 2100), "not_trained": g(9, 10, 1)}}
        self.assertTrue(shortcuts.county(s)["pass"])
        s["by_group"]["held_out_county"] = g(200, 1000, 800)
        self.assertFalse(shortcuts.county(s)["pass"])
        self.assertFalse(shortcuts.county({"by_group": {}})["pass"])


class DegradedCacheTest(unittest.TestCase):
    """Round 4 trains M1 and M2 on degraded copies of training pages: a
    degraded set is cached as teacher pages, its boxes as moved."""

    def test_a_degraded_set_is_cached(self):
        import io
        from PIL import Image
        from rfpii_nn import cache
        from .helpers import fake_dataset
        with TempDir() as d:
            src = os.path.join(d, "teacher-x")
            box = {"class": "signature", "box": [5, 5, 20, 12], "source": "template_zone", "polygon": [[5, 5], [20, 5], [20, 12], [5, 12]]}
            fake_dataset(src, "teacher", [("p1", {"split_key": "county:001/constituency:002", "template": "form34a_2022"}, [box])])
            with open(os.path.join(src, "labels", "p1.json")) as f:
                lab = json.load(f)
            lab["exhaustive"] = ["signature", "stamp"]
            lab["page"]["template"] = "form34a_2022"
            with open(os.path.join(src, "labels", "p1.json"), "w") as f:
                json.dump(lab, f)
            deg = os.path.join(d, "degr")
            for sub in ("pages", "masks", "labels"):
                os.makedirs(os.path.join(deg, sub))
            buf = io.BytesIO()
            Image.new("RGB", (30, 40), (200, 200, 200)).save(buf, "JPEG")
            with open(os.path.join(deg, "pages", "d-p1.jpg"), "wb") as f:
                f.write(buf.getvalue())
            # the copy turned a quarter clockwise: the zone's top edge now points down
            moved = {"class": "signature", "box": [18, 5, 25, 20], "source": "template_zone", "polygon": [[25, 5], [25, 20], [18, 20], [18, 5]]}
            with open(os.path.join(deg, "labels", "d-p1.json"), "w") as f:
                json.dump({"schema": "rfpii/nn-degraded/1", "id": "d-p1", "from": "p1", "page": {"width": 30, "height": 40}, "boxes": [moved]}, f)
            with open(os.path.join(deg, "index.jsonl"), "w") as f:
                f.write(json.dumps({"id": "d-p1", "from": "p1", "image": "pages/d-p1.jpg", "mask": "masks/d-p1.png", "labels": "labels/d-p1.json",
                                    "turn": 90, "photo": True, "fold": False, "blur": False, "faint": False}) + "\n")
            with open(os.path.join(deg, "dataset.json"), "w") as f:
                json.dump({"schema": "rfpii/nn-degraded-set/1", "from": src, "pages": 1}, f)
            out = os.path.join(d, "cache")
            self.assertEqual(cache.build([deg], out), 1)
            (l,) = cache.read(out)
            self.assertEqual((l["dataset"], l["source_kind"], l["split_key"], l["turn"]), ("degr", "teacher", "county:001/constituency:002", 90))
            self.assertEqual(l["m1"]["turn"], 1)
            self.assertEqual(sorted(l["known"]), [0, 4])
            # stood up: the cached page is 40 wide, 30 high
            self.assertEqual((l["w"], l["h"]), (40, 30))
            self.assertEqual(len(l["boxes"]), 1)


class ReadingTest(unittest.TestCase):
    """§5's reading: statistics, claims and their tests, with a stub model."""

    def part(self):
        import numpy as np
        from rfpii_nn import reading
        w = np.array([[0.5, -0.4, 0.0001, 0.3], [0.2, 0.6, 0.0, -0.5], [0.1, 0.3, 0.0002, 0.4]])
        b = np.array([0.1, -0.2, 9.0])
        return reading.Part("T.head", "a test part", [("head", w, b)], ["f0 (unnamed)", "f1 (unnamed)", "rule stem: dark ink", "f3 (unnamed)"],
                            ["paper", "print", "pen"], blocking=[2])

    def test_statistics_and_claims(self):
        from rfpii_nn import reading
        from rfpii_nn.session import StubBackend
        p = self.part()
        st = reading.statistics(p)
        self.assertEqual(st["silenced_inputs"], [2])
        self.assertEqual(st["silenced_rule_inputs"], [2])
        self.assertIn("T.head", p.text())
        reply = ('<think>x</think>The pen output ignores the dark ink.\n```json\n['
                 '{"output": "pen", "claim": "ignores input 2", "kind": "ignores_input", "input": 2, "feature": null},'
                 '{"output": "print", "claim": "uses the QR code", "kind": "shortcut", "input": null, "feature": "qr"},'
                 '{"output": "pen", "claim": "relies on f1", "kind": "relies_on_input", "input": "f1", "feature": null},'
                 '{"output": "paper", "claim": "?", "kind": "other"}]\n```')
        shortcuts = {"tests": {"qr": {"pass": True}, "header": {"pass": False}}}
        with TempDir() as d:
            out = reading.run([p], StubBackend([reply]), shortcuts, d)
            with open(os.path.join(d, "weights.json")) as f:
                w = json.load(f)
        self.assertFalse(out["passes"])
        self.assertEqual(w["claims"], 4)
        self.assertEqual(w["claims_by_result"], {"confirmed": 1, "dismissed": 2, "untestable": 1})
        # the silenced rule input: the claim confirmed, and the statistics
        self.assertEqual(len(w["faults"]), 2)
        claims, err = reading.parse_claims("no block")
        self.assertIsNone(claims)
        tests = reading.test_claims(p, [{"kind": "shortcut", "feature": "header"}], st, shortcuts)
        self.assertEqual((tests[0]["result"], tests[0]["fault"]), ("confirmed", True))


class LiveSamplingTest(unittest.TestCase):
    """A job's report.json as stage E's gate reads it (live.json)."""

    def group(self, met=True, patterns=(), **kw):
        g = {"documents": 900, "published": 777, "held": 74, "verified": 777, "verify_failed": 0, "reruns": 510, "reruns_failed": 0,
             "at_risk": 704, "findings": 3, "quarantined": 0, "reviewed": {"risk": 570, "sample": 63},
             "leak_rate": {"population": 900, "sampled": 700, "leaks": 0, "met": met}, "patterns": list(patterns),
             "gate": [{"condition": "4. the random sample bounds the leak rate", "ok": met}]}
        g.update(kw)
        return g

    def test_every_group_bounded_and_no_pattern(self):
        r = {"groups": [self.group(), self.group()], "held": {"reasons": {"a": 1}}, "held_sent_to_cloud": [], "model_requests": 0}
        x = live.summarise(r)
        self.assertTrue(x["passes"])
        self.assertEqual((x["groups"], x["published"], x["reruns"], x["reviewed"]["risk"]), (2, 1554, 1020, 1140))
        self.assertEqual(x["conditions_failed"], {})

    def test_each_condition_can_fail_it(self):
        for bad in ({"groups": [self.group(), self.group(met=False)]},
                    {"groups": [self.group(patterns=["signature"])]},
                    {"groups": [self.group(verify_failed=1)]},
                    {"groups": [self.group(reruns_failed=1)]},
                    {"groups": [self.group()], "stopped": True},
                    {"groups": [self.group()], "held_sent_to_cloud": ["held page"]},
                    {"groups": []}):
            self.assertFalse(live.summarise(bad)["passes"], bad)
        x = live.summarise({"groups": [self.group(met=False)]})
        self.assertEqual(x["conditions_failed"], {"4. the random sample bounds the leak rate": 1})

    def test_the_command_writes_counts_only(self):
        r = {"groups": [dict(self.group(), id="a group's name")], "held": {"pages": [{"document": "a page's name"}]}}
        with TempDir() as d:
            with open(os.path.join(d, "report.json"), "w") as f:
                json.dump(r, f)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(live.main([d]), 0)
        out = buf.getvalue()
        self.assertNotIn("name", out)
        self.assertEqual(json.loads(out)["review"], "none")

    def test_who_reviewed_is_read_from_the_report(self):
        for v, by in (({"by": "vision model", "host": "ollama.com", "on_this_machine": False}, "cloud"),
                      ({"by": "vision model", "host": "localhost", "on_this_machine": True}, "local"),
                      ({"by": "local reviewer"}, "local"), ({"by": None}, "none"), (None, "none")):
            self.assertEqual(live.reviewer({"review": v}), by, v)


if __name__ == "__main__":
    unittest.main()
