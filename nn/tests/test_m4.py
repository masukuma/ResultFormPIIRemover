"""Milestone 4: the comments rule, the gate over page groups, starting a
round from the last one's weights (a class added), the comments' writing on
synthetic pages, R1's crops, planting and threshold, M2's weight-space
repair tools (the part, its edits, the session with a stub model) and the
golden vectors of the pre-processing that rust/tests/nn_golden.rs checks."""

import importlib.util
import json
import os
import unittest

import numpy as np

from rfpii_nn import disagree, models, pre

from .helpers import TempDir

HAVE_TORCH = importlib.util.find_spec("torch") is not None
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "nn")


def box(cls, b, score=0.9):
    return {"class": cls, "box": list(b), "score": score}


class CommentsRuleTest(unittest.TestCase):
    def test_writing_in_the_comments_box_is_settled(self):
        sig = box("signature", [20, 20, 60, 40], 0.5)
        com = box("comments", [0, 0, 200, 100], 0.9)
        text = box("comment_text", [15, 18, 120, 42], 0.7)
        self.assertTrue(disagree.comment_writing(sig, [sig, com, text]))

    def test_a_signature_read_as_a_signature_stays_flagged(self):
        sig = box("signature", [20, 20, 60, 40], 0.8)
        com = box("comments", [0, 0, 200, 100], 0.9)
        text = box("comment_text", [15, 18, 120, 42], 0.7)
        self.assertFalse(disagree.comment_writing(sig, [sig, com, text]))

    def test_outside_the_comments_box_or_half_covered(self):
        sig = box("signature", [20, 20, 60, 40], 0.5)
        text = box("comment_text", [15, 18, 120, 42], 0.7)
        self.assertFalse(disagree.comment_writing(sig, [sig, box("comments", [300, 0, 400, 100]), text]))
        com = box("comments", [0, 0, 200, 100])
        self.assertFalse(disagree.comment_writing(sig, [sig, com, box("comment_text", [50, 18, 120, 42], 0.7)]))
        self.assertFalse(disagree.comment_writing(box("id_number", [20, 20, 60, 40], 0.5), [com, text]))


class CommentsPolicyTest(unittest.TestCase):
    """The owner's decision of 19 December 2026: in the comments box, a
    signature is masked when the model and the rules both take it for one;
    comment text stays readable."""

    def test_the_rules_take_a_joined_stroke_for_a_signature(self):
        import cv2
        h = 34.6
        sig = np.zeros((60, 220), np.uint8)
        cv2.ellipse(sig, (70, 30), (45, 12), 0, 0, 300, 1, 2)
        cv2.line(sig, (110, 30), (170, 22), 1, 2)
        ok, stroke, letters = disagree.rules_signature(sig > 0, h)
        self.assertTrue(ok)
        self.assertGreaterEqual(stroke, 1.4)
        # block capitals: letter-sized pieces, no stroke wider than a letter
        caps = np.zeros((60, 320), np.uint8)
        for i, c in enumerate("NODISPU"):
            cv2.putText(caps, c, (8 + 42 * i, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 1, 2)
        self.assertFalse(disagree.rules_signature(caps > 0, h)[0])
        # a straight line struck across is not a signature
        line = np.zeros((60, 300), np.uint8)
        cv2.line(line, (5, 30), (290, 33), 1, 3)
        self.assertFalse(disagree.rules_signature(line > 0, h)[0])
        self.assertEqual(disagree.rules_signature(np.zeros((10, 10), bool), h), (False, 0.0, 0))

    def test_the_template_comments_area_is_the_comments_box_too(self):
        sig = box("signature", [20, 220, 60, 240], 0.5)
        text = box("comment_text", [15, 218, 120, 242], 0.7)
        self.assertFalse(disagree.in_comments(sig, [sig, text]))
        self.assertTrue(disagree.in_comments(sig, [sig, text], area=[0, 200, 300, 300]))
        self.assertTrue(disagree.comment_writing(sig, [sig, text], area=[0, 200, 300, 300]))
        self.assertFalse(disagree.in_comments(box("id_number", [20, 220, 60, 240]), [], area=[0, 200, 300, 300]))

    def test_form_34a_names_its_comments_area_and_text_height(self):
        root = os.path.join(os.path.dirname(__file__), "..", "..", "templates")
        th, com = disagree.template_values(os.path.join(root, "form34a_2022", "template.yaml"))
        self.assertEqual(th, 34.6)
        self.assertEqual(len(com), 4)
        self.assertEqual(disagree.template_values(os.path.join(root, "form34b_2022_block", "template.yaml"))[1], None)


class PlantedLeakGateTest(unittest.TestCase):
    """The gate for B and C (the owner's decision): gold targets, the
    flagged rule and every planted leak found, at least 199 of them."""

    def inputs(self, sig=0.95, ids=0.995, phone=0.995, ct=0.996, names=2, k1_pass=True):
        f = lambda r: {"recall@0.3": r}
        scores = {"synthetic": {"fields_teacher_on_its_published_pages": {"signature": f(0.94), "id_number": f(0.785), "phone_number": f(0.957)},
                                "fields_student_on_the_same_pages": {"signature": f(sig), "id_number": f(ids), "phone_number": f(phone)},
                                "page_class_and_turn": {"student": {"class_and_turn": {"accuracy": ct}}},
                                "collateral": {"student_names_touched_published": names, "teacher_names_touched": 2,
                                               "student_regions_touched_published": 0, "teacher_regions_touched": 0}}}
        g = {"pass": k1_pass, "checks": {"pages_over_margin": {"pass": k1_pass}}}
        summary = {"gates": {"B": g, "C": g}}
        return scores, summary, {"identical": 500, "pages_in_both": 500, "different": 0}

    def test_everything_met_and_every_planted_leak_found(self):
        from rfpii_nn import promote
        self.assertEqual(promote.PLANTED_NEEDED, 199)
        scores, summary, rep = self.inputs()
        review = {"real": {"leaks": 200, "found": 200, "found_by_stage_b": 199}}
        r = promote.gate(scores, summary, rep, 250.0, review)
        self.assertTrue(r["stages"]["C"]["pass"])
        self.assertFalse(r["stages"]["B"]["pass"])  # stage B missed one
        self.assertFalse(promote.gate(scores, summary, rep, 250.0, {"real": {"leaks": 150, "found": 150, "found_by_stage_b": 150}})["stages"]["C"]["pass"])

    def test_each_part_can_fail_it(self):
        from rfpii_nn import promote
        review = {"real": {"leaks": 300, "found": 300, "found_by_stage_b": 300}}
        for kw in ({"ids": 0.98}, {"ct": 0.99}, {"names": 3}, {"k1_pass": False}):
            scores, summary, rep = self.inputs(**kw)
            r = promote.gate(scores, summary, rep, 250.0, review)
            self.assertFalse(r["stages"]["B"]["pass"] or r["stages"]["C"]["pass"], kw)
        scores, summary, rep = self.inputs()
        self.assertFalse(promote.gate(scores, summary, rep, 2500.0, review)["stages"]["C"]["pass"])
        self.assertFalse(promote.gate(scores, summary, rep, 250.0, None)["stages"]["C"]["pass"])


class GroupGateTest(unittest.TestCase):
    def summary(self):
        g = lambda pages, over, t, s, m, f1: {"pages": pages, "pages_over_margin": over, "teacher_fields": t, "student_fields": s,
                                             "fields_matched": m, "flagged": {"1": f1}}
        return {"by_group": {"trained": g(900, 3, 3000, 3010, 2990, 12), "not_trained": g(100, 0, 400, 401, 399, 1)}}

    def test_sums_the_groups_asked(self):
        s = disagree.group_summary(self.summary(), ["not_trained"])
        self.assertEqual(s["pages"]["published"], 100)
        self.assertEqual(s["pages_over_margin"], 0)
        self.assertEqual(s["fields"], {"union_of_both_sides": 402, "student": 401})
        self.assertEqual(s["kinds"]["1"]["flagged"], 1)
        both = disagree.group_summary(self.summary(), ["trained", "not_trained", "missing"])
        self.assertEqual(both["pages"]["published"], 1000)
        self.assertEqual(both["pages_over_margin"], 3)

    def test_gate_on_a_group_and_against_the_last_round(self):
        s = disagree.group_summary(self.summary(), ["not_trained"])
        g = disagree.gate(s, "B")
        self.assertTrue(g["pass"])
        worse = {"kinds": {"1": {"flagged": 0}}, "fields": {"union_of_both_sides": 402}}
        g = disagree.gate(s, "B", previous=worse)
        self.assertFalse(g["checks"]["not_worse_than_last_round"]["pass"])
        self.assertFalse(disagree.gate(disagree.group_summary(self.summary(), ["trained"]), "B")["pass"])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class InitFromTest(unittest.TestCase):
    def test_a_round_starts_from_the_last_and_grows_the_heatmap(self):
        import torch
        from rfpii_nn import train
        small = dict(widths=(8, 8, 8, 8, 8), fpn=8, head=8, blocks=(0, 0, 0, 0, 0))
        old = models.build_m2(classes=models.CLASSES_S0, **small)
        new = models.build_m2(classes=len(models.CLASSES), **small)
        with TempDir() as d:
            torch.save({"state": old.state_dict()}, os.path.join(d, "m2.pt"))
            before = {k: v.clone() for k, v in new.state_dict().items()}
            got = train.init_from(torch, new, d, "m2")
            self.assertEqual(sorted(got["grown"]), ["hm_out.bias", "hm_out.weight"])
            sd, od = new.state_dict(), old.state_dict()
            for k, v in od.items():
                self.assertTrue(torch.equal(sd[k][: v.shape[0]] if v.ndim else sd[k], v), k)
            self.assertTrue(torch.equal(sd["hm_out.weight"][models.CLASSES_S0:], before["hm_out.weight"][models.CLASSES_S0:]))
            self.assertIsNone(train.init_from(torch, new, None, "m2"))
            other = models.build_m2(classes=len(models.CLASSES), widths=(8, 8, 8, 8, 16), fpn=8, head=8, blocks=(0, 0, 0, 0, 0))
            with self.assertRaises(ValueError):
                train.init_from(torch, other, d, "m2")


class CommentTextTest(unittest.TestCase):
    def test_pen_in_the_comments_box_outside_the_fields(self):
        from rfpii_nn import cache
        h, w = 100, 200
        mask = np.zeros((h, w), np.uint8)
        mask[50:62, 30:150] = 2          # a line of writing
        mask[22:38, 22:58] = 2           # a signature's pen, in its own field
        mask[5:8, 170:174] = 2           # a speck: too small
        labels = {"boxes": [{"class": "comments", "box": [10, 10, 190, 90]}, {"class": "signature", "box": [20, 20, 60, 40]}]}
        self.assertEqual(cache.comment_text_boxes(labels, mask), [[30, 50, 150, 62]])
        self.assertEqual(cache.comment_text_boxes({"boxes": []}, mask), [])
        self.assertEqual(cache.comment_text_boxes(labels, None), [])


class R1CropTest(unittest.TestCase):
    def test_crop_and_tensor(self):
        rgb = np.full((500, 400, 3), 255, np.uint8)
        rgb[100:130, 50:250] = 0
        c = pre.r1_crop(rgb, [50, 100, 250, 130])
        g = pre.R1_GROW * 500
        cw, ch = 250 + np.ceil(g) - (50 - np.ceil(g)), 130 + np.ceil(g) - (100 - np.ceil(g))
        s = min(pre.R1_W / cw, pre.R1_H / ch)
        self.assertEqual(c.shape, (min(pre.R1_H, round(ch * s)), min(pre.R1_W, round(cw * s)), 3))
        t = pre.r1_input(rgb, [[50, 100, 250, 130], [0, 0, 3, 3], [390, 490, 400, 500]])
        self.assertEqual(t.shape, (3, 3, pre.R1_H, pre.R1_W))
        self.assertEqual(t.dtype, np.float32)
        self.assertEqual(float(t[0, :, -1, -1].max()), 0.0)  # padding is mid grey
        self.assertAlmostEqual(float(t[1].max()), 2.0, places=5)  # white
        self.assertEqual(pre.r1_input(rgb, []).shape, (0, 3, pre.R1_H, pre.R1_W))


class PlantTest(unittest.TestCase):
    def page(self):
        h, w = 200, 400
        ink = np.zeros((h, w), bool)
        for k in range(10):  # ten digits, 12 px tall
            ink[20:32, 40 + 14 * k:46 + 14 * k] = True
        ink[120:150, 60:200:3] = True  # a signature's strokes
        grid = np.zeros((h // 8, w // 8), bool)
        fields = [{"class": "id_number", "box": [38, 18, 182, 34]}, {"class": "signature", "box": [58, 118, 202, 152]}]
        for f in fields:
            c0, c1 = disagree_span(f["box"][0], f["box"][2], grid.shape[1])
            r0, r1 = disagree_span(f["box"][1], f["box"][3], grid.shape[0])
            grid[r0:r1, c0:c1] = True
        return ink, grid, fields

    def test_writing_shows_only_where_unmasked(self):
        from rfpii_nn import review
        ink, grid, fields = self.page()
        for f in fields:
            self.assertEqual(review.writing(ink, grid, f["box"]), (0, 0))
        px, glyphs = review.writing(ink, np.zeros_like(grid), fields[0]["box"])
        self.assertEqual((px, glyphs), (10 * 12 * 6, 10))
        self.assertTrue(review.shows("id_number", px, glyphs, fields[0]["box"]))
        self.assertFalse(review.shows("phone_number", px, 7, fields[0]["box"]))

    def test_planted_leaks_show_and_the_rest_stay_masked(self):
        from rfpii_nn import review
        ink, grid, fields = self.page()
        planted_any = 0
        for seed in range(40):
            g, planted = review.plant(grid, ink, fields, np.random.default_rng(seed))
            self.assertFalse((g & ~grid).any())  # only ever takes masks away
            done = {k for k, _ in planted}
            planted_any += len(planted)
            for k, f in enumerate(fields):
                px, glyphs = review.writing(ink, g, f["box"])
                self.assertEqual(review.shows(f["class"], px, glyphs, f["box"]), k in done, (seed, k))
        self.assertGreater(planted_any, 10)

    def test_check_threshold_finds_every_validation_leak(self):
        from rfpii_nn import review
        p = np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1], [0.6, 0.3, 0.1], [0.97, 0.02, 0.01]])
        y = np.array([0, 1, 2, 0])
        th, res = review.choose_threshold(p, y, np.array(["real", "real", "synthetic", "synthetic"]))
        self.assertEqual(th, 0.4)
        self.assertEqual(res["real"], {"leaks": 1, "found": 1, "ok": 1, "false_finds": 0})
        self.assertEqual(res["synthetic"]["found"], 1)
        th2, _ = review.choose_threshold(p, np.array([0, 0, 0, 0]), np.array(["real"] * 4))
        self.assertEqual(th2, 0.5)
        low = review.find_thresholds_of([0.4] * len(models.CLASSES))
        for c, t in zip(models.CLASSES, low):
            self.assertEqual(t, 0.15 if c in review.FIELDS else 0.4)


def disagree_span(lo, hi, n):
    from rfpii_nn import review
    return review.block_span(lo, hi, n)


class RepairToolsTest(unittest.TestCase):
    F = 4

    def part(self):
        from rfpii_nn import m2wsp
        C = len(models.CLASSES)
        w = np.zeros((C, self.F))
        b = np.full(C, -6.0)
        sig = models.CLASSES.index("signature")
        w[sig, 0] = 12.0
        w[sig, 1] = 12.0
        return m2wsp.Part(w, b, [0.3] * C)

    def test_edit_and_diff(self):
        from rfpii_nn import m2wsp
        p = self.part()
        q = p.edit([{"what": "weight", "class": "signature", "channel": 0, "value": 0},
                    {"what": "threshold", "class": "phone_number", "value": 0.5}])
        self.assertEqual(p.w[models.CLASSES.index("signature"), 0], 12.0)
        ch = m2wsp.changed(p, q)
        self.assertEqual([(c["what"], c["class"]) for c in ch], [("weight", "signature"), ("threshold", "phone_number")])
        self.assertEqual(ch[0]["to"], 0.0)
        for bad in ({"what": "threshold", "class": "signature", "value": 1.5}, {"what": "weight", "class": "signature", "channel": 9, "value": 1},
                    {"what": "scale", "class": "signature", "value": 1}, {"what": "bias", "class": "signature", "value": float("nan")}):
            with self.assertRaises(ValueError):
                p.edit([bad])
        with self.assertRaises(ValueError):
            p.edit([{"what": "bias", "class": "no_such_class", "value": 1}])
        self.assertEqual(p.n(), len(models.CLASSES) * (self.F + 2))
        self.assertIn("class 0 signature: b=-6 th=0.3 w=[12, 12, 0, 0]", m2wsp.text(p))

    def test_parse_edit(self):
        from rfpii_nn import m2wsp
        e, err = m2wsp.parse_edit("<think>```json\n[1]\n```</think>\nSo:\n```json\n[{\"what\": \"bias\", \"class\": \"signature\", \"value\": -7}]\n```")
        self.assertIsNone(err)
        self.assertEqual(e, [{"what": "bias", "class": "signature", "value": -7}])
        self.assertEqual(m2wsp.parse_edit('```json\n{"edits": [{"what": "bias"}]}\n```')[0], [{"what": "bias"}])
        self.assertIsNotNone(m2wsp.parse_edit("no block")[1])
        self.assertIsNotNone(m2wsp.parse_edit("```json\n[}\n```")[1])
        self.assertIsNotNone(m2wsp.parse_edit("```json\n[]\n```")[1])

    def prep(self, d):
        """A prepared repair: one page whose feature 0 marks the fault's
        signature, feature 1 an agreed one, one regression page."""
        from rfpii_nn import m2wsp
        part = self.part()
        os.makedirs(os.path.join(d, "pages"))
        H = W = 16
        ltrb = np.full((4, H, W), 6.0, np.float16)
        pages = []
        for role, cells in (("fault", [(0, 3, 3), (1, 11, 11)]), ("regression", [(1, 8, 4)])):
            f = np.zeros((self.F, H, W), np.float16)
            for k, y, x in cells:
                f[k, y, x] = 1
            name = role + ".npz"
            np.savez(os.path.join(d, "pages", name), f=f, ltrb=ltrb)
            hm = np.einsum("cf,fhw->chw", part.w, f.astype(np.float64)) + part.b[:, None, None]
            got = models.decode(hm, ltrb, list(part.th), size=(W * 4, H * 4))
            by = {(int((b["box"][1] + b["box"][3]) / 8), int((b["box"][0] + b["box"][2]) / 8)): b for b in got}
            faults = [{"cls": "signature", "box": by[(y, x)]["box"], "score": 0.99} for k, y, x in cells if k == 0]
            teacher = [{"class": "signature", "box": by[(y, x)]["box"]} for k, y, x in cells if k == 1]
            pages.append({"file": name, "role": role, "scale": 1.0, "size": [W * 4, H * 4], "orig": [W * 4, H * 4], "turn": 0,
                          "teacher": teacher, "faults": faults})
        with open(os.path.join(d, "prep.json"), "w") as f:
            json.dump({"fault": "comments_signature", "words": "a test fault", "part": part.to_json(), "pages": pages}, f)
        return m2wsp.Prep(d)

    def test_score_and_session(self):
        from rfpii_nn import m2wsp
        from rfpii_nn.session import StubBackend
        with TempDir() as d:
            prep = self.prep(os.path.join(d, "prep"))
            self.assertEqual(prep.score(prep.part), {"fault_boxes": 1, "fixed": 0, "agreed_fields": 2, "agreed_lost": 0, "field_boxes_new": 0,
                                                     "field_boxes": 3, "passes": False})
            off_both = prep.score(prep.part.edit([{"what": "bias", "class": "signature", "value": -20}]))
            self.assertEqual((off_both["fixed"], off_both["agreed_lost"], off_both["passes"]), (1, 2, False))
            replies = ["<think>all of it</think>\n```json\n[{\"what\": \"bias\", \"class\": \"signature\", \"value\": -20}]\n```",
                       "```json\n" + json.dumps([{"what": "weight", "class": "signature", "channel": k, "value": 0} for k in range(4)]) + "\n```",
                       "no edit here",
                       "```json\n[{\"what\": \"weight\", \"class\": \"signature\", \"channel\": 0, \"value\": 0}]\n```\nDONE"]
            backend = StubBackend(replies)
            out = os.path.join(d, "session")
            s = m2wsp.session(os.path.join(d, "prep"), backend, out, tries=5)
            self.assertEqual(s["end"], "done")
            self.assertEqual(s["tries_used"], 2)  # too many numbers, then no edit: neither is tried
            self.assertEqual(s["best"]["fixed"], 1)
            self.assertEqual(s["best"]["changes"], [{"what": "weight", "class": "signature", "channel": 0, "from": 12.0, "to": 0.0}])
            self.assertIn("at most 1 may change", backend.seen[2])
            self.assertIn("No edit was tried", backend.seen[3])
            with open(os.path.join(out, "answer.json")) as f:
                self.assertEqual(json.load(f)["score"]["passes"], True)
            self.assertEqual(oct(os.stat(out).st_mode & 0o777), "0o700")


class RegistryTest(unittest.TestCase):
    def run_dir(self, d, m2_bytes, repair=None):
        import hashlib
        os.makedirs(d)
        exp, run = {}, {}
        for k, data in (("m1", b"m1 weights"), ("m2", m2_bytes)):
            with open(os.path.join(d, k + ".onnx"), "wb") as f:
                f.write(data)
            exp[k] = {"onnx": k + ".onnx", "sha256": hashlib.sha256(data).hexdigest(), "opset": 17, "max_abs_diff": 0.0,
                      "same_answers": True, "checked_inputs": 2}
            run[k] = {"created": "now", "recipe_file": k + "-r1.json", "seed": 1, "commit": "c", "versions": {}, "params": 1,
                      "init": {"run": "s0", "file": k + ".pt", "sha256": "0" * 64, "grown": []},
                      "data": {"train_pages": 2, "val_pages": 1, "train_by_source": {}, "data_list_sha256": "0" * 64}}
        run["m2"]["recipe"] = {"side": 1280, "classes": 10}
        run["m2"]["thresholds"] = [0.4] * 10
        if repair:
            run["m2"]["repair"] = repair
        for name, doc in (("export.json", exp), ("run.json", run)):
            with open(os.path.join(d, name), "w") as f:
                json.dump(doc, f)
        return d

    def test_round_versions_the_reviewer_and_a_repair(self):
        import hashlib
        from rfpii_nn import registry
        with TempDir() as d:
            s1 = self.run_dir(os.path.join(d, "s1"), b"m2 weights")
            r1 = os.path.join(d, "r1")
            os.makedirs(r1)
            with open(os.path.join(r1, "r1.onnx"), "wb") as f:
                f.write(b"r1 weights")
            with open(os.path.join(r1, "r1_export.json"), "w") as f:
                json.dump({"onnx": "r1.onnx", "sha256": hashlib.sha256(b"r1 weights").hexdigest(), "max_abs_diff": 0.0, "same_answers": True}, f)
            with open(os.path.join(r1, "r1_run.json"), "w") as f:
                json.dump({"recipe_file": "r1.json", "seed": 3, "params": 5, "crops": 10, "train": {}, "val": {}, "check_threshold": 0.2}, f)
            reg = os.path.join(d, "registry.json")
            out = registry.add(reg, s1, "S_1", "A", 1, "host:/w", reviewer=r1)
            by = {m["model"]: m for m in out["models"]}
            self.assertEqual(sorted(by), ["M1", "M2", "R1"])
            self.assertEqual(by["M2"]["input"], {"side": 1280})
            self.assertEqual(by["M2"]["classes"], list(models.CLASSES))
            self.assertEqual(by["M2"]["trained_from"]["run"], "s0")
            self.assertEqual(by["R1"]["check_threshold"], 0.2)
            self.assertEqual(by["R1"]["find_thresholds"], [0.15, 0.15, 0.15] + [0.4] * 7)
            self.assertEqual(by["R1"]["card"], "nn/cards/r1-s1.md")
            # S_1': M2 repaired, M1 its round's own (not added again)
            fix = {"from": "s1", "changes": [{"what": "bias", "class": "signature", "from": -1.0, "to": -1.5}]}
            out = registry.add(reg, self.run_dir(os.path.join(d, "s1r"), b"m2 repaired", repair=fix), "S_1'", "A", 1, "host:/w")
            got = [(m["model"], m["version"]) for m in out["models"]]
            self.assertEqual(got, [("M1", "S_1"), ("M2", "S_1"), ("M2", "S_1'"), ("R1", "S_1")])
            rep = [m for m in out["models"] if m["version"] == "S_1'"][0]
            self.assertEqual(rep["repair"], fix)
            self.assertEqual(rep["card"], "nn/cards/m2-s1-repaired.md")


class GoldenVectorsTest(unittest.TestCase):
    """rust/tests/nn_golden.rs checks Rust against these: here, that Python
    still makes them (re-make with `rfpii_nn.golden` if `pre` changes on
    purpose)."""

    def test_pre_processing_matches_the_fixtures(self):
        from rfpii_nn import golden
        with open(os.path.join(FIXTURES, "golden.json"), encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(doc["r1"], [pre.R1_H, pre.R1_W, pre.R1_GROW])
        self.assertEqual(doc["sides"], golden.SIDES)
        for page in doc["pages"]:
            path = os.path.join(FIXTURES, page["file"])
            self.assertEqual(golden.file_sha(path), page["sha256"])
            self.assertEqual(golden.tensors(pre.read(path), page["turn"], page["boxes"]), page["tensors"], page["file"])


if __name__ == "__main__":
    unittest.main()
