"""Milestone 5: M3's tiles (each pixel owned by one tile, the mask's hash),
its network's size and outputs; M4's strip, its decoding into slots and
the rules on them; the margin's exemption for agreed signatures (the
owner's decision of 19 December 2026); M3 and M4 in the registry."""

import hashlib
import importlib.util
import json
import os
import random
import unittest

import numpy as np

from rfpii_nn import disagree, m3, m4

from .helpers import TempDir

HAVE_TORCH = importlib.util.find_spec("torch") is not None


class M3TilesTest(unittest.TestCase):
    def test_every_pixel_is_owned_by_one_tile(self):
        for w, h in ((300, 200), (512, 512), (513, 1000), (1654, 2339), (2339, 1654)):
            own = np.zeros((h, w), np.int32)
            for t, o in m3.tiles(w, h):
                x0, y0, x1, y1 = t
                self.assertTrue(x1 - x0 <= m3.TILE and y1 - y0 <= m3.TILE)
                ox0, oy0, ox1, oy1 = o
                # a tile owns only what it reads, away from its cut edges
                self.assertTrue(x0 <= ox0 < ox1 <= x1 and y0 <= oy0 < oy1 <= y1)
                own[oy0:oy1, ox0:ox1] += 1
            self.assertTrue((own == 1).all(), (w, h))

    def test_the_overlap_is_split_in_its_middle(self):
        st = m3.starts(1000)
        self.assertEqual(st, [0, 448, 488])
        self.assertEqual(m3.owned(st, 1000), [(0, 480), (480, 724), (724, 1000)])

    def test_tile_input_pads_by_repeating_the_edge(self):
        rgb = np.zeros((10, 20, 3), np.uint8)
        rgb[:, -1] = 200
        x = m3.tile_input(rgb, (0, 0, 20, 10), tile=32)
        self.assertEqual(x.shape, (1, 3, 32, 32))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue((x[0, :, :, 19:] == 200).all())
        self.assertTrue((x[0, :, 10:, :19] == 0).all())

    def test_bits_and_their_hash(self):
        p = np.zeros((4, 2, 3), np.float32)
        p[1, 0, 0] = 0.9  # print
        p[2, 0, 1] = 0.6  # pen
        p[3, 1, 2] = 0.51  # stamp
        p[2, 1, 2] = 0.7  # and pen under it
        b = m3.bits_of(p)
        self.assertEqual(b.tolist(), [[1, 2, 0], [0, 0, 6]])
        want = hashlib.sha256(b.tobytes() + (3).to_bytes(4, "little") + (2).to_bytes(4, "little")).hexdigest()
        self.assertEqual(m3.tile_sha(b), want)
        self.assertNotEqual(m3.tile_sha(b), m3.tile_sha(b.T.copy()))

    @unittest.skipUnless(HAVE_TORCH, "torch not installed")
    def test_the_network_reads_any_size_and_gives_four_channels(self):
        import torch
        model = m3.build_m3()
        self.assertLess(m3.n_params(model), 120_000)
        with torch.no_grad():
            y = model(torch.full((1, 3, 96, 160), 230.0))
        self.assertEqual(tuple(y.shape), (1, 4, 96, 160))


class M4StripTest(unittest.TestCase):
    def test_strip_box_and_size(self):
        self.assertEqual(m4.strip_box([100, 50, 300, 90], 1000, 1000), (88, 46, 312, 94))
        self.assertEqual(m4.strip_box([0, 0, 50, 20], 40, 30), (0, 0, 40, 22))
        self.assertEqual(m4.strip_size(224, 48), (224, 48))
        self.assertEqual(m4.strip_size(2000, 48), (m4.MAX_W, 48))
        self.assertEqual(m4.strip_size(10, 96), (5, 48))

    def test_strip_input_is_darkness_48_high(self):
        rgb = np.full((200, 400, 3), 255, np.uint8)
        rgb[100:120, 150:160] = 0
        x, r = m4.strip_input(rgb, [140, 95, 260, 125])
        self.assertEqual(x.shape[:2], (1, m4.STRIP_H))
        self.assertEqual(x.dtype, np.float32)
        self.assertAlmostEqual(float(x.min()), 0.0)
        self.assertGreater(float(x.max()), 0.9)
        self.assertEqual(r, (131, 92, 269, 128))

    def test_decode_cuts_touching_characters_and_drops_specks(self):
        n = 40
        p_in = np.zeros(n, np.float32)
        p_cut = np.zeros(n, np.float32)
        p_in[2:20] = 0.9  # two characters touching, cut at 11
        p_cut[11] = 0.8
        p_cut[12] = 0.7  # not a second cut: within 2 of a higher one
        p_in[24:30] = 0.9  # a third
        p_in[34:36] = 0.9  # a speck (2 columns)
        self.assertEqual(m4.decode(p_in, p_cut), [(2, 11), (12, 20), (24, 30)])
        self.assertEqual(m4.to_page([(2, 11)], (100, 0, 180, 48), 40), [[104.0, 122.0]])

    def test_the_rules_on_slots(self):
        s = {"hide": 3, "phone_tail": 6}
        rnd = random.Random(5)
        for _ in range(50):
            h = m4.choose_hidden(8, "id", rnd, s)
            self.assertTrue(m4.rule_met(8, "id", h, s), h)
            h = m4.choose_hidden(10, "phone", rnd, s)
            self.assertTrue(m4.rule_met(10, "phone", h, s), h)
            self.assertTrue(all(i >= 4 for i in h))
        self.assertEqual(m4.choose_hidden(8, "id", rnd, dict(s, full_ids=True)), list(range(8)))
        self.assertFalse(m4.rule_met(8, "id", [0, 1, 2], s))  # five visible in a row
        self.assertFalse(m4.rule_met(10, "phone", [0, 6, 8], s))  # the prefix hidden
        self.assertEqual(m4.PLAUSIBLE, {"id_number": (6, 9), "phone_number": (9, 11)})


class AgreedSignatureTest(unittest.TestCase):
    """§0's margin at stage B: a whole signature the model and the rules
    both take for one doesn't count (the owner's decision of 19 December
    2026); every other addition does."""

    class Stub:
        def __init__(self, sig):
            self.sig = sig
            self.asked = []

        def rules_signature(self, b):
            self.asked.append(b)
            return self.sig, 3.2, 1

    def test_only_signatures_both_readings_agree_on(self):
        yes, no = self.Stub(True), self.Stub(False)
        leak = {"type": "possible_leak", "cls": "signature", "student_box": [0, 0, 80, 30]}
        self.assertTrue(disagree.agreed_signature(dict(leak), yes))
        self.assertFalse(disagree.agreed_signature(dict(leak), no))
        self.assertEqual(yes.asked, [[0, 0, 80, 30]])
        # in the comments box both were asked already
        self.assertTrue(disagree.agreed_signature({"type": "comments_signature", "cls": "signature"}, no))
        # a number, or any other kind, always counts
        self.assertFalse(disagree.agreed_signature({"type": "possible_leak", "cls": "id_number", "student_box": [0, 0, 9, 9]}, yes))
        self.assertFalse(disagree.agreed_signature({"type": "missed_number", "cls": "signature", "student_box": [0, 0, 9, 9]}, yes))
        d = dict(leak)
        disagree.agreed_signature(d, yes)
        self.assertEqual((d["rules_signature"], d["stroke_text_heights"], d["letters"]), (True, 3.2, 1))


class InkRegistryTest(unittest.TestCase):
    def test_m3_and_m4_are_added_with_the_version(self):
        from rfpii_nn import registry
        with TempDir() as d:
            for key, data, extra in (("m3", b"m3 weights", {"same_marks_per_million": 999990}), ("m4", b"m4 weights", {"same_slots": True})):
                run = os.path.join(d, key)
                os.makedirs(run)
                with open(os.path.join(run, key + ".onnx"), "wb") as f:
                    f.write(data)
                exp = dict({"onnx": key + ".onnx", "sha256": hashlib.sha256(data).hexdigest(), "opset": 17, "max_abs_diff": 1e-6}, **extra)
                with open(os.path.join(run, "export-%s.json" % key), "w") as f:
                    json.dump(exp, f)
                rec = {"recipe": {"seed": 5}, "commit": "c", "versions": {}, "data_list_sha256": "0" * 64, "params": 7, "finished": "now"}
                rec.update({"tiles": 10, "tiles_by_source": {"synthetic": 6, "real": 4}} if key == "m3" else {"strips": {"synthetic": 9, "real": 3}})
                with open(os.path.join(run, "run.json"), "w") as f:
                    json.dump({key: rec}, f)
            reg = os.path.join(d, "registry.json")
            out = registry.add(reg, os.path.join(d, "m3"), "S_3", "A", 3, "host:/w", ink=[os.path.join(d, "m3"), os.path.join(d, "m4")])
            by = {m["model"]: m for m in out["models"]}
            self.assertEqual(sorted(by), ["M3", "M4"])
            self.assertEqual(by["M3"]["card"], "nn/cards/m3-s3.md")
            self.assertEqual(by["M3"]["data"]["tiles"], 10)
            self.assertEqual(by["M4"]["data"]["strips"], {"synthetic": 9, "real": 3})
            self.assertEqual(by["M4"]["onnx"]["sha256"], hashlib.sha256(b"m4 weights").hexdigest())
            self.assertEqual(by["M3"]["stage"], "A")
            self.assertEqual(by["M4"]["kept_at"], "host:%s/m4.onnx" % os.path.abspath(os.path.join(d, "m4")))


if __name__ == "__main__":
    unittest.main()


class StageDGateTest(unittest.TestCase):
    """Stage D's gate (the owner's decision of 19 December 2026): the gold
    targets, §6.3's rule for D and the three degraded-copy tests."""

    def files(self, d, published=650, missed=0, touched=0, recall=1.0, leaks=210, found=210):
        for name, doc in (("degraded.json", {"published": published, "held": 40, "block_recall": recall, "pages_missed": missed,
                                             "results_region_pages_touched": touched,
                                             "gate": {"pages_needed": 600, "passes": published >= 600 and not missed and not touched}}),
                          ("synthetic.json", {"published": 150, "fields": 900, "field_recall": 1.0, "results_region_pages_touched": 0,
                                              "gate": {"passes": True}}),
                          ("plant.json", {"leaks": leaks, "found": found})):
            with open(os.path.join(d, name), "w") as f:
                json.dump(doc, f)
        return d

    def test_each_test_can_fail_it(self):
        from rfpii_nn import promote
        from .test_m4 import PlantedLeakGateTest
        scores, summary, rep = PlantedLeakGateTest.inputs(PlantedLeakGateTest())
        summary["gates"]["D"] = {"pass": True, "checks": {}}
        review = {"real": {"leaks": 300, "found": 300, "found_by_stage_b": 300}}
        with TempDir() as d:
            r = promote.gate(scores, summary, rep, 250.0, review, self.files(d))
            self.assertTrue(r["stages"]["D"]["pass"], r["stages"]["D"])
            for kw in ({"published": 599}, {"missed": 1}, {"touched": 1}, {"leaks": 210, "found": 209}, {"leaks": 150, "found": 150}):
                r = promote.gate(scores, summary, rep, 250.0, review, self.files(d, **kw))
                self.assertFalse(r["stages"]["D"]["pass"], kw)
        r = promote.gate(scores, summary, rep, 250.0, review, None)
        self.assertFalse(r["stages"]["D"]["pass"])
        del summary["gates"]["D"]
        self.assertFalse(promote.gate(scores, summary, rep, 250.0, review)["stages"]["D"]["pass"])


class M3RepairTest(unittest.TestCase):
    """M3's head repaired in weight space (`m3wsp`): an edit tried on the
    prepared pixels, scored on the fault and the guard sample, the best
    passing one kept."""

    def prep(self, d):
        rng = np.random.default_rng(0)
        # pen where input 9 (the stem's dark ink) is high; faint pen has it
        # at 0.6, under the head's bias
        w = np.zeros((4, 11))
        w[2, 9] = 10.0
        b = np.array([0.0, -5.0, -7.0, -5.0])
        guard = np.zeros((400, 11))
        truth = np.zeros((400, 4), bool)
        guard[:100, 9] = 1.0
        truth[:100, 2] = True
        truth[100:, 0] = True
        guard[100:, 9] = rng.uniform(0.0, 0.3, 300)
        fault = np.zeros((50, 11))
        fault[:, 9] = 0.6
        np.savez(os.path.join(d, "pixels.npz"), fault=fault, guard=guard, guard_truth=truth)
        meta = {"fault": "faint_pen", "words": "faint pen", "want": "pen", "part": {"w": w.tolist(), "b": b.tolist()},
                "fault_pixels": 50, "guard_pixels": 400, "class_shares": [0.9, 0.04, 0.05, 0.01]}
        with open(os.path.join(d, "prep.json"), "w") as f:
            json.dump(meta, f)

    def test_score_and_session(self):
        from rfpii_nn import m3wsp
        from rfpii_nn.session import StubBackend
        with TempDir() as d:
            self.prep(d)
            p = m3wsp.Prep(d)
            s0 = p.score(p.part)
            self.assertEqual((s0["right_before"], s0["right"]), (0, 0))
            self.assertFalse(s0["passes"])
            good = p.part.edit([{"what": "bias", "class": "pen", "value": -5.5}])
            s = p.score(good)
            self.assertEqual(s["right"], 50)
            self.assertTrue(s["passes"], s)
            # too far: paper's pixels marked pen too
            self.assertFalse(p.score(p.part.edit([{"what": "bias", "class": "pen", "value": -1.0}]))["passes"])
            with self.assertRaises(ValueError):
                p.part.edit([{"what": "weight", "class": "pen", "input": 11, "value": 1.0}])
            replies = ['```json\n[{"what": "bias", "class": "pen", "value": -1.0}]\n```',
                       '```json\n[{"what": "bias", "class": "pen", "value": -5.5}, {"what": "bias", "class": "stamp", "value": 0}]\n```',
                       'try this ```json\n[{"what": "bias", "class": "pen", "value": -5.5}]\n``` DONE']
            r = m3wsp.session(d, StubBackend(replies), os.path.join(d, "s"), tries=5, hours=1.0)
            self.assertEqual(r["tries_used"], 2)  # the second changes two numbers: refused
            self.assertEqual(r["best"]["changes"], [{"what": "bias", "class": "pen", "from": -7.0, "to": -5.5}])
            self.assertTrue(os.path.exists(os.path.join(d, "s", "answer.json")))

    def test_pen_on_rules_pixels(self):
        """The pen_on_rules fault: pen within a pixel of a printed rule, and
        no pen elsewhere or print alone."""
        from rfpii_nn import m3wsp
        lab = np.zeros((80, 120), np.uint8)
        lab[40, 5:115] = 1           # a printed rule, long enough to be a line
        lab[30:50, 60] |= 2          # a pen stroke crossing it
        lab[10:20, 20] = 2           # pen away from the rule
        rgb = np.full((80, 120, 3), 255, np.uint8)
        got = m3wsp.fault_pixels("pen_on_rules", rgb, lab)
        self.assertTrue(got[39:42, 60].all())
        self.assertFalse(got[10:20, 20].any())
        self.assertFalse(got[40, 5:55].any())
        self.assertIn("pen_on_rules", m3wsp.FAULTS)
