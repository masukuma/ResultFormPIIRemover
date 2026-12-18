"""The weight-space tools: printer, diff, probe and try (with its budget)."""

import importlib.util
import os
import unittest

import numpy as np

from rfpii_nn import inkset, stem, wsp

from .helpers import TempDir, fake_inkset

HAVE_TORCH = importlib.util.find_spec("torch") is not None


class PrinterTest(unittest.TestCase):
    def test_weights_as_text_with_meanings(self):
        w = stem.zeros()
        w["dark_raw.w"][0, :, 0, 0] = [-8.123456, 8.0]
        w["dark_raw.b"][0] = -92.0
        t = wsp.text(w)
        for l in stem.LAYERS:
            self.assertIn(f"## layer {l.name}:", t)
        self.assertIn("in[1] mean: the 25x25 local mean", t)
        self.assertIn("out[0] dark_raw: [-8.123 8] | -92", t)  # 4 significant figures
        self.assertIn("## layer blur: conv 3x3", t)
        self.assertIn("every weight 0 (kernels 3x3; row i is offset i-1, column j offset j-1)", t)
        w["blur.w"][0, 0, 1, 1] = 1.0
        self.assertIn("    kernel blur<-gray (3x3; row i is offset i-1, column j offset j-1):\n      [0 0 0]\n      [0 1 0]", wsp.text(w, ["blur"]))
        one = wsp.text(w, ["rule_h"])
        self.assertIn("1x33", one)
        self.assertNotIn("## layer gray", one)

    def test_arrays_are_copies(self):
        w = stem.zeros()
        a = wsp.arrays(w)
        a["gray.w"][:] = 1
        self.assertEqual(float(w["gray.w"].sum()), 0.0)
        self.assertEqual(wsp.spec()[0]["name"], "gray")

    def test_diff(self):
        a = stem.zeros()
        b = stem.zeros()
        b["gray.w"][0, 1, 0, 0] = 0.587
        b["rule.b"][0] = -10
        d = wsp.diff(a, b)
        self.assertTrue(d.startswith("2 of %d weights differ" % stem.n_weights()), d)
        self.assertIn("gray.w: 1 of 3 changed", d)
        self.assertIn("gray.w[0, 1, 0, 0] 0 -> 0.587", d)
        self.assertEqual(wsp.changed(a, b), 2)
        self.assertTrue(wsp.diff(a, a).startswith("0 of"))


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TryProbeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TempDir()
        d = self.tmp.__enter__()
        self.sets = inkset.open_sets([fake_inkset(os.path.join(d, "ink"), n=4, groups=("synthetic", "2013-34"))])
        self.pages = wsp.Pages(self.sets, "train")

    def tearDown(self):
        self.tmp.__exit__()

    def test_try_scores_a_copy_and_counts(self):
        events = []
        b = wsp.Budget(self.pages, total=2, log=events.append)
        w = stem.zeros()
        w["dark.b"][0] = 50.0  # everything dark
        r = b.run(w, "all dark")
        w["dark.b"][0] = -50.0  # changing it afterwards changes nothing tried
        self.assertEqual((r["try"], r["left"]), (1, 1))
        self.assertEqual(r["dark"]["recall"], 1.0)
        self.assertLess(r["dark"]["precision"], 0.2)
        self.assertEqual(set(r["iou_by_group"]), {"synthetic", "2013-34"})
        self.assertEqual(float(b.history[0]["weights"]["dark.b"][0]), 50.0)
        b.run(w)
        with self.assertRaises(RuntimeError):
            b.run(w)
        self.assertEqual(len(events), 2)
        # neither passes 99% on every mask, so the higher IoU wins: all dark finds the dark ink
        self.assertEqual(b.best()["try"], 1)

    def test_probe_gives_statistics_not_pixels(self):
        w = stem.zeros()
        w["gray.w"][0, :, 0, 0] = [0.299, 0.587, 0.114]
        r = wsp.probe(w, self.pages, [0, 1], ["gray", "R"], where="nostem:stamp")
        self.assertEqual(len(r), 2)
        s = r[0]
        self.assertEqual(s["channels"]["R"]["max"], "236")
        self.assertEqual(s["count"], 128 * 96)  # a blank stem marks nothing: every pixel
        self.assertEqual(set(s["where_channels"]["gray"]), set(s["channels"]["gray"]))  # the same statistics
        self.assertEqual(set(s["outputs"]), set(stem.OUTPUTS))
        self.assertNotIn("samples", s)
        # a kind of pixel rarer than PROBE_MIN_PIXELS: its count, nothing about its values
        r = wsp.probe(w, self.pages, [0], ["gray", "R"], where="pipe:stamp")
        self.assertEqual(r[0]["count"], 120)  # the violet patch
        self.assertIsNone(r[0]["where_channels"])
        self.assertEqual(wsp.probe(w, self.pages, [0], ["gray"], where="nostem:stamp"),
                         wsp.probe(w, self.pages, [0], ["gray"], where="nostem:stamp"))  # nothing random in it
        with self.assertRaises(ValueError):
            wsp.probe(w, self.pages, [0], ["nope"])
        with self.assertRaises(ValueError):
            wsp.probe(w, self.pages, [99], ["gray"])
        with self.assertRaises(ValueError):
            wsp.probe(w, self.pages, [0], ["gray"], where="fn:ink")
        with self.assertRaises(ValueError):
            wsp.probe(w, self.pages, [0] * 9, ["gray"])
        with self.assertRaises(TypeError):
            wsp.probe(w, self.pages, [0], ["gray"], where="nostem:stamp", samples=256)

    def test_inkset_scores(self):
        st = self.sets[0]
        self.assertEqual(len(st.pages("train")) + len(st.pages("held")), len(st))
        line = st.index[0]
        c = inkset.counts({"stamp": np.zeros(st.mask(line).shape), "dark": (st.mask(line) & 1) * 1.0,
                           "rule": np.ones(st.mask(line).shape)}, st.mask(line))
        s = inkset.summary(c)
        self.assertEqual(s["dark"]["iou"], 1.0)
        self.assertEqual(s["stamp"]["iou"], 0.0)
        self.assertGreater(s["stamp"]["agreement"], 0.98)  # why agreement is no test
        self.assertFalse(inkset.passes(s))  # the rule mask marks everything
        # (the IoU test itself: PassTestTest)


class PassTestTest(unittest.TestCase):
    """M10: the test is each output's IoU against a threshold, not 99%
    agreement, which a blank output reaches wherever ink is rare."""

    def page(self, h=400, w=300):
        """The pipeline's mask of a page with ink in the corpus's shares:
        dark ink 14%, rules 7% (within it), stamp ink 0.5%."""
        bits = np.zeros((h, w), np.uint8)
        bits[: int(h * 0.14), :] |= 1
        bits[: int(h * 0.07), :] |= 2
        bits[h - 6:h - 4, :] |= 4  # 2 rows of 400: 0.5%
        return bits

    def summary(self, pred_of):
        bits = self.page()
        truth = {n: (bits & stem.OUTPUT_BITS[n]) != 0 for n in stem.OUTPUTS}
        return inkset.summary(inkset.counts({n: pred_of(n, truth[n]).astype(np.float32) for n in stem.OUTPUTS}, bits))

    def test_blank_and_full_outputs_fail(self):
        s = self.summary(lambda n, t: np.zeros_like(t))
        self.assertFalse(inkset.passes(s))
        s = self.summary(lambda n, t: np.ones_like(t))
        self.assertFalse(inkset.passes(s))
        # the case the old test let through: dark ink and rules right, stamp ink blank (99.5% agreement)
        s = self.summary(lambda n, t: t if n != "stamp" else np.zeros_like(t))
        self.assertGreater(s["stamp"]["agreement"], 0.99)
        self.assertGreater(s["min_agreement"], 0.99)
        self.assertEqual(s["stamp"]["iou"], 0.0)
        self.assertFalse(inkset.passes(s))
        s = self.summary(lambda n, t: t if n != "stamp" else np.ones_like(t))
        self.assertFalse(inkset.passes(s))

    def test_each_output_against_its_threshold(self):
        self.assertTrue(inkset.passes(self.summary(lambda n, t: t)))
        t = inkset.THRESHOLDS
        self.assertEqual((t["stamp"], t["dark"], t["rule"]), (0.5, 0.95, 0.95))

        def at(iou_of):
            # each output marks its ink and a margin of extra pixels, for a chosen IoU
            def pred(n, truth):
                p = truth.copy()
                extra = int(round(truth.sum() * (1 / iou_of[n] - 1)))
                free = np.flatnonzero(~truth.ravel())[:extra]
                p.ravel()[free] = True
                return p
            return self.summary(pred)
        self.assertTrue(inkset.passes(at({"stamp": 0.51, "dark": 0.951, "rule": 0.951})))
        self.assertFalse(inkset.passes(at({"stamp": 0.49, "dark": 0.99, "rule": 0.99})))
        self.assertFalse(inkset.passes(at({"stamp": 0.9, "dark": 0.94, "rule": 0.99})))
        self.assertFalse(inkset.passes(at({"stamp": 0.9, "dark": 0.99, "rule": 0.94})))
        # the stems' IoUs on the real training pages (nn/stems/scores.json): the hand-written passes, the others not
        def s_of(stamp, dark, rule):
            return {n: {"iou": v, "ink": 1} for n, v in zip(stem.OUTPUTS, (stamp, dark, rule))}
        self.assertTrue(inkset.passes(s_of(0.58132, 0.99177, 0.98923)))
        self.assertFalse(inkset.passes(s_of(0.0, 0.85442, 0.80503)))
        self.assertFalse(inkset.passes(s_of(0.00538, 0.13837, 0.07225)))

    def test_no_ink_to_find_is_no_pass(self):
        bits = np.zeros((50, 50), np.uint8)
        bits[:5] |= 1 | 2
        s = inkset.summary(inkset.counts({n: np.zeros((50, 50)) if n == "stamp" else (bits & stem.OUTPUT_BITS[n]) * 1.0
                                          for n in stem.OUTPUTS}, bits))
        self.assertEqual(s["stamp"]["iou"], 1.0)  # nothing to find, nothing found
        self.assertFalse(inkset.passes(s))  # but nothing was measured


if __name__ == "__main__":
    unittest.main()
