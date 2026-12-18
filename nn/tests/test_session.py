"""A weight-space session driven by a stub model: the loop, the budget,
the answer and the log, with no language model needed."""

import importlib.util
import json
import os
import unittest

import numpy as np

from rfpii_nn import inkset, sandbox, session, stem, wsp

from .helpers import TempDir, fake_inkset

HAVE_TORCH = importlib.util.find_spec("torch") is not None
UNISOLATED = not all(sandbox.isolation_available().values())  # tests only: no isolation where there is none


class PromptTest(unittest.TestCase):
    def test_the_source_is_read_from_the_repository(self):
        src = session.source_text()
        for fn in ("pub fn dark_ink", "pub fn color_ink", "pub fn rule_lines", "pub fn ink_bits", "pub fn adaptive_inv",
                   "pub fn rule_len"):
            self.assertIn(fn, src)
        self.assertIn("da * da + db * db > 81", src)  # the thresholds come with the code
        self.assertIn("adaptive_inv(&util::gaussian(gray, 3)?, 25, 12.0)", src)

    def test_replies_are_parsed(self):
        r = "<think>\nmaybe ```python\nprint('no')\n```\n</think>\n\nHere:\n```python\nx = 1\n```\nthen\n```python\nprint(x)\n```\nDONE"
        self.assertEqual(session.code_of(r), "print(x)\n")
        self.assertTrue(session.done_of(r))
        self.assertIsNone(session.code_of("<think>```python\nprint(1)\n```</think> nothing"))
        self.assertFalse(session.done_of("<think>DONE</think> not yet"))
        cut = "</think>\n```python\nx = 1\ny = [1,\n  2,\n  3"
        self.assertIsNone(session.code_of(cut))
        self.assertEqual(session.cut_code(cut), ("x = 1", 3))
        self.assertIsNone(session.cut_code("</think>\n```python\nx = 1\n```"))
        self.assertTrue(session.same_code("x = 1\ny = 2\n", "x = 1\n\ny  = 2"))
        self.assertFalse(session.same_code("x = 1\ny = 2\n", "x = 1\nz = [3, 4, 5]\n"))
        self.assertFalse(session.same_code("b = -50.0", "b = 50.0"))
        long = "".join(f"W['l{i}.w'] = np.zeros(3)\n" for i in range(40))
        self.assertTrue(session.same_code(long, long.replace("l3.w", "l3.b")))
        tb = ('Traceback (most recent call last):\n  File "/x/sandbox_kernel.py", line 176, in <module>\n'
              '    exec(compile(msg["code"], "<cell>", "exec"), G)\n    ~~~~^^^^^^\n  File "<cell>", line 3, in <module>\nNameError: y')
        self.assertEqual(session.trim_traceback(tb), 'Traceback (most recent call last):\n  File "<cell>", line 3, in <module>\nNameError: y')


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class StubSessionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TempDir()
        d = self.tmp.__enter__()
        self.sets = inkset.open_sets([fake_inkset(os.path.join(d, "ink"), n=3)])
        self.out = os.path.join(d, "session")

    def tearDown(self):
        self.tmp.__exit__()

    def test_a_session_writes_tries_and_submits(self):
        replies = [
            "<think>\nGrey first.\n</think>\n\n```python\nW['gray.w'][0, :, 0, 0] = [0.299, 0.587, 0.114]\n"
            "r = try_run(W, 'grey only')\nprint('agreement', r['dark']['agreement'], 'left', r['left'])\n```",
            "<think>\nhm\n</think>\n\nI will think about it.",
            "```python\nW['gray.w'][0, :, 0, 0] = [0.299, 0.587, 0.114]\nr = try_run(W, 'grey only')\n"
            "print('agreement', r['dark']['agreement'], 'left', r['left'])\n```",
            "```python\nprint(probe(W, [0], ['gray'])[0]['channels']['gray']['max'])\nW['dark.b'][0] = -3.0\n"
            "submit(W, 'grey, and nothing marked')\n```\nDONE",
        ]
        backend = session.StubBackend(replies)
        s = session.Session(backend, self.sets, self.out, tries=5, hours=0.5, unsafe_no_isolation=UNISOLATED)
        summary = s.run()
        self.assertEqual(summary["end"], "done")
        self.assertEqual((summary["turns"], summary["tries_used"]), (4, 1))
        self.assertEqual(summary["answer"], "submitted")
        self.assertEqual(summary["reasons"], "grey, and nothing marked")
        self.assertEqual(summary["weights_changed_from_start"], 4)
        w = stem.load(os.path.join(self.out, "written.npz"))
        self.assertEqual(float(w["dark.b"][0]), -3.0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "tries", "try_01.npz")))
        # what the model was told: the goal and source first, then each result
        self.assertIn("pub fn color_ink", backend.seen[0])
        self.assertIn("Test runs left: 4 of 5", backend.seen[1])
        self.assertIn("Layers of W still all zero (19 of 20): blur, mean_h", backend.seen[1])
        self.assertIn("agreement", backend.seen[1])
        self.assertIn("No ```python block", backend.seen[2])
        self.assertIn("same code as your last reply", backend.seen[3])  # not run again: one test run, not two
        events = [json.loads(l)["event"] for l in open(os.path.join(self.out, "session.jsonl"))]
        for e in ("start", "prompt", "reply", "cell", "try", "probe", "submit", "end"):
            self.assertIn(e, events)
        self.assertIn("test run 1", open(os.path.join(self.out, "transcript.md")).read())

    def test_without_a_submission_the_best_try_is_the_answer(self):
        def replies(turn, last):
            b = [-50.0, 50.0, -50.0][turn] if turn < 3 else 0.0
            return f"```python\nW['dark.b'][0] = {b}\nprint(try_run(W)['try'])\n```"

        s = session.Session(session.StubBackend(replies), self.sets, self.out, tries=3, hours=0.5, max_turns=5,
                            unsafe_no_isolation=UNISOLATED)
        summary = s.run()
        self.assertEqual(summary["tries_used"], 3)
        self.assertEqual(summary["answer"], "best test run (nothing was submitted)")
        self.assertEqual(summary["turns"], 5)
        best = max(summary["tries"], key=lambda t: sum(t[n]["iou"] for n in stem.OUTPUTS))
        w = stem.load(os.path.join(self.out, "written.npz"))
        self.assertEqual(float(w["dark.b"][0]), 50.0 if best["try"] == 2 else -50.0)
        # after the last run, the model is told to submit
        self.assertTrue(np.isfinite(summary["seconds"]))


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class ProbeLeakTest(unittest.TestCase):
    """H7: what probes return can't be put back together into a page, however
    many there are, and a session's probes return few numbers in all."""

    def setUp(self):
        self.tmp = TempDir()
        d = self.tmp.__enter__()
        self.sets = inkset.open_sets([fake_inkset(os.path.join(d, "ink"), n=3)])
        self.s = session.Session(session.StubBackend([]), self.sets, os.path.join(d, "s"), unsafe_no_isolation=UNISOLATED)
        self.s.sandbox.cleanup()  # the tool handlers are called directly, as the sandbox would
        # a blank stem's activations (every channel 0, nothing marked), without PyTorch's time per page
        self.run_torch = wsp.run_torch
        wsp.run_torch = lambda w, rgb, keep=(): {c: np.zeros(rgb.shape[:2], np.float32) for c in [*keep, *stem.OUTPUTS]}

    def tearDown(self):
        wsp.run_torch = self.run_torch
        self.s.log_f.close()
        self.s.md.close()
        self.tmp.__exit__()

    def test_samples_carry_no_positions(self):
        page = self.s.pages.images[0]
        h, w = page.shape[:2]
        flat = page.reshape(-1, 3)
        blank = stem.zeros()  # marks nothing, so "nostem:stamp" is every pixel of the page
        placed, seen = {}, []
        for k in range(1, 41):
            # the old API asked for samples; the probe's number was the seed of the pixels it picked
            r = self.s._probe({"pages": [0], "channels": ["R", "G", "B"], "where": "nostem:stamp", "samples": 256}, blank)
            seen.append(r)
            vals = r[0].get("samples") or {}
            if vals:
                idx = np.random.default_rng(k).choice(np.arange(h * w), size=min(256, h * w), replace=False)
                for j, pos in enumerate(idx[: len(vals["R"])]):
                    placed[int(pos)] = (vals["R"][j], vals["G"][j], vals["B"][j])
        right = sum(1 for pos, v in placed.items() if tuple(float(x) for x in flat[pos]) == v)
        self.assertEqual(right, 0, f"{right} of {h * w} pixels put back in place")

        def lists(x):
            if isinstance(x, dict):
                return [y for v in x.values() for y in lists(v)]
            if isinstance(x, list):
                return [x] + [y for v in x for y in lists(v)]
            return []
        for r in seen:
            self.assertNotIn("samples", r[0])
            self.assertLessEqual(max(len(x) for x in lists(r[0])), 4)  # (tp, fp, fn, tn): nothing per pixel
        self.assertEqual(seen[0], seen[-1])  # the same probe twice: the same statistics, nothing new to gather

    def test_a_session_probes_few_numbers_in_all(self):
        every = list(stem.channels())
        total, refused = 0, False
        for _ in range(400):
            try:
                r = self.s._probe({"pages": [0, 1] * 4, "channels": every, "where": "nostem:dark"}, stem.zeros())
            except RuntimeError as e:
                self.assertIn("left", str(e))
                refused = True
                break
            total += wsp.count_values(r)
        self.assertTrue(refused)
        self.assertLessEqual(total, wsp.PROBE_VALUES)
        self.assertEqual(self.s.probe_values, total)
        self.assertLess(wsp.PROBE_VALUES, 0.02 * 1280 * 905 * 3)  # under 2% of one page's values, at 1,280 px
        with self.assertRaises(ValueError):
            self.s._probe({"pages": list(range(9)), "channels": ["R"]}, stem.zeros())


if __name__ == "__main__":
    unittest.main()
