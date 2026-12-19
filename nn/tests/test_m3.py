"""Milestone 3: sampling and safe extraction of the corpus, pre-processing,
M1 and M2 (shapes, targets, decoding, ONNX parity), the shadow's
repeatability check, the disagreement report's kinds and rules, the gate
rule and the gold scorer's matching."""

import base64
import importlib.util
import io
import json
import os
import stat
import unittest
import zipfile

import numpy as np

from rfpii_nn import corpus, models, pre

from .helpers import TempDir

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_ONNX = HAVE_TORCH and importlib.util.find_spec("onnx") is not None and importlib.util.find_spec("onnxruntime") is not None


def kiems(county, const, n, kit="Y3KK12CQ9IA02H8"):
    return "1_34_A_%s%s%04d%03d01_%s_20220809_185704.pdf" % (county, const, n % 10000, n % 1000, kit)


def make_zip(path, members, link=None):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members:
            z.writestr(name, data)
        if link:
            info = zipfile.ZipInfo(link)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, "/etc/passwd")


class CorpusTest(unittest.TestCase):
    def test_member_checks(self):
        ok = zipfile.ZipInfo("x/" + kiems("001", "002", 3))
        self.assertTrue(corpus.check_member(ok).endswith(".pdf"))
        for bad in ("/abs/" + kiems("001", "002", 3), "a/../" + kiems("001", "002", 3), "c:" + kiems("001", "002", 3), "notes.txt",
                    "x\\" + kiems("001", "002", 3)):
            with self.assertRaises(corpus.Refused, msg=bad):
                corpus.check_member(zipfile.ZipInfo(bad))
        link = zipfile.ZipInfo(kiems("001", "002", 4))
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaises(corpus.Refused):
            corpus.check_member(link)
        d = zipfile.ZipInfo("dir/")
        with self.assertRaises(corpus.Refused):
            corpus.check_member(d)

    def test_sample_is_stratified_fixed_and_disjoint(self):
        with TempDir() as d:
            zips = os.path.join(d, "zips")
            os.makedirs(zips)
            for c, n in (("001", 60), ("002", 6), ("003", 30)):
                members = [(kiems(c, "%03d" % (i % 3 + 1), i), b"%PDF-1.4 " + bytes([i % 250])) for i in range(n)]
                make_zip(os.path.join(zips, "c%s.zip" % c), members,
                         link=kiems(c, "009", 999) if c == "001" else None)
            entries, refused = corpus.listing(zips)
            self.assertEqual(len(entries), 96)
            self.assertEqual(refused, {"not a plain file (link or device)": 1})
            a = corpus.sample(entries, 20, minimum=5)
            self.assertEqual(len(a), 20)
            by = {}
            for e in a:
                by[e["county"]] = by.get(e["county"], 0) + 1
            self.assertEqual(by["002"], 5)            # the minimum
            self.assertGreater(by["001"], by["003"])  # the rest in proportion
            self.assertEqual(len({e["constituency"] for e in a if e["county"] == "001"}), 3)  # spread over constituencies
            self.assertEqual([e["file"] for e in a], [e["file"] for e in corpus.sample(entries, 20, minimum=5)])
            b = corpus.sample(entries, 20, minimum=5, skip={e["file"] for e in a} | {e["station"] for e in a})
            self.assertFalse({e["file"] for e in a} & {e["file"] for e in b})
            out = os.path.join(d, "out")
            done = corpus.extract(zips, a, out)
            self.assertEqual(len(done), 20)
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o700)
            f = os.path.join(out, done[0]["path"])
            self.assertEqual(stat.S_IMODE(os.stat(f).st_mode), 0o600)
            with self.assertRaises(corpus.Refused):
                corpus.extract(zips, a, out)  # not empty


class PreTest(unittest.TestCase):
    def test_inputs(self):
        rgb = np.full((300, 200, 3), 255, np.uint8)
        x = pre.m1_input(rgb)
        self.assertEqual(x.shape, (1, 3, pre.M1_SIDE, pre.M1_SIDE))
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), 2.0)         # white
        self.assertAlmostEqual(float(x[0, 0, 0, pre.M1_SIDE - 1]), 0.0)  # padding
        x2, s = pre.m2_input(rgb, 768)
        self.assertEqual(x2.shape[2] % 32, 0)
        self.assertEqual(x2.shape[3] % 32, 0)
        self.assertAlmostEqual(s, 768 / 300)
        # the same bytes give the same tensor
        self.assertTrue(np.array_equal(pre.m1_input(rgb), x))

    def test_turns_move_boxes_with_the_page(self):
        rgb = np.zeros((60, 40, 3), np.uint8)
        rgb[10:20, 5:30] = 255
        box = [5, 10, 30, 20]
        for turn in (0, 90, 180, 270):
            turned = pre.turn_by(rgb, turn)
            # the page as stored stands turned; stand it up: the box comes back
            up = pre.turn_upright(turned, turn)
            self.assertTrue(np.array_equal(up, rgb))
            h, w = turned.shape[:2]
            ys, xs = np.nonzero(turned[..., 0])
            stored = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            self.assertEqual(pre.boxes_upright([stored], w, h, turn)[0], box)
            back = pre.boxes_upright([box], 40, 60, (360 - turn) % 360)[0]
            self.assertEqual(back, stored)


@unittest.skipUnless(HAVE_TORCH, "torch")
class ModelsTest(unittest.TestCase):
    def test_shapes(self):
        import torch
        m1 = models.build_m1(0.5)
        m1.eval()
        with torch.no_grad():
            p, t, k = m1(torch.zeros(2, 3, 128, 128))
        self.assertEqual((p.shape[1], t.shape[1], k.shape[1]), (len(models.PRINTINGS), 4, len(models.KINDS)))
        self.assertLess(sum(x.numel() for x in (m1.printing.weight, m1.turn.weight, m1.kind.weight)), 20000)  # programmable (§2)
        m2 = models.build_m2()
        m2.eval()
        with torch.no_grad():
            hm, ltrb = m2(torch.zeros(1, 3, 128, 96))
        self.assertEqual(tuple(hm.shape), (1, len(models.CLASSES), 32, 24))
        self.assertEqual(tuple(ltrb.shape), (1, 4, 32, 24))
        self.assertEqual(m2.hm_out.weight.shape[:2], (len(models.CLASSES), m2.hm_out.weight.shape[1]))

    def test_targets_and_decoding_agree(self):
        boxes = [(1, 40.0, 30.0, 120.0, 50.0, False), (0, 10.0, 80.0, 90.0, 110.0, False), (2, 0.0, 0.0, 20.0, 20.0, True)]
        hm, ign, reg, wt = models.m2_targets(boxes, 128, 128)
        self.assertEqual(float(hm[1].max()), 1.0)
        self.assertEqual(float(hm[2].max()), 0.0)
        self.assertEqual(float(ign[2].max()), 1.0)
        # a perfect prediction from the targets decodes to the boxes
        logits = np.where(hm >= 0.999, 5.0, -5.0).astype(np.float32)
        ys = (np.arange(32) + 0.5) * 4
        xs = (np.arange(32) + 0.5) * 4
        cy, cx = np.meshgrid(ys, xs, indexing="ij")
        ltrb = np.stack([cx - reg[0], cy - reg[1], reg[2] - cx, reg[3] - cy]).astype(np.float32)
        out = models.decode(logits, ltrb, [0.5] * len(models.CLASSES))
        got = {(d["class"], tuple(d["box"])) for d in out}
        self.assertIn(("id_number", (40.0, 30.0, 120.0, 50.0)), got)
        self.assertIn(("signature", (10.0, 80.0, 90.0, 110.0)), got)
        self.assertEqual(len(out), 2)

    def test_m1_answer(self):
        a = models.m1_answer(np.eye(len(models.PRINTINGS))[2] * 5, np.array([0, 0, 3.0, 0]), np.array([4.0, 0, 0]))
        self.assertEqual((a["printing"], a["turn"], a["kind"]), (models.PRINTINGS[2], 180, "form"))


@unittest.skipUnless(HAVE_TORCH, "torch")
class CheckpointTest(unittest.TestCase):
    def test_a_training_stopped_and_resumed_ends_with_the_same_weights(self):
        import torch
        from rfpii_nn import train

        def run(d, stop=None):
            torch.manual_seed(0)
            rng = np.random.default_rng(0)
            model = torch.nn.Linear(4, 2)
            opt = torch.optim.AdamW(model.parameters(), lr=0.01)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
            ck = train.Checkpoint(torch, os.path.join(d, "m.ckpt"), {"seed": 0}, "data", minutes=0)
            start, losses, _ = ck.load(model, opt, sched, rng)
            for step in range(start, 6):
                if step == stop:
                    return None  # "the container restarted"
                x = torch.from_numpy(rng.normal(size=(8, 4)).astype(np.float32)) + torch.randn(8, 4)
                loss = model(x).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                losses.append(float(loss))
                ck.save(step + 1, model, opt, sched, rng, losses, 0.0)
            ck.done()
            return model.weight.detach().clone(), losses

        with TempDir() as d1, TempDir() as d2:
            whole = run(d1)
            self.assertIsNone(run(d2, stop=3))
            again = run(d2)
            self.assertTrue(torch.equal(whole[0], again[0]))
            self.assertEqual(whole[1], again[1])
            self.assertFalse(os.path.exists(os.path.join(d2, "m.ckpt")))
            # a checkpoint of another recipe is not used
            run(d2, stop=2)
            ck = train.Checkpoint(torch, os.path.join(d2, "m.ckpt"), {"seed": 1}, "data", minutes=0)
            self.assertEqual(ck.load(torch.nn.Linear(4, 2), None, None, None)[0], 0)


@unittest.skipUnless(HAVE_ONNX, "torch, onnx, onnxruntime")
class ExportTest(unittest.TestCase):
    def test_onnx_gives_the_same_answers(self):
        import torch
        from rfpii_nn import train
        torch.manual_seed(0)
        with TempDir() as d:
            m1 = models.build_m1(0.5)
            m2 = models.build_m2()
            torch.save({"state": m1.state_dict(), "recipe": {"width": 0.5}}, os.path.join(d, "m1.pt"))
            torch.save({"state": m2.state_dict(), "recipe": {"side": 256, "classes": len(models.CLASSES)}, "thresholds": [0.3] * len(models.CLASSES)}, os.path.join(d, "m2.pt"))
            rng = np.random.default_rng(1)
            img = rng.integers(0, 255, (300, 210, 3), dtype=np.uint8)
            r = train.export(d, check_images=[img])
            for k in ("m1", "m2"):
                self.assertTrue(r[k]["same_answers"], r)
                self.assertLess(r[k]["max_abs_diff"], 1e-3, r)
                self.assertEqual(len(r[k]["sha256"]), 64)
            # the registry records both by the SHA-256 of their ONNX file
            from rfpii_nn import registry
            run = {}
            for k in ("m1", "m2"):
                run[k] = {"created": "now", "recipe_file": k + ".json", "seed": 1, "commit": "c", "versions": {}, "params": 1,
                          "data": {"train_pages": 2, "val_pages": 1, "train_by_source": {}, "data_list_sha256": "0" * 64}}
            with open(os.path.join(d, "run.json"), "w") as f:
                json.dump(run, f)
            reg = os.path.join(d, "registry.json")
            out = registry.add(reg, d, "S_0", "A", 0, "host:/weights")
            self.assertEqual([(m["model"], m["stage"]) for m in out["models"]], [("M1", "A"), ("M2", "A")])
            self.assertEqual(out["models"][0]["onnx"]["sha256"], r["m1"]["sha256"])
            self.assertEqual(out["models"][1]["card"], "nn/cards/m2-s0.md")
            registry.add(reg, d, "S_0", "A", 0, "host:/weights")  # adding again replaces, never duplicates
            self.assertEqual(len(registry.load(reg)["models"]), 2)
            self.assertEqual(registry.check(reg, d), {"M1 S_0": True, "M2 S_0": True})
            with self.assertRaises(ValueError):
                registry.add(reg, d, "S_0", "Z", 0, "host:/weights")


def pack(grid):
    bits = np.packbits(grid.astype(np.uint8).ravel())
    return {"rows": grid.shape[0], "cols": grid.shape[1], "bits": base64.b64encode(bits.tobytes()).decode()}


class DisagreeTest(unittest.TestCase):
    def page(self, d, pen_box=None):
        """A 400 x 320 page: the teacher masked one ID (blocks under it),
        protected one results region and one stamp; `pen_box` has writing
        left visible."""
        from rfpii_nn import disagree
        w, h = 320, 400
        grid = np.zeros((h // 8, w // 8), bool)
        grid[25:27, 10:20] = True  # the teacher's ID: x 80-160, y 200-216
        mp = {"template": "none", "blocks": pack(grid), "alignment": {"H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "score": 0.9, "inliers": 100},
              "protected": [{"name": "votes", "polygon": [[0, 0], [320, 0], [320, 80], [0, 80]]},
                            {"name": "stamp", "kind": "stamp", "circle": [260, 300, 30], "polygon": [[230, 270], [290, 270], [290, 330], [230, 330]]}]}
        labels = {"page": {"width": w, "height": h, "template": "form34a_2022", "turn": 0, "held": False},
                  "exhaustive": ["signature", "id_number", "phone_number", "stamp", "results_region"],
                  "boxes": [{"class": "id_number", "box": [80, 200, 160, 216], "source": "blocks", "polygon": [[80, 200], [160, 200], [160, 216], [80, 216]]},
                            {"class": "phone_number", "box": [20, 300, 120, 316], "empty": True, "source": "template_zone"},
                            {"class": "results_region", "box": [0, 0, 320, 80], "zone": "votes"},
                            {"class": "stamp", "box": [230, 270, 290, 330], "circle": [260, 300, 30]}]}
        img = np.full((h, w, 3), 240, np.uint8)
        for x0, y0, x1, y1 in [(80, 200, 160, 216)] + ([pen_box] if pen_box else []):
            for i in range(8):  # eight separate digits
                xa = x0 + 4 + i * (x1 - x0 - 8) // 8
                img[y0 + 2:y1 - 2, xa:xa + 3] = 20
        path = os.path.join(d, "p.png")
        import cv2
        cv2.imwrite(path, img)
        return disagree.Page(mp, labels, path, None, {}), labels

    def line(self, boxes, turn=0, printing="form34a_2022"):
        return {"m1": {"printing": printing, "printing_p": 0.9, "turn": turn, "turn_p": 0.9, "kind": "form", "kind_p": 0.9},
                "m2": [{"class": c, "box": b, "score": s} for c, b, s in boxes]}

    def test_kinds_and_rules(self):
        from rfpii_nn import disagree
        th = [0.3] * len(models.CLASSES)
        with TempDir() as d:
            page, labels = self.page(d, pen_box=(20, 300, 120, 316))
            line = self.line([("id_number", [82, 200, 158, 216], 0.9),        # matches the teacher's
                              ("phone_number", [20, 300, 120, 316], 0.8),     # on the empty cell, writing shows: kind 1
                              ("signature", [10, 20, 100, 60], 0.7),          # on the results region: settled
                              ("stamp", [230, 270, 290, 330], 0.9)], turn=90)
            out, agree = disagree.compare_page(line, labels, page, th)
            k1 = [x for x in out if x["kind"] == 1]
            self.assertEqual(len(k1), 2)
            leak = [x for x in k1 if not x["settled"]]
            self.assertEqual(len(leak), 1)
            self.assertEqual(leak[0]["type"], "possible_leak")
            self.assertTrue(leak[0]["on_empty_cell"])
            self.assertEqual([x["rule"] for x in k1 if x["settled"]], ["results region"])
            turn = [x for x in out if x["type"] == "turn"]
            self.assertEqual((turn[0]["kind"], turn[0]["settled"], turn[0]["rule"]), (3, True, "alignment"))
            self.assertEqual(agree["fields_matched"], 1)
            self.assertFalse([x for x in out if x["kind"] == 2])
            # the student misses the teacher's ID: kind 2, flagged
            out, _ = disagree.compare_page(self.line([]), labels, page, th)
            k2 = [x for x in out if x["kind"] == 2]
            self.assertEqual(len(k2), 1)
            self.assertEqual((k2[0]["type"], k2[0]["settled"]), ("student_miss", False))
            # ... unless there was no writing under what the teacher hid
            blank, _ = self.page(d)
            blank.image_path = os.path.join(d, "blank.png")
            import cv2
            cv2.imwrite(blank.image_path, np.full((400, 320, 3), 240, np.uint8))
            out, _ = disagree.compare_page(self.line([]), labels, blank, th)
            k2 = [x for x in out if x["kind"] == 2]
            self.assertEqual((k2[0]["type"], k2[0]["settled"], k2[0]["rule"]), ("teacher_field_no_writing", True, "leak check"))
            # a box over the ID that's too short: kind 4 (extent), flagged as it leaves blocks out
            out, _ = disagree.compare_page(self.line([("id_number", [80, 200, 100, 216], 0.9)]), labels, page, th)
            k4 = [x for x in out if x["kind"] == 4]
            self.assertEqual((len(k4), k4[0]["type"], k4[0]["settled"]), (1, "extent", False))

    def test_stamp_rules_and_ring(self):
        from rfpii_nn import disagree
        with TempDir() as d:
            page, labels = self.page(d)
            self.assertTrue(page.ring_intact([260, 300, 30]))
            self.assertFalse(page.ring_intact([120, 208, 40]))  # the ID's blocks cross this ring
            out, _ = disagree.compare_page(self.line([("stamp", [100, 330, 160, 390], 0.9)]), labels, page, [0.3] * 9)
            extra = [x for x in out if x["type"] == "stamp_extra"]
            self.assertEqual((extra[0]["settled"], extra[0]["rule"]), (True, "stamp ring"))
            missed = [x for x in out if x["type"] == "stamp_missed"]
            self.assertFalse(missed[0]["settled"])

    def test_unpack(self):
        from rfpii_nn import disagree
        g = np.zeros((5, 13), bool)
        g[1, 3] = g[4, 12] = g[0, 0] = True
        self.assertTrue(np.array_equal(disagree.unpack(pack(g)), g))

    def test_gate_counts_flagged_against_the_student(self):
        from rfpii_nn import disagree
        s = {"kinds": {"1": {"flagged": 1}, "2": {"flagged": 3}, "3": {"flagged": 0}},
             "fields": {"union_of_both_sides": 10000, "student": 9000}, "pages": {"published": 1000}, "pages_over_margin": 0}
        b = disagree.gate(s, "B")
        self.assertTrue(b["pass"], b)
        e = disagree.gate(s, "E")
        self.assertFalse(e["pass"])
        self.assertFalse(e["checks"]["misses_flagged"]["pass"])
        s["pages_over_margin"] = 1
        self.assertFalse(disagree.gate(s, "B")["pass"])
        s["pages_over_margin"] = 0
        worse = disagree.gate(s, "B", previous={"kinds": {"1": {"flagged": 0}}, "fields": {"union_of_both_sides": 10000}})
        self.assertFalse(worse["pass"])


class ShadowAndScoreTest(unittest.TestCase):
    def test_repeatability_compare(self):
        from rfpii_nn import shadow
        with TempDir() as d:
            a, b = os.path.join(d, "a.jsonl"), os.path.join(d, "b.jsonl")
            base = {"m1": {"turn": 0}, "m2": [{"class": "signature", "box": [1, 2, 3, 4], "score": 0.5}], "ms": {"total": 1}}
            with open(a, "w") as f:
                for i in range(3):
                    f.write(json.dumps(dict(base, id="p%d" % i)) + "\n")
            with open(b, "w") as f:
                for i in range(3):
                    x = dict(base, id="p%d" % i, ms={"total": 99})  # times differ: still identical
                    if i == 2:
                        x["m2"] = [{"class": "signature", "box": [1, 2, 3, 5], "score": 0.5}]
                    f.write(json.dumps(x) + "\n")
            self.assertEqual(shadow.compare(a, b), {"pages_in_both": 3, "identical": 2, "different": 1})

    def test_greedy_matching(self):
        from rfpii_nn import score
        t = [[0, 0, 10, 10], [20, 0, 30, 10]]
        p = [[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]]
        self.assertEqual(score.greedy(t, p, 0.5), 1)
        r = score.tally([({"boxes": [{"class": "signature", "box": b} for b in t]}, [{"class": "signature", "box": b} for b in p], None)], ("signature",))
        self.assertEqual(r["signature"]["recall@0.3"], 0.5)
        self.assertAlmostEqual(r["signature"]["precision@0.3"], 1 / 3, places=3)


class ResumeTest(unittest.TestCase):
    def test_only_documents_written_whole_are_kept(self):
        import hashlib
        from rfpii_nn import resume
        sha = lambda b: hashlib.sha256(b).hexdigest()
        with TempDir() as d:
            pub = os.path.join(d, "run", "public", "001")
            os.makedirs(pub)
            os.makedirs(os.path.join(d, "run", "review"))
            with open(os.path.join(d, "run", "review", "report.jsonl"), "w") as f:
                f.write('{"ok": false, "file": "x"}\n{"ok": fa')
            ledger = []
            for i, name in enumerate(["good", "cutpdf", "cutmanifest", "lost"]):
                pdf, src = b"%PDF " + name.encode() * 50, b"source " + name.encode()
                m = {"source": {"sha256": sha(src)}, "output": {"pdf_sha256": sha(pdf)}}
                with open(os.path.join(pub, name + ".pdf"), "wb") as f:
                    f.write(pdf[:20] if name == "cutpdf" else pdf)
                with open(os.path.join(pub, name + ".manifest.json"), "w") as f:
                    f.write(json.dumps(m)[:15] if name == "cutmanifest" else json.dumps(m))
                ledger.append(json.dumps({"seq": i, "prev": "0" * 64 if i == 0 else "h%d" % (i - 1), "entry_hash": "h%d" % i,
                                          "source_sha256": sha(src), "output_sha256": sha(pdf)}))
            with open(os.path.join(pub, "orphan.pdf"), "wb") as f:
                f.write(b"%PDF")
            with open(os.path.join(d, "run", "public", "ledger.jsonl"), "w") as f:
                f.write("\n".join(ledger[:3]) + "\n" + ledger[3][:30])  # the last entry cut off
            r = resume.check_run(os.path.join(d, "run"), apply=False)
            self.assertEqual((r["published_kept"], r["published_removed"], r["pdf_without_manifest"]), (1, 3, 1))
            self.assertTrue(r["ledger_last_line_cut"] and r["ledger_chain_ok"])
            self.assertTrue(os.path.exists(os.path.join(pub, "lost.pdf")))  # nothing changed without --apply
            r = resume.check_run(os.path.join(d, "run"), apply=True)
            self.assertEqual(sorted(os.listdir(pub)), ["good.manifest.json", "good.pdf"])
            self.assertFalse(os.path.exists(os.path.join(d, "run", "review")))
            self.assertEqual(len(open(os.path.join(d, "run", "public", "ledger.jsonl")).read().splitlines()), 3)
            self.assertEqual(resume.count(os.path.join(d, "run")), {"published": 1, "held": 0, "total": 1})
            # the sources against the extraction's list
            os.makedirs(os.path.join(d, "src", "001"))
            with open(os.path.join(d, "src", "001", "a.pdf"), "wb") as f:
                f.write(b"abc")
            with open(os.path.join(d, "done.jsonl"), "w") as f:
                f.write(json.dumps({"path": "001/a.pdf", "size": 3, "sha256": sha(b"abc")}) + "\n")
                f.write(json.dumps({"path": "001/b.pdf", "size": 3, "sha256": sha(b"abd")}) + "\n")
            self.assertEqual(resume.check_sources(os.path.join(d, "done.jsonl"), os.path.join(d, "src")), {"sources": 2, "sources_bad": 1})


if __name__ == "__main__":
    unittest.main()
