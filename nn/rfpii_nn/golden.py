"""Golden vectors for the Rust loader (NEURAL.md §4: pre-processing
defined once, tested twice; milestone 4).

Fixed inputs, two synthetic pages (`nn/tests/fixtures/nn/page-*.jpg`, made
by `rfpii dataset synth`: no real page), go through `rfpii_nn.pre` here
and through `rust/src/nn.rs` in `rust/tests/nn_golden.rs`:

- **the input tensors**, byte for byte: the SHA-256 of each float32 tensor
  (M1's, M2's at 768 and 1,280 px, R1's for fixed boxes) and of the page
  stood up. These need no weights, so the Rust test always runs them;
- **M3's and M4's inputs** (milestone 5), byte for byte: the SHA-256 of
  each of a page's 512 px tiles as M3 reads them (`m3.tiles`,
  `m3.tile_input`), and of M4's strip for each fixed box on the page stood
  up, with its width and region (`m4.strip_input`);
- **the outputs**, with real weights: M1's logits and answer, M2's boxes at
  its registered thresholds, a sample of its raw outputs, and R1's
  probabilities for fixed boxes, from Python's ONNX Runtime; with `--ink`,
  M3's probabilities at sample points of its first tile and the share of
  each tile's owned mask, and M4's probabilities at sample columns and
  its slots for each fixed box. The weights
  are not in git: the Rust test runs this part only when
  `RFPII_NN_MODELS` names a folder whose files have the SHA-256s recorded
  here, and says it skipped otherwise. Tolerances (`TOLERANCE`): the same
  runtime version on one thread, so differences come only from the order
  of floating-point sums.

    python3 -I nn/run.py rfpii_nn.golden --out nn/tests/fixtures/nn/golden.json [--models RUN] [--reviewer RUN] [--ink RUN]
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

from . import models, pre

FIXTURES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "fixtures", "nn")
# page file, the turn it is read with (its content stands turned this much
# clockwise), and boxes on the page stood up for R1
PAGES = [
    ("page-a.jpg", 0, [[100.0, 700.0, 300.0, 760.0], [420.5, 650.2, 470.9, 664.8], [3.0, 2.0, 60.0, 30.0]]),
    ("page-b.jpg", 270, [[150.0, 900.0, 420.0, 990.0], [500.0, 1200.0, 560.0, 1216.0], [950.0, 1340.0, 1016.0, 1400.0]]),
]
SIDES = [768, 1280]
TOLERANCE = {"logits_abs": 1e-3, "probability_abs": 1e-4, "box_px": 0.15, "score_abs": 2e-4, "mask_marked_share": 1e-4}


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def tensors(rgb, turn, boxes):
    from . import m3, m4
    up = pre.turn_upright(rgb, turn)
    out = {"shape": list(rgb.shape), "upright_sha256": sha(up), "m1": sha(pre.m1_input(rgb)), "m2": {}, "r1": sha(pre.r1_input(up, boxes))}
    for s in SIDES:
        x, scale = pre.m2_input(up, s)
        out["m2"][str(s)] = {"shape": list(x.shape), "scale": scale, "sha256": sha(x)}
    h, w = rgb.shape[:2]
    out["m3_tiles"] = [{"tile": list(t), "owned": list(o), "sha256": sha(m3.tile_input(rgb, t))} for t, o in m3.tiles(w, h)]
    strips = []
    for b in boxes:
        x, r = m4.strip_input(up, b)
        strips.append({"box": b, "region": list(r), "width": int(x.shape[2]), "sha256": sha(x)})
    out["m4_strips"] = strips
    return out


def ink_outputs(rgb, turn, boxes, ink_dir):
    """M3's and M4's outputs on a page, from Python's ONNX Runtime on one
    thread."""
    from . import m3, m4
    s3, s4 = m3.session(os.path.join(ink_dir, "m3.onnx")), m4.session(os.path.join(ink_dir, "m4.onnx"))
    h, w = rgb.shape[:2]
    ts = m3.tiles(w, h)
    p = s3.run(["ink"], {"image": m3.tile_input(rgb, ts[0][0])})[0][0]
    pts = [((k * 37) % 512, (k * 101) % 512) for k in range(16)]
    out = {"m3_samples": [[y, x, [round(float(p[c, y, x]), 6) for c in range(4)]] for y, x in pts]}
    bits, recs = m3.read_page(s3, rgb)
    out["m3_tiles"] = [{"tile": list(t), "sha256": hsh, "marked": int((bits[o[1]:o[3], o[0]:o[2]] > 0).sum())} for t, o, hsh in recs]
    up = pre.turn_upright(rgb, turn)
    strips = []
    for b in boxes:
        x, r = m4.strip_input(up, b)
        z = s4.run(["slots"], {"strip": x})[0][0]
        cols = list(range(0, x.shape[2], max(1, x.shape[2] // 8)))
        strips.append({"samples": [[c, round(float(z[0, c]), 6), round(float(z[1, c]), 6)] for c in cols],
                       "slots": m4.to_page(m4.decode(z[0], z[1]), r, x.shape[2])})
    out["m4"] = strips
    return out


def outputs(rgb, turn, boxes, m_dir, r_dir):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    mk = lambda p: ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    run = json.load(open(os.path.join(m_dir, "run.json"), encoding="utf-8"))
    th = run["m2"]["thresholds"]
    side = run["m2"]["recipe"].get("side", pre.M2_SIDE)
    m1 = mk(os.path.join(m_dir, "m1.onnx"))
    o1 = m1.run(None, {"image": pre.m1_input(rgb)})
    out = {"m1_logits": [[round(float(v), 6) for v in o[0]] for o in o1], "m1": models.m1_answer(o1[0][0], o1[1][0], o1[2][0])}
    up = pre.turn_upright(rgb, turn)
    x, scale = pre.m2_input(up, side)
    hm, ltrb = mk(os.path.join(m_dir, "m2.onnx")).run(None, {"image": x})
    uh, uw = up.shape[:2]
    out["m2_boxes"] = models.decode(hm[0], ltrb[0], th, scale=scale, size=(uw, uh))
    c, h, w = hm.shape[1:]
    pts = [(k % c, (k * 7) % h, (k * 13) % w) for k in range(12)]
    out["m2_samples"] = [[k, y, x_, round(float(hm[0, k, y, x_]), 6), [round(float(ltrb[0, j, y, x_]), 5) for j in range(4)]] for k, y, x_ in pts]
    if r_dir:
        z = mk(os.path.join(r_dir, "r1.onnx")).run(None, {"crops": pre.r1_input(up, boxes)})[0]
        out["r1_p"] = [[round(float(v), 6) for v in row] for row in models.softmax(z)]
    return out


def file_sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.golden", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", help="a run with m1.onnx, m2.onnx and run.json: the outputs part")
    ap.add_argument("--reviewer", help="a run with r1.onnx (default: --models, if it has one)")
    ap.add_argument("--ink", help="a folder with m3.onnx and m4.onnx: M3's and M4's outputs")
    a = ap.parse_args(argv)
    import cv2
    cv2.setNumThreads(1)
    doc = {"about": "golden vectors of rfpii_nn.pre and the models' outputs, for rust/tests/nn_golden.rs (rfpii_nn.golden)",
           "tolerance": TOLERANCE, "sides": SIDES, "r1": [pre.R1_H, pre.R1_W, pre.R1_GROW], "pages": []}
    r_dir = a.reviewer or (a.models if a.models and os.path.exists(os.path.join(a.models, "r1.onnx")) else None)
    if a.models:
        doc["models"] = {k: file_sha(os.path.join(a.models, k + ".onnx")) for k in ("m1", "m2")}
        if r_dir:
            doc["models"]["r1"] = file_sha(os.path.join(r_dir, "r1.onnx"))
    if a.ink:
        doc["ink_models"] = {k: file_sha(os.path.join(a.ink, k + ".onnx")) for k in ("m3", "m4")}
    for name, turn, boxes in PAGES:
        path = os.path.join(FIXTURES, name)
        rgb = pre.read(path)
        page = {"file": name, "sha256": file_sha(path), "turn": turn, "boxes": boxes, "tensors": tensors(rgb, turn, boxes)}
        if a.models:
            page["outputs"] = outputs(rgb, turn, boxes, a.models, r_dir)
        if a.ink:
            page["ink_outputs"] = ink_outputs(rgb, turn, boxes, a.ink)
        doc["pages"].append(page)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(json.dumps({"pages": len(doc["pages"]), "models": doc.get("models")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
