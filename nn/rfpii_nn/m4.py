"""M4, the character slots (NEURAL.md §2; milestone 5): a 1-D CNN of about
7,400 weights over a 48 px-high strip of one ID or phone number, read left
to right. Per column of the strip it says whether the column is inside a
character and whether it is a cut between two characters; the slots
(each character's start and end) and their number follow (`decode`).

**It never reads what a character is.** It is trained on where the
characters are, never on which they are: synthetic pages (`rfpii dataset
synth`) draw numbers character by character, so their slots are exact;
real crops only through the teacher's own splits where it has them (a
number with some characters hidden, fitted from its hidden blocks:
`slots_from: "hidden_blocks"`), weighted less. No label or output is a
character's value (data minimisation, s.25(d)).

**The strip** (`strip_box`, `strip_input`, shared with `rust/src/nn.rs`):
the number's box on the upright page grown by `GROW_X` of its height left
and right and `GROW_Y` above and below, to whole px inside the page; grey
(OpenCV's RGB to grey); made `STRIP_H` px high keeping its shape
(`INTER_AREA` when shrinking, `INTER_LINEAR` when growing; the width
rounded as Python rounds, at most `MAX_W`); each pixel (255 - v) / 255 in
float32. Its rows are the 48 input channels of the 1-D convolutions.

    python3 -I nn/run.py rfpii_nn.m4 prepare --synthetic DS ... --teacher DS ... --gold G --out STRIPS
    python3 -I nn/run.py rfpii_nn.m4 train --strips STRIPS --recipe nn/recipes/m4.json --out RUN [--init RUN0]
    python3 -I nn/run.py rfpii_nn.m4 export --run RUN
    python3 -I nn/run.py rfpii_nn.m4 measure --run RUN --gold G --teacher-gold T0GOLD --teacher DS ... --manifests ... --out RUN/m4-measure.json
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np

from . import pre
from .dataset import Dataset

STRIP_H = 48
MAX_W = 640
GROW_X = 0.3
GROW_Y = 0.1
THRESHOLD = 0.5
# stored for training: the box grown more, so a strip can be cut from it with jitter
STORE_H = 72
STORE_GROW_X, STORE_GROW_Y = 0.8, 0.3
NUMBERS = ("id_number", "phone_number")
# a count M4 gives that the rules can mask a number by (the pipeline's
# digits: 8 for an ID, 10 for a phone number; one either way)
PLAUSIBLE = {"id_number": (6, 9), "phone_number": (9, 11)}


# --- the strip (shared with rust/src/nn.rs) --------------------------------------------------------

def strip_box(box, w, h, gx=GROW_X, gy=GROW_Y):
    """The strip's region of a page (x0, y0, x1, y1), whole px inside it."""
    bh = max(1.0, box[3] - box[1])
    x0 = min(max(math.floor(box[0] - gx * bh), 0), w - 1)
    y0 = min(max(math.floor(box[1] - gy * bh), 0), h - 1)
    x1 = max(min(math.ceil(box[2] + gx * bh), w), x0 + 1)
    y1 = max(min(math.ceil(box[3] + gy * bh), h), y0 + 1)
    return x0, y0, x1, y1


def strip_size(cw, ch, height=STRIP_H):
    s = height / ch
    return min(MAX_W, max(1, int(round(cw * s)))), height


def strip_grey(grey, height=STRIP_H):
    ch, cw = grey.shape
    nw, nh = strip_size(cw, ch, height)
    if (nw, nh) == (cw, ch):
        return np.ascontiguousarray(grey)
    interp = cv2.INTER_AREA if nh < ch else cv2.INTER_LINEAR
    return cv2.resize(np.ascontiguousarray(grey), (nw, nh), interpolation=interp)


def strip_input(rgb, box):
    """(1, STRIP_H, W) float32, and the strip's region (x0, y0, x1, y1) on
    the page, for an RGB page (upright) and a number's box."""
    h, w = rgb.shape[:2]
    r = strip_box(box, w, h)
    grey = cv2.cvtColor(np.ascontiguousarray(rgb[r[1]:r[3], r[0]:r[2]]), cv2.COLOR_RGB2GRAY)
    s = strip_grey(grey)
    x = (255.0 - s.astype(np.float32)) * np.float32(1.0 / 255.0)
    return np.ascontiguousarray(x)[None], r


def decode(p_in, p_cut, threshold=THRESHOLD):
    """Slots [(start, end)] in strip columns (end exclusive) from the
    per-column probabilities: the columns inside a character, cut at the
    cuts (local peaks over the threshold, at least 3 columns apart) and at
    gaps; a slot needs 3 columns inside."""
    n = len(p_in)
    inside = p_in > threshold
    cuts = set()
    for i in range(n):
        if p_cut[i] > threshold and p_cut[i] >= p_cut[max(0, i - 2):i + 3].max():
            if not any(abs(i - c) < 3 for c in cuts):
                cuts.add(i)
    slots, cur = [], None
    for i in range(n):
        if inside[i] and i not in cuts:
            if cur is None:
                cur = [i, i + 1]
            else:
                cur[1] = i + 1
        else:
            if cur is not None:
                slots.append(tuple(cur))
                cur = None
    if cur is not None:
        slots.append(tuple(cur))
    return [s for s in slots if s[1] - s[0] >= 3]


def to_page(slots, r, nw):
    """Strip columns -> page x (a slot's [x0, x1])."""
    sx = (r[2] - r[0]) / float(nw)
    return [[round(r[0] + a * sx, 1), round(r[0] + b * sx, 1)] for a, b in slots]


# --- the model ---------------------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def build_m4(width=14):
    torch = _torch()
    nn = torch.nn

    class M4(nn.Module):
        def __init__(self):
            super().__init__()
            c = width
            self.body = nn.Sequential(
                nn.Conv1d(STRIP_H, c, 5, padding=2), nn.ReLU(),
                nn.Conv1d(c, c, 5, padding=2), nn.ReLU(),
                nn.Conv1d(c, c, 5, padding=4, dilation=2), nn.ReLU(),
                nn.Conv1d(c, c, 5, padding=8, dilation=4), nn.ReLU(),
                nn.Conv1d(c, c, 5, padding=16, dilation=8), nn.ReLU())
            self.out = nn.Conv1d(c, 2, 1)

        def logits(self, x):
            return self.out(self.body(x))

        def forward(self, x):
            return torch.sigmoid(self.logits(x))

    return M4()


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


# --- prepare --------------------------------------------------------------------------------------------

def _private(p):
    os.makedirs(p, mode=0o700, exist_ok=True)
    os.chmod(p, 0o700)


def _wopen(path, mode="w"):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, mode)


def stored(rgb, box, slots):
    """A number kept for training: the box grown by STORE_GROW_*, grey, made
    STORE_H px high; the box and slots in its px."""
    h, w = rgb.shape[:2]
    r = strip_box(box, w, h, STORE_GROW_X, STORE_GROW_Y)
    grey = cv2.cvtColor(np.ascontiguousarray(rgb[r[1]:r[3], r[0]:r[2]]), cv2.COLOR_RGB2GRAY)
    s = strip_grey(grey, STORE_H)
    fx, fy = s.shape[1] / (r[2] - r[0]), s.shape[0] / (r[3] - r[1])
    b = [(box[0] - r[0]) * fx, (box[1] - r[1]) * fy, (box[2] - r[0]) * fx, (box[3] - r[1]) * fy]
    sl = [[(a - r[0]) * fx, (c - r[0]) * fx] for a, c in slots]
    return s, b, sl


def number_boxes(labels, exact):
    """(class, box, slots) of a page's numbers with slots, on pages not turned."""
    if labels["page"].get("turn", 0):
        return []
    out = []
    for b in labels.get("boxes", []):
        if b.get("class") not in NUMBERS or not b.get("slots") or b.get("empty"):
            continue
        if not exact and b.get("slots_from") != "hidden_blocks":
            continue
        out.append((b["class"], b["box"], b["slots"]))
    return out


def prepare(synthetic, teacher, gold, out, max_synth_pages=None):
    from . import gold as gold_mod
    _private(out)
    excl = gold_mod.Exclusion.load(gold)
    data = {"train": [], "val": []}
    for kind, dirs in (("synthetic", synthetic), ("real", teacher)):
        for d in dirs:
            ds = Dataset(d)
            for split in ("train", "val"):
                n = 0
                for e in ds.pages(split, exclude=excl):
                    if e.get("held") or not any(e.get("classes", {}).get(c) for c in NUMBERS):
                        continue
                    if kind == "synthetic" and max_synth_pages and n >= max_synth_pages:
                        break
                    lab = ds.labels(e)
                    nb = number_boxes(lab, kind == "synthetic")
                    if not nb:
                        continue
                    rgb = pre.read(ds.image_path(e))
                    n += 1
                    for cls, box, slots in nb:
                        s, b, sl = stored(rgb, box, slots)
                        data[split].append({"img": s, "box": b, "slots": sl, "cls": cls, "src": kind, "page": e["id"]})
    for split, items in data.items():
        np.savez_compressed(os.path.join(out, split + ".npz"), **{"img%d" % i: it["img"] for i, it in enumerate(items)})
        with _wopen(os.path.join(out, split + ".json")) as f:
            json.dump([{k: v for k, v in it.items() if k != "img"} for it in items], f)
    counts = {s: {"synthetic": sum(1 for i in v if i["src"] == "synthetic"), "real": sum(1 for i in v if i["src"] == "real")} for s, v in data.items()}
    with _wopen(os.path.join(out, "strips.json")) as f:
        json.dump({"counts": counts, "synthetic": [os.path.basename(os.path.normpath(d)) for d in synthetic],
                   "teacher": [os.path.basename(os.path.normpath(d)) for d in teacher]}, f, indent=1)
    return counts


def load_strips(folder, split):
    with open(os.path.join(folder, split + ".json"), encoding="utf-8") as f:
        meta = json.load(f)
    z = np.load(os.path.join(folder, split + ".npz"))
    for i, m in enumerate(meta):
        m["img"] = z["img%d" % i]
    return meta


def sample(it, rng, jitter=True):
    """A training strip cut from a stored number: (x (STRIP_H, W) float32,
    targets (2, W), weight)."""
    img, b = it["img"], it["box"]
    bh = b[3] - b[1]
    if jitter:
        gx0, gx1 = rng.uniform(0.0, 0.7) * bh, rng.uniform(0.0, 0.7) * bh
        gy0, gy1 = rng.uniform(-0.1, 0.25) * bh, rng.uniform(-0.1, 0.25) * bh
    else:
        gx0 = gx1 = GROW_X * bh
        gy0 = gy1 = GROW_Y * bh
    H, Wd = img.shape
    x0 = int(min(max(math.floor(b[0] - gx0), 0), Wd - 1))
    x1 = int(max(min(math.ceil(b[2] + gx1), Wd), x0 + 1))
    y0 = int(min(max(math.floor(b[1] - gy0), 0), H - 1))
    y1 = int(max(min(math.ceil(b[3] + gy1), H), y0 + 1))
    g = img[y0:y1, x0:x1]
    if jitter:
        g = g.astype(np.float32)
        if rng.random() < 0.5:
            g = (g - 128) * rng.uniform(0.6, 1.3) + 128 + rng.uniform(-30, 25)
        if rng.random() < 0.3:
            paper = np.percentile(g, 85)
            g = paper - (paper - g) * rng.uniform(0.3, 0.8)
        if rng.random() < 0.2:
            g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.4, 1.2))
        g = np.clip(g + rng.normal(0, rng.uniform(0, 6), g.shape), 0, 255).astype(np.uint8)
    s = strip_grey(g)
    nw = s.shape[1]
    fx = nw / float(x1 - x0)
    x = (255.0 - s.astype(np.float32)) / 255.0
    t = np.zeros((2, nw), np.float32)
    sl = sorted(it["slots"])
    cols = np.arange(nw) + 0.5
    inside = np.zeros(nw, bool)
    for a, c in sl:
        inside |= (cols >= (a - x0) * fx) & (cols < (c - x0) * fx)
    t[0] = inside
    for (a, c), (a2, c2) in zip(sl, sl[1:]):
        m = ((c + a2) / 2 - x0) * fx
        t[1][np.abs(cols - m) <= 1.6] = 1.0
    t[0][t[1] > 0] = 0.0
    return x, t, (1.0 if it["src"] == "synthetic" else 0.3)


def batch_of(items, idx, rng, jitter=True):
    xs, ts, ws = [], [], []
    for i in idx:
        x, t, w = sample(items[i], rng, jitter)
        xs.append(x)
        ts.append(t)
        ws.append(w)
    W = max(x.shape[1] for x in xs)
    X = np.zeros((len(xs), STRIP_H, W), np.float32)
    T = np.zeros((len(xs), 2, W), np.float32)
    M = np.zeros((len(xs), W), np.float32)
    for k, (x, t) in enumerate(zip(xs, ts)):
        X[k, :, : x.shape[1]] = x
        T[k, :, : x.shape[1]] = t
        M[k, : x.shape[1]] = ws[k]
    return X, T, M


def train(strips, recipe_path, out, init=None):
    from .train import Checkpoint, versions, commit, now, write_private
    torch = _torch()
    with open(recipe_path, encoding="utf-8") as f:
        recipe = json.load(f)
    torch.set_num_threads(recipe.get("threads", 4))
    torch.manual_seed(recipe["seed"])
    rng = np.random.default_rng(recipe["seed"])
    _private(out)
    tr = load_strips(strips, "train")
    va = load_strips(strips, "val")
    text = "".join("%s %s %s\n" % (it["src"], it["page"], it["cls"]) for it in tr)
    dl_sha = hashlib.sha256(text.encode()).hexdigest()
    write_private(os.path.join(out, "m4_data_list.txt"), text)
    model = build_m4(recipe.get("width", 14))
    started = None
    if init:
        # the previous version's weights (NEURAL.md §6: S_k from S_(k-1))
        with open(os.path.join(init, "m4.pt"), "rb") as f:
            started = {"run": os.path.basename(os.path.normpath(init)), "file": "m4.pt", "sha256": hashlib.sha256(f.read()).hexdigest()}
        model.load_state_dict(torch.load(os.path.join(init, "m4.pt"), map_location="cpu", weights_only=False)["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=1e-4)
    steps = recipe["steps"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=recipe["lr"], total_steps=steps, pct_start=0.05)
    ck = Checkpoint(torch, os.path.join(out, "m4.ckpt"), dict(recipe, init=started), dl_sha, recipe.get("checkpoint_minutes", 10))
    start, losses, spent = ck.load(model, opt, sched, rng)
    t0 = time.time()
    pw = torch.tensor([1.0, recipe.get("cut_weight", 4.0)])[None, :, None]
    for step in range(start, steps):
        idx = rng.integers(0, len(tr), recipe["batch"])
        X, T, M = batch_of(tr, idx, rng)
        z = model.logits(torch.from_numpy(X))
        l = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.from_numpy(T), reduction="none", pos_weight=pw)
        m = torch.from_numpy(M)[:, None, :]
        loss = (l * m).sum() / m.sum().clamp(min=1) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(round(float(loss), 5))
        if (step + 1) % 200 == 0:
            print(json.dumps({"step": step + 1, "loss": float(np.mean(losses[-200:])), "s": round(spent + time.time() - t0, 1)}), flush=True)
        ck.save(step + 1, model, opt, sched, rng, losses, spent + time.time() - t0)
    model.eval()
    seconds = spent + time.time() - t0
    val = evaluate(model, [v for v in va if v["src"] == "synthetic"], torch)
    torch.save({"state": model.state_dict(), "recipe": recipe}, os.path.join(out, "m4.pt"))
    run_path = os.path.join(out, "run.json")
    run = json.load(open(run_path, encoding="utf-8")) if os.path.exists(run_path) else {}
    run["m4"] = {"recipe": recipe, "init": started, "commit": commit(), "versions": versions(), "data_list_sha256": dl_sha,
                 "strips": {"synthetic": sum(1 for i in tr if i["src"] == "synthetic"), "real": sum(1 for i in tr if i["src"] == "real")},
                 "params": n_params(model), "steps": steps, "seconds": round(seconds, 1), "finished": now(), "val_synthetic": val}
    write_private(run_path, json.dumps(run, indent=1) + "\n")
    ck.done()
    print(json.dumps({"done": True, "val": val}))
    return run["m4"]


def evaluate(model, items, torch):
    """Exact count and boundary error (strip px of the stored scale) on
    stored numbers, without jitter."""
    rng = np.random.default_rng(0)
    same, n, errs = 0, 0, []
    with torch.no_grad():
        for it in items:
            x, t, _ = sample(it, rng, jitter=False)
            p = model(torch.from_numpy(x[None]))[0].numpy()
            pred = decode(p[0], p[1])
            truth = decode(t[0], t[1])
            n += 1
            if len(pred) == len(truth):
                same += 1
                errs += [abs(a - b) for (a, c), (b, d) in zip(pred, truth) for a, b in ((a, b), (c, d))]
    return {"numbers": n, "exact_count": round(same / n, 4) if n else None, "mean_boundary_err_strip_px": round(float(np.mean(errs)), 2) if errs else None}


def load(run_dir):
    torch = _torch()
    ck = torch.load(os.path.join(run_dir, "m4.pt"), map_location="cpu", weights_only=False)
    m = build_m4(ck["recipe"].get("width", 14))
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def export(run_dir, opset=17):
    """m4.onnx: input "strip" (N, 48, W) float32, output "slots" (N, 2, W):
    inside and cut probabilities per column. Checked against PyTorch."""
    from .train import write_private
    torch = _torch()
    model, ck = load(run_dir)
    path = os.path.join(run_dir, "m4.onnx")
    torch.onnx.export(model, (torch.zeros(1, STRIP_H, 200),), path, input_names=["strip"], output_names=["slots"], opset_version=opset,
                      dynamic_axes={"strip": {0: "n", 2: "w"}, "slots": {0: "n", 2: "w"}}, dynamo=False)
    sess = session(path)
    rng = np.random.default_rng(0)
    worst, same = 0.0, True
    for w in (40, 177, 640):
        x = rng.uniform(0, 1, (1, STRIP_H, w)).astype(np.float32)
        with torch.no_grad():
            a = model(torch.from_numpy(x)).numpy()
        b = sess.run(["slots"], {"strip": x})[0]
        worst = max(worst, float(np.abs(a - b).max()))
        same &= decode(a[0][0], a[0][1]) == decode(b[0][0], b[0][1])
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    rep = {"onnx": "m4.onnx", "sha256": sha, "bytes": os.path.getsize(path), "opset": opset, "max_abs_diff": worst, "same_slots": bool(same),
           "params": n_params(model)}
    write_private(os.path.join(run_dir, "export-m4.json"), json.dumps(rep, indent=1) + "\n")
    return rep


def session(path, threads=1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def read_number(sess, rgb, box):
    """M4 on one number of an upright RGB page: its slots, page x."""
    x, r = strip_input(rgb, box)
    p = sess.run(["slots"], {"strip": x[None] if x.ndim == 2 else x})[0][0]
    return to_page(decode(p[0], p[1]), r, x.shape[-1])


# --- the rules' choice (masking::choose_hidden) on M4's slots ---------------------------------------

def pick_hidden(n, k, rnd, max_run=2):
    k = min(k, n)
    best = None
    for _ in range(200):
        hidden = sorted(rnd.sample(range(n), k))
        run = top = 0
        hs = set(hidden)
        for i in range(n):
            run = 0 if i in hs else run + 1
            top = max(top, run)
        if top <= max_run:
            return hidden
        if not best:
            best = hidden
    return best or []


def choose_hidden(n, rule, rnd, s):
    if (rule == "id" and s.get("full_ids")) or (rule == "phone" and s.get("full_phones")):
        return list(range(n))
    hide = int(s.get("hide", 3))
    if rule == "phone":
        start = max(0, n - int(s.get("phone_tail", 6)))
        return [start + i for i in pick_hidden(n - start, hide, rnd)]
    return pick_hidden(n, hide, rnd)


def rule_met(n, rule, hidden, s):
    """Does the choice meet the manifest's settings? ID: `hide` hidden (all
    with full_ids), no more than two visible side by side where the count
    allows; phone: `hide` of the last `phone_tail` (the prefix visible),
    all with full_phones; and never 5 visible in a row (8 for phones), the
    leak check's bar."""
    hs = set(hidden)
    run = top = 0
    for i in range(n):
        run = 0 if i in hs else run + 1
        top = max(top, run)
    if (rule == "id" and s.get("full_ids")) or (rule == "phone" and s.get("full_phones")):
        return len(hs) == n
    hide = int(s.get("hide", 3))
    if len(hs) != min(hide, n):
        return False
    if rule == "phone":
        tail = int(s.get("phone_tail", 6))
        if any(i < n - tail for i in hs):
            return False
    return top < (8 if rule == "phone" else 5)


# --- measures ----------------------------------------------------------------------------------------------

def match_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def slot_errors(pred, truth):
    return [abs(p[0] - t[0]) for p, t in zip(pred, truth)] + [abs(p[1] - t[1]) for p, t in zip(pred, truth)]


def measure(run_dir, gold, teacher_gold, teacher, manifest_dirs, out, onnx=None):
    from .disagree import manifests_by_source
    sess = session(onnx or os.path.join(run_dir, "m4.onnx"))
    res = {}
    # 1. the synthetic gold set: exact slots
    ds = Dataset(os.path.join(gold, "synthetic"))
    tg = Dataset(teacher_gold) if teacher_gold else None
    tg_by_src = {}
    if tg:
        for e in tg.pages(None, exclude=None):
            lab = tg.labels(e)
            tg_by_src[lab["page"]["source"].get("sha256")] = lab
    cnt = {c: {"numbers": 0, "exact": 0, "errs": [], "within4": 0, "bounds": 0, "t0_numbers": 0, "t0_exact": 0, "t0_errs": [], "t0_within4": 0,
               "m4_on_t0": 0, "m4_exact_on_t0": 0, "m4_errs_on_t0": [], "m4_within4_on_t0": 0}
           for c in NUMBERS}
    times = []
    for e in ds.pages(None, exclude=None):
        lab = ds.labels(e)
        nb = number_boxes(lab, True)
        if not nb:
            continue
        rgb = pre.read(ds.image_path(e))
        tlab = tg_by_src.get(e.get("image_sha256"))
        tnums = [b for b in (tlab or {}).get("boxes", []) if b.get("class") in NUMBERS and b.get("slots")]
        for cls, box, slots in nb:
            t0 = time.time()
            pred = read_number(sess, rgb, box)
            times.append(time.time() - t0)
            c = cnt[cls]
            c["numbers"] += 1
            ok = len(pred) == len(slots)
            if ok:
                c["exact"] += 1
                er = slot_errors(pred, slots)
                c["errs"] += er
                c["bounds"] += len(er)
                c["within4"] += sum(1 for v in er if v <= 4)
            # T0's own slots, where it has them, on the same number
            best = max(tnums, key=lambda b: match_iou(b["box"], box), default=None)
            if best is not None and match_iou(best["box"], box) >= 0.3:
                c["t0_numbers"] += 1
                c["m4_on_t0"] += 1
                if len(best["slots"]) == len(slots):
                    c["t0_exact"] += 1
                    er = slot_errors(best["slots"], slots)
                    c["t0_errs"] += er
                    c["t0_within4"] += sum(1 for v in er if v <= 4)
                if ok:
                    c["m4_exact_on_t0"] += 1
    syn = {}
    for cls, c in cnt.items():
        syn[cls] = {"numbers": c["numbers"], "exact_count": round(c["exact"] / c["numbers"], 4) if c["numbers"] else None,
                    "mean_boundary_err_px": round(float(np.mean(c["errs"])), 2) if c["errs"] else None,
                    "boundaries_within_4px": round(c["within4"] / c["bounds"], 4) if c["bounds"] else None,
                    "t0": {"numbers_with_slots": c["t0_numbers"], "exact_count": round(c["t0_exact"] / c["t0_numbers"], 4) if c["t0_numbers"] else None,
                           "mean_boundary_err_px": round(float(np.mean(c["t0_errs"])), 2) if c["t0_errs"] else None,
                           "boundaries_within_4px": round(c["t0_within4"] / len(c["t0_errs"]), 4) if c["t0_errs"] else None,
                           "m4_exact_count_on_the_same": round(c["m4_exact_on_t0"] / c["m4_on_t0"], 4) if c["m4_on_t0"] else None}}
    alln = sum(c["numbers"] for c in cnt.values())
    syn["all"] = {"numbers": alln, "exact_count": round(sum(c["exact"] for c in cnt.values()) / alln, 4) if alln else None,
                  "boundaries_within_4px": round(sum(c["within4"] for c in cnt.values()) / max(1, sum(c["bounds"] for c in cnt.values())), 4),
                  "target": "exact count on >= 98%; each boundary within 4 px (NEURAL.md §6.2)"}
    res["synthetic_gold"] = syn
    res["time_ms_per_number_median"] = round(1000 * float(np.median(times)), 2) if times else None
    # 2. numbers today's pipeline hides whole because it can't split them, and 3. the rules on M4's slots
    mans = manifests_by_source(manifest_dirs) if manifest_dirs else {}
    whole = {c: {"hidden_whole": 0, "m4_splits": 0, "m4_counts": {}} for c in NUMBERS}
    rules = {"numbers": 0, "met": 0, "by_setting": {}, "too_few_slots": 0}
    rnd = random.Random(5)
    for d in teacher:
        tds = Dataset(d)
        for e in tds.pages(None, exclude=None):
            if e.get("held"):
                continue
            lab = tds.labels(e)
            if lab["page"].get("turn", 0):
                continue
            fulls = [b for b in lab.get("boxes", []) if b.get("class") in NUMBERS and b.get("mode") == "full" and not b.get("empty")]
            if not fulls:
                continue
            src = lab["page"]["source"]
            mp = mans.get((src.get("sha256"), int(src.get("page") or 1)))
            rgb = pre.read(tds.image_path(e))
            settings = ((lab.get("teacher") or {}).get("settings")) or {}
            for b in fulls:
                cls = b["class"]
                pred = read_number(sess, rgb, b["box"])
                w = whole[cls]
                w["hidden_whole"] += 1
                w["m4_counts"][str(len(pred))] = w["m4_counts"].get(str(len(pred)), 0) + 1
                lo, hi = PLAUSIBLE[cls]
                if lo <= len(pred) <= hi:
                    w["m4_splits"] += 1
                    rule = "phone" if cls == "phone_number" else "id"
                    for st in (settings, dict(settings, full_ids=True, full_phones=True)):
                        hid = choose_hidden(len(pred), rule, rnd, st)
                        key = "full" if st.get("full_ids") and st is not settings else "as_recorded"
                        bs = rules["by_setting"].setdefault(key, {"numbers": 0, "met": 0})
                        bs["numbers"] += 1
                        ok = rule_met(len(pred), rule, hid, st)
                        bs["met"] += int(ok)
                        if key == "as_recorded":
                            rules["numbers"] += 1
                            rules["met"] += int(ok)
                elif len(pred) < 4:
                    rules["too_few_slots"] += 1
            _ = mp
    res["hidden_whole_today"] = {c: dict(w, m4_counts=dict(sorted(w["m4_counts"].items(), key=lambda kv: int(kv[0])))) for c, w in whole.items()}
    res["hidden_whole_today"]["notes"] = ("numbers the teacher hid whole (mode full: the line could not be split into characters) on the pages "
                                          "it published; m4_splits: M4 gives a count the rules can mask by (ID 6-9, phone 9-11)")
    res["rules_on_m4_slots"] = rules
    with _wopen(out) as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.m4", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--synthetic", action="append", default=[])
    p.add_argument("--teacher", action="append", default=[])
    p.add_argument("--gold", required=True)
    p.add_argument("--max-synth-pages", type=int)
    p.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--strips", required=True)
    t.add_argument("--recipe", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--init", help="a run to start from (its m4.pt): the previous version")
    e = sub.add_parser("export")
    e.add_argument("--run", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--run", required=True)
    m.add_argument("--onnx")
    m.add_argument("--gold", required=True)
    m.add_argument("--teacher-gold")
    m.add_argument("--teacher", action="append", default=[])
    m.add_argument("--manifests", action="append", default=[])
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    if a.cmd == "prepare":
        r = prepare(a.synthetic, a.teacher, a.gold, a.out, a.max_synth_pages)
    elif a.cmd == "train":
        r = train(a.strips, a.recipe, a.out, a.init)
    elif a.cmd == "export":
        r = export(a.run)
    else:
        r = measure(a.run, a.gold, a.teacher_gold, a.teacher, a.manifests, a.out, a.onnx)
        r = {"done": a.out}
    print(json.dumps(r, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
