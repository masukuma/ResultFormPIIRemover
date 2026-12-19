"""R1, the local reviewer's checker, and the local review it is part of
(NEURAL.md §7, stage C; milestone 4).

The local review replaces the cloud vision review. On a published,
redacted page it **finds** the fields (M2, on the page stood up by M1, at
R1's find thresholds, lower than M2's own) and **checks** each: R1, a small
CNN, reads the field's crop (`pre.r1_crop`) and says what it shows: `ok`
(masked as the rules ask, or nothing to hide), `leak_signature` or
`leak_number`. A field whose leak share (the two together) reaches the
check threshold is a find, masked as a reviewer's find is (a spot mask). It
only adds masks; nothing leaves the machine. `rust/src/nn.rs` runs the same
steps in `rfpii redact --local-review` and the job's QA.

R1 learns from crops of redacted pages of two kinds:

- **synthetic** (`rfpii dataset synth --redacted`): the pipeline redacts
  the page, some masks are undone or cut back on purpose, and each field is
  labelled by what its own ink shows, exactly;
- **real**: the teacher's published pages (its blacked blocks, from the
  manifests, put on the original page), with leaks planted locally on a
  copy: on about 60% of pages, one to three fields the teacher masked have
  their mask undone whole or cut back (a signature's band left on one half
  only; a number shown over 70% of its width). A field counts as a planted
  leak only where the writing the leak check reads then shows (`writing`,
  as `disagree.Page.writing`); otherwise its mask is put back. Masked
  fields left alone are `ok`, as are empty cells and the comments' writing.

Splits follow the pages' split keys (constituencies for real pages, seeds
for synthetic ones): R1 trains on `train`, its check threshold is chosen
on `val`, and the review is measured on `test` (and `val`), on pages it
never saw, by planting on whole pages and running find and check end to
end (`measure`): recall on planted leaks, and finds on the same pages
published as they are (false finds, unless the teacher missed something).
Real crops are personal data: they stay with the pages, outside git.

    python3 -I nn/run.py rfpii_nn.review crops --synthetic DS [...] --teacher DS [...] --manifests RUN/public [...] \\
        --templates templates --gold GOLD --out CROPS [--max-real N]
    python3 -I nn/run.py rfpii_nn.review train --crops CROPS --recipe nn/recipes/r1.json --out RUN
    python3 -I nn/run.py rfpii_nn.review measure --models RUN --synthetic DS --teacher DS --manifests RUN/public \\
        --templates templates --gold GOLD --split test --out MEASURE.json
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import cv2
import numpy as np

from . import models, pre
from .cache import teacher_turn
from .dataset import Dataset
from .disagree import NOTHING, Page, comment_writing, in_comments, manifests_by_source, references, rules_signature, teacher_fields

R1_CLASSES = ["ok", "leak_signature", "leak_number"]
LABEL = {"masked_ok": 0, "leak_signature": 1, "leak_number": 2}
FIELDS = ("signature", "id_number", "phone_number")
PLANT_P = 0.6
MATCH = 0.3


def _seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()[:8], "big")


def leak_label(cls):
    return 1 if cls == "signature" else 2


def jitter(box, rng, w, h):
    """A label box as M2 might draw it: each edge moved by up to 12% of the
    box's size (at least 2 px)."""
    x0, y0, x1, y1 = box
    bw, bh = max(2.0, 0.12 * (x1 - x0)), max(2.0, 0.12 * (y1 - y0))
    d = rng.uniform(-1, 1, 4)
    out = [x0 + d[0] * bw, y0 + d[1] * bh, x1 + d[2] * bw, y1 + d[3] * bh]
    out = [min(max(out[0], 0), w - 2), min(max(out[1], 0), h - 2), min(max(out[2], 0), w), min(max(out[3], 0), h)]
    if out[2] - out[0] < 2 or out[3] - out[1] < 2:
        return list(box)
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def covers(find, leak):
    """Share of `leak` inside `find`."""
    ix = max(0.0, min(find[2], leak[2]) - max(find[0], leak[0]))
    iy = max(0.0, min(find[3], leak[3]) - max(find[1], leak[1]))
    return ix * iy / max(1e-6, (leak[2] - leak[0]) * (leak[3] - leak[1]))


def found(leak_box, finds):
    return any(iou(leak_box, f) >= MATCH or covers(f, leak_box) >= 0.5 for f in finds)


# --- real redacted pages, with leaks planted ------------------------------------------------------

def blacked(rgb, grid):
    """The page with the blocks of `grid` black, as published (the
    pipeline blacks them in the JPEG's coefficients: black, no detail)."""
    out = rgb.copy()
    g = np.kron(grid, np.ones((pre_block(), pre_block()), bool))
    h, w = min(g.shape[0], out.shape[0]), min(g.shape[1], out.shape[1])
    out[:h, :w][g[:h, :w]] = 0
    return out


def pre_block():
    return 8


def block_span(lo, hi, n):
    return int(max(0, math.floor(lo / 8))), int(min(n, math.ceil(hi / 8)))


def writing(ink, grid, b):
    """What the leak check would read in box `b` with `grid` blacked: ink
    pixels, and character-sized marks (`disagree.Page.writing`)."""
    h, w = ink.shape
    x0, y0, x1, y1 = (int(round(v)) for v in b)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return 0, 0
    g = np.kron(grid, np.ones((8, 8), bool))
    gg = np.zeros((h, w), bool)
    hh, ww = min(g.shape[0], h), min(g.shape[1], w)
    gg[:hh, :ww] = g[:hh, :ww]
    sub = (ink[y0:y1, x0:x1] & ~gg[y0:y1, x0:x1]).astype(np.uint8)
    px = int(sub.sum())
    if px == 0:
        return 0, 0
    n, _, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    tall = max(8, 0.25 * (y1 - y0))
    return px, int(sum(1 for s in st[1:] if s[3] >= tall and s[4] > 30))


def shows(cls, px, glyphs, b):
    a = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    if cls == "signature":
        return px >= max(60, 0.01 * a)
    return glyphs >= (8 if cls == "phone_number" else 5)


def plant(grid, ink, fields, rng):
    """Undo or cut back the masks of one to three of `fields` (each a teacher
    field the teacher masked) on a copy of `grid`; returns the copy and the
    planted fields (index, how), only those where writing now shows."""
    g = grid.copy()
    planted = []
    if not fields or rng.random() >= PLANT_P:
        return g, planted
    order = list(rng.permutation(len(fields)))[: int(rng.integers(1, min(3, len(fields)) + 1))]
    for k in order:
        b = fields[k]["box"]
        cls = fields[k]["class"]
        before = g.copy()
        how = rng.choice(["undone", "cut"])
        x0, y0, x1, y1 = b
        if how == "undone":
            cut = [x0 - 2, y0 - 2, x1 + 2, y1 + 2]
        elif cls == "signature":
            mid = (x0 + x1) / 2
            cut = [x0 - 2, y0 - 2, mid, y1 + 2] if rng.random() < 0.5 else [mid, y0 - 2, x1 + 2, y1 + 2]
        else:
            span = 0.7 * (x1 - x0)
            cut = [x0 - 2, y0 - 2, x0 + span, y1 + 2] if rng.random() < 0.5 else [x1 - span, y0 - 2, x1 + 2, y1 + 2]
        c0, c1 = block_span(cut[0], cut[2], g.shape[1])
        r0, r1 = block_span(cut[1], cut[3], g.shape[0])
        g[r0:r1, c0:c1] = False
        px, glyphs = writing(ink, g, b)
        if shows(cls, px, glyphs, b):
            planted.append((k, str(how)))
        else:
            g = before
    return g, planted


def visible_writing(page, grid):
    """The writing showing on a page with `grid` blacked: its writing on the
    original (dark ink less the template's print) less those blocks."""
    ink = page.pen(visible=False)
    g = np.kron(grid, np.ones((8, 8), bool))
    gg = np.zeros_like(ink)
    hh, ww = min(g.shape[0], ink.shape[0]), min(g.shape[1], ink.shape[1])
    gg[:hh, :ww] = g[:hh, :ww]
    return ink & ~gg


class RealPage:
    """A published teacher page: its original, its blacked blocks, its
    fields, its writing (dark ink less the template's print)."""

    def __init__(self, ds, e, mans, refs):
        self.labels = ds.labels(e)
        self.e = e
        src = self.labels["page"]["source"]
        self.mp = mans.get((src.get("sha256"), int(src.get("page") or 1)))
        self.ok = self.mp is not None and not self.labels["page"].get("held") and self.mp.get("blocks")
        if not self.ok:
            return
        self.page = Page(self.mp, self.labels, ds.image_path(e), ds.mask_path(e), refs)
        self.image_path = ds.image_path(e)
        self.turn = teacher_turn(self.labels)

    def masked_fields(self):
        return [b for b in teacher_fields(self.labels) if self.page.blacked_frac(b["box"]) >= 0.3]

    def ink(self):
        return self.page.pen(visible=False)


# --- crops ----------------------------------------------------------------------------------------

class Crops:
    def __init__(self):
        self.x, self.size, self.y, self.src, self.split, self.cls, self.how = [], [], [], [], [], [], []

    def add(self, up, box, y, src, split, cls, how=""):
        c = pre.r1_crop(up, box)
        pad = np.zeros((pre.R1_H, pre.R1_W, 3), np.uint8)
        pad[: c.shape[0], : c.shape[1]] = c
        self.x.append(pad)
        self.size.append(c.shape[:2])
        self.y.append(y)
        self.src.append(src)
        self.split.append(split)
        self.cls.append(cls)
        self.how.append(how)

    def save(self, out):
        os.makedirs(out, mode=0o700, exist_ok=True)
        os.chmod(out, 0o700)
        arrays = {"x": np.stack(self.x) if self.x else np.zeros((0, pre.R1_H, pre.R1_W, 3), np.uint8),
                  "size": np.array(self.size, np.int16).reshape(-1, 2), "y": np.array(self.y, np.int8),
                  "src": np.array(self.src), "split": np.array(self.split), "cls": np.array(self.cls), "how": np.array(self.how)}
        path = os.path.join(out, "crops.npz")
        fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
        os.replace(path + ".tmp", path)


def synthetic_crops(ds, crops, exclusion, rng, splits=("train", "val", "test")):
    n = 0
    for e in ds.pages(exclude=exclusion):
        if e.get("split") not in splits:
            continue
        labels = ds.labels(e)
        turn = int(labels["page"].get("turn") or 0) % 360
        rgb = pre.read(ds.image_path(e))
        h, w = rgb.shape[:2]
        up = pre.turn_upright(rgb, turn)
        uh, uw = up.shape[:2]
        train = e.get("split") == "train"
        for b in labels.get("boxes", []):
            c = b.get("class")
            red = b.get("redaction")
            if c in FIELDS and red and not b.get("empty"):
                y = LABEL[red["status"]]
                how = red.get("perturbed") or ("missed" if y else "")
            elif c in ("name",) and rng.random() < 0.5:
                y, how = 0, "name"
            elif c in FIELDS and b.get("empty") and rng.random() < 0.3:
                y, how = 0, "empty"
            else:
                continue
            ub = pre.boxes_upright([b["box"]], w, h, turn)[0]
            box = jitter(ub, rng, uw, uh) if train else ub
            crops.add(up, box, y, "synthetic", e.get("split"), c, how)
            if train and y:
                crops.add(up, jitter(ub, rng, uw, uh), y, "synthetic", e.get("split"), c, how)
        n += 1
    return n


def real_crops(ds, crops, exclusion, mans, refs, rng, max_pages, splits=("train", "val")):
    entries = [e for e in ds.pages(exclude=exclusion) if e.get("split") in splits and not e.get("held")]
    entries.sort(key=lambda e: hashlib.sha256(("r1:" + e["id"]).encode()).hexdigest())
    n = 0
    for e in entries:
        if n >= max_pages:
            break
        rp = RealPage(ds, e, mans, refs)
        if not rp.ok:
            continue
        fields = rp.masked_fields()
        if not fields:
            continue
        ink = rp.ink()
        prng = np.random.default_rng(_seed("plant", e["id"]))
        grid, planted = plant(rp.page.grid, ink, fields, prng)
        rgb = pre.read(rp.image_path)
        h, w = rgb.shape[:2]
        up = pre.turn_upright(blacked(rgb, grid), rp.turn)
        uh, uw = up.shape[:2]
        train = e.get("split") == "train"
        done = {k for k, _ in planted}
        for k, how in planted:
            b = fields[k]
            ub = pre.boxes_upright([b["box"]], w, h, rp.turn)[0]
            for _ in range(2 if train else 1):
                crops.add(up, jitter(ub, rng, uw, uh) if train else ub, leak_label(b["class"]), "real", e.get("split"), b["class"], how)
        ok = [k for k in range(len(fields)) if k not in done]
        rng.shuffle(ok)
        for k in ok[:5]:
            b = fields[k]
            ub = pre.boxes_upright([b["box"]], w, h, rp.turn)[0]
            crops.add(up, jitter(ub, rng, uw, uh) if train else ub, 0, "real", e.get("split"), b["class"], "")
        for b in rp.labels.get("boxes", []):
            if b.get("class") in FIELDS and b.get("empty") and rng.random() < 0.2:
                ub = pre.boxes_upright([b["box"]], w, h, rp.turn)[0]
                crops.add(up, jitter(ub, rng, uw, uh) if train else ub, 0, "real", e.get("split"), b["class"], "empty")
            if b.get("class") == "comments" and rng.random() < 0.7:
                # a signature-sized window of the comments box: its writing stays readable
                x0, y0, x1, y1 = b["box"]
                ww, hh = min(x1 - x0, rng.uniform(80, 260)), min(y1 - y0, rng.uniform(20, 60))
                if ww > 10 and hh > 8:
                    cx0 = rng.uniform(x0, x1 - ww)
                    cy0 = rng.uniform(y0, y1 - hh)
                    ub = pre.boxes_upright([[cx0, cy0, cx0 + ww, cy0 + hh]], w, h, rp.turn)[0]
                    crops.add(up, ub, 0, "real", e.get("split"), "comments", "comments")
        n += 1
    return n


# --- the model ------------------------------------------------------------------------------------

def build_r1(widths=(24, 32, 48, 64, 96, 128), fc=128):
    import torch
    nn = torch.nn

    def block(cin, cout, s):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class R1(nn.Module):
        def __init__(self):
            super().__init__()
            w = list(widths)
            layers = [block(3, w[0], 2)]
            strides = [1, 2, 2, 2, 1]
            for i in range(1, len(w)):
                layers.append(block(w[i - 1], w[i], strides[i - 1]))
            self.features = nn.Sequential(*layers)
            self.fc = nn.Sequential(nn.Linear(2 * w[-1], fc), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(fc, len(R1_CLASSES)))

        def forward(self, x):
            f = self.features(x)
            z = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
            return self.fc(z)

    return R1()


def augment(x, rng):
    """Photometric changes of a batch of crops (uint8, N x H x W x 3)."""
    out = x.astype(np.float32)
    n = len(out)
    a = rng.uniform(0.8, 1.2, (n, 1, 1, 1)).astype(np.float32)
    b = rng.uniform(-20, 20, (n, 1, 1, 1)).astype(np.float32)
    out = (out - 128) * a + 128 + b
    out += rng.normal(0, 3, out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def batch(x, size, idx, rng=None):
    xs = x[idx]
    if rng is not None:
        xs = augment(xs, rng)
    crops = [xs[i, : size[j][0], : size[j][1]] for i, j in enumerate(idx)]
    return pre.r1_tensor(crops)


def train(crops_dir, recipe_path, out):
    import torch
    with open(recipe_path, encoding="utf-8") as f:
        recipe = json.load(f)
    d = np.load(os.path.join(crops_dir, "crops.npz"))
    x, size, y, split, src = d["x"], d["size"], d["y"].astype(np.int64), d["split"], d["src"]
    tr = np.nonzero(split == "train")[0]
    va = np.nonzero(split == "val")[0]
    seed = int(recipe["seed"])
    torch.manual_seed(seed)
    torch.set_num_threads(int(recipe.get("threads", 4)))
    rng = np.random.default_rng(seed)
    model = build_r1(tuple(recipe.get("widths", (24, 32, 48, 64, 96, 128))), recipe.get("fc", 128))
    counts = np.bincount(y[tr], minlength=3).astype(np.float64)
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1) / 3) ** 0.5, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe.get("weight_decay", 0.01))
    steps = int(recipe["epochs"] * len(tr) / recipe["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=recipe["lr"], total_steps=max(1, steps), pct_start=0.1)
    t0 = time.time()
    model.train()
    losses = []
    for step in range(steps):
        idx = rng.choice(tr, recipe["batch"])
        xb = torch.from_numpy(batch(x, size, idx, rng))
        loss = torch.nn.functional.cross_entropy(model(xb), torch.from_numpy(y[idx]), weight=weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss))
        if step % 200 == 0 or step == steps - 1:
            print(json.dumps({"r1_step": step, "of": steps, "loss": round(float(np.mean(losses[-200:])), 4),
                              "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
    model.eval()
    p = predict(model, x, size, va)
    th, val = choose_threshold(p, y[va], src[va])
    os.makedirs(out, mode=0o700, exist_ok=True)
    torch.save({"state": model.state_dict(), "recipe": recipe, "check_threshold": th}, os.path.join(out, "r1.pt"))
    from .train import commit, now, versions
    meta = {"model": "R1", "created": now(), "commit": commit(), "versions": versions(),
            "recipe_file": os.path.basename(recipe_path), "seed": seed, "crops": int(len(y)),
            "train": {k: int(v) for k, v in zip(R1_CLASSES, np.bincount(y[tr], minlength=3))},
            "val": {k: int(v) for k, v in zip(R1_CLASSES, np.bincount(y[va], minlength=3))},
            "steps": steps, "seconds_training": round(time.time() - t0, 1), "check_threshold": th, "val_scores": val,
            "params": int(sum(p.numel() for p in model.parameters())), "recipe": recipe}
    with open(os.path.join(out, "r1_run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({"check_threshold": th, "val": val}))
    return meta


def predict(model, x, size, idx, bs=256):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            z = model(torch.from_numpy(batch(x, size, idx[i:i + bs])))
            out.append(torch.softmax(z.double(), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 3))


def choose_threshold(p, y, src, floor=0.05):
    """The check threshold: the largest under which every leak crop of the
    validation pages (real and synthetic) is a find, at least `floor`; and
    what it gives."""
    leak = p[:, 1] + p[:, 2]
    pos = leak[y > 0]
    th = float(max(floor, math.floor(float(pos.min()) * 1000) / 1000)) if pos.size else 0.5
    th = min(th, 0.5)
    res = {}
    for s in ("real", "synthetic"):
        m = src == s
        tp = int(((leak >= th) & (y > 0) & m).sum())
        res[s] = {"leaks": int(((y > 0) & m).sum()), "found": tp, "ok": int(((y == 0) & m).sum()),
                  "false_finds": int(((leak >= th) & (y == 0) & m).sum())}
    return round(th, 3), res


def export(run_dir):
    import torch
    ck = torch.load(os.path.join(run_dir, "r1.pt"), map_location="cpu", weights_only=False)
    r = ck["recipe"]
    model = build_r1(tuple(r.get("widths", (24, 32, 48, 64, 96, 128))), r.get("fc", 128))
    model.load_state_dict(ck["state"])
    model.eval()
    path = os.path.join(run_dir, "r1.onnx")
    dummy = torch.zeros(2, 3, pre.R1_H, pre.R1_W)
    torch.onnx.export(model, dummy, path, input_names=["crops"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"crops": {0: "n"}, "logits": {0: "n"}}, dynamo=False)
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (5, 3, pre.R1_H, pre.R1_W)).astype(np.float32)
    with torch.no_grad():
        a = model(torch.from_numpy(x)).numpy()
    b = s.run(None, {"crops": x})[0]
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    res = {"onnx": "r1.onnx", "sha256": sha, "max_abs_diff": float(np.abs(a - b).max()), "same_answers": bool((a.argmax(1) == b.argmax(1)).all())}
    with open(os.path.join(run_dir, "r1_export.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    return res


# --- the review, end to end -----------------------------------------------------------------------

class Reviewer:
    """M1, M2 and R1 as `nn.rs` runs them: one thread, basic graph
    optimisations."""

    def __init__(self, m_dir, r_dir, find_thresholds=None, check_threshold=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        mk = lambda p: ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        self.m1, self.m2, self.r1 = mk(os.path.join(m_dir, "m1.onnx")), mk(os.path.join(m_dir, "m2.onnx")), mk(os.path.join(r_dir, "r1.onnx"))
        run = json.load(open(os.path.join(m_dir, "run.json"), encoding="utf-8"))
        self.thresholds = run["m2"]["thresholds"]
        self.side = run["m2"]["recipe"].get("side", pre.M2_SIDE)
        meta = json.load(open(os.path.join(r_dir, "r1_run.json"), encoding="utf-8"))
        self.find = find_thresholds or find_thresholds_of(self.thresholds)
        self.check = meta["check_threshold"] if check_threshold is None else check_threshold

    def read(self, rgb, thresholds, every=False):
        """M1, then M2's field boxes (`every`: boxes of every class) at
        `thresholds` on the page stood up: (M1's answer, the page stood up,
        its boxes)."""
        o1 = self.m1.run(None, {"image": pre.m1_input(rgb)})
        a1 = models.m1_answer(o1[0][0], o1[1][0], o1[2][0])
        up = pre.turn_upright(rgb, a1["turn"])
        x2, scale = pre.m2_input(up, self.side)
        hm, ltrb = self.m2.run(None, {"image": x2})
        uh, uw = up.shape[:2]
        boxes = [b for b in models.decode(hm[0], ltrb[0], thresholds[: hm.shape[1]], scale=scale, size=(uw, uh)) if every or b["class"] in FIELDS]
        return a1, up, boxes

    def second_opinion(self, rgb, page=None, grid=None):
        """Stage B's input: M2's field boxes at its own thresholds on the
        page as it came (before any mask), on the page as stored. With the
        page and its blacked blocks, a signature box in the comments box is
        kept only when the model and the rules both take it for one (as
        `nn::second_opinion` adds it)."""
        a1, up, every = self.read(rgb, self.thresholds, every=True)
        uh, uw = up.shape[:2]
        back = pre.boxes_upright([b["box"] for b in every], uw, uh, (360 - a1["turn"]) % 360) if a1["turn"] else [b["box"] for b in every]
        stored = [dict(b, box=list(nb)) for b, nb in zip(every, back)]
        area = page.comments_area() if page is not None else None
        visible = visible_writing(page, grid) if page is not None else None
        out = []
        for b in stored:
            if b["class"] not in FIELDS:
                continue
            if page is not None and in_comments(b, stored, area):
                x0, y0, x1, y1 = (int(round(v)) for v in b["box"])
                x0, y0 = max(0, x0), max(0, y0)
                if comment_writing(b, stored, area) or not rules_signature(visible[y0:max(y0, y1), x0:max(x0, x1)], page.text_height())[0]:
                    continue
            out.append(b["box"])
        return out

    def review(self, rgb, page=None, grid=None):
        """Find, then check, on a redacted page (RGB as stored): every field
        M2 finds at the find thresholds, with R1's probabilities, on the
        page as stored; and M1's answer. With the page's `Page` and the
        blocks blacked on it (`grid`), the comments box's policy applies
        (the owner's decision): a find there is kept only when the model
        (R1's leak, on a signature box the comments rule doesn't read as the
        comments' writing) and the rules (`rules_signature`, on the writing
        showing) both take it for a signature (`nn::review` in Rust)."""
        a1, up, every = self.read(rgb, self.find, every=True)
        uh, uw = up.shape[:2]
        back_all = pre.boxes_upright([b["box"] for b in every], uw, uh, (360 - a1["turn"]) % 360) if a1["turn"] else [b["box"] for b in every]
        stored = [dict(b, box=list(nb)) for b, nb in zip(every, back_all)]
        idx = [i for i, b in enumerate(every) if b["class"] in FIELDS]
        boxes = [every[i] for i in idx]
        if boxes:
            z = np.concatenate([self.r1.run(None, {"crops": pre.r1_input(up, [b["box"] for b in boxes[i:i + 32]])})[0] for i in range(0, len(boxes), 32)])
            p = models.softmax(z)
        else:
            p = np.zeros((0, 3))
        area, visible = None, None
        if page is not None:
            area = page.comments_area()
        out = []
        for i, b, q in zip(idx, boxes, p):
            sb = stored[i]
            o = {"class": b["class"], "box": [round(float(v), 1) for v in sb["box"]], "find_score": b["score"],
                 "p": [round(float(v), 4) for v in q], "kept": bool(q[1] + q[2] >= self.check)}
            if o["kept"] and page is not None and in_comments(sb, stored, area):
                if visible is None:
                    visible = visible_writing(page, grid)
                x0, y0, x1, y1 = (int(round(v)) for v in sb["box"])
                x0, y0 = max(0, x0), max(0, y0)
                model = not comment_writing(sb, stored, area)
                rules = rules_signature(visible[y0:max(y0, y1), x0:max(x0, x1)], page.text_height())[0]
                o["comments"] = "both" if model and rules else "neither" if not (model or rules) else "model only" if model else "rules only"
                o["kept"] = bool(model and rules)
            out.append(o)
        return a1, out


def find_thresholds_of(thresholds, low=0.15):
    """R1's find thresholds: M2's own, lowered to `low` for the field
    classes (the check step decides)."""
    return [min(low, t) if c in FIELDS else t for c, t in zip(models.CLASSES, thresholds)]


def measure(rv, synthetic, teacher, mans, refs, exclusion, splits, max_real=None):
    """Recall on planted leaks and finds on clean pages, end to end, on pages
    of `splits`."""
    res = {"synthetic": {"pages": 0, "leaks": 0, "found": 0, "found_by_find_step": 0, "by_how": {}, "by_class": {},
                         "finds": 0, "finds_on_masked_ok": 0, "pages_with_false_finds": 0, "fields_labelled": 0},
           "real": {"pages": 0, "pages_planted": 0, "leaks": 0, "found": 0, "found_by_find_step": 0, "found_by_stage_b": 0, "by_how": {}, "by_class": {},
                    "clean_pages": 0, "clean_finds": 0, "clean_pages_with_finds": 0, "planted_page_false_finds": 0,
                    "student_fields_checked": 0, "held_back_by_comments_policy": 0, "clean_comments_held_back": 0,
                    "clean_comments_masked": 0}, "seconds": {}}

    def tally(d, key, sub, hit):
        e = d.setdefault(key, {}).setdefault(sub, {"leaks": 0, "found": 0})
        e["leaks"] += 1
        e["found"] += 1 if hit else 0

    t0 = time.time()
    for ds in synthetic:
        for e in ds.pages(exclude=exclusion):
            if e.get("split") not in splits:
                continue
            labels = ds.labels(e)
            rgb = pre.read(ds.image_path(e))
            _, out = rv.review(rgb)
            finds = [o["box"] for o in out if o["kept"]]
            boxes = [o["box"] for o in out]
            r = res["synthetic"]
            r["pages"] += 1
            r["finds"] += len(finds)
            leaks = [b for b in labels.get("boxes", []) if b.get("class") in FIELDS and (b.get("redaction") or {}).get("status", "masked_ok") != "masked_ok"]
            masked = [b for b in labels.get("boxes", []) if b.get("class") in FIELDS and (b.get("redaction") or {}).get("status") == "masked_ok"]
            r["fields_labelled"] += len(leaks) + len(masked)
            for b in leaks:
                hit = found(b["box"], finds)
                r["leaks"] += 1
                r["found"] += 1 if hit else 0
                r["found_by_find_step"] += 1 if found(b["box"], boxes) else 0
                tally(r, "by_how", b["redaction"].get("perturbed") or "missed_by_pipeline", hit)
                tally(r, "by_class", b["class"], hit)
            false = [f for f in finds if not any(found(b["box"], [f]) or iou(b["box"], f) >= MATCH for b in leaks)]
            r["finds_on_masked_ok"] += sum(1 for f in false if any(iou(b["box"], f) >= MATCH for b in masked))
            r["pages_with_false_finds"] += 1 if false else 0
    res["seconds"]["synthetic"] = round(time.time() - t0, 1)
    t0 = time.time()
    n = 0
    for ds in teacher:
        entries = [e for e in ds.pages(exclude=exclusion) if e.get("split") in splits and not e.get("held")]
        entries.sort(key=lambda e: hashlib.sha256(("measure:" + e["id"]).encode()).hexdigest())
        for e in entries:
            if max_real and n >= max_real:
                break
            rp = RealPage(ds, e, mans, refs)
            if not rp.ok:
                continue
            n += 1
            r = res["real"]
            r["pages"] += 1
            rgb = pre.read(rp.image_path)
            fields = rp.masked_fields()
            ink = rp.ink()
            prng = np.random.default_rng(_seed("plant", e["id"]))
            grid, planted = plant(rp.page.grid, ink, fields, prng)
            # the page as published: every find is a false find, unless
            # the teacher missed something (the disagreement report's kind 1)
            _, out = rv.review(blacked(rgb, rp.page.grid), rp.page, rp.page.grid)
            kept = [o for o in out if o["kept"]]
            r["clean_comments_held_back"] += sum(1 for o in out if o.get("comments") and not o["kept"])
            r["clean_comments_masked"] += sum(1 for o in out if o.get("comments") == "both")
            r["clean_pages"] += 1
            r["student_fields_checked"] += len(out)
            r["clean_finds"] += len(kept)
            r["clean_pages_with_finds"] += 1 if kept else 0
            if not planted:
                continue
            r["pages_planted"] += 1
            # stage B, the second opinion, on the page as it came: M2's
            # field boxes at its own thresholds, masked where writing shows
            # (a planted leak shows writing by construction)
            second = rv.second_opinion(rgb, rp.page, grid)
            _, out = rv.review(blacked(rgb, grid), rp.page, grid)
            finds = [o["box"] for o in out if o["kept"]]
            boxes = [o["box"] for o in out]
            held_back = [o["box"] for o in out if o.get("comments") and not o["kept"]]
            pboxes = []
            for k, how in planted:
                b = fields[k]
                hit = found(b["box"], finds)
                pboxes.append(b["box"])
                r["leaks"] += 1
                r["found"] += 1 if hit else 0
                r["found_by_find_step"] += 1 if found(b["box"], boxes) else 0
                r["found_by_stage_b"] += 1 if found(b["box"], second) else 0
                r["held_back_by_comments_policy"] += 1 if not hit and found(b["box"], held_back) else 0
                tally(r, "by_how", how, hit)
                tally(r, "by_class", b["class"], hit)
            r["planted_page_false_finds"] += sum(1 for f in finds if not any(iou(p, f) >= MATCH or covers(f, p) >= 0.5 for p in pboxes))
    res["seconds"]["real"] = round(time.time() - t0, 1)
    for k in ("synthetic", "real"):
        r = res[k]
        r["recall"] = round(r["found"] / r["leaks"], 4) if r["leaks"] else None
        r["find_step_recall"] = round(r["found_by_find_step"] / r["leaks"], 4) if r["leaks"] else None
    r = res["real"]
    r["stage_b_recall"] = round(r["found_by_stage_b"] / r["leaks"], 4) if r["leaks"] else None
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.review", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--synthetic", action="append", default=[])
    c.add_argument("--teacher", action="append", default=[])
    c.add_argument("--manifests", action="append", default=[])
    c.add_argument("--templates", required=True)
    c.add_argument("--gold", required=True)
    c.add_argument("--max-real", type=int, default=2500, help="real pages per teacher dataset")
    c.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--crops", required=True)
    t.add_argument("--recipe", required=True)
    t.add_argument("--out", required=True)
    x = sub.add_parser("export")
    x.add_argument("--run", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--models", required=True, help="the run holding M1 and M2 (m1.onnx, m2.onnx, run.json)")
    m.add_argument("--reviewer", help="the run holding R1 (default: --models)")
    m.add_argument("--synthetic", action="append", default=[])
    m.add_argument("--teacher", action="append", default=[])
    m.add_argument("--manifests", action="append", default=[])
    m.add_argument("--templates", required=True)
    m.add_argument("--gold", required=True)
    m.add_argument("--split", action="append", required=True)
    m.add_argument("--max-real", type=int)
    m.add_argument("--find-low", type=float, default=0.15)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    if a.cmd == "train":
        train(a.crops, a.recipe, a.out)
        return 0
    if a.cmd == "export":
        export(a.run)
        return 0
    from .gold import Exclusion
    exclusion = Exclusion.load(a.gold)
    mans = manifests_by_source(a.manifests)
    refs = references(a.templates, models.PRINTINGS)
    if a.cmd == "crops":
        crops = Crops()
        rng = np.random.default_rng(40404)
        counts = {}
        for d in a.synthetic:
            counts[os.path.basename(os.path.normpath(d))] = synthetic_crops(Dataset(d), crops, exclusion, rng)
        for d in a.teacher:
            counts[os.path.basename(os.path.normpath(d))] = real_crops(Dataset(d), crops, exclusion, mans, refs, rng, a.max_real)
        crops.save(a.out)
        y, src, split = np.array(crops.y), np.array(crops.src), np.array(crops.split)
        summary = {"pages": counts, "crops": {s: {sp: {k: int(((y == i) & (src == s) & (split == sp)).sum()) for i, k in enumerate(R1_CLASSES)}
                                                  for sp in ("train", "val", "test")} for s in ("synthetic", "real")}}
        with open(os.path.join(a.out, "crops.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        print(json.dumps(summary))
        return 0
    rv = Reviewer(a.models, a.reviewer or a.models)
    rv.find = find_thresholds_of(rv.thresholds, a.find_low)
    res = measure(rv, [Dataset(d) for d in a.synthetic], [Dataset(d) for d in a.teacher], mans, refs, exclusion, tuple(a.split), a.max_real)
    res.update({"splits": a.split, "find_thresholds": rv.find, "check_threshold": rv.check})
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)} if isinstance(v, dict) else v for k, v in res.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
