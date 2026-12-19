"""Train M1 and M2 on the CPU, export them to ONNX, check the export
(NEURAL.md §6, round 0: student S_0; §6.4).

    python3 -I nn/run.py rfpii_nn.train m1 --cache CACHE [--cache C2] --gold GOLD --recipe nn/recipes/m1.json --out RUN
    python3 -I nn/run.py rfpii_nn.train m2 --cache CACHE [--cache C2] --gold GOLD --recipe nn/recipes/m2.json --out RUN
    python3 -I nn/run.py rfpii_nn.train export --run RUN [--check-cache CACHE]

A recipe is this code plus a config with its seed (`nn/recipes/`). Every
page read for training goes through the gold set's exclusion
(`gold.Exclusion`): the reference set and the synthetic gold seeds are
never trained on, and pages held by the teacher have no labels. A run
records, in RUN/run.json: the recipe, its seed, the code's commit, the
library versions, the data list (every training page's image SHA-256, in
RUN/data_list.txt, kept with the run because it names real pages) and its
SHA-256, the counts, the time, and the losses.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time

import cv2
import numpy as np

from . import cache as cache_mod
from . import gold as gold_mod
from . import models, pre

HERE = os.path.dirname(os.path.abspath(__file__))


def _torch(threads):
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already set
    return torch


def versions():
    import torch
    out = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__}
    for m in ("onnx", "onnxruntime"):
        try:
            out[m] = __import__(m).__version__
        except ImportError:
            out[m] = None
    return out


def commit():
    try:
        root = os.path.dirname(os.path.dirname(HERE))
        c = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "nn/rfpii_nn", "nn/recipes"], capture_output=True, text=True, timeout=10).stdout.strip()
        return c + ("+changes" if dirty else "")
    except Exception:
        return None


def now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


class Checkpoint:
    """Training survives a restart. Every `minutes` the model, the
    optimiser, the schedule, the step, both random generators, the losses
    and the time spent are saved to RUN/NAME.ckpt (written whole, then
    renamed into place); a run started again with the same recipe and data
    list goes on from the step saved, so it ends where one never stopped
    would. A checkpoint of another recipe or data list is ignored."""

    def __init__(self, torch, path, recipe, data_sha, minutes=10.0):
        self.torch, self.path, self.minutes = torch, path, minutes
        self.key = hashlib.sha256((json.dumps(recipe, sort_keys=True) + data_sha).encode()).hexdigest()
        self.last = time.time()

    def load(self, model, opt, sched, rng):
        """(step to start from, losses so far, seconds spent so far)."""
        if not os.path.exists(self.path):
            return 0, [], 0.0
        ck = self.torch.load(self.path, map_location="cpu", weights_only=False)
        if ck.get("key") != self.key:
            print(json.dumps({"checkpoint": "ignored: another recipe or data list"}), flush=True)
            return 0, [], 0.0
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        self.torch.set_rng_state(ck["torch_rng"])
        print(json.dumps({"checkpoint": "resumed", "step": ck["step"]}), flush=True)
        return ck["step"], ck["losses"], ck["seconds"]

    def save(self, step, model, opt, sched, rng, losses, seconds, force=False):
        if not force and time.time() - self.last < self.minutes * 60:
            return
        tmp = self.path + ".tmp"
        if os.path.exists(tmp):
            os.remove(tmp)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            self.torch.save({"key": self.key, "step": step, "model": model.state_dict(), "opt": opt.state_dict(),
                             "sched": sched.state_dict(), "rng": rng.bit_generator.state, "torch_rng": self.torch.get_rng_state(),
                             "losses": losses, "seconds": seconds}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        self.last = time.time()

    def done(self):
        if os.path.exists(self.path):
            os.remove(self.path)


def held_out(line, counties):
    """Is a page in one of `counties` (county codes), which a round keeps
    out of its training and validation altogether, so that the shortcut
    test of §5 has pages from a county the round never trained on?"""
    key = line.get("split_key") or ""
    return any(key.startswith("county:%s/" % c) for c in counties)


def load_pages(caches, exclusion, splits, need, hold_out=()):
    """Cache lines of `splits` that the gold set doesn't exclude, with labels
    for `need` ("m1" or "m2"), each with its cache folder; none of the
    counties in `hold_out`."""
    if exclusion is None:
        raise ValueError("training needs the gold set's exclusion")
    out = []
    for c in caches:
        for l in cache_mod.read(c):
            if l.get("split") not in splits or l.get("held"):
                continue
            if exclusion.excludes(l):
                continue
            if hold_out and held_out(l, hold_out):
                continue
            if need == "m1" and max(l["m1"].values()) < 0:
                continue
            if need == "m2" and not l["known"]:
                continue
            l["_cache"] = c
            out.append(l)
    out.sort(key=lambda l: l["id"])
    return out


def data_list(lines):
    text = "".join("%s  %s\n" % (l["image_sha256"], l["id"]) for l in lines)
    return text, hashlib.sha256(text.encode()).hexdigest()


# --- augmentation ---------------------------------------------------------------------------------

def photometric(rgb, rng):
    x = rgb.astype(np.float32)
    if rng.random() < 0.3:
        g = x @ np.array([0.299, 0.587, 0.114], np.float32)
        x = np.repeat(g[..., None], 3, axis=2)
    a = rng.uniform(0.75, 1.25)          # contrast
    b = rng.uniform(-25, 25)             # brightness
    x = (x - 128) * a + 128 + b
    x = x * rng.uniform(0.92, 1.08, size=3).astype(np.float32)  # tint
    if rng.random() < 0.3:
        gamma = rng.uniform(0.7, 1.4)
        x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0, gamma)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        k = int(rng.choice([3, 5]))
        x = cv2.GaussianBlur(x, (k, k), 0)
    if rng.random() < 0.25:
        ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 90))])
        x = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
        if x.ndim == 2:
            x = np.repeat(x[..., None], 3, axis=2)
    return x


def init_from(torch, model, run_dir, name):
    """Start from the previous round's weights (NEURAL.md §6: S_k is trained
    from S_(k-1)): RUN/NAME.pt, as saved by a run. A layer whose shape grew
    (M2's `hm_out` when a class is added) keeps the old rows and leaves the
    new ones as initialised. Returns what was loaded, for run.json: None
    when starting from scratch."""
    if not run_dir:
        return None
    path = os.path.join(run_dir, name + ".pt")
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    own = model.state_dict()
    grown = []
    for k, v in ck["state"].items():
        if k not in own:
            raise ValueError("%s: %s is not in this model" % (path, k))
        if tuple(v.shape) == tuple(own[k].shape):
            own[k] = v
        elif v.ndim == own[k].ndim and v.shape[0] < own[k].shape[0] and tuple(v.shape[1:]) == tuple(own[k].shape[1:]):
            own[k][: v.shape[0]] = v
            grown.append(k)
        else:
            raise ValueError("%s: %s has shape %s, the model %s" % (path, k, tuple(v.shape), tuple(own[k].shape)))
    model.load_state_dict(own)
    return {"run": os.path.basename(os.path.normpath(run_dir)), "file": name + ".pt", "sha256": sha, "grown": grown}


# --- M1 -------------------------------------------------------------------------------------------

def m1_small(caches_lines):
    """Each page at M1's side, upright, in memory (uint8)."""
    out = []
    for l in caches_lines:
        rgb = cache_mod.image(l["_cache"], l)
        small, _ = pre.resize_long(rgb, pre.M1_SIDE)
        out.append(small)
    return out


def m1_batch(smalls, lines, idx, rng, augment=True):
    S = pre.M1_SIDE
    xs = np.zeros((len(idx), 3, S, S), np.float32)
    ys = np.full((len(idx), 3), -1, np.int64)
    for j, i in enumerate(idx):
        img = smalls[i]
        l = lines[i]
        k = int(rng.integers(0, 4)) if augment else 0
        if augment:
            img = photometric(img, rng)
            s = rng.uniform(0.85, 1.0)
            h, w = img.shape[:2]
            img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            ang = rng.uniform(-3, 3)
            M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), ang, 1.0)
            img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        img = pre.turn_by(img, 90 * k)
        canvas = np.zeros((S, S, 3), np.float32)
        h, w = img.shape[:2]
        oy = int(rng.integers(0, S - h + 1)) if augment else 0
        ox = int(rng.integers(0, S - w + 1)) if augment else 0
        canvas[oy:oy + h, ox:ox + w] = pre.normalise(img)
        xs[j] = canvas.transpose(2, 0, 1)
        m = l["m1"]
        # the cache is upright: the page as shown stands turned k quarters clockwise
        ys[j] = [m["printing"], k if m["turn"] >= 0 else -1, m["kind"]]
    return xs, ys


def train_m1(a):
    recipe = json.load(open(a.recipe, encoding="utf-8"))
    torch = _torch(recipe.get("threads", 4))
    seed = int(recipe["seed"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    excl = gold_mod.Exclusion.load(a.gold)
    hold = tuple(a.hold_out_county or ())
    train = load_pages(a.cache, excl, ("train",), "m1", hold)
    val = load_pages(a.cache, excl, ("val",), "m1", hold)
    os.makedirs(a.out, mode=0o700, exist_ok=True)
    dl, dl_sha = data_list(train)
    write_private(os.path.join(a.out, "m1_data_list.txt"), dl)
    t0 = time.time()
    s_train = m1_small(train)
    s_val = m1_small(val)
    load_s = time.time() - t0
    model = models.build_m1(recipe.get("width", 1.0), recipe.get("bottleneck", 128))
    init = init_from(torch, model, a.init, "m1")
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe.get("weight_decay", 0.01))
    steps = int(recipe["epochs"] * len(train) / recipe["batch"])
    warm = recipe.get("warmup", 100)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    ce = torch.nn.CrossEntropyLoss(ignore_index=-1)
    ckpt = Checkpoint(torch, os.path.join(a.out, "m1.ckpt"), dict(recipe, init=init), dl_sha, recipe.get("checkpoint_minutes", 10))
    start, losses, before = ckpt.load(model, opt, sched, rng)
    t1 = time.time()
    model.train()
    for step in range(start, steps):
        idx = rng.integers(0, len(train), recipe["batch"])
        x, y = m1_batch(s_train, train, idx, rng, True)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        p, t, k = model(x)
        loss = ce(p, y[:, 0]) + ce(t, y[:, 1]) + ce(k, y[:, 2])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss))
        if step % 50 == 0 or step == steps - 1:
            print(json.dumps({"m1_step": step, "of": steps, "loss": round(float(np.mean(losses[-50:])), 4),
                              "lr": round(sched.get_last_lr()[0], 6), "minutes": round((before + time.time() - t1) / 60, 1)}), flush=True)
        ckpt.save(step + 1, model, opt, sched, rng, losses, before + time.time() - t1)
    train_s = before + time.time() - t1
    model.eval()
    val_scores = m1_evaluate(model, s_val, val, torch)
    torch.save({"state": model.state_dict(), "recipe": recipe}, os.path.join(a.out, "m1.pt"))
    run = {"model": "M1", "created": now(), "recipe": recipe, "recipe_file": os.path.basename(a.recipe), "seed": seed,
           "commit": commit(), "versions": versions(), "params": models.n_params(model),
           "data": {"caches": [os.path.basename(os.path.normpath(c)) for c in a.cache], "train_pages": len(train), "val_pages": len(val),
                    "train_by_source": count_by(train, "source_kind"), "data_list_sha256": dl_sha,
                    "excluded_by_gold": "reference set and synthetic gold seeds (gold.Exclusion)",
                    "counties_held_out": len(hold), "held_out_counties": list(hold)},
           "init": init, "steps": steps, "seconds_loading": round(load_s, 1), "seconds_training": round(train_s, 1),
           "loss_first_50": round(float(np.mean(losses[:50])), 4), "loss_last_50": round(float(np.mean(losses[-50:])), 4),
           "resumed_from_step": start or None, "val": val_scores}
    merge_run(a.out, "m1", run)
    ckpt.done()
    print(json.dumps({"m1_val": val_scores}))


def m1_evaluate(model, smalls, lines, torch, batch=32):
    """Accuracy of each head on upright pages and on each quarter turn."""
    rng = np.random.default_rng(0)
    right = {"printing": [0, 0], "turn": [0, 0], "kind": [0, 0]}
    with torch.no_grad():
        for k in range(4):
            for s in range(0, len(lines), batch):
                idx = list(range(s, min(len(lines), s + batch)))
                x, y = m1_batch(smalls, lines, idx, rng, False)
                if k:
                    x = np.stack([np.rot90(xx, -k, axes=(1, 2)) for xx in x]).copy()
                    y[:, 1] = np.where(y[:, 1] >= 0, k, -1)
                outs = model(torch.from_numpy(x))
                for h, name in enumerate(("printing", "turn", "kind")):
                    pred = outs[h].argmax(1).numpy()
                    ok = y[:, h] >= 0
                    right[name][0] += int((pred[ok] == y[ok, h]).sum())
                    right[name][1] += int(ok.sum())
    return {k: {"right": v[0], "of": v[1], "accuracy": round(v[0] / v[1], 4) if v[1] else None} for k, v in right.items()}


# --- M2 -------------------------------------------------------------------------------------------

CANVAS = (768, 576)  # h, w: an upright A4 page at 768 px is 768 x 543


def m2_store(lines, side):
    """Each page at M2's side, as JPEG bytes in memory (decoded per step)."""
    out = []
    for l in lines:
        rgb = cache_mod.image(l["_cache"], l)
        small, s = pre.resize_long(rgb, side)
        ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out.append((enc.tobytes(), s))
    return out


def m2_sample(store, line, rng, augment, canvas=CANVAS, side=pre.M2_SIDE):
    enc, s = store
    img = cv2.imdecode(np.frombuffer(enc, np.uint8), cv2.IMREAD_UNCHANGED)
    boxes = [[b[0], b[1] * s, b[2] * s, b[3] * s, b[4] * s, b[5]] for b in line["boxes"]]
    H, W = canvas
    if augment:
        img = photometric(img, rng)
        f = rng.uniform(0.85, 1.08)
        h, w = img.shape[:2]
        img = cv2.resize(img, (max(1, int(round(w * f))), max(1, int(round(h * f)))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        f = img.shape[1] / w
        boxes = [[b[0], b[1] * f, b[2] * f, b[3] * f, b[4] * f, b[5]] for b in boxes]
    h, w = img.shape[:2]
    ox = int(rng.integers(min(0, W - w), max(0, W - w) + 1)) if augment else 0
    oy = int(rng.integers(min(0, H - h), max(0, H - h) + 1)) if augment else 0
    x = np.zeros((H, W, 3), np.float32)
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    cw, ch = min(w - sx0, W - dx0), min(h - sy0, H - dy0)
    x[dy0:dy0 + ch, dx0:dx0 + cw] = pre.normalise(img[sy0:sy0 + ch, sx0:sx0 + cw])
    out = []
    for c, x0, y0, x1, y1, ign in boxes:
        a0 = (x1 - x0) * (y1 - y0)
        x0, x1 = x0 + ox, x1 + ox
        y0, y1 = y0 + oy, y1 + oy
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if cx1 - cx0 < 1 or cy1 - cy0 < 1:
            continue
        cut = (cx1 - cx0) * (cy1 - cy0) / max(a0, 1e-6) < 0.6
        out.append((c, cx0, cy0, cx1, cy1, bool(ign) or cut))
    return x.transpose(2, 0, 1), out


def m2_batch(stores, lines, idx, rng, augment=True, canvas=CANVAS, classes=None):
    xs, hms, igns, regs, wts, known = [], [], [], [], [], []
    C = len(models.CLASSES) if classes is None else int(classes)
    for i in idx:
        x, boxes = m2_sample(stores[i], lines[i], rng, augment, canvas)
        hm, ign, reg, wt = models.m2_targets(boxes, canvas[0], canvas[1], classes=C)
        kn = np.zeros((C, 1, 1), np.float32)
        kn[[k for k in lines[i]["known"] if k < C]] = 1
        xs.append(x), hms.append(hm), igns.append(ign), regs.append(reg), wts.append(wt), known.append(kn)
    return [np.stack(v) for v in (xs, hms, igns, regs, wts, known)]


def focal_loss(torch, logits, gt, mask):
    """CenterNet's penalty-reduced focal loss; `mask` 1 where the class is
    known and not ignored."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = (gt >= 0.999).float() * mask
    neg = (1 - (gt >= 0.999).float()) * mask
    pl = -torch.log(p) * (1 - p) ** 2 * pos
    nl = -torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum().clamp(min=1.0)
    return (pl.sum() + nl.sum()) / n


def giou_loss(torch, ltrb, reg, wt):
    """GIoU between the predicted box at each location and its target,
    weighted (TTFNet)."""
    B, _, h, w = ltrb.shape
    ys = (torch.arange(h, dtype=torch.float32) + 0.5) * models.STRIDE
    xs = (torch.arange(w, dtype=torch.float32) + 0.5) * models.STRIDE
    cy, cx = torch.meshgrid(ys, xs, indexing="ij")
    px0, py0 = cx - ltrb[:, 0], cy - ltrb[:, 1]
    px1, py1 = cx + ltrb[:, 2], cy + ltrb[:, 3]
    tx0, ty0, tx1, ty1 = reg[:, 0], reg[:, 1], reg[:, 2], reg[:, 3]
    m = wt > 0
    if not bool(m.any()):
        return ltrb.sum() * 0
    px0, py0, px1, py1, tx0, ty0, tx1, ty1, ww = (v[m] for v in (px0, py0, px1, py1, tx0, ty0, tx1, ty1, wt))
    ap = (px1 - px0).clamp(min=0) * (py1 - py0).clamp(min=0)
    at = (tx1 - tx0) * (ty1 - ty0)
    iw = (torch.min(px1, tx1) - torch.max(px0, tx0)).clamp(min=0)
    ih = (torch.min(py1, ty1) - torch.max(py0, ty0)).clamp(min=0)
    inter = iw * ih
    union = ap + at - inter + 1e-6
    iou = inter / union
    ew = torch.max(px1, tx1) - torch.min(px0, tx0)
    eh = torch.max(py1, ty1) - torch.min(py0, ty0)
    enc = ew * eh + 1e-6
    giou = iou - (enc - union) / enc
    return ((1 - giou) * ww).sum() / (ww.sum() + 1e-6)


def train_m2(a):
    recipe = json.load(open(a.recipe, encoding="utf-8"))
    torch = _torch(recipe.get("threads", 4))
    seed = int(recipe["seed"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    excl = gold_mod.Exclusion.load(a.gold)
    hold = tuple(a.hold_out_county or ())
    train = load_pages(a.cache, excl, ("train",), "m2", hold)
    val = load_pages(a.cache, excl, ("val",), "m2", hold)
    if recipe.get("max_val"):
        # a fixed draw of the validation pages, across their sources
        val = sorted(val, key=lambda l: hashlib.sha256(("val:" + l["id"]).encode()).hexdigest())[: recipe["max_val"]]
    os.makedirs(a.out, mode=0o700, exist_ok=True)
    dl, dl_sha = data_list(train)
    write_private(os.path.join(a.out, "m2_data_list.txt"), dl)
    side = recipe.get("side", pre.M2_SIDE)
    canvas = tuple(recipe.get("canvas", CANVAS))
    t0 = time.time()
    st_train = m2_store(train, side)
    st_val = m2_store(val, side)
    load_s = time.time() - t0
    model = models.m2_from_recipe(recipe)
    C = int(recipe.get("classes", models.CLASSES_S0))
    init = init_from(torch, model, a.init, "m2")
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe.get("weight_decay", 0.0005))
    steps = recipe.get("steps") or int(recipe["epochs"] * len(train) / recipe["batch"])
    warm = recipe.get("warmup", 200)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    budget = recipe.get("minutes")
    ckpt = Checkpoint(torch, os.path.join(a.out, "m2.ckpt"), dict(recipe, init=init), dl_sha, recipe.get("checkpoint_minutes", 10))
    start, losses, before = ckpt.load(model, opt, sched, rng)
    t1 = time.time()
    model.train()
    done = start
    for step in range(start, steps):
        idx = rng.integers(0, len(train), recipe["batch"])
        x, hm, ign, reg, wt, kn = (torch.from_numpy(v) for v in m2_batch(st_train, train, idx, rng, True, canvas, C))
        out_hm, out_box = model(x)
        mask = kn * (1 - ign)
        lh = focal_loss(torch, out_hm, hm, mask)
        lb = giou_loss(torch, out_box, reg, wt)
        loss = lh + recipe.get("box_weight", 5.0) * lb
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        losses.append((float(lh), float(lb)))
        done = step + 1
        if step % 25 == 0 or step == steps - 1:
            l = np.mean(losses[-25:], axis=0)
            print(json.dumps({"m2_step": step, "of": steps, "heatmap": round(float(l[0]), 4), "box": round(float(l[1]), 4),
                              "lr": round(sched.get_last_lr()[0], 6), "minutes": round((before + time.time() - t1) / 60, 1)}), flush=True)
        ckpt.save(done, model, opt, sched, rng, losses, before + time.time() - t1)
        if budget and (before + time.time() - t1) / 60 > budget:
            print(json.dumps({"m2_stopped_at": step, "minutes": budget}), flush=True)
            break
    train_s = before + time.time() - t1
    model.eval()
    preds = m2_predict_lines(model, st_val, val, torch, side, classes=C)
    thresholds, val_scores = m2_choose_thresholds(preds, val, recipe.get("iou", 0.3), classes=C)
    torch.save({"state": model.state_dict(), "recipe": recipe, "thresholds": thresholds}, os.path.join(a.out, "m2.pt"))
    run = {"model": "M2", "created": now(), "recipe": recipe, "recipe_file": os.path.basename(a.recipe), "seed": seed,
           "commit": commit(), "versions": versions(), "params": models.n_params(model),
           "data": {"caches": [os.path.basename(os.path.normpath(c)) for c in a.cache], "train_pages": len(train), "val_pages": len(val),
                    "train_by_source": count_by(train, "source_kind"), "data_list_sha256": dl_sha,
                    "excluded_by_gold": "reference set and synthetic gold seeds (gold.Exclusion)",
                    "counties_held_out": len(hold), "held_out_counties": list(hold)},
           "init": init, "steps_planned": steps, "steps": done, "seconds_loading": round(load_s, 1), "seconds_training": round(train_s, 1),
           "loss_first_25": [round(float(v), 4) for v in np.mean(losses[:25], axis=0)],
           "loss_last_25": [round(float(v), 4) for v in np.mean(losses[-25:], axis=0)],
           "resumed_from_step": start or None, "thresholds": thresholds, "val": val_scores}
    merge_run(a.out, "m2", run)
    ckpt.done()
    print(json.dumps({"m2_val": val_scores, "thresholds": thresholds}))


def m2_predict_lines(model, stores, lines, torch, side, low=0.05, classes=None):
    """Every box above `low` on each page (cache px), for choosing thresholds."""
    out = []
    with torch.no_grad():
        for st, l in zip(stores, lines):
            enc, s = st
            img = cv2.imdecode(np.frombuffer(enc, np.uint8), cv2.IMREAD_UNCHANGED)
            h, w = img.shape[:2]
            x = np.zeros((pre.padded(h), pre.padded(w), 3), np.float32)
            x[:h, :w] = pre.normalise(img)
            hm, box = model(torch.from_numpy(x.transpose(2, 0, 1)[None].copy()))
            dets = models.decode(hm[0].numpy(), box[0].numpy(), [low] * int(hm.shape[1]), scale=s, size=(l["w"], l["h"]))
            out.append(dets)
    return out


def match_count(truth, pred, bar):
    """Greedy one-to-one matching by IoU, best pairs first (as
    `rfpii dataset compare`): how many pairs reach `bar`."""
    if not truth or not pred:
        return 0, []
    iou = models.box_iou(truth, pred)
    pairs = sorted(((iou[i, j], i, j) for i in range(len(truth)) for j in range(len(pred)) if iou[i, j] >= bar), reverse=True)
    ut, up = set(), set()
    for _, i, j in pairs:
        if i not in ut and j not in up:
            ut.add(i)
            up.add(j)
    return len(ut), sorted(up)


def m2_choose_thresholds(preds, lines, bar, classes=None):
    """Each class's score threshold: the one with the best F1 at IoU `bar`
    on the validation pages, from 0.1 to 0.7."""
    grid = [round(0.1 + 0.05 * i, 2) for i in range(13)]
    thresholds, scores = [], {}
    n = len(models.CLASSES) if classes is None else int(classes)
    for ci, c in enumerate(models.CLASSES[:n]):
        best = None
        for t in grid:
            tp = nt = npred = 0
            for dets, l in zip(preds, lines):
                if ci not in l["known"]:
                    continue
                truth = [b[1:5] for b in l["boxes"] if b[0] == ci and not b[5]]
                pred = [d["box"] for d in dets if d["class"] == c and d["score"] >= t]
                m, _ = match_count(truth, pred, bar)
                tp += m
                nt += len(truth)
                npred += len(pred)
            if nt == 0:
                continue
            r, p = tp / nt, (tp / npred if npred else 0.0)
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            if best is None or f1 > best[0] + 1e-9:
                best = (f1, t, r, p, nt)
        if best is None:
            thresholds.append(0.3)
            scores[c] = None
        else:
            thresholds.append(best[1])
            scores[c] = {"threshold": best[1], "recall": round(best[2], 4), "precision": round(best[3], 4), "f1": round(best[0], 4), "truth": best[4]}
    return thresholds, scores


def count_by(lines, key):
    out = {}
    for l in lines:
        out[l.get(key)] = out.get(l.get(key), 0) + 1
    return out


def merge_run(out, name, run):
    path = os.path.join(out, "run.json")
    cur = json.load(open(path)) if os.path.exists(path) else {}
    cur[name] = run
    write_private(path, json.dumps(cur, indent=1) + "\n")


# --- export ---------------------------------------------------------------------------------------

def load_model(run_dir, name, torch):
    ck = torch.load(os.path.join(run_dir, name + ".pt"), map_location="cpu", weights_only=False)
    r = ck["recipe"]
    if name == "m1":
        m = models.build_m1(r.get("width", 1.0), r.get("bottleneck", 128))
    else:
        m = models.m2_from_recipe(r)
    m.load_state_dict(ck["state"])
    m.eval()
    r = dict(r)
    if "thresholds" in ck:
        r["thresholds"] = ck["thresholds"]
    return m, r


def export(run_dir, opset=17, check_images=()):
    """Write m1.onnx and m2.onnx, and check each against PyTorch on
    `check_images` (RGB arrays) and on random inputs: largest difference of
    the outputs, and whether the answers (M1's classes, M2's boxes) are the
    same."""
    torch = _torch(4)
    import onnxruntime as ort
    report = {}
    for name in ("m1", "m2"):
        if not os.path.exists(os.path.join(run_dir, name + ".pt")):
            continue
        model, recipe = load_model(run_dir, name, torch)
        path = os.path.join(run_dir, name + ".onnx")
        if name == "m1":
            dummy = torch.zeros(1, 3, pre.M1_SIDE, pre.M1_SIDE)
            torch.onnx.export(model, dummy, path, input_names=["image"], output_names=["printing", "turn", "kind"],
                              opset_version=opset, dynamo=False)
        else:
            side = recipe.get("side", pre.M2_SIDE)
            dummy = torch.zeros(1, 3, side, pre.padded(int(side * 0.71)))
            torch.onnx.export(model, dummy, path, input_names=["image"], output_names=["heatmap", "ltrb"], opset_version=opset,
                              dynamic_axes={"image": {2: "h", 3: "w"}, "heatmap": {2: "h4", 3: "w4"}, "ltrb": {2: "h4", 3: "w4"}}, dynamo=False)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        inputs = []
        for img in check_images:
            if name == "m1":
                inputs.append(pre.m1_input(img))
            else:
                inputs.append(pre.m2_input(img, recipe.get("side", pre.M2_SIDE))[0])
        for _ in range(2):
            if name == "m1":
                inputs.append(rng.normal(0, 1, (1, 3, pre.M1_SIDE, pre.M1_SIDE)).astype(np.float32))
            else:
                inputs.append(rng.normal(0, 1, (1, 3, 256, 192)).astype(np.float32))
        worst, same = 0.0, True
        thresholds = recipe.get("thresholds")
        for x in inputs:
            with torch.no_grad():
                pt = [o.numpy() for o in model(torch.from_numpy(x))]
            ox = sess.run(None, {"image": x})
            worst = max(worst, max(float(np.abs(a - b).max()) for a, b in zip(pt, ox)))
            if name == "m1":
                same &= models.m1_answer(*(o[0] for o in pt)) == models.m1_answer(*(o[0] for o in ox))
            else:
                th = [0.3] * int(pt[0].shape[1])
                a_ = models.decode(pt[0][0], pt[1][0], th)
                b_ = models.decode(ox[0][0], ox[1][0], th)
                same &= len(a_) == len(b_) and all(p["class"] == q["class"] and np.allclose(p["box"], q["box"], atol=0.25) for p, q in zip(a_, b_))
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        report[name] = {"onnx": os.path.basename(path), "sha256": sha, "bytes": os.path.getsize(path), "opset": opset,
                        "checked_inputs": len(inputs), "pages": len(check_images), "max_abs_diff": worst, "same_answers": bool(same)}
    path = os.path.join(run_dir, "export.json")
    write_private(path, json.dumps(report, indent=1) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.train", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("m1", "m2"):
        p = sub.add_parser(n)
        p.add_argument("--cache", action="append", required=True)
        p.add_argument("--gold", required=True)
        p.add_argument("--recipe", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--init", help="the previous round's run: start from its weights (NEURAL.md §6, S_k from S_(k-1))")
        p.add_argument("--hold-out-county", action="append", metavar="CODE",
                       help="a county (code) kept out of training and validation: §5's shortcut test of a county never trained on")
    e = sub.add_parser("export")
    e.add_argument("--run", required=True)
    e.add_argument("--check-cache", help="a cache whose first pages also check the export")
    e.add_argument("--check-pages", type=int, default=8)
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    if a.cmd == "m1":
        train_m1(a)
    elif a.cmd == "m2":
        train_m2(a)
    else:
        imgs = []
        if a.check_cache:
            for l in cache_mod.read(a.check_cache)[: a.check_pages]:
                imgs.append(cache_mod.image(a.check_cache, l))
        print(json.dumps(export(a.run, check_images=imgs), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
