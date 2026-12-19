"""Weight-space repair of M3's programmable part (NEURAL.md §5, "Repair";
milestone 5).

M3's programmable part is its head: a 1x1 convolution from the decoder's
last features (8 channels) and the rule stem's three outputs (stamp ink,
dark ink, rule lines: the pipeline's own rules, fixed) to one logit per
class (paper, print, pen, stamp): 44 weights and 4 biases; a pixel is of a
class where its sigmoid is over 0.5. The tools of §5 over it, and a session
in which the local language model repairs a fault M3's measures name:

- **prepare**: the head's inputs (11 numbers) at pixels of the validation
  tiles (`m3 prepare`'s val split: never the gold set, never trained on):
  the fault's pixels, and a guard sample of every class from the synthetic
  tiles (exact truth), computed once with the run's M3 and kept with the
  run (owner-only). Nothing of them is shown to the language model;
- **print** (`text`): the part as text;
- **probe** (`probe_text`): statistics over many pixels, never a tile or
  a position: each input at the fault's pixels against the same at pixels
  of the class the fault should be;
- **try** (`Prep.score`): a candidate scored on a copy: of the fault's
  pixels, how many are now right; on the guard sample, each class's IoU
  (weighted back to the tiles' class shares) against the run's;
- **diff** (`m2wsp.changed`'s kind): which numbers differ.

As for M2 (`m2wsp`): the whole part is in the prompt, each reply ends with
an edit (JSON), tried and scored; at most 1% of the part's numbers may
change (here 1); nothing runs code the model writes. The answer is the best
edit that passes (fixes some of the fault, no class's guard IoU down by
more than 0.002); it becomes M3 S_k', is measured as any version, and is
promoted only once a training round started from it keeps the fix (§5).

    python3 -I nn/run.py rfpii_nn.m3wsp prepare --run RUN --tiles TILES --fault faint_pen --out PREP
    python3 -I nn/run.py rfpii_nn.m3wsp session --prep PREP --model M.gguf --out SESSION [--tries 15 --hours 0.6]
    python3 -I nn/run.py rfpii_nn.m3wsp apply --run RUN --edit SESSION/answer.json --out RUN2
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

from . import m3
from .m2wsp import best_of, g4, parse_edit

MAX_CHANGED_SHARE = 0.01
GUARD_DROP = 0.002
INPUTS = ["decoder feature %d" % k for k in range(8)] + ["stem: stamp ink", "stem: dark ink", "stem: rule lines"]
FAULTS = {
    "faint_pen": {
        "words": ("Faint pen strokes are missed: handwriting whose grey is within 60 levels of the paper around it (a "
                  "light pen, a faded scan) is not marked pen. The goal: these pixels are marked pen, while every class "
                  "elsewhere keeps its IoU."),
        "want": "pen",
    },
    "print_as_pen": {
        "words": ("Printed rules are marked as pen: pixels of a printed line (a table's rules, a box's border) that no pen "
                  "crosses are marked pen. The goal: these pixels are not marked pen, while every class elsewhere keeps its IoU."),
        "want": "not pen",
    },
    "pen_on_rules": {
        "words": ("Pen on printed rules is missed: handwriting that touches or crosses a printed line (a signature over "
                  "a box's border, digits written on a table's rule) is marked print or paper, not pen. The goal: these "
                  "pixels are marked pen, while every class elsewhere keeps its IoU."),
        "want": "pen",
    },
    "pen_under_stamp": {
        "words": ("Pen under a stamp is missed: handwriting crossed by stamp ink is not marked pen. The goal: these pixels "
                  "are marked pen, while every class elsewhere keeps its IoU."),
        "want": "pen",
    },
}


def _torch():
    import torch
    return torch


def _private_dir(p):
    os.makedirs(p, mode=0o700, exist_ok=True)
    os.chmod(p, 0o700)


class Part:
    """The head: `w` (4, 11), `b` (4)."""

    def __init__(self, w, b):
        self.w = np.asarray(w, np.float64)
        self.b = np.asarray(b, np.float64)

    def copy(self):
        return Part(self.w.copy(), self.b.copy())

    def n(self):
        return self.w.size + self.b.size

    def to_json(self):
        return {"w": self.w.tolist(), "b": self.b.tolist()}

    @staticmethod
    def from_json(d):
        return Part(d["w"], d["b"])

    def edit(self, edits):
        """A copy with `edits` applied: each {"what": "weight"|"bias",
        "class": NAME, "input": K (weights), "value": V}."""
        p = self.copy()
        for e in edits:
            c = m3.CLASSES.index(e["class"])
            v = float(e["value"])
            if not np.isfinite(v) or abs(v) > 100:
                raise ValueError("a value must be a finite number within +-100")
            if e["what"] == "weight":
                k = int(e.get("input", e.get("channel")))
                if not 0 <= k < p.w.shape[1]:
                    raise ValueError(f"input {k} is not 0..{p.w.shape[1] - 1}")
                p.w[c, k] = v
            elif e["what"] == "bias":
                p.b[c] = v
            else:
                raise ValueError(f"'what' must be weight or bias, not {e['what']!r}")
        return p


def changed(a, b):
    out = []
    for c, name in enumerate(m3.CLASSES):
        for k in np.nonzero(a.w[c] != b.w[c])[0]:
            out.append({"what": "weight", "class": name, "input": int(k), "from": round(float(a.w[c, k]), 6), "to": round(float(b.w[c, k]), 6)})
        if a.b[c] != b.b[c]:
            out.append({"what": "bias", "class": name, "from": round(float(a.b[c]), 6), "to": round(float(b.b[c]), 6)})
    return out


def text(part):
    lines = ["head: a 1x1 convolution, 11 inputs per pixel -> 4 class logits; a pixel is of a class where sigmoid(logit) > 0.5 "
             "(classes are not exclusive: pen under a stamp is both).",
             "Inputs: " + "; ".join("%d %s" % (k, n) for k, n in enumerate(INPUTS)) + ". The stem's inputs are near 0 (no) or 1 (yes)."]
    for c, name in enumerate(m3.CLASSES):
        lines.append(f"class {c} {name}: b={g4(part.b[c])} w=[" + ", ".join(g4(v) for v in part.w[c]) + "]")
    return "\n".join(lines)


def head_inputs(model, x):
    """The head's inputs (11, H, W) for one tile tensor (1, 3, H, W)."""
    torch = _torch()
    with torch.no_grad():
        _, d0, s = model.logits(torch.from_numpy(x))
    return torch.cat([d0, s], 1)[0].numpy()


def fault_pixels(fault, rgb, lab):
    pen, prt, stp = (lab & 2) > 0, (lab & 1) > 0, (lab & 4) > 0
    if fault == "faint_pen":
        return m3.faint_pen(rgb, pen)
    if fault == "print_as_pen":
        import cv2
        rules = cv2.dilate(m3.rule_lines(prt).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return rules & prt & ~pen
    if fault == "pen_on_rules":
        import cv2
        rules = cv2.dilate(m3.rule_lines(prt).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return rules & pen
    return pen & stp


def prepare(run_dir, tiles_dir, fault, out, per_set=20000, seed=0):
    torch = _torch()
    model, _ = m3.load(run_dir)
    tiles = m3.Tiles(tiles_dir, "val")
    rng = np.random.default_rng(seed)
    fx, gx, gy = [], [], []
    shares = np.zeros(4)
    order = sorted(range(len(tiles)), key=lambda i: hashlib.sha256(b"m3wsp:%d" % i).hexdigest())
    for i in order:
        rgb, lab, src = tiles.get(i)
        if src != "synthetic":
            continue
        x = np.ascontiguousarray(rgb.astype(np.float32).transpose(2, 0, 1))[None]
        f = head_inputs(model, x)
        truth = np.stack([(lab & 7) == 0, (lab & 1) > 0, (lab & 2) > 0, (lab & 4) > 0])
        shares += truth.reshape(4, -1).mean(1)
        fp = fault_pixels(fault, rgb, lab)
        ys, xs = np.nonzero(fp)
        if len(ys):
            k = rng.choice(len(ys), min(len(ys), 400), replace=False)
            fx.append(f[:, ys[k], xs[k]].T)
        for c in range(4):
            ys, xs = np.nonzero(truth[c])
            if len(ys):
                k = rng.choice(len(ys), min(len(ys), 120), replace=False)
                gx.append(f[:, ys[k], xs[k]].T)
                gy.append(truth[:, ys[k], xs[k]].T)
    fx = np.concatenate(fx)[: per_set] if fx else np.zeros((0, 11), np.float32)
    gx, gy = np.concatenate(gx), np.concatenate(gy)
    keep = rng.permutation(len(gx))[: per_set * 2]
    gx, gy = gx[keep], gy[keep]
    _private_dir(out)
    fd = os.open(os.path.join(out, "pixels.npz"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as fh:
        np.savez(fh, fault=fx.astype(np.float32), guard=gx.astype(np.float32), guard_truth=gy)
    w = model.head.weight.detach().numpy()[:, :, 0, 0]
    b = model.head.bias.detach().numpy()
    meta = {"run": os.path.abspath(run_dir), "fault": fault, "words": FAULTS[fault]["words"], "want": FAULTS[fault]["want"],
            "part": Part(w, b).to_json(), "fault_pixels": int(len(fx)), "guard_pixels": int(len(gx)),
            "class_shares": [float(v) for v in shares / max(1, shares.sum())]}
    fd = os.open(os.path.join(out, "prep.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    torch.set_num_threads(1)
    return {"fault_pixels": meta["fault_pixels"], "guard_pixels": meta["guard_pixels"]}


class Prep:
    def __init__(self, d):
        self.meta = json.load(open(os.path.join(d, "prep.json"), encoding="utf-8"))
        z = np.load(os.path.join(d, "pixels.npz"))
        self.fault, self.guard, self.truth = z["fault"].astype(np.float64), z["guard"].astype(np.float64), z["guard_truth"].astype(bool)
        self.part = Part.from_json(self.meta["part"])
        self.want_pen = self.meta["want"] == "pen"
        # each class's guard pixels weighted back to its share of the tiles
        sample = self.truth.mean(0)
        self.weight = np.asarray(self.meta["class_shares"]) / np.maximum(sample, 1e-9)
        self.base = self.guard_iou(self.part)

    def marks(self, part, x):
        return (x @ part.w.T + part.b) > 0  # sigmoid > 0.5

    def guard_iou(self, part):
        pred = self.marks(part, self.guard)
        out = []
        for c in range(4):
            # a pixel counts with the weight of its own (first true) class
            wt = self.weight[np.argmax(self.truth, 1)]
            tp = float((wt * (pred[:, c] & self.truth[:, c])).sum())
            fp = float((wt * (pred[:, c] & ~self.truth[:, c])).sum())
            fn = float((wt * (~pred[:, c] & self.truth[:, c])).sum())
            out.append(tp / (tp + fp + fn) if tp + fp + fn else 1.0)
        return out

    def score(self, part):
        pen = m3.CLASSES.index("pen")
        right = self.marks(part, self.fault)[:, pen] == self.want_pen
        right0 = self.marks(self.part, self.fault)[:, pen] == self.want_pen
        iou = self.guard_iou(part)
        drops = {m3.CLASSES[c]: round(self.base[c] - iou[c], 4) for c in range(4)}
        res = {"fault_pixels": int(len(self.fault)), "right_before": int(right0.sum()), "right": int(right.sum()),
               "fixed": int((right & ~right0).sum()), "broken": int((~right & right0).sum()),
               "guard_iou": {m3.CLASSES[c]: round(iou[c], 4) for c in range(4)}, "guard_iou_drop": drops}
        res["passes"] = bool(res["right"] > res["right_before"] and max(drops.values()) <= GUARD_DROP)
        return res

    def probe_text(self):
        pen = m3.CLASSES.index("pen")
        same = self.guard[self.truth[:, pen]] if self.want_pen else self.guard[~self.truth[:, pen]]
        a, b = self.fault, same
        rows = ["Each input over the fault's %d pixels, then over %d guard pixels %s: mean (sd)." % (len(a), len(b), "of pen" if self.want_pen else "that are not pen")]
        for k, n in enumerate(INPUTS):
            rows.append(f"input {k} ({n}): fault {g4(a[:, k].mean())} ({g4(a[:, k].std())}); {'pen' if self.want_pen else 'not pen'} "
                        f"{g4(b[:, k].mean())} ({g4(b[:, k].std())})")
        la, lb = a @ self.part.w[pen] + self.part.b[pen], b @ self.part.w[pen] + self.part.b[pen]
        rows.append(f"pen's logit: median {g4(np.median(la))} at the fault's pixels, {g4(np.median(lb))} at the others; "
                    f"guard IoU now: " + ", ".join(f"{m3.CLASSES[c]} {g4(self.base[c])}" for c in range(4)))
        return "\n".join(rows)


GOAL = """\
You are repairing a small part of a neural network by editing its weights directly (weight-space programming).

THE NETWORK: M3, an ink segmenter for scanned election forms. For every pixel it says whether it is paper, print
(the form's printing), pen (handwriting) or stamp ink. A U-Net gives 8 features per pixel; a fixed rule stem gives
3 more (stamp ink, dark ink, rule lines: the pipeline's own hand-written rules). The part you may edit turns these
11 inputs into one logit per class: logit[c] = sum_k w[c][k] * input[k] + b[c]; the pixel is of class c where the
logit is over 0 (sigmoid over 0.5).

THE FAULT: {words}
On the prepared pixels: {right0} of the fault's {n_fault} pixels are right now.

THE RULES: change at most {max_changed} number(s) of the part (a weight or a bias). Every reply ends with one edit as
JSON in a ```json block: a list of changes, each {{"what": "weight", "class": NAME, "input": K, "value": V}} or
{{"what": "bias", "class": NAME, "value": V}}. Each edit is applied to the part as it was at the start, tried, and
its score comes back: the fault's pixels now right, and each class's IoU on a guard sample against now. An edit passes
when more of the fault's pixels are right and no class's guard IoU drops by more than {drop}. You have {tries} tries.
When you are done, write DONE after your last edit.

THE PART NOW:
{part}

A PROBE (statistics, already run for you):
{probe}
"""


def session(prep_dir, backend, out, tries=15, hours=0.6, max_turns=40, think=600, answer=400):
    _private_dir(out)
    prep = Prep(prep_dir)
    part0 = prep.part
    max_changed = max(1, int(MAX_CHANGED_SHARE * part0.n()))
    s0 = prep.score(part0)
    sysmsg = GOAL.format(words=prep.meta["words"], right0=s0["right_before"], n_fault=s0["fault_pixels"], max_changed=max_changed,
                         drop=GUARD_DROP, tries=tries, part=text(part0), probe=prep.probe_text())
    log = open(os.path.join(out, "session.jsonl"), "a")
    t0 = time.time()

    def ev(e):
        log.write(json.dumps({"t": round(time.time() - t0, 1), **e}) + "\n")
        log.flush()

    ev({"event": "start", "model": backend.name, "tries": tries, "hours": hours, "part_numbers": part0.n(), "max_changed": max_changed,
        "baseline": s0, "fault": prep.meta["fault"]})
    ev({"event": "prompt", "role": "system", "text": sysmsg})
    backend.append(f"<|im_start|>system\n{sysmsg}<|im_end|>\n<|im_start|>user\nBegin: look at the part and the probe, "
                   f"then propose your first edit.<|im_end|>\n<|im_start|>assistant\n<think>\n")
    history, used, turn, end = [], 0, 0, "max turns"
    while turn < max_turns:
        turn += 1
        if (time.time() - t0) / 3600 > hours:
            end = "time"
            break
        reply, g = backend.generate(think, answer)
        ev({"event": "reply", "turn": turn, "text": reply, **g})
        edits, err = parse_edit(reply)
        if edits is not None:
            try:
                cand = part0.edit(edits)
                ch = changed(part0, cand)
                if len(ch) > max_changed:
                    raise ValueError(f"the edit changes {len(ch)} numbers; at most {max_changed} may change")
                if not ch:
                    raise ValueError("the edit changes nothing")
            except (ValueError, KeyError, TypeError) as e2:
                edits, err = None, str(e2)
        if edits is not None:
            used += 1
            sc = prep.score(cand)
            history.append({"try": used, "changes": ch, **sc})
            ev({"event": "try", "turn": turn, "try": used, "changes": ch, **sc})
            fb = (f"Try {used}: right {sc['right']} of {sc['fault_pixels']} (before {sc['right_before']}); guard IoU drops "
                  + ", ".join(f"{k} {v}" for k, v in sc["guard_iou_drop"].items()) + f"; {'passes' if sc['passes'] else 'does not pass'}.")
        else:
            fb = f"No edit was tried: {err}."
        best = best_of(history)
        fb += f" [Tries left: {tries - used} of {tries}." + (f" Best passing so far: try {best['try']} (fixed {best['fixed']})." if best else "") + "]"
        if "DONE" in reply.split("</think>")[-1] and history:
            end = "done"
            break
        if used >= tries:
            end = "tries used up"
            break
        msg = f"<|im_end|>\n<|im_start|>user\n{fb}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        if backend.used + len(msg) // 2 + think + answer > 0.8 * backend.n_ctx:
            end = "context full"
            break
        backend.append(msg)
    best = best_of(history)
    summary = {"model": backend.name, "end": end, "turns": turn, "seconds": round(time.time() - t0, 1), "tries_used": used,
               "tries_total": tries, "baseline": s0, "best": best, "tries": history}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if best:
        with open(os.path.join(out, "answer.json"), "w", encoding="utf-8") as f:
            json.dump({"changes": best["changes"], "score": {k: v for k, v in best.items() if k != "changes"}}, f, indent=1)
    ev({"event": "end", **{k: v for k, v in summary.items() if k != "tries"}})
    log.close()
    return summary


def apply(run_dir, edit_path, out):
    """A copy of M3's run with the edit applied to its head (m3.pt) and
    exported again (m3.onnx, export-m3.json): M3 S_k'."""
    torch = _torch()
    with open(edit_path, encoding="utf-8") as f:
        edit = json.load(f)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    _private_dir(out)
    ck = torch.load(os.path.join(run_dir, "m3.pt"), map_location="cpu", weights_only=False)
    for c in edit["changes"]:
        k = m3.CLASSES.index(c["class"])
        if c["what"] == "weight":
            ck["state"]["head.weight"][k, c["input"], 0, 0] = c["to"]
        else:
            ck["state"]["head.bias"][k] = c["to"]
    ck["repair"] = edit
    torch.save(ck, os.path.join(out, "m3.pt"))
    run = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))
    run["m3"]["repair"] = {"from": os.path.basename(os.path.normpath(run_dir)), "changes": edit["changes"]}
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    shutil.copy2(os.path.join(run_dir, "run.json"), os.path.join(out, "run-before-repair.json"))
    return m3.export(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.m3wsp", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--run", required=True)
    p.add_argument("--tiles", required=True)
    p.add_argument("--fault", choices=sorted(FAULTS), required=True)
    p.add_argument("--out", required=True)
    s = sub.add_parser("session")
    s.add_argument("--prep", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--model")
    g.add_argument("--stub")
    s.add_argument("--tries", type=int, default=15)
    s.add_argument("--hours", type=float, default=0.6)
    s.add_argument("--ctx", type=int, default=32768)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    x = sub.add_parser("apply")
    x.add_argument("--run", required=True)
    x.add_argument("--edit", required=True)
    x.add_argument("--out", required=True)
    pr = sub.add_parser("print")
    pr.add_argument("--prep", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        print(json.dumps(prepare(a.run, a.tiles, a.fault, a.out)))
    elif a.cmd == "session":
        from .session import LlamaBackend, StubBackend
        backend = LlamaBackend(a.model, n_ctx=a.ctx, threads=a.threads, seed=a.seed) if a.model else StubBackend(json.load(open(a.stub)))
        r = session(a.prep, backend, a.out, tries=a.tries, hours=a.hours)
        print(json.dumps({k: v for k, v in r.items() if k != "tries"}))
    elif a.cmd == "apply":
        print(json.dumps(apply(a.run, a.edit, a.out)))
    else:
        print(text(Prep(a.prep).part))
    return 0


if __name__ == "__main__":
    sys.exit(main())
