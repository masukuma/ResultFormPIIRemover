"""Weight-space repair of M2's programmable part (NEURAL.md §5, "Repair";
§6 step 8; milestone 4).

M2's programmable part is its head's last layer and the rule after it:
`hm_out`, a 1x1 convolution from the head's features (32 channels here) to
one heatmap per class (weights and a bias per class), each class's score
threshold, and the box-fusion rule (`models.decode`). This module gives the
tools of §5 over it, and a session in which the local language model
repairs a fault named by the round's disagreement report:

- **prepare**: the head's features and box distances on the fault's pages
  (those with a flagged disagreement of the fault's kind) and on a
  regression set (published pages of the train split with none), computed
  once with the round's M2, kept with the pages (personal data: owner-only,
  outside git). Nothing of them is shown to the language model;
- **print** (`text`): the part's weights as text, one row per class, with
  what each row and number is;
- **probe** (`probe_text`): statistics over many boxes, never a page, a
  pixel or a position: per channel, the head's features at the fault's
  boxes against those at the boxes the student and the teacher agree on;
- **try** (`Part.score`): a candidate scored on a copy: of the fault's
  boxes, how many the student no longer boxes as a field (or reads as the
  comments' writing); on every page, how many fields the student and the
  teacher agreed on are lost, and how many new field boxes appear;
- **diff** (`changed`): which numbers two versions differ in.

The session is the "whole, as text, no tools" mode of §5: the part (340
numbers) is in the prompt, with the fault in words and its counts, and the
probe's statistics; each reply ends with an edit, a JSON list of the
numbers changed, which is tried and scored, and the score comes back. A
repair may change at most 1% of the part's numbers (3 here), or it is
treated as needing training. Nothing runs code the model writes. The
session ends when the model says DONE, or at the end of its tries or time.
The answer is the best edit that loses no agreed field; it becomes S_k'
and goes through the gate like any version, and is promoted only once the
next training round, started from it, keeps the fix (§5, "Keeping a
repair").

    python3 -I nn/run.py rfpii_nn.m2wsp prepare --run RUN --shadow SHADOW --report REPORT --dataset D ... --fault comments_signature --out PREP
    python3 -I nn/run.py rfpii_nn.m2wsp session --prep PREP --model M.gguf --out SESSION [--tries 30 --hours 1.25]
    python3 -I nn/run.py rfpii_nn.m2wsp apply --run RUN --edit SESSION/answer.json --out RUN2
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time

import numpy as np

from . import models, pre
from .disagree import FIELDS, comment_writing, iou

MATCH = 0.3
MAX_CHANGED_SHARE = 0.01
FAULTS = {
    "comments_signature": {
        "words": ("The student boxes writing as a signature where the teacher masked nothing and no rule settles it "
                  "(kind-1 disagreements, flagged). Nearly all of them are in the Form 34A comments box, whose writing "
                  "stays readable by policy (a signature there is masked only where the rules take it for one too): the "
                  "student reads comment writing as a signature. The goal: the student "
                  "no longer boxes these as signatures (or reads them as the comments' writing: its comment_text box "
                  "covers the signature box and scores higher), while every field the student and the teacher agree "
                  "on is kept, and no new field box appears."),
        "select": lambda d: d["kind"] == 1 and not d["settled"] and d.get("cls") == "signature",
    },
    "kind1_flagged": {
        "words": ("The student boxes a field (signature, ID number or phone number) where the teacher masked nothing and "
                  "the leak check reads writing (kind-1 disagreements, flagged). The goal: the student no longer boxes "
                  "these, while every field the student and the teacher agree on is kept, and no new field box appears."),
        "select": lambda d: d["kind"] == 1 and not d["settled"],
    },
}


def _torch():
    import torch
    return torch


def load_m2(run_dir):
    torch = _torch()
    ck = torch.load(os.path.join(run_dir, "m2.pt"), map_location="cpu", weights_only=False)
    m = models.m2_from_recipe(ck["recipe"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def head_features(model, x):
    """The input of `hm_out` (head features) and the box distances, for one
    input tensor (1, 3, H, W)."""
    torch = _torch()
    got = {}
    h = model.hm_out.register_forward_hook(lambda mod, inp, out: got.__setitem__("f", inp[0].detach()))
    try:
        with torch.no_grad():
            hm, ltrb = model(torch.from_numpy(x))
    finally:
        h.remove()
    return got["f"][0].numpy(), ltrb[0].numpy(), hm[0].numpy()


class Part:
    """The programmable part: `w` (C, F), `b` (C), `th` (C)."""

    def __init__(self, w, b, th):
        self.w = np.asarray(w, np.float64)
        self.b = np.asarray(b, np.float64)
        self.th = np.asarray(th, np.float64)

    def copy(self):
        return Part(self.w.copy(), self.b.copy(), self.th.copy())

    def flat(self):
        return np.concatenate([self.w.ravel(), self.b, self.th])

    def n(self):
        return self.w.size + self.b.size + self.th.size

    def to_json(self):
        return {"w": self.w.tolist(), "b": self.b.tolist(), "th": self.th.tolist()}

    @staticmethod
    def from_json(d):
        return Part(d["w"], d["b"], d["th"])

    def edit(self, edits):
        """A copy with `edits` applied: each {"what": "weight"|"bias"|"threshold",
        "class": NAME, "channel": K (weights), "value": V}."""
        p = self.copy()
        for e in edits:
            c = models.CLASSES.index(e["class"])
            v = float(e["value"])
            if not np.isfinite(v):
                raise ValueError("a value must be a finite number")
            if e["what"] == "weight":
                k = int(e["channel"])
                if not 0 <= k < p.w.shape[1]:
                    raise ValueError(f"channel {k} is not 0..{p.w.shape[1] - 1}")
                p.w[c, k] = v
            elif e["what"] == "bias":
                p.b[c] = v
            elif e["what"] == "threshold":
                if not 0.01 <= v <= 0.99:
                    raise ValueError("a threshold is between 0.01 and 0.99")
                p.th[c] = v
            else:
                raise ValueError(f"'what' must be weight, bias or threshold, not {e['what']!r}")
        return p


def changed(a, b):
    """Which numbers of the part differ between versions `a` and `b`."""
    out = []
    for c, name in enumerate(models.CLASSES[: a.w.shape[0]]):
        for k in np.nonzero(a.w[c] != b.w[c])[0]:
            out.append({"what": "weight", "class": name, "channel": int(k), "from": round(float(a.w[c, k]), 6), "to": round(float(b.w[c, k]), 6)})
        if a.b[c] != b.b[c]:
            out.append({"what": "bias", "class": name, "from": round(float(a.b[c]), 6), "to": round(float(b.b[c]), 6)})
        if a.th[c] != b.th[c]:
            out.append({"what": "threshold", "class": name, "from": round(float(a.th[c]), 4), "to": round(float(b.th[c]), 4)})
    return out


def g4(v):
    v = float(v)
    return "0" if v == 0 else f"{v:.4g}"


def text(part):
    """The printer: the part as text."""
    C, F = part.w.shape
    lines = [f"hm_out: a 1x1 convolution, {F} head features -> {C} class heatmaps (logits; score = sigmoid(logit)).",
             "Each class: its {F} weights w[0..{F1}], its bias b, and its score threshold th (a box is kept where its score >= th).".format(F=F, F1=F - 1)]
    for c in range(C):
        lines.append(f"class {c} {models.CLASSES[c]}: b={g4(part.b[c])} th={g4(part.th[c])} w=[" + ", ".join(g4(v) for v in part.w[c]) + "]")
    return "\n".join(lines)


# --- prepare ------------------------------------------------------------------------------------

def _private_dir(p):
    os.makedirs(p, mode=0o700, exist_ok=True)
    os.chmod(p, 0o700)


def prepare(run_dir, shadow, report_dir, datasets, fault, out, n_regression=150, max_fault_pages=200):
    from .dataset import Dataset
    model, ck = load_m2(run_dir)
    side = ck["recipe"].get("side", pre.M2_SIDE)
    run = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))
    th = run["m2"]["thresholds"]
    sel = FAULTS[fault]["select"]
    faults = {}
    flagged_pages = set()
    with open(os.path.join(report_dir, "disagreements.jsonl"), encoding="utf-8") as f:
        for l in f:
            d = json.loads(l)
            if d["kind"] == 1 and not d["settled"]:
                flagged_pages.add(d["page"])
            if sel(d):
                faults.setdefault(d["page"], []).append({"cls": d["cls"], "box": d["student_box"], "score": d["score"]})
    lines = {}
    with open(shadow, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                x = json.loads(l)
                lines[x["id"]] = x
    dss = {os.path.basename(os.path.normpath(d)): Dataset(d) for d in datasets}
    fault_ids = sorted(faults, key=lambda i: hashlib.sha256(("fault:" + i).encode()).hexdigest())[:max_fault_pages]
    pool = [i for i, x in lines.items() if i not in flagged_pages and x.get("split") == "train" and x["dataset"] in dss
            and not dss[x["dataset"]].labels(dss[x["dataset"]].by_id[x["page"]])["page"].get("held")]
    pool.sort(key=lambda i: hashlib.sha256(("regression:" + i).encode()).hexdigest())
    reg_ids = pool[:n_regression]
    _private_dir(out)
    _private_dir(os.path.join(out, "pages"))
    index = []
    for role, ids in (("fault", fault_ids), ("regression", reg_ids)):
        for k, pid in enumerate(ids):
            x = lines[pid]
            ds = dss[x["dataset"]]
            e = ds.by_id[x["page"]]
            labels = ds.labels(e)
            rgb = pre.read(ds.image_path(e))
            h0, w0 = rgb.shape[:2]
            turn = x["m1"]["turn"]
            up = pre.turn_upright(rgb, turn)
            xin, scale = pre.m2_input(up, side)
            feat, ltrb, _ = head_features(model, xin)
            name = f"{role}-{k:04d}.npz"
            fd = os.open(os.path.join(out, "pages", name), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as f:
                np.savez(f, f=feat.astype(np.float16), ltrb=ltrb.astype(np.float16))
            teacher = [{"class": b["class"], "box": b["box"]} for b in labels.get("boxes", []) if b.get("class") in FIELDS and not b.get("empty") and not b.get("stamp_band")]
            index.append({"file": name, "id": pid, "role": role, "scale": scale, "size": [up.shape[1], up.shape[0]], "orig": [w0, h0], "turn": turn,
                          "teacher": teacher, "faults": faults.get(pid, [])})
    w = model.hm_out.weight.detach().numpy()[:, :, 0, 0]
    b = model.hm_out.bias.detach().numpy()
    meta = {"run": os.path.abspath(run_dir), "fault": fault, "words": FAULTS[fault]["words"], "part": Part(w, b, th).to_json(),
            "pages": index, "fault_boxes": sum(len(p["faults"]) for p in index), "side": side}
    fd = os.open(os.path.join(out, "prep.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return {"fault_pages": len(fault_ids), "fault_boxes": meta["fault_boxes"], "regression_pages": len(reg_ids)}


# --- try ----------------------------------------------------------------------------------------

class Prep:
    def __init__(self, d):
        self.dir = d
        self.meta = json.load(open(os.path.join(d, "prep.json"), encoding="utf-8"))
        self.part = Part.from_json(self.meta["part"])
        self.pages = []
        for p in self.meta["pages"]:
            z = np.load(os.path.join(d, "pages", p["file"]))
            self.pages.append((p, z["f"].astype(np.float32), z["ltrb"].astype(np.float32)))
        self.base = self.boxes_all(self.part)

    def boxes(self, part, p, f, ltrb):
        C, F = part.w.shape
        hm = np.einsum("cf,fhw->chw", part.w.astype(np.float32), f) + part.b.astype(np.float32)[:, None, None]
        uw, uh = p["size"]
        out = models.decode(hm, ltrb, list(part.th), scale=p["scale"], size=(uw, uh))
        if p["turn"]:
            back = pre.boxes_upright([b["box"] for b in out], uw, uh, (360 - p["turn"]) % 360)
            for b, nb in zip(out, back):
                b["box"] = [round(float(v), 1) for v in nb]
        return out

    def boxes_all(self, part):
        return [self.boxes(part, p, f, l) for p, f, l in self.pages]

    def score(self, part):
        """A candidate against the round's M2: the fault's boxes fixed, the
        agreed fields lost, new field boxes."""
        res = {"fault_boxes": 0, "fixed": 0, "agreed_fields": 0, "agreed_lost": 0, "field_boxes_new": 0, "field_boxes": 0}
        for (p, _, _), old, new in zip(self.pages, self.base, self.boxes_all(part)):
            th = dict(zip(models.CLASSES, part.th))
            th0 = dict(zip(models.CLASSES, self.part.th))
            sf_new = [b for b in new if b["class"] in FIELDS and b["score"] >= th[b["class"]]]
            sf_old = [b for b in old if b["class"] in FIELDS and b["score"] >= th0[b["class"]]]
            res["field_boxes"] += len(sf_new)
            for fb in p["faults"]:
                res["fault_boxes"] += 1
                hit = [b for b in sf_new if iou(b["box"], fb["box"]) >= 0.05]
                if not hit or all(b["class"] == "signature" and comment_writing(b, [x for x in new if x["score"] >= th.get(x["class"], 2)]) for b in hit):
                    res["fixed"] += 1
            for t in p["teacher"]:
                was = any(b["class"] == t["class"] and iou(b["box"], t["box"]) >= MATCH for b in sf_old)
                if was:
                    res["agreed_fields"] += 1
                    if not any(b["class"] == t["class"] and iou(b["box"], t["box"]) >= MATCH for b in sf_new):
                        res["agreed_lost"] += 1
            for b in sf_new:
                if not any(iou(b["box"], o["box"]) >= 0.5 and o["class"] == b["class"] for o in sf_old):
                    res["field_boxes_new"] += 1
        res["passes"] = res["agreed_lost"] == 0 and res["field_boxes_new"] == 0 and res["fixed"] > 0
        return res

    def probe_text(self):
        """Statistics over many boxes: each head feature at the fault's boxes
        (at the box's centre cell) against the same at boxes of the same
        class the student and the teacher agree on."""
        fault_v, agreed_v = [], []
        for (p, f, _), old in zip(self.pages, self.base):
            s = p["scale"]
            uw, uh = p["size"]
            H, W = f.shape[1:]

            def cell(box):
                bx = pre.boxes_upright([box], p["orig"][0], p["orig"][1], p["turn"])[0] if p["turn"] else box
                cx, cy = (bx[0] + bx[2]) / 2 * s / models.STRIDE, (bx[1] + bx[3]) / 2 * s / models.STRIDE
                return min(H - 1, max(0, int(cy))), min(W - 1, max(0, int(cx)))

            for fb in p["faults"]:
                y, x = cell(fb["box"])
                fault_v.append(f[:, y, x])
            for t in p["teacher"]:
                if t["class"] != "signature":
                    continue
                if any(b["class"] == "signature" and iou(b["box"], t["box"]) >= MATCH for b in old):
                    y, x = cell(t["box"])
                    agreed_v.append(f[:, y, x])
        if len(fault_v) < 20 or len(agreed_v) < 20:
            return "(too few boxes for statistics)"
        a, b = np.array(fault_v), np.array(agreed_v)
        rows = []
        C = self.part.w.shape[0]
        for name in ("signature", "comment_text", "comments"):
            k = models.CLASSES.index(name)
            if k >= C:
                continue
            la, lb = a @ self.part.w[k] + self.part.b[k], b @ self.part.w[k] + self.part.b[k]
            sg = lambda z: 1 / (1 + np.exp(-z))
            rows.append(f"class {name} at the centre cell: logit median {g4(np.median(la))} (score {g4(sg(np.median(la)))}) at the fault's boxes; "
                        f"median {g4(np.median(lb))} (score {g4(sg(np.median(lb)))}) at the agreed signatures; its threshold {g4(self.part.th[k])}")
        rows.append("Head features at the centre cell of each box: mean (sd) over the fault's {} boxes, then over {} signature boxes "
                    "the student and the teacher agree on:".format(len(a), len(b)))
        for k in range(a.shape[1]):
            rows.append(f"feature {k}: fault {g4(a[:, k].mean())} ({g4(a[:, k].std())}); agreed signatures {g4(b[:, k].mean())} ({g4(b[:, k].std())})")
        return "\n".join(rows)


# --- the session --------------------------------------------------------------------------------

GOAL = """\
You are repairing a small part of a neural network by editing its weights directly (weight-space programming).

THE NETWORK: M2, a field detector for scanned election forms (CenterNet style). Its backbone turns the page into
{F} head features per cell of a grid (one cell per 4x4 pixels). The part you may edit turns them into one heatmap per
class: logit[c] = sum_k w[c][k] * feature[k] + b[c]; score = sigmoid(logit). A box of class c is kept where the
score is a local peak and at least th[c]. The classes: {classes}. The field classes, which are masked on published
forms, are signature, id_number and phone_number. comment_text is the handwriting of the comments box, which stays
readable.

THE FAULT: {words}
On the pages prepared for this repair: {n_fault} boxes of the fault, and {n_agreed} fields the student and the
teacher agree on, which must all be kept.

THE RULES: change at most {max_changed} numbers of the part (weights, biases or thresholds), the fewest that fix the
fault. Every reply ends with one edit as JSON in a ```json block: a list of changes, each
{{"what": "weight", "class": NAME, "channel": K, "value": V}} or {{"what": "bias", "class": NAME, "value": V}} or
{{"what": "threshold", "class": NAME, "value": V}} (0.01 to 0.99). Each edit is applied to the part as it was at the
start (not on top of your last one), tried on the prepared pages, and its score comes back: fixed (of the fault's
boxes), agreed fields lost, and new field boxes. An edit passes when it fixes some, loses no agreed field and makes no
new field box. You have {tries} tries. When you are done, write DONE after your last edit.

THE PART NOW:
{part}

A PROBE (statistics, already run for you):
{probe}
"""


def parse_edit(reply):
    answer = reply.split("</think>")[-1]
    blocks = re.findall(r"```(?:json)?[ \t]*\n(.*?)```", answer, re.S)
    if not blocks:
        return None, "no ```json block in your reply"
    try:
        e = json.loads(blocks[-1])
    except json.JSONDecodeError as err:
        return None, f"the JSON could not be read: {err}"
    if isinstance(e, dict):
        e = e.get("edits") or [e]
    if not isinstance(e, list) or not e:
        return None, "the edit must be a non-empty list of changes"
    return e, None


def session(prep_dir, backend, out, tries=30, hours=1.25, max_turns=60, think=600, answer=500):
    _private_dir(out)
    prep = Prep(prep_dir)
    part0 = prep.part
    max_changed = max(1, int(MAX_CHANGED_SHARE * part0.n()))
    s0 = prep.score(part0)
    sysmsg = GOAL.format(F=part0.w.shape[1], classes=", ".join(models.CLASSES[: part0.w.shape[0]]), words=prep.meta["words"],
                         n_fault=s0["fault_boxes"], n_agreed=s0["agreed_fields"], max_changed=max_changed, tries=tries,
                         part=text(part0), probe=prep.probe_text())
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
    gen_tokens, gen_secs = 0, 0.0
    while turn < max_turns:
        turn += 1
        if (time.time() - t0) / 3600 > hours:
            end = "time"
            break
        reply, g = backend.generate(think, answer)
        gen_tokens += g["tokens"]
        gen_secs += g["seconds"]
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
            fb = (f"Try {used}: fixed {sc['fixed']} of {sc['fault_boxes']}; agreed fields lost {sc['agreed_lost']} of "
                  f"{sc['agreed_fields']}; new field boxes {sc['field_boxes_new']}; {'passes' if sc['passes'] else 'does not pass'}.")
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
    summary = {"model": backend.name, "end": end, "turns": turn, "seconds": round(time.time() - t0, 1), "tries_used": used, "tries_total": tries,
               "baseline": s0, "best": best, "gen_tokens": gen_tokens, "gen_tok_per_s": round(gen_tokens / gen_secs, 2) if gen_secs else None,
               "tries": history}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if best:
        with open(os.path.join(out, "answer.json"), "w", encoding="utf-8") as f:
            json.dump({"changes": best["changes"], "score": {k: v for k, v in best.items() if k not in ("changes",)}}, f, indent=1)
    ev({"event": "end", **{k: v for k, v in summary.items() if k != "tries"}})
    log.close()
    return summary


def best_of(history):
    ok = [h for h in history if h["passes"]]
    if not ok:
        return None
    return sorted(ok, key=lambda h: (-h["fixed"], len(h["changes"]), h["try"]))[0]


def apply(run_dir, edit_path, out):
    """A copy of run `run_dir` with the edit applied to M2's part: m2.pt,
    the thresholds in run.json, and the ONNX export (S_k')."""
    torch = _torch()
    with open(edit_path, encoding="utf-8") as f:
        edit = json.load(f)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    _private_dir(out)
    for name in ("m1.pt", "m1.onnx", "m1_data_list.txt", "m2_data_list.txt", "r1.pt", "r1.onnx", "r1_run.json"):
        if os.path.exists(os.path.join(run_dir, name)):
            shutil.copy2(os.path.join(run_dir, name), os.path.join(out, name))
    ck = torch.load(os.path.join(run_dir, "m2.pt"), map_location="cpu", weights_only=False)
    run = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))
    th = list(ck.get("thresholds") or run["m2"]["thresholds"])
    for c in edit["changes"]:
        k = models.CLASSES.index(c["class"])
        if c["what"] == "weight":
            ck["state"]["hm_out.weight"][k, c["channel"], 0, 0] = c["to"]
        elif c["what"] == "bias":
            ck["state"]["hm_out.bias"][k] = c["to"]
        else:
            th[k] = c["to"]
    ck["thresholds"] = th
    ck["repair"] = edit
    torch.save(ck, os.path.join(out, "m2.pt"))
    run["m2"]["thresholds"] = th
    run["m2"]["repair"] = {"from": os.path.basename(os.path.normpath(run_dir)), "changes": edit["changes"]}
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    from .train import export
    r = export(out)
    # M1 is S_k's own: its file as it was (an export again may differ in bytes)
    shutil.copy2(os.path.join(run_dir, "m1.onnx"), os.path.join(out, "m1.onnx"))
    with open(os.path.join(out, "m1.onnx"), "rb") as f:
        r["m1"]["sha256"] = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(out, "export.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.m2wsp", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--run", required=True)
    p.add_argument("--shadow", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--dataset", action="append", required=True)
    p.add_argument("--fault", choices=sorted(FAULTS), required=True)
    p.add_argument("--regression", type=int, default=150)
    p.add_argument("--out", required=True)
    s = sub.add_parser("session")
    s.add_argument("--prep", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--model")
    g.add_argument("--stub")
    s.add_argument("--tries", type=int, default=30)
    s.add_argument("--hours", type=float, default=1.25)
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
        print(json.dumps(prepare(a.run, a.shadow, a.report, a.dataset, a.fault, a.out, a.regression)))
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
