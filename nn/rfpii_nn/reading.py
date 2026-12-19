"""The reading of a round's programmable parts (NEURAL.md §5, "Read"; §6
step 10): before a promotion, the local language model reads each part's
weights as text, with no tools, and says what each output responds to and
names any input it ignores or any feature it shouldn't use. The reading is
a pointer, never a verdict: each claim it makes is turned into a test, and
the same checks run every round as plain statistics.

The parts (§2): M1's three heads (a linear layer each over its 128
bottleneck features), M2's class layer (`hm_out`: a 1x1 convolution over
the head's features, a bias and a score threshold per class), M3's output
layer (`head`: a 1x1 convolution over the last decoder features and the
rule stem's three channels: stamp ink, dark ink, rules), and M4 whole (a
1-D CNN over a 48 px strip). Nothing of a page is shown: weights only.

**Statistics** (`statistics`), every round: an input whose weights into a
part have shrunk to nothing (its largest absolute weight under 2% of the
part's median input's: silenced), a bias or threshold far from the others
of its layer (more than 4 median absolute deviations), an output row all
but zero (a unit that can't fire).

**Claims to tests** (`test_claims`). The model answers with a JSON list of
claims, each `{"part", "output", "claim", "kind", "input", "feature"}`.
A claim naming a feature the part shouldn't use (`feature`: qr, header,
border, stamps) is tested by the shortcut test of that name (`shortcuts`):
dismissed when it passes, confirmed (a fault) when it fails. A claim that
an input is ignored, silenced or leaned on (`kind` ignores_input,
relies_on_input) is tested against the statistics of that input's weights:
confirmed or dismissed; an unnamed backbone feature being used or not is
not a fault by itself, so either way it is recorded, not blocking. A claim
of an outlier bias or threshold is tested against the statistics the same
way. Anything else is recorded as untestable. The reading passes when no
claim is confirmed as a fault and the statistics find none of the inputs
that carry a rule silenced (M3's three stem channels); other silenced
inputs, outliers and dead outputs are recorded.

    python3 -I nn/run.py rfpii_nn.reading --m1 RUN --m2 RUN --m3 RUN --m4 RUN --model M.gguf --shortcuts RUN/shortcuts.json --out DIR

DIR/reading.json holds the parts' statistics, each reply, its claims and
their tests; DIR/weights.json what `promote --stage-e` reads. The weights
of parts trained on real forms are derived from personal data: the
reading runs on this machine only (§5).
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np

from . import models

SILENT = 0.02
OUTLIER_MAD = 4.0
SHORTCUT_FEATURES = ("qr", "header", "border", "stamps")
KINDS = ("ignores_input", "relies_on_input", "outlier", "shortcut", "other")


def g4(v):
    v = float(v)
    return "0" if v == 0 else f"{v:.4g}"


class Part:
    """A programmable part: name, layers [(name, w (out, in, ...), b)], the
    names of its inputs and outputs (or None), and extra numbers
    (thresholds)."""

    def __init__(self, name, about, layers, inputs=None, outputs=None, extra=None, blocking=()):
        self.name, self.about, self.layers = name, about, layers
        self.inputs, self.outputs, self.extra = inputs, outputs, extra or {}
        # inputs whose silencing is a fault (they carry a rule the part must use)
        self.blocking = tuple(blocking)

    def n(self):
        return int(sum(w.size + (b.size if b is not None else 0) for _, w, b in self.layers) + sum(len(v) for v in self.extra.values()))

    def text(self):
        lines = [f"PART {self.name}: {self.about}", f"{self.n()} numbers."]
        if self.inputs:
            lines.append("Inputs: " + "; ".join(f"{k}: {v}" for k, v in enumerate(self.inputs)))
        for lname, w, b in self.layers:
            shape = "x".join(str(s) for s in w.shape)
            lines.append(f"layer {lname}: weights {shape} (output, input{', tap' if w.ndim > 2 else ''})" + (", bias per output" if b is not None else ""))
            for o in range(w.shape[0]):
                oname = self.outputs[o] if (self.outputs and lname == self.layers[-1][0] and o < len(self.outputs)) else str(o)
                row = w[o].reshape(w.shape[1], -1)
                cells = " | ".join(" ".join(g4(v) for v in r) for r in row) if row.shape[1] > 1 else " ".join(g4(v) for v in row[:, 0])
                lines.append(f"  out {oname}: b={g4(b[o]) if b is not None else '-'} w=[{cells}]")
        for k, v in self.extra.items():
            lines.append(f"{k}: " + ", ".join(f"{(self.outputs or [])[i] if self.outputs and i < len(self.outputs) else i}={g4(x)}" for i, x in enumerate(v)))
        return "\n".join(lines)


def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def m1_parts(run_dir):
    from .train import load_model
    m, _ = load_model(run_dir, "m1", _torch())
    out = []
    for head, names in (("printing", models.PRINTINGS), ("turn", [str(t) for t in models.TURNS]), ("kind", models.KINDS)):
        lin = getattr(m, head)
        w, b = lin.weight.detach().numpy(), lin.bias.detach().numpy()
        out.append(Part("M1." + head, f"M1's {head} head: a linear layer over the 128 bottleneck features its backbone ends in "
                        f"(unnamed features learnt by training); softmax over the outputs", [(head, w, b)], None, list(names)))
    return out


def m2_part(run_dir):
    from .m2wsp import load_m2
    m, _ = load_m2(run_dir)
    th = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))["m2"]["thresholds"]
    w = m.hm_out.weight.detach().numpy()[:, :, 0, 0]
    b = m.hm_out.bias.detach().numpy()
    return Part("M2.hm_out", "M2's class layer: a 1x1 convolution over the head's features (unnamed, learnt) to one heatmap per class "
                "(logit; score = sigmoid); a box of a class is kept where its score peaks at or above the class's threshold",
                [("hm_out", w, b)], None, models.CLASSES[: w.shape[0]], {"threshold": list(th)[: w.shape[0]]})


def m3_part(run_dir):
    from . import m3
    m, _ = m3.load(run_dir)
    w = m.head.weight.detach().numpy()[:, :, 0, 0]
    b = m.head.bias.detach().numpy()
    nf = w.shape[1] - 3
    inputs = [f"decoder feature {k} (unnamed, learnt)" for k in range(nf)] + ["rule stem: stamp ink (colour off the paper)",
                                                                              "rule stem: dark ink (adaptive threshold)",
                                                                              "rule stem: rules (long thin lines)"]
    return Part("M3.head", "M3's output layer: a 1x1 convolution per pixel over the last decoder features and the rule stem's three "
                "channels to four independent sigmoids", [("head", w, b)], inputs, m3.CLASSES, blocking=range(nf, nf + 3))


def m4_part(run_dir):
    from . import m4
    torch = _torch()
    ck = torch.load(os.path.join(run_dir, "m4.pt"), map_location="cpu", weights_only=False)
    m = m4.build_m4(ck["recipe"].get("width", 14))
    m.load_state_dict(ck["state"])
    layers = []
    convs = [l for l in m.body if hasattr(l, "weight")] + [m.out]
    for k, c in enumerate(convs):
        layers.append((f"conv{k}" if c is not m.out else "out", c.weight.detach().numpy(), c.bias.detach().numpy()))
    inputs = [f"strip row {r} (darkness, top to bottom of the 48 px strip)" for r in range(m4.STRIP_H)]
    return Part("M4", "M4 whole: 1-D convolutions along the strip of one ID or phone number (ReLU between), the input channels being the "
                "strip's 48 rows; out 0: the column is inside a character, out 1: the column is a cut between two",
                layers, inputs, ["inside", "cut"])


def _mad_outliers(v):
    v = np.asarray(v, np.float64)
    if v.size < 4:
        return []
    med = np.median(v)
    mad = np.median(np.abs(v - med)) or 1e-9
    return [int(i) for i in np.nonzero(np.abs(v - med) > OUTLIER_MAD * mad)[0]]


def statistics(part):
    """The plain checks of §5 on a part: silenced inputs (of its first
    layer), outlier biases and thresholds, output rows all but zero."""
    _, w0, _ = part.layers[0]
    per_in = np.abs(w0.reshape(w0.shape[0], w0.shape[1], -1)).max(axis=(0, 2))
    med = float(np.median(per_in)) or 1e-9
    silenced = [int(i) for i in np.nonzero(per_in < SILENT * med)[0]]
    out = {"inputs": int(w0.shape[1]), "silenced_inputs": silenced, "input_weight_max_median": round(med, 6),
           "silenced_rule_inputs": [k for k in silenced if k in part.blocking], "outlier_biases": {}, "dead_outputs": {}, "outlier_thresholds": []}
    for lname, w, b in part.layers:
        if b is not None:
            o = _mad_outliers(b)
            if o:
                out["outlier_biases"][lname] = o
        rows = np.abs(w.reshape(w.shape[0], -1)).max(axis=1)
        rmed = float(np.median(rows)) or 1e-9
        dead = [int(i) for i in np.nonzero(rows < SILENT * rmed)[0]]
        if dead:
            out["dead_outputs"][lname] = dead
    if "threshold" in part.extra:
        out["outlier_thresholds"] = _mad_outliers(part.extra["threshold"])
    out["input_norms"] = [round(float(x), 6) for x in per_in]
    return out


GOAL = """\
You are reading a small part of a neural network from its weights (NEURAL.md section 5, "Read"). The network belongs to
a system that masks personal data (signatures, ID numbers, phone numbers) on scanned election result forms.

THE TASK: say what each output of this part responds to, and name any input it ignores or any feature it shouldn't use
(the QR code, the page border, the KIEMS header, the stamps). Read the numbers: large weights, signs, biases, inputs
with nothing going out of them, outputs that can hardly fire, thresholds or biases far from the others.

Answer with your reading in a few sentences, then a list of claims as JSON in a ```json block. Each claim:
{{"output": NAME_OR_INDEX, "claim": "one sentence", "kind": one of {kinds}, "input": INDEX_OR_null,
"feature": one of {features} or null}}. kind "ignores_input": an input with (almost) no weight out of it;
"relies_on_input": an input that dominates an output; "outlier": a bias or threshold far from the others;
"shortcut": the part seems to use a feature it shouldn't (name it in "feature"); "other": anything else.
Say only what the numbers show. An empty list is a fine answer.

{part}
"""


CLAIMS = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.S)


def parse_claims(reply):
    answer = reply.split("</think>")[-1]
    blocks = CLAIMS.findall(answer)
    if not blocks:
        return None, "no ```json block"
    try:
        c = json.loads(blocks[-1])
    except json.JSONDecodeError as e:
        return None, str(e)
    if isinstance(c, dict):
        c = c.get("claims") or [c]
    if not isinstance(c, list):
        return None, "not a list"
    return [x for x in c if isinstance(x, dict)], None


def read_part(backend, part, think=1200, answer=900):
    backend.reset()
    prompt = GOAL.format(kinds=json.dumps(list(KINDS)), features=json.dumps(list(SHORTCUT_FEATURES)), part=part.text())
    t0 = time.time()
    a = backend.append(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n")
    reply, g = backend.generate(think, answer)
    claims, err = parse_claims(reply)
    return {"prompt_tokens": a["tokens"], "reply": reply, "generation": g, "seconds": round(time.time() - t0, 1),
            "claims": claims or [], "parse_error": err}


def _input_index(c, part):
    v = c.get("input")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, str):
        m = re.search(r"\d+", v)
        if m:
            return int(m.group())
        for k, name in enumerate(part.inputs or []):
            if v.lower() in name.lower():
                return k
    return None


def test_claims(part, claims, stats, shortcuts):
    """Each claim turned into a test: its result (dismissed, confirmed,
    untestable), whether a confirmed one is a fault, and why."""
    out = []
    norms = stats["input_norms"]
    med = stats["input_weight_max_median"]
    for c in claims:
        feat = (c.get("feature") or "")
        feat = feat.lower() if isinstance(feat, str) else ""
        kind = c.get("kind") if c.get("kind") in KINDS else "other"
        t = {"claim": c, "test": None, "result": "untestable", "fault": False}
        if feat in SHORTCUT_FEATURES or kind == "shortcut":
            name = feat if feat in SHORTCUT_FEATURES else None
            tests = (shortcuts or {}).get("tests") or {}
            if name and name in tests:
                ok = bool(tests[name].get("pass"))
                t.update(test="shortcut test: " + name, result="dismissed" if ok else "confirmed", fault=not ok)
            elif name:
                t.update(test="shortcut test: " + name, result="not run", fault=True)
            else:
                # a shortcut with no feature named: every shortcut test
                ok = bool(tests) and all(x.get("pass") for k, x in tests.items() if k in SHORTCUT_FEATURES)
                t.update(test="every shortcut test", result="dismissed" if ok else "confirmed", fault=not ok)
        elif kind in ("ignores_input", "relies_on_input"):
            k = _input_index(c, part)
            if k is None or k >= len(norms):
                t.update(test="input weights", result="untestable")
            else:
                silent = norms[k] < SILENT * med
                big = norms[k] > 3.0 * med
                if kind == "ignores_input":
                    t.update(test=f"input {k}'s largest weight {g4(norms[k])} against the median input's {g4(med)}",
                             result="confirmed" if silent else "dismissed",
                             fault=bool(silent and k in part.blocking))
                else:
                    t.update(test=f"input {k}'s largest weight {g4(norms[k])} against the median input's {g4(med)}",
                             result="confirmed" if big else "dismissed", fault=False)
        elif kind == "outlier":
            any_out = bool(stats["outlier_biases"] or stats["outlier_thresholds"])
            t.update(test="biases and thresholds against the others' (median absolute deviation)",
                     result="confirmed" if any_out else "dismissed", fault=False)
        out.append(t)
    return out


def run(parts, backend, shortcuts, out_dir):
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    res = {"model": getattr(backend, "name", None), "parts": {}}
    faults = []
    for p in parts:
        st = statistics(p)
        r = read_part(backend, p)
        tests = test_claims(p, r["claims"], st, shortcuts)
        res["parts"][p.name] = {"numbers": p.n(), "statistics": {k: v for k, v in st.items() if k != "input_norms"}, "reading": r, "tests": tests}
        for t in tests:
            if t["fault"]:
                faults.append({"part": p.name, "claim": t["claim"].get("claim"), "test": t["test"], "result": t["result"]})
        if st["silenced_rule_inputs"]:
            faults.append({"part": p.name, "claim": "statistics: a rule input silenced", "inputs": st["silenced_rule_inputs"], "result": "confirmed"})
    res["faults"] = faults
    n_claims = sum(len(v["tests"]) for v in res["parts"].values())
    res["claims"] = n_claims
    res["claims_by_result"] = {}
    for v in res["parts"].values():
        for t in v["tests"]:
            res["claims_by_result"][t["result"]] = res["claims_by_result"].get(t["result"], 0) + 1
    fd = os.open(os.path.join(out_dir, "reading.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    summary = {"passes": not faults, "why": None if not faults else "%d flag(s) confirmed as a fault and not fixed" % len(faults),
               "parts": sorted(res["parts"]), "claims": n_claims, "claims_by_result": res["claims_by_result"], "faults": faults}
    fd = os.open(os.path.join(out_dir, "weights.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.reading", description=__doc__.split("\n\n")[0])
    ap.add_argument("--m1")
    ap.add_argument("--m2")
    ap.add_argument("--m3")
    ap.add_argument("--m4")
    ap.add_argument("--model", required=True, help="the local language model (GGUF)")
    ap.add_argument("--shortcuts", help="the round's shortcut tests (`rfpii_nn.shortcuts`)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    parts = []
    if a.m1:
        parts += m1_parts(a.m1)
    if a.m2:
        parts.append(m2_part(a.m2))
    if a.m3:
        parts.append(m3_part(a.m3))
    if a.m4:
        parts.append(m4_part(a.m4))
    shortcuts = None
    if a.shortcuts:
        with open(a.shortcuts, encoding="utf-8") as f:
            shortcuts = json.load(f)
    from .session import LlamaBackend
    backend = LlamaBackend(a.model, n_ctx=65536, threads=a.threads)
    print(json.dumps(run(parts, backend, shortcuts, a.out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
