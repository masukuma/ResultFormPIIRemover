"""M1, the page classifier, and M2, the field detector (NEURAL.md §2), at
the reduced size milestone 3 trains on the CPU (§6.4).

**M1**: a MobileNetV3-Small-style backbone (inverted residuals with
squeeze-and-excitation and hard-swish), a 128-feature bottleneck, and three
heads, a linear layer each: the printing (`PRINTINGS`), the turn (0, 90,
180, 270 degrees clockwise) and the kind of page (`KINDS`). The heads are
M1's programmable parts (§2, about 1,700 weights here).

**M2**: a single-stage, anchor-free detector in the TTFNet manner (a
CenterNet heatmap per class, with the box's distances to its four edges
regressed under a Gaussian around its centre), on a small residual CNN
with a feature pyramid down to a quarter of the input. Each class's final
1x1 convolution (`hm_out`), its score threshold (in the model's config)
and the box-fusion rule (`decode`) are M2's programmable parts.

Pre-processing is `rfpii_nn.pre`, defined once; decoding is numpy, so the
PyTorch model and its ONNX export share it.
"""

import math

import numpy as np

PRINTINGS = ["form34a_2022", "form34b_2022_block", "form34b_2022_block_b", "form34b_2022_block_c",
             "form34b_2022_results", "form34b_2022_results_b", "form34b_2022_results_layout_b",
             "form34b_2022_results_layout_c", "none"]
TURNS = [0, 90, 180, 270]
KINDS = ["form", "blank", "not_form"]
CLASSES = ["signature", "id_number", "phone_number", "name", "stamp", "results_region", "agents_table",
           "declaration", "comments", "comment_text"]
# S_0 (round 0) has the first 9; "comment_text", the handwritten words of the
# Form 34A comments box, was added in round 1 so that comment writing has a
# class of its own and is not read as a signature (milestone 4).
CLASSES_S0 = 9
FIELDS = ["signature", "id_number", "phone_number"]
STRIDE = 4


def _torch():
    import torch
    return torch


def build_m1(width=1.0, bottleneck=128):
    torch = _torch()
    nn = torch.nn

    def ch(c):
        return max(8, int(round(c * width / 8)) * 8)

    class SE(nn.Module):
        def __init__(self, c, r=4):
            super().__init__()
            self.f1 = nn.Conv2d(c, max(8, c // r), 1)
            self.f2 = nn.Conv2d(max(8, c // r), c, 1)

        def forward(self, x):
            s = x.mean((2, 3), keepdim=True)
            s = torch.nn.functional.relu(self.f1(s))
            return x * torch.nn.functional.hardsigmoid(self.f2(s))

    class IR(nn.Module):
        """Inverted residual: expand 1x1, depthwise kxk, (SE), project 1x1."""

        def __init__(self, cin, exp, cout, k, s, se, hs):
            super().__init__()
            act = nn.Hardswish if hs else nn.ReLU
            layers = []
            if exp != cin:
                layers += [nn.Conv2d(cin, exp, 1, bias=False), nn.BatchNorm2d(exp), act()]
            layers += [nn.Conv2d(exp, exp, k, s, k // 2, groups=exp, bias=False), nn.BatchNorm2d(exp), act()]
            if se:
                layers.append(SE(exp))
            layers += [nn.Conv2d(exp, cout, 1, bias=False), nn.BatchNorm2d(cout)]
            self.body = nn.Sequential(*layers)
            self.res = s == 1 and cin == cout

        def forward(self, x):
            y = self.body(x)
            return x + y if self.res else y

    # MobileNetV3-Small's blocks: kernel, expansion, out, SE, hard-swish, stride
    cfg = [(3, 16, 16, True, False, 2), (3, 72, 24, False, False, 2), (3, 88, 24, False, False, 1),
           (5, 96, 40, True, True, 2), (5, 240, 40, True, True, 1), (5, 240, 40, True, True, 1),
           (5, 120, 48, True, True, 1), (5, 144, 48, True, True, 1), (5, 288, 96, True, True, 2),
           (5, 576, 96, True, True, 1), (5, 576, 96, True, True, 1)]

    class M1(nn.Module):
        def __init__(self):
            super().__init__()
            c = ch(16)
            layers = [nn.Conv2d(3, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.Hardswish()]
            for k, e, o, se, hs, s in cfg:
                layers.append(IR(c, ch(e), ch(o), k, s, se, hs))
                c = ch(o)
            last = ch(576)
            layers += [nn.Conv2d(c, last, 1, bias=False), nn.BatchNorm2d(last), nn.Hardswish()]
            self.features = nn.Sequential(*layers)
            self.bottleneck = nn.Sequential(nn.Linear(last, bottleneck), nn.Hardswish(), nn.Dropout(0.2))
            self.printing = nn.Linear(bottleneck, len(PRINTINGS))
            self.turn = nn.Linear(bottleneck, len(TURNS))
            self.kind = nn.Linear(bottleneck, len(KINDS))

        def forward(self, x):
            f = self.features(x).mean((2, 3))
            z = self.bottleneck(f)
            return self.printing(z), self.turn(z), self.kind(z)

    return M1()


def build_m2(widths=(16, 32, 48, 96, 128), fpn=48, head=48, blocks=(0, 0, 1, 2, 2), classes=None):
    """Stages at strides 2 to 32 (a strided 3x3 convolution, then residual
    blocks of two 3x3 convolutions), a feature pyramid down to stride 4,
    and two heads there. At stride 4 every 3x3 convolution is depthwise
    then 1x1 (separable), where the pixels are many."""
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional
    n_classes = len(CLASSES) if classes is None else int(classes)

    def cbr(cin, cout, k=3, s=1):
        return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def sep(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cin, 3, 1, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
                             nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class Block(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.a = cbr(c, c)
            self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

        def forward(self, x):
            return F.relu(x + self.b(self.a(x)))

    class M2(nn.Module):
        def __init__(self):
            super().__init__()
            stages = []
            cin = 3
            for c, n in zip(widths, blocks):
                layers = [cbr(cin, c, 3, 2)] + [Block(c) for _ in range(n)]
                stages.append(nn.Sequential(*layers))
                cin = c
            self.stages = nn.ModuleList(stages)        # strides 2, 4, 8, 16, 32
            self.lat = nn.ModuleList([nn.Conv2d(c, fpn, 1) for c in widths[1:]])  # s4..s32
            self.smooth = sep(fpn, fpn)
            self.hm_conv = sep(fpn, head)
            self.hm_out = nn.Conv2d(head, n_classes, 1)  # each class's final 1x1: a programmable part
            self.box_conv = sep(fpn, head)
            self.box_out = nn.Conv2d(head, 4, 1)
            nn.init.constant_(self.hm_out.bias, -4.6)  # p = 0.01 at the start
            nn.init.normal_(self.hm_out.weight, 0, 0.01)

        def forward(self, x):
            feats = []
            for s in self.stages:
                x = s(x)
                feats.append(x)
            c = feats[1:]  # s4, s8, s16, s32
            p = self.lat[-1](c[-1])
            for i in range(len(c) - 2, -1, -1):
                p = F.interpolate(p, scale_factor=2.0, mode="nearest") + self.lat[i](c[i])
            p = self.smooth(p)
            hm = self.hm_out(self.hm_conv(p))
            # distances to the box's four edges, in input px: positive, in 16 px units
            ltrb = F.relu(self.box_out(self.box_conv(p))) * 16.0
            return hm, ltrb

    return M2()


def m2_from_recipe(recipe):
    """M2 as a recipe sizes it (the defaults of `build_m2` where it doesn't).
    A recipe without `classes` is round 0's, with S_0's 9 classes."""
    kw = {"classes": int(recipe.get("classes", CLASSES_S0))}
    for k in ("widths", "blocks"):
        if k in recipe:
            kw[k] = tuple(recipe[k])
    for k in ("fpn", "head"):
        if k in recipe:
            kw[k] = int(recipe[k])
    return build_m2(**kw)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# --- decoding (numpy: shared by PyTorch and ONNX) -------------------------------------------------

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def box_iou(a, b):
    """IoU of boxes a (N,4) and b (M,4), x0 y0 x1 y1."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda r: np.clip(r[:, 2] - r[:, 0], 0, None) * np.clip(r[:, 3] - r[:, 1], 0, None)
    u = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-9), 0.0)


def nms(boxes, scores, iou):
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ov = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ov < iou]
    return keep


def decode(hm_logits, ltrb, thresholds, top_k=200, nms_iou=0.5, scale=1.0, size=None):
    """Boxes from M2's outputs for one page: `hm_logits` (C, h, w), `ltrb`
    (4, h, w) in input px. A peak is a heatmap value that is the largest
    in its 3x3 neighbourhood and above its class's threshold; its box is
    its distances to the four edges. The box-fusion rule: per class,
    greedy non-maximum suppression at `nms_iou`. Boxes are divided by
    `scale` (input px per page px) and clipped to `size` (w, h)."""
    hm = sigmoid(np.asarray(hm_logits, np.float64))
    C, h, w = hm.shape
    pad = np.pad(hm, ((0, 0), (1, 1), (1, 1)), constant_values=-1)
    win = np.max(np.stack([pad[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]), axis=0)
    peak = (hm >= win) & (hm > np.asarray(thresholds, np.float64)[:, None, None] - 1e-12)
    cs, ys, xs = np.nonzero(peak)
    sc = hm[cs, ys, xs]
    if sc.size > top_k * C:
        o = np.argsort(-sc, kind="stable")[: top_k * C]
        cs, ys, xs, sc = cs[o], ys[o], xs[o], sc[o]
    cx = (xs + 0.5) * STRIDE
    cy = (ys + 0.5) * STRIDE
    l, t, r, b = (np.asarray(ltrb, np.float64)[k, ys, xs] for k in range(4))
    boxes = np.stack([cx - l, cy - t, cx + r, cy + b], 1) / scale
    if size is not None:
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, size[0])
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, size[1])
    out = []
    for c in range(C):
        idx = np.nonzero(cs == c)[0]
        if not idx.size:
            continue
        ok = idx[(boxes[idx, 2] - boxes[idx, 0] > 1) & (boxes[idx, 3] - boxes[idx, 1] > 1)]
        if not ok.size:
            continue
        keep = nms(boxes[ok], sc[ok], nms_iou)[:top_k]
        for k in keep:
            i = ok[k]
            out.append({"class": CLASSES[c], "box": [round(float(v), 1) for v in boxes[i]], "score": round(float(sc[i]), 4)})
    out.sort(key=lambda d: (CLASSES.index(d["class"]), -d["score"], d["box"]))
    return out


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def m1_answer(printing, turn, kind):
    """M1's three heads (logits for one page) as its answer."""
    p, t, k = softmax(printing), softmax(turn), softmax(kind)
    return {"printing": PRINTINGS[int(p.argmax())], "printing_p": round(float(p.max()), 4),
            "turn": TURNS[int(t.argmax())], "turn_p": round(float(t.max()), 4),
            "kind": KINDS[int(k.argmax())], "kind_p": round(float(k.max()), 4)}


# --- training targets for M2 (TTFNet) --------------------------------------------------------------

def m2_targets(boxes, h, w, alpha=0.54, beta=0.54, classes=None):
    """Targets at a quarter of an input of h x w px. `boxes`: list of
    (class index, x0, y0, x1, y1, ignore) in input px. Returns heatmap
    (C, h/4, w/4), ignore mask (C, h/4, w/4), box targets (4, ...) as
    x0 y0 x1 y1, and the box loss's weights (h/4, w/4).

    The heatmap is an elliptical Gaussian at each box's centre (sigma = alpha
    times the box's side over 6); the box target sits on every location of a
    smaller Gaussian (beta) inside the box, weighted by it and normalised by
    the log of the box's area, as TTFNet does. Larger boxes are drawn first,
    so a small box's targets win where they overlap. An `ignore` box marks
    its class's heatmap as unknown over its area instead."""
    oh, ow = h // STRIDE, w // STRIDE
    C = len(CLASSES) if classes is None else int(classes)
    hm = np.zeros((C, oh, ow), np.float32)
    ign = np.zeros((C, oh, ow), np.float32)
    reg = np.zeros((4, oh, ow), np.float32)
    wt = np.zeros((oh, ow), np.float32)
    ys = (np.arange(oh) + 0.5) * STRIDE
    xs = (np.arange(ow) + 0.5) * STRIDE
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][3] - boxes[i][1]) * (boxes[i][4] - boxes[i][2]))
    for i in order:
        c, x0, y0, x1, y1, ignore = boxes[i]
        if c >= C:
            continue
        bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        gx0, gx1 = int(max(0, math.floor(x0 / STRIDE))), int(min(ow, math.ceil(x1 / STRIDE)))
        gy0, gy1 = int(max(0, math.floor(y0 / STRIDE))), int(min(oh, math.ceil(y1 / STRIDE)))
        if gx1 <= gx0 or gy1 <= gy0:
            continue
        if ignore:
            ign[c, gy0:gy1, gx0:gx1] = 1
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        sx, sy = max(alpha * bw / 6, 0.8 * STRIDE / 2), max(alpha * bh / 6, 0.8 * STRIDE / 2)
        gx = np.exp(-((xs[gx0:gx1] - cx) ** 2) / (2 * sx * sx))
        gy = np.exp(-((ys[gy0:gy1] - cy) ** 2) / (2 * sy * sy))
        g = gy[:, None] * gx[None, :]
        # the centre's own cell is exactly 1
        ci, cj = min(max(int(cy // STRIDE), gy0), gy1 - 1), min(max(int(cx // STRIDE), gx0), gx1 - 1)
        g = g / max(g[ci - gy0, cj - gx0], 1e-9)
        g = np.minimum(g, 1.0)
        hm[c, gy0:gy1, gx0:gx1] = np.maximum(hm[c, gy0:gy1, gx0:gx1], g)
        sbx, sby = max(beta * bw / 6, 0.5 * STRIDE / 2), max(beta * bh / 6, 0.5 * STRIDE / 2)
        rg = np.exp(-((ys[gy0:gy1, None] - cy) ** 2) / (2 * sby * sby) - ((xs[None, gx0:gx1] - cx) ** 2) / (2 * sbx * sbx))
        rg = rg / max(rg.max(), 1e-9)
        rg[rg < 0.05] = 0
        if rg.sum() <= 0:
            continue
        put = rg > 0
        sub = wt[gy0:gy1, gx0:gx1]
        norm = math.log(bw * bh + 1.0) * rg / rg.sum()
        sub[put] = norm[put]
        for k, v in enumerate((x0, y0, x1, y1)):
            r = reg[k, gy0:gy1, gx0:gx1]
            r[put] = v
    return hm, ign, reg, wt
