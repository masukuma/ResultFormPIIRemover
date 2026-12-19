"""M3, the ink segmenter (NEURAL.md §2; milestone 5): a small U-Net over
512 x 512 tiles of the page at full resolution, overlapping, with
milestone 2's rule stem, written by hand from the pipeline's rules
(`stem_hand`, the owner's choice), in front of it.

**What it reads.** A tile as stored (no EXIF turn), RGB, float32, 0-255.
The stem (`stem.LAYERS`, its weights fixed: the hand-written ones) turns
it into three rule channels (stamp ink, dark ink, rules, as the pipeline's
`color_ink`, `dark_ink` and `rule_lines` compute them); the U-Net reads the
tile scaled as M1 and M2 read pages, (v / 255 - 0.5) / 0.25, with the
stem's three channels beside it.

**What it says.** Per pixel, four probabilities: paper, print and rules,
pen, stamp ink (`CLASSES`). They are separate sigmoids, so a pixel of pen
under a stamp can be both. A pixel is marked for a class above 0.5.

**Programmable parts** (§2): the stem (684 weights) and the per-class
output layer, `head`: a 1x1 convolution from the last decoder features and
the stem's three channels to the four classes. The rest, the U-Net, is
trained.

**Tiles.** A page is read in tiles of `TILE` px, `OVERLAP` px apart at
the joins (`tiles`); each pixel's answer is the tile's that owns it, split
at the middle of each overlap, so that no answer comes from a tile's edge.
A tile is cut from the page at whole px; a page smaller than a tile is
padded by repeating its edge pixels. Python and Rust (`rust/src/nn.rs`)
cut the same tiles.

**Labels.** Synthetic pages (`rfpii dataset synth`, full size): exact
(print, pen and stamp ink are drawn on separate layers). Real pages the
teacher published: the pipeline's own ink (the teacher dataset's mask:
dark ink, coloured ink): rules (an opening of the dark ink by a line of a
fortieth of the long side) and the dark ink on the template's print where
the alignment puts it are print; the rest of the dark ink is pen; coloured
ink is stamp ink. Approximate, and weighted less. Under the teacher's
signature masks (a signature box it blacked, the blocks it blacked there:
`SURE`, bit 8 of a real tile's labels; milestone 6) pen is pen: the ink
under a mask the teacher put over a signature, less the template's print
and the rules, is the signature's. There print and pen are trained apart
as on synthetic pages, and measured (`signature_pen`).

    python3 -I nn/run.py rfpii_nn.m3 prepare --synthetic DS --teacher DS ... --manifests RUN/public ... --templates T --gold G --out TILES
    python3 -I nn/run.py rfpii_nn.m3 train --tiles TILES --recipe nn/recipes/m3.json --out RUN [--init RUN0]
    python3 -I nn/run.py rfpii_nn.m3 export --run RUN
    python3 -I nn/run.py rfpii_nn.m3 measure --run RUN --synthetic GOLD/synthetic --teacher DS ... --manifests ... --templates T --out RUN/m3-measure.json
"""

import argparse
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

from . import pre, stem
from .dataset import Dataset

TILE = 512
OVERLAP = 64
CLASSES = ["paper", "print", "pen", "stamp"]
BITS = {"print": 1, "pen": 2, "stamp": 4}
SURE = 8  # a real tile's label bit: pen and print known here (under a signature mask the teacher blacked)
THRESHOLD = 0.5
HERE = os.path.dirname(os.path.abspath(__file__))
HAND_STEM = os.path.join(os.path.dirname(HERE), "stems", "hand.npz")
# a tile kept for training: this many px, a random crop of CROP px from it each time
STORE = 448


# --- tiles (shared with rust/src/nn.rs) ---------------------------------------------------------

def starts(n, tile=TILE, overlap=OVERLAP):
    """Where the tiles start along a side of n px."""
    if n <= tile:
        return [0]
    step = tile - overlap
    out = list(range(0, n - tile, step))
    if not out or out[-1] != n - tile:
        out.append(n - tile)
    return out


def owned(st, n, tile=TILE):
    """The span [lo, hi) each tile owns along a side of n px: split at the
    middle of each overlap."""
    out = []
    for i, s in enumerate(st):
        lo = 0 if i == 0 else (st[i - 1] + min(tile, n) + s) // 2
        hi = n if i == len(st) - 1 else (s + min(tile, n) + st[i + 1]) // 2
        out.append((lo, hi))
    return out


def tiles(w, h, tile=TILE, overlap=OVERLAP):
    """The tiles of a w x h page: each (x0, y0, x1, y1) cut from the page
    (at most `tile` px each way) and the region it owns (ox0, oy0, ox1,
    oy1), row by row."""
    xs, ys = starts(w, tile, overlap), starts(h, tile, overlap)
    ox, oy = owned(xs, w, tile), owned(ys, h, tile)
    out = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            out.append(((x, y, min(x + tile, w), min(y + tile, h)), (ox[i][0], oy[j][0], ox[i][1], oy[j][1])))
    return out


def tile_input(rgb, t, tile=TILE):
    """(1, 3, tile, tile) float32 0-255: the tile cut from an RGB page,
    padded at the right and bottom by repeating its edge pixels."""
    x0, y0, x1, y1 = t
    crop = rgb[y0:y1, x0:x1]
    ph, pw = tile - (y1 - y0), tile - (x1 - x0)
    if ph or pw:
        crop = cv2.copyMakeBorder(np.ascontiguousarray(crop), 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(crop.astype(np.float32).transpose(2, 0, 1))[None]


def bits_of(probs):
    """(4, h, w) probabilities -> uint8 bits: 1 print, 2 pen, 4 stamp."""
    out = np.zeros(probs.shape[1:], np.uint8)
    for c, b in BITS.items():
        out |= np.where(probs[CLASSES.index(c)] > THRESHOLD, b, 0).astype(np.uint8)
    return out


def tile_sha(bits):
    """The SHA-256 of a tile's owned mask, as a manifest records it: the
    uint8 bits row by row, then its width and height as 4-byte
    little-endian numbers."""
    h, w = bits.shape
    return hashlib.sha256(np.ascontiguousarray(bits).tobytes() + int(w).to_bytes(4, "little") + int(h).to_bytes(4, "little")).hexdigest()


def read_page(sess, rgb, only=None):
    """M3 on a whole RGB page with an ONNX session: (bits (h, w) uint8,
    per-tile records [(tile, owned, sha)]). `only`: boxes (x0, y0, x1, y1);
    when given, only the tiles whose owned region meets one are read (the
    rest of the mask stays 0)."""
    h, w = rgb.shape[:2]
    out = np.zeros((h, w), np.uint8)
    recs = []
    for t, o in tiles(w, h):
        if only is not None and not any(b[0] < o[2] and b[2] > o[0] and b[1] < o[3] and b[3] > o[1] for b in only):
            continue
        p = sess.run(["ink"], {"image": tile_input(rgb, t)})[0][0]
        b = bits_of(p[:, : t[3] - t[1], : t[2] - t[0]])
        sub = b[o[1] - t[1]: o[3] - t[1], o[0] - t[0]: o[2] - t[0]]
        out[o[1]:o[3], o[0]:o[2]] = sub
        recs.append((t, o, tile_sha(sub)))
    return out, recs


# --- the model -----------------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def build_m3(widths=(8, 16, 24, 32, 48), stem_w=None):
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional
    sw = stem.clean(stem_w if stem_w is not None else stem.load(HAND_STEM))

    def cbr(cin, cout, s=1):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def sep(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cin, 3, 1, 1, groups=cin, bias=False), nn.Conv2d(cin, cout, 1, bias=False),
                             nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    w0, w1, w2, w3, w4 = widths

    class Stem(nn.Module):
        """The rule stem, its weights fixed (buffers, not parameters)."""

        def __init__(self):
            super().__init__()
            for l in stem.LAYERS:
                self.register_buffer(l.name + "__w", torch.from_numpy(sw[l.name + ".w"].copy()))
                self.register_buffer(l.name + "__b", torch.from_numpy(sw[l.name + ".b"].copy()))

        def forward(self, x):
            p = {l.name + s: getattr(self, l.name + "__" + s[1:]) for l in stem.LAYERS for s in (".w", ".b")}
            o = stem.torch_run(p, x)
            return torch.stack([o[n] for n in stem.OUTPUTS], 1)

    class M3(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = Stem()
            self.e0 = cbr(6, w0)
            self.e1 = nn.Sequential(cbr(w0, w1, 2), cbr(w1, w1))
            self.e2 = nn.Sequential(cbr(w1, w2, 2), cbr(w2, w2))
            self.e3 = nn.Sequential(cbr(w2, w3, 2), cbr(w3, w3))
            self.e4 = nn.Sequential(cbr(w3, w4, 2), cbr(w4, w4))
            self.d3 = cbr(w4 + w3, w3)
            self.d2 = sep(w3 + w2, w2)
            self.d1 = sep(w2 + w1, w1)
            self.d0 = sep(w1 + w0, w0)
            # the per-class output layer: a programmable part (§2)
            self.head = nn.Conv2d(w0 + 3, len(CLASSES), 1)

        def logits(self, x):
            s = self.stem(x)
            z = torch.cat([(x * (1.0 / 255.0) - 0.5) * 4.0, s], 1)
            e0 = self.e0(z)
            e1 = self.e1(e0)
            e2 = self.e2(e1)
            e3 = self.e3(e2)
            e4 = self.e4(e3)
            up = lambda a: F.interpolate(a, scale_factor=2.0, mode="nearest")
            d3 = self.d3(torch.cat([up(e4), e3], 1))
            d2 = self.d2(torch.cat([up(d3), e2], 1))
            d1 = self.d1(torch.cat([up(d2), e1], 1))
            d0 = self.d0(torch.cat([up(d1), e0], 1))
            return self.head(torch.cat([d0, s], 1)), d0, s

        def forward(self, x):
            return torch.sigmoid(self.logits(x)[0])

    return M3()


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


# --- labels ---------------------------------------------------------------------------------------

def rule_lines(dark):
    """`masking::rule_lines`: an opening of the dark ink by a horizontal and
    a vertical line of a fortieth of the page's long side."""
    h, w = dark.shape
    n = max(3, int(round(max(h, w) / 40)))
    d = dark.astype(np.uint8)
    hor = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((1, n), np.uint8))
    ver = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((n, 1), np.uint8))
    return (hor | ver) > 0


def signature_region(labels, mp, w, h):
    """Where the teacher masked a signature: each signature box it didn't
    find empty, within the blocks it blacked (the manifest's grid), as a
    boolean image."""
    out = np.zeros((h, w), bool)
    if not mp or not mp.get("blocks"):
        return out
    from .disagree import unpack
    g = unpack(mp["blocks"])
    px = np.kron(g, np.ones((8, 8), bool))[:h, :w]
    if px.shape != (h, w):
        q = np.zeros((h, w), bool)
        q[: px.shape[0], : px.shape[1]] = px
        px = q
    for b in (labels or {}).get("boxes", []):
        if b.get("class") != "signature" or b.get("empty") or b.get("mode") == "empty":
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in b["box"])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] |= px[y0:y1, x0:x1]
    return out


def real_bits(mask, mp, refs, w, h, labels=None):
    """Approximate M3 labels of a real page from the teacher's ink mask
    (bit 1 dark ink, 4 coloured ink) and its manifest: 1 print, 2 pen,
    4 stamp; with the page's labels, `SURE` (8) under its signature masks,
    where pen is the signature's ink (`signature_region`)."""
    dark = (mask & 1) > 0
    stamp = (mask & 4) > 0
    printed = np.zeros_like(dark)
    tname = (mp or {}).get("template")
    H = ((mp or {}).get("alignment") or {}).get("H")
    if tname in refs and H:
        warped = cv2.warpPerspective(refs[tname].astype(np.uint8) * 255, np.array(H, np.float64), (w, h), flags=cv2.INTER_NEAREST)
        printed = cv2.dilate(warped, np.ones((5, 5), np.uint8)) > 0
    pr = rule_lines(dark) | (dark & printed)
    out = np.zeros((h, w), np.uint8)
    out[pr] |= 1
    out[dark & ~pr] |= 2
    out[stamp] |= 4
    if labels is not None:
        out[signature_region(labels, mp, w, h)] |= SURE
    return out


def synth_bits(mask):
    return (mask & 7).astype(np.uint8)


# --- prepare: the tile store ------------------------------------------------------------------------

def _private(p):
    os.makedirs(p, mode=0o700, exist_ok=True)
    os.chmod(p, 0o700)


def _wopen(path, mode="w"):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, mode)


def pick_tiles(boxes, w, h, n, rng):
    """`n` tile origins of STORE px: most centred near a field or stamp
    (jittered), the rest anywhere."""
    out = []
    fields = [b["box"] for b in boxes if b.get("class") in ("signature", "id_number", "phone_number", "stamp", "comment_text", "name")
              and not b.get("empty")]
    for k in range(n):
        if fields and k < int(0.7 * n):
            b = fields[rng.integers(len(fields))]
            cx = (b[0] + b[2]) / 2 + rng.normal(0, STORE / 6)
            cy = (b[1] + b[3]) / 2 + rng.normal(0, STORE / 6)
        else:
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        x0 = int(np.clip(cx - STORE / 2, 0, max(0, w - STORE)))
        y0 = int(np.clip(cy - STORE / 2, 0, max(0, h - STORE)))
        out.append((x0, y0))
    return out


def prepare(synthetic, teacher, manifest_dirs, templates, gold, out, per_page=8, max_real=320, max_synth=None, seed=0):
    """Tiles for training (train split) and validation (val split): each a
    PNG of the page's pixels and a PNG of its label bits, with its source
    (synthetic, exact; real, approximate)."""
    from . import gold as gold_mod
    from .disagree import manifests_by_source, references
    from . import models
    _private(out)
    excl = gold_mod.Exclusion.load(gold)
    rng = np.random.default_rng(seed)
    refs = references(templates, models.PRINTINGS)
    mans = manifests_by_source(manifest_dirs) if manifest_dirs else {}
    stores = {s: (open(os.path.join(out, s + ".bin"), "wb"), []) for s in ("train", "val")}
    counts = {}

    def put(split, img, lab, src, page_id):
        f, idx = stores[split]
        a = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()
        b = cv2.imencode(".png", lab)[1].tobytes()
        off = f.tell()
        f.write(a)
        f.write(b)
        idx.append({"off": off, "img": len(a), "lab": len(b), "source": src, "page": page_id})
        counts[split + "/" + src] = counts.get(split + "/" + src, 0) + 1

    def tiles_of(split, rgb, bits, boxes, src, page_id):
        h, w = bits.shape
        for (x0, y0) in pick_tiles(boxes, w, h, per_page, rng):
            img = rgb[y0:y0 + STORE, x0:x0 + STORE]
            lab = bits[y0:y0 + STORE, x0:x0 + STORE]
            if img.shape[0] < STORE or img.shape[1] < STORE:
                continue
            put(split, np.ascontiguousarray(img), np.ascontiguousarray(lab), src, page_id)

    for d in synthetic:
        ds = Dataset(d)
        n = 0
        for split in ("train", "val"):
            for e in ds.pages(split, exclude=excl):
                if max_synth and n >= max_synth:
                    break
                lab = ds.labels(e)
                rgb = pre.read(ds.image_path(e))
                m = cv2.imread(ds.mask_path(e), cv2.IMREAD_UNCHANGED)
                if m is None or m.shape[:2] != rgb.shape[:2]:
                    continue
                tiles_of(split, rgb, synth_bits(m), lab.get("boxes", []), "synthetic", e["id"])
                n += 1
    for d in teacher:
        ds = Dataset(d)
        for split in ("train", "val"):
            pages = [e for e in ds.pages(split, exclude=excl) if not e.get("held")]
            rng.shuffle(pages)
            k = 0
            for e in pages:
                if k >= (max_real if split == "train" else max(8, max_real // 8)) // max(1, len(teacher)):
                    break
                lab = ds.labels(e)
                src = lab["page"]["source"]
                mp = mans.get((src.get("sha256"), int(src.get("page") or 1)))
                if mp is None:
                    continue
                rgb = pre.read(ds.image_path(e))
                m = cv2.imread(ds.mask_path(e), cv2.IMREAD_UNCHANGED)
                if m is None or m.shape[:2] != rgb.shape[:2]:
                    continue
                h, w = m.shape[:2]
                tiles_of(split, rgb, real_bits(m, mp, refs, w, h, lab), lab.get("boxes", []), "real", e["id"])
                k += 1
    for s, (f, idx) in stores.items():
        f.close()
        with _wopen(os.path.join(out, s + ".json")) as g:
            json.dump(idx, g)
    meta = {"tile": STORE, "counts": counts, "synthetic": [os.path.basename(os.path.normpath(d)) for d in synthetic],
            "teacher": [os.path.basename(os.path.normpath(d)) for d in teacher], "per_page": per_page, "seed": seed}
    with _wopen(os.path.join(out, "tiles.json")) as g:
        json.dump(meta, g, indent=1)
    return meta


class Tiles:
    def __init__(self, folder, split):
        with open(os.path.join(folder, split + ".json"), encoding="utf-8") as f:
            self.idx = json.load(f)
        with open(os.path.join(folder, split + ".bin"), "rb") as f:
            self.blob = f.read()

    def __len__(self):
        return len(self.idx)

    def get(self, i):
        e = self.idx[i]
        a = self.blob[e["off"]: e["off"] + e["img"]]
        b = self.blob[e["off"] + e["img"]: e["off"] + e["img"] + e["lab"]]
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(a, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        lab = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
        return img, lab, e["source"]


# --- training ---------------------------------------------------------------------------------------

def augment(img, rng):
    x = img.astype(np.float32)
    if rng.random() < 0.5:  # light and contrast
        x = (x - 128.0) * rng.uniform(0.7, 1.2) + 128.0 + rng.uniform(-25, 20)
    if rng.random() < 0.25:  # faint: ink pulled towards the paper
        paper = np.percentile(x, 90)
        x = paper - (paper - x) * rng.uniform(0.35, 0.8)
    if rng.random() < 0.2:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.2))
    return np.clip(x, 0, 255)


def batch(tiles_by_src, n, crop, rng, real_share, train=True):
    xs, ys, ws = [], [], []
    for k in range(n):
        src = "real" if (tiles_by_src.get("real") and rng.random() < real_share) else "synthetic"
        if not tiles_by_src.get(src):
            src = "real"
        store, ids = tiles_by_src[src]
        img, lab, s = store.get(ids[rng.integers(len(ids))])
        y0, x0 = rng.integers(0, img.shape[0] - crop + 1), rng.integers(0, img.shape[1] - crop + 1)
        img, lab = img[y0:y0 + crop, x0:x0 + crop], lab[y0:y0 + crop, x0:x0 + crop]
        x = augment(img, rng) if train else img.astype(np.float32)
        xs.append(x.transpose(2, 0, 1))
        t = np.stack([(lab & 7) == 0, (lab & 1) > 0, (lab & 2) > 0, (lab & 4) > 0, (lab & SURE) > 0]).astype(np.float32)
        ys.append(t)
        ws.append(1.0 if s == "synthetic" else -1.0)
    return np.stack(xs).astype(np.float32), np.stack(ys), np.array(ws, np.float32)


CHANNEL_W = [1.0, 1.0, 3.0, 3.0]


def loss_of(torch, logits, y, src, real_weight):
    """Per-channel BCE (weighted), and soft Dice on pen and stamp. On real
    tiles (src < 0), print and pen are told apart only approximately: the
    BCE of print and pen there is replaced by that of "dark ink" (print or
    pen) and weighted by `real_weight`; under the teacher's signature masks
    (`y`'s fifth channel, `SURE`, when given) print and pen count as on a
    synthetic tile, and pen there counts in the Dice term too."""
    F = torch.nn.functional
    sure = y[:, 4] if y.shape[1] > 4 else torch.zeros_like(y[:, 0])
    y = y[:, :4]
    syn = (src > 0).float()[:, None, None, None]
    wch = torch.tensor(CHANNEL_W, dtype=logits.dtype)[None, :, None, None]
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * wch
    p = torch.sigmoid(logits)
    # real tiles: print/pen as "dark ink", the max of the two
    dark_p = torch.maximum(p[:, 1], p[:, 2]).clamp(1e-6, 1 - 1e-6)
    dark_y = torch.maximum(y[:, 1], y[:, 2])
    dark_bce = -(dark_y * torch.log(dark_p) + (1 - dark_y) * torch.log(1 - dark_p))
    real_terms = bce[:, 0] + bce[:, 3] + 2.0 * dark_bce + 0.3 * (bce[:, 1] + bce[:, 2])
    syn_terms = bce.sum(1)
    real_terms = sure * syn_terms + (1 - sure) * real_terms
    per_px = syn[:, 0] * syn_terms + (1 - syn[:, 0]) * real_weight * real_terms
    loss = per_px.mean()
    for c in (2, 3):
        pc, yc = p[:, c], y[:, c]
        m = torch.maximum(syn[:, 0], sure) if c == 2 else torch.ones_like(syn[:, 0])
        inter = (pc * yc * m).sum()
        den = (pc * m).sum() + (yc * m).sum()
        loss = loss + 0.5 * (1 - (2 * inter + 1) / (den + 1))
    return loss


def train(tiles_dir, recipe_path, out, init=None):
    from .train import Checkpoint, versions, commit, now, write_private
    torch = _torch()
    with open(recipe_path, encoding="utf-8") as f:
        recipe = json.load(f)
    torch.set_num_threads(recipe.get("threads", 4))
    torch.manual_seed(recipe["seed"])
    rng = np.random.default_rng(recipe["seed"])
    _private(out)
    tr = Tiles(tiles_dir, "train")
    va = Tiles(tiles_dir, "val")
    by = {}
    for i, e in enumerate(tr.idx):
        by.setdefault(e["source"], []).append(i)
    tby = {s: (tr, ids) for s, ids in by.items()}
    vby_ids = {}
    for i, e in enumerate(va.idx):
        vby_ids.setdefault(e["source"], []).append(i)
    data_text = "".join("%s %s %d\n" % (e["source"], e["page"], e["off"]) for e in tr.idx)
    dl_sha = hashlib.sha256(data_text.encode()).hexdigest()
    write_private(os.path.join(out, "m3_data_list.txt"), data_text)
    model = build_m3(tuple(recipe.get("widths", (8, 16, 24, 32, 48))))
    started = None
    if init:
        # the previous version's weights (NEURAL.md §6: S_k from S_(k-1); a
        # repaired version's, to confirm or reject its repair, §5)
        ck0 = torch.load(os.path.join(init, "m3.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state"])
        with open(os.path.join(init, "m3.pt"), "rb") as f:
            started = {"run": os.path.basename(os.path.normpath(init)), "file": "m3.pt", "sha256": hashlib.sha256(f.read()).hexdigest()}
    params = [p for n, p in model.named_parameters()]
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=1e-4)
    steps = recipe["steps"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=recipe["lr"], total_steps=steps, pct_start=0.05)
    ck = Checkpoint(torch, os.path.join(out, "m3.ckpt"), dict(recipe, init=started), dl_sha, recipe.get("checkpoint_minutes", 10))
    start, losses, spent = ck.load(model, opt, sched, rng)
    t0 = time.time()
    model.train()
    for step in range(start, steps):
        x, y, src = batch(tby, recipe["batch"], recipe["crop"], rng, recipe.get("real_share", 0.4))
        logits = model.logits(torch.from_numpy(x))[0]
        loss = loss_of(torch, logits, torch.from_numpy(y), torch.from_numpy(src), recipe.get("real_weight", 0.5))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(round(float(loss), 5))
        if (step + 1) % 50 == 0:
            print(json.dumps({"step": step + 1, "loss": float(np.mean(losses[-50:])), "s": round(spent + time.time() - t0, 1)}), flush=True)
        ck.save(step + 1, model, opt, sched, rng, losses, spent + time.time() - t0)
    seconds = spent + time.time() - t0
    model.eval()
    # validation on the val tiles: IoU per class, synthetic and real apart
    val = {}
    with torch.no_grad():
        for s, ids in vby_ids.items():
            tp = np.zeros(4)
            un = np.zeros(4)
            sp = np.zeros(2)  # pen under the teacher's signature masks: intersection, union
            for i in ids[:200]:
                img, lab, _ = va.get(i)
                p = model(torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1)[None].copy()))[0].numpy()
                pb = p > THRESHOLD
                tb = np.stack([(lab & 7) == 0, (lab & 1) > 0, (lab & 2) > 0, (lab & 4) > 0])
                if s == "real":  # print or pen: dark ink
                    sure = (lab & SURE) > 0
                    sp += [(pb[2] & tb[2] & sure).sum(), ((pb[2] | tb[2]) & sure).sum()]
                    pb = np.stack([pb[0], pb[1] | pb[2], pb[1] | pb[2], pb[3]])
                    tb = np.stack([tb[0], tb[1] | tb[2], tb[1] | tb[2], tb[3]])
                tp += (pb & tb).reshape(4, -1).sum(1)
                un += (pb | tb).reshape(4, -1).sum(1)
            val[s] = {c: round(float(tp[k] / un[k]), 4) if un[k] else None for k, c in enumerate(CLASSES)}
            if s == "real":
                val[s]["signature_pen"] = round(float(sp[0] / sp[1]), 4) if sp[1] else None
    torch.save({"state": model.state_dict(), "recipe": recipe}, os.path.join(out, "m3.pt"))
    run_path = os.path.join(out, "run.json")
    run = json.load(open(run_path, encoding="utf-8")) if os.path.exists(run_path) else {}
    run["m3"] = {"recipe": recipe, "init": started, "commit": commit(), "versions": versions(), "data_list_sha256": dl_sha, "tiles": len(tr),
                 "tiles_by_source": {s: len(v) for s, v in by.items()}, "params": n_params(model), "steps": steps,
                 "seconds": round(seconds, 1), "finished": now(), "loss_last_100": float(np.mean(losses[-100:])), "val_iou": val}
    write_private(run_path, json.dumps(run, indent=1) + "\n")
    ck.done()
    print(json.dumps({"done": True, "val_iou": val, "seconds": round(seconds, 1)}))
    return run["m3"]


def load(run_dir):
    torch = _torch()
    ck = torch.load(os.path.join(run_dir, "m3.pt"), map_location="cpu", weights_only=False)
    m = build_m3(tuple(ck["recipe"].get("widths", (8, 16, 24, 32, 48))))
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def export(run_dir, opset=17):
    """m3.onnx: input "image" (N, 3, H, W) float32 RGB 0-255 (H and W
    multiples of 16), output "ink" (N, 4, H, W): paper, print, pen, stamp
    probabilities. Checked against PyTorch."""
    from .train import write_private
    torch = _torch()
    torch.set_num_threads(4)
    import onnxruntime as ort
    model, ck = load(run_dir)
    path = os.path.join(run_dir, "m3.onnx")
    x = torch.zeros(1, 3, TILE, TILE)
    torch.onnx.export(model, (x,), path, input_names=["image"], output_names=["ink"], opset_version=opset,
                      dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}, "ink": {0: "n", 2: "h", 3: "w"}}, dynamo=False)
    sess = session(path)
    rng = np.random.default_rng(0)
    worst, same = 0.0, 0
    n = 0
    for k in range(3):
        xi = rng.uniform(0, 255, (1, 3, 128, 192)).astype(np.float32) if k else np.full((1, 3, 64, 64), 230.0, np.float32)
        with torch.no_grad():
            a = model(torch.from_numpy(xi)).numpy()
        b = sess.run(["ink"], {"image": xi})[0]
        worst = max(worst, float(np.abs(a - b).max()))
        same += int(((a > THRESHOLD) == (b > THRESHOLD)).mean() * 1e6)
        n += 1
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    rep = {"onnx": "m3.onnx", "sha256": sha, "bytes": os.path.getsize(path), "opset": opset, "max_abs_diff": worst,
           "same_marks_per_million": same // n, "params": n_params(model)}
    p = os.path.join(run_dir, "export-m3.json")
    write_private(p, json.dumps(rep, indent=1) + "\n")
    return rep


def session(path, threads=1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


# --- measures ------------------------------------------------------------------------------------------

def pipeline_dark(rgb):
    from .disagree import dark_ink
    return dark_ink(rgb)


def pipeline_color(rgb):
    """`stamps::color_ink`: Lab, each channel's 31x31 median as the paper,
    da^2 + db^2 > 81 and da > -2 and dL < 5, a 2x2 opening."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
    med = np.stack([cv2.medianBlur(np.ascontiguousarray(lab[:, :, c].astype(np.uint8)), 31) for c in range(3)], 2).astype(np.int16)
    d = lab - med
    m = ((d[:, :, 1] ** 2 + d[:, :, 2] ** 2) > 81) & (d[:, :, 1] > -2) & (d[:, :, 0] < 5)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0


class Count:
    def __init__(self):
        self.tp = self.fp = self.fn = 0

    def add(self, pred, truth):
        self.tp += int((pred & truth).sum())
        self.fp += int((pred & ~truth).sum())
        self.fn += int((~pred & truth).sum())

    def out(self):
        u = self.tp + self.fp + self.fn
        return {"iou": round(self.tp / u, 4) if u else None, "recall": round(self.tp / (self.tp + self.fn), 4) if self.tp + self.fn else None,
                "precision": round(self.tp / (self.tp + self.fp), 4) if self.tp + self.fp else None, "truth_px": self.tp + self.fn}


def faint_pen(rgb, pen):
    """Pen pixels whose grey is within 60 levels of the paper around them
    (the paper: a 31 px median of the grey)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    paper = cv2.medianBlur(g, 31).astype(np.int16)
    return pen & ((paper - g.astype(np.int16)) < 60)


def measure(run_dir, synthetic, teacher, manifest_dirs, templates, out, max_synth=120, max_real=60, onnx=None):
    """M3's measures (milestone 5): per class IoU on synthetic truth (the
    gold set's pages, never trained on), against the pipeline's own ink
    rules on the same pages (the baseline); faint strokes, pen on rules and
    pen under a stamp; IoU against the pipeline's masks on real pages the
    teacher published (constituencies held out); time per page."""
    from .disagree import manifests_by_source, references
    from . import models
    sess = session(onnx or os.path.join(run_dir, "m3.onnx"))
    res = {"synthetic": {}, "real": {}, "time": {}}
    cs = {k: Count() for k in ("print", "pen", "stamp", "dark_m3", "dark_pipeline", "stamp_pipeline", "faint_m3", "faint_pipeline",
                                "pen_on_rules_m3", "pen_on_rules_pipeline", "pen_under_stamp_m3", "pen_under_stamp_pipeline",
                                "print_as_pen_on_rules")}
    times, pages = [], 0
    for d in synthetic:
        ds = Dataset(d)
        for e in ds.pages(None, exclude=None):
            if pages >= max_synth:
                break
            if e.get("kind") != "form":
                continue
            rgb = pre.read(ds.image_path(e))
            m = cv2.imread(ds.mask_path(e), cv2.IMREAD_UNCHANGED)
            if m is None or m.shape[:2] != rgb.shape[:2]:
                continue
            t0 = time.time()
            bits, _ = read_page(sess, rgb)
            times.append(time.time() - t0)
            pages += 1
            tp, tpen, tst = (m & 1) > 0, (m & 2) > 0, (m & 4) > 0
            pp, ppen, pst = (bits & 1) > 0, (bits & 2) > 0, (bits & 4) > 0
            cs["print"].add(pp, tp)
            cs["pen"].add(ppen, tpen)
            cs["stamp"].add(pst, tst)
            dark_t = tp | tpen
            pd = pipeline_dark(rgb)
            cs["dark_m3"].add(pp | ppen, dark_t)
            cs["dark_pipeline"].add(pd, dark_t)
            cs["stamp_pipeline"].add(pipeline_color(rgb), tst)
            fp = faint_pen(rgb, tpen)
            if fp.any():
                cs["faint_m3"].add(ppen & fp, fp)
                cs["faint_pipeline"].add(pd & fp, fp)
            rules = cv2.dilate(rule_lines(tp).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            on = tpen & rules
            if on.any():
                cs["pen_on_rules_m3"].add(ppen & on, on)
                cs["pen_on_rules_pipeline"].add(pd & on, on)
            rp = rules & tp & ~tpen
            if rp.any():
                cs["print_as_pen_on_rules"].add(ppen & rp, rp)
            us = tpen & tst
            if us.any():
                cs["pen_under_stamp_m3"].add(ppen & us, us)
                cs["pen_under_stamp_pipeline"].add(pd & us, us)
    res["synthetic"] = {"pages": pages, **{k: v.out() for k, v in cs.items()}}
    res["synthetic"]["notes"] = ("print, pen, stamp: M3 against exact truth; dark_m3: print or pen against print and pen; dark_pipeline: "
                                 "the pipeline's dark_ink against the same; faint: pen pixels within 60 grey levels of the paper "
                                 "(recall: share of them marked pen by M3, or dark by the pipeline); pen_on_rules: pen within a px of a "
                                 "printed rule; print_as_pen_on_rules: printed rule px M3 calls pen (recall here = share wrongly marked); "
                                 "pen_under_stamp: pen under stamp ink")
    # real pages the teacher published, of held-out constituencies
    refs = references(templates, models.PRINTINGS)
    mans = manifests_by_source(manifest_dirs) if manifest_dirs else {}
    rc = {k: Count() for k in ("dark", "stamp", "rules_as_print", "writing_as_pen", "signature_pen", "signature_pen_pipeline")}
    rpages, rtimes = 0, []
    for d in teacher:
        ds = Dataset(d)
        for e in ds.pages("test", exclude=None):
            if rpages >= max_real:
                break
            if e.get("held"):
                continue
            lab = ds.labels(e)
            src = lab["page"]["source"]
            mp = mans.get((src.get("sha256"), int(src.get("page") or 1)))
            if mp is None:
                continue
            rgb = pre.read(ds.image_path(e))
            m = cv2.imread(ds.mask_path(e), cv2.IMREAD_UNCHANGED)
            if m is None:
                continue
            t0 = time.time()
            bits, _ = read_page(sess, rgb)
            rtimes.append(time.time() - t0)
            rpages += 1
            h, w = m.shape
            rb = real_bits(m, mp, refs, w, h)
            pp, ppen, pst = (bits & 1) > 0, (bits & 2) > 0, (bits & 4) > 0
            rc["dark"].add(pp | ppen, (m & 1) > 0)
            rc["stamp"].add(pst, (m & 4) > 0)
            rl = rule_lines((m & 1) > 0)
            rc["rules_as_print"].add(pp & rl, rl)
            wr = (rb & 2) > 0
            rc["writing_as_pen"].add(ppen, wr)
            # under the teacher's signature masks: the ink there off the
            # print and rules is the signature's (milestone 6)
            sure = signature_region(lab, mp, w, h)
            if sure.any():
                rc["signature_pen"].add(ppen & sure, wr & sure)
                rc["signature_pen_pipeline"].add(pipeline_dark(rgb) & sure, wr & sure)
    res["real"] = {"pages": rpages, **{k: v.out() for k, v in rc.items()},
                   "notes": "against the pipeline's own masks (approximate truth): dark = print or pen against dark_ink; stamp against "
                            "color_ink; rules_as_print: rule px marked print (recall); writing_as_pen: pen against dark ink off the "
                            "template's print and rules; signature_pen: the same under the teacher's signature masks (a signature "
                            "box it blacked, within its blacked blocks), where that ink is the signature's; signature_pen_pipeline: "
                            "the pipeline's dark ink there against the same (its print not told from pen)"}
    allt = times + rtimes
    res["time"] = {"pages": len(allt), "median_s_one_thread": round(float(np.median(allt)), 3) if allt else None,
                   "median_s_synthetic": round(float(np.median(times)), 3) if times else None,
                   "median_s_real": round(float(np.median(rtimes)), 3) if rtimes else None}
    with _wopen(out) as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.m3", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--synthetic", action="append", default=[])
    p.add_argument("--teacher", action="append", default=[])
    p.add_argument("--manifests", action="append", default=[])
    p.add_argument("--templates", required=True)
    p.add_argument("--gold", required=True)
    p.add_argument("--per-page", type=int, default=8)
    p.add_argument("--max-real", type=int, default=320)
    p.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--tiles", required=True)
    t.add_argument("--recipe", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--init", help="a run to start from (its m3.pt): the previous version, or a repaired one to confirm")
    e = sub.add_parser("export")
    e.add_argument("--run", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--run", required=True)
    m.add_argument("--onnx")
    m.add_argument("--synthetic", action="append", default=[])
    m.add_argument("--teacher", action="append", default=[])
    m.add_argument("--manifests", action="append", default=[])
    m.add_argument("--templates", required=True)
    m.add_argument("--max-synth", type=int, default=120)
    m.add_argument("--max-real", type=int, default=60)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    if a.cmd == "prepare":
        r = prepare(a.synthetic, a.teacher, a.manifests, a.templates, a.gold, a.out, a.per_page, a.max_real)
    elif a.cmd == "train":
        r = train(a.tiles, a.recipe, a.out, a.init)
    elif a.cmd == "export":
        r = export(a.run)
    else:
        r = measure(a.run, a.synthetic, a.teacher, a.manifests, a.templates, a.out, a.max_synth, a.max_real, a.onnx)
    print(json.dumps(r if a.cmd != "measure" else {"done": a.out}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
