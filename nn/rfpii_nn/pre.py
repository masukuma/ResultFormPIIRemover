"""Pre-processing of M1 and M2, defined once (NEURAL.md §4).

A page is decoded as stored (no EXIF turn: `IMREAD_IGNORE_ORIENTATION`),
as RGB. M1 takes it made `M1_SIDE` px on its long side (OpenCV `INTER_AREA`),
put at the top left of a square of that side; M2 takes it made `side` px on
its long side, padded at the right and bottom to a multiple of 32. Pixels
are scaled to (v / 255 - 0.5) / 0.25, and padding is 0 after scaling (mid
grey). The Rust loader of stage B must do the same, step for step, which a
test of golden vectors will check (§4).
"""

import cv2
import numpy as np

M1_SIDE = 384
M2_SIDE = 768
MULTIPLE = 32
# R1, the local reviewer's checker (milestone 4): a field's crop, the box
# grown by R1_GROW of the page's long side all round, fitted into R1_H x R1_W
R1_H, R1_W = 64, 256
R1_GROW = 0.006


def decode(data):
    """An image file's bytes as an RGB uint8 array, pixels as stored."""
    arr = np.frombuffer(data, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("not an image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read(path):
    with open(path, "rb") as f:
        return decode(f.read())


def fit(w, h, side):
    """The size (w, h) with the long side `side`, rounded."""
    s = side / max(w, h)
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


def resize_long(rgb, side):
    """The page made `side` px on its long side (INTER_AREA when shrinking,
    INTER_LINEAR when growing); returns it and the scale (new px per old)."""
    h, w = rgb.shape[:2]
    nw, nh = fit(w, h, side)
    if (nw, nh) == (w, h):
        return rgb, 1.0
    interp = cv2.INTER_AREA if nw < w else cv2.INTER_LINEAR
    return cv2.resize(rgb, (nw, nh), interpolation=interp), nw / w


def normalise(rgb):
    x = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
    return (x - np.float32(0.5)) * np.float32(4.0)


def m1_input(rgb):
    """(1, 3, M1_SIDE, M1_SIDE) float32."""
    small, _ = resize_long(rgb, M1_SIDE)
    out = np.zeros((M1_SIDE, M1_SIDE, 3), np.float32)
    out[: small.shape[0], : small.shape[1]] = normalise(small)
    return out.transpose(2, 0, 1)[None].copy()


def padded(n, multiple=MULTIPLE):
    return int(-(-n // multiple) * multiple)


def m2_input(rgb, side=M2_SIDE):
    """(1, 3, H, W) float32 and the scale (input px per page px)."""
    small, s = resize_long(rgb, side)
    h, w = small.shape[:2]
    out = np.zeros((padded(h), padded(w), 3), np.float32)
    out[:h, :w] = normalise(small)
    return out.transpose(2, 0, 1)[None].copy(), s


def turn_upright(rgb, turn):
    """A page whose content stands turned `turn` degrees clockwise, stood
    up (turned that much counter-clockwise)."""
    k = (turn // 90) % 4
    return np.ascontiguousarray(np.rot90(rgb, k)) if k else rgb


def turn_by(rgb, turn):
    """The page turned `turn` degrees clockwise."""
    k = (turn // 90) % 4
    return np.ascontiguousarray(np.rot90(rgb, -k)) if k else rgb


def boxes_upright(boxes, w, h, turn):
    """Boxes (x0, y0, x1, y1) on a w x h page turned `turn` degrees
    clockwise, on the page stood up."""
    k = (turn // 90) % 4
    out = []
    for b in boxes:
        x0, y0, x1, y1 = b
        W, H = w, h
        for _ in range(k):
            # one turn counter-clockwise: (x, y) -> (y, W - x); the new page is H x W
            x0, y0, x1, y1 = y0, W - x1, y1, W - x0
            W, H = H, W
        out.append([x0, y0, x1, y1])
    return out


def r1_crop(rgb, box):
    """R1's crop of `box` (x0, y0, x1, y1) on an RGB page, before scaling:
    the box grown by `R1_GROW` of the page's long side all round, to whole
    px inside the page, fitted into R1_H x R1_W (`INTER_AREA` when
    shrinking, `INTER_LINEAR` when growing; sizes rounded as Python rounds).
    Returns the crop (uint8, at most R1_H x R1_W)."""
    import math
    h, w = rgb.shape[:2]
    g = R1_GROW * max(w, h)
    x0 = min(max(math.floor(box[0] - g), 0), w - 1)
    y0 = min(max(math.floor(box[1] - g), 0), h - 1)
    x1 = max(min(math.ceil(box[2] + g), w), x0 + 1)
    y1 = max(min(math.ceil(box[3] + g), h), y0 + 1)
    crop = rgb[y0:y1, x0:x1]
    cw, ch = x1 - x0, y1 - y0
    s = min(R1_W / cw, R1_H / ch)
    nw = min(max(1, int(round(cw * s))), R1_W)
    nh = min(max(1, int(round(ch * s))), R1_H)
    if (nw, nh) == (cw, ch):
        return np.ascontiguousarray(crop)
    interp = cv2.INTER_AREA if nw < cw else cv2.INTER_LINEAR
    return cv2.resize(np.ascontiguousarray(crop), (nw, nh), interpolation=interp)


def r1_tensor(crops):
    """(N, 3, R1_H, R1_W) float32 from crops: each scaled, at the top left,
    0 (mid grey) elsewhere."""
    out = np.zeros((len(crops), R1_H, R1_W, 3), np.float32)
    for i, c in enumerate(crops):
        out[i, : c.shape[0], : c.shape[1]] = normalise(c)
    return out.transpose(0, 3, 1, 2).copy()


def r1_input(rgb, boxes):
    """R1's input for boxes on an RGB page (upright, as M2 read it)."""
    return r1_tensor([r1_crop(rgb, b) for b in boxes])

