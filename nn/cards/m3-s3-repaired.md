# M3, ink segmenter: S_3' (repaired)

M3 S_3 (`cards/m3-s3.md`) with one weight of its head changed by the
local language model (NEURAL.md §5), **stage A**: a repair is not
promoted before a training round confirms it, and M3 has had none since
(NEURAL.md §12, milestone 5). Registered in `nn/registry.json` so that it
can be measured (`--nn-unpromoted`); stage D reads with S_3.

## The fault and the change

- The fault: pen on printed rules is missed. Handwriting within a pixel of
  a printed line (a signature over a box's border, digits on a table's
  rule) is marked print or paper, not pen: on the synthetic gold pages
  M3 marks 0.447 of it pen.
- `rfpii_nn.m3wsp prepare` took 20,000 such pixels and 40,000 guard pixels
  (up to 120 of each class a tile) from M3's synthetic validation tiles, and
  the 11 inputs of the head at each (8 decoder features, the stem's stamp
  ink, dark ink and rule lines). On those, 14,074 of the fault's pixels
  were already pen.
- The session showed the model the head's 48 numbers as text, the fault in
  words and the inputs' statistics at the fault's pixels and at pen
  elsewhere; never a page. It could change one number a try. In 7 minutes
  it made 2 tries and stopped. The first (pen's weight on the stem's rule
  lines, -0.528 to 0.5) fixed 887 pixels but cost pen 0.0029 of IoU on the
  guard pixels (at most 0.002 allowed); the second, kept:
  **pen's weight on the rule-line input, -0.528 to 0.1**: 580 fault pixels
  fixed, none broken, guard IoU unchanged (pen +0.0002).
- ONNX: `m3.onnx`, 423,238 bytes, SHA-256
  `4544b4203b81fdf93cb282510927276ee67e78eac64fb8409175e7e1fa3eaa2a`; kept
  at `/home/user/nn-data/work/m5/m3r`.

## Measured as any version

On the 120 synthetic gold pages and 60 real test pages (as S_3's card):

| | S_3 | S_3' |
|---|---|---|
| pen on a printed rule marked pen | 0.447 | 0.474 |
| faint strokes marked pen | 0.736 | 0.740 |
| pen under a stamp marked pen | 0.869 | 0.884 |
| printed rule pixels marked pen | 0.0022 | 0.0032 |
| pen IoU (recall) | 0.549 (0.866) | 0.543 (0.870) |
| print, stamp, dark ink IoU | 0.713, 0.368, 0.736 | 0.713, 0.368, 0.736 |
| real pages: dark ink IoU, writing marked pen | 0.903, 0.161 | 0.903, 0.163 |

It does what it was made for, a little (0.447 to 0.474), and a little more
pen everywhere: pen's IoU on whole pages falls by 0.006, three times the
guard's tolerance, which the 40,000 guard pixels did not see.

## Use

None: stage A, not promoted.
