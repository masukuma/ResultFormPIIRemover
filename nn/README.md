# nn/: data for rfpii's own networks

The data side of NEURAL.md, milestone 1: datasets of labelled pages for
training and measuring the local networks, a gold set they are measured
on and never trained on, and a read-only viewer to look at both. And
milestone 2: M3's rule stem, the weight-space programming tools (printer,
probe, try, diff, a sandbox and a session driver for a local language
model), and the stem trained by gradient descent as a baseline
([below](#milestone-2-the-rule-stem-and-weight-space-programming)). And
milestone 3: M1 and M2 trained small on the CPU (student S_0), exported to
ONNX, run in the shadow of the pipeline on the real corpus (stage A), and
the first disagreement report
([below](#milestone-3-m1-and-m2-stage-a)). And milestone 4: rounds 1 and 2,
the networks in `rfpii` itself (stage B's second opinion, stage C's local
reviewer R1) and a repair of M2's head each round
([below](#milestone-4-rounds-to-stage-b-and-c-the-local-reviewer)). And
milestone 5: M3, M4 and stage D
([below](#milestone-5-m3-m4-and-stage-d-held-pages-read-locally)); and
milestone 6: stage E, round 4, shortcut tests and the weight reading
([below](#milestone-6-stage-e-the-networks-as-primary-reader-and-round-4)).

What is here:

| | |
|---|---|
| `rfpii dataset synth` (Rust, `rust/src/dataset/`) | synthetic forms with exact labels and masks; with `--redacted`, the same pages redacted by the pipeline, labelled with what still shows |
| `rfpii dataset build` | the teacher's labels (the current pipeline's) from published manifests and their originals, and the pages it held |
| `rfpii dataset check`, `stats`, `compare` | verify a dataset; count it; score one dataset's boxes against another's on the same pages |
| `rfpii_nn/dataset.py` | read a dataset: index, labels, images, masks, splits |
| `rfpii_nn/gold.py` | plan the gold set; the exclusion every training reader must use |
| `rfpii_nn/view.py` | the local, read-only viewer |
| `rfpii dataset ink` | the pipeline's own ink masks (dark ink, rules, stamp ink) of any pages: an ink set |
| `rfpii_nn/stem.py` | M3's rule stem: the architecture, the numpy reference, PyTorch, ONNX |
| `rfpii_nn/inkset.py` | read an ink set; score a stem against it (agreement and IoU) |
| `rfpii_nn/wsp.py` | the weight-space tools: print, probe, try (with its budget), diff; `score`, `export` |
| `rfpii_nn/sandbox.py`, `sandbox_kernel.py` | the isolated Python kernel the language model's code runs in |
| `rfpii_nn/session.py` | a weight-space session with the local language model (or a stub) |
| `rfpii_nn/stem_hand.py`, `stem_train.py` | the stem written by hand from the rules; trained by gradient descent |
| `stems/` | the three stems' weights (`written.npz` by the local model, `hand.npz`, `trained.npz`; 8–11 kB each), their scores (`scores.json`; `scores-synthetic.json`, the synthetic pages made again and re-scored under the current test) and the session's summary (`session.json`) |
| `rfpii_nn/corpus.py`, `cache.py`, `models.py`, `pre.py`, `train.py` | milestone 3: sample and extract the corpus safely; the page cache; M1 and M2; training and ONNX export |
| `rfpii_nn/shadow.py`, `disagree.py`, `score.py`, `registry.py` | the stage A shadow; the disagreement report and the gate; the gold-set scores; the model registry |
| `rfpii_nn/review.py`, `m2wsp.py`, `golden.py` | milestone 4: the local reviewer R1; the repair of M2's head; golden vectors for the Rust loader |
| `run.py`, `recipes/`, `cards/`, `registry.json` | the isolated runner (`python3 -I nn/run.py rfpii_nn.MODULE`); the training recipes; the model cards; every model version and its stage (weights are not in the repository) |
| `tests/` | `python3 -m pytest -q` (in `nn/`); or `python3 -m unittest discover -s nn/tests -t nn` from the root |

Python, milestone 1: the standard library, numpy and Pillow; nothing else,
and nothing fetched from the network. Milestone 2 adds PyTorch (CPU),
`onnx` and `onnxruntime` (for the stem; the tests that need them skip
without them) and `llama-cpp-python` (for a session with the local model;
the tests use a stub). Milestone 3 adds OpenCV's Python module (`cv2`) for
reading and resizing pages.

## Quick start

```sh
cd rust && cargo build --release && cd ..
B=rust/target/release/rfpii

# 2,000 synthetic pages, 1,280 px on the long side, for training
$B dataset synth --templates templates --out nn/data/synth --count 2000 --max-side 1280
# redacted ones, for the local reviewer
$B dataset synth --templates templates --out nn/data/redacted --count 500 --seed 100000 --redacted --max-side 1280
$B dataset check nn/data/synth
$B dataset stats nn/data/synth

# the teacher's labels from a run (personal data: see below)
$B dataset build public/ --originals Forms/ --templates templates --review review/ --out nn/data/teacher

# the gold set: its synthetic part, and a reference sample of the teacher's pages
cd nn
python3 -m rfpii_nn.gold plan --gold data/gold --reference data/teacher --templates ../templates
python3 -m rfpii_nn.gold make-synthetic --gold data/gold --rfpii ../rust/target/release/rfpii --templates ../templates
python3 -m rfpii_nn.view --gold data/gold        # http://127.0.0.1:8765/
python3 -m rfpii_nn.view --dataset data/synth
```

`nn/data/` is in `.gitignore`: datasets are never committed.

## The dataset format

A dataset is a folder. Schema names carry a version; a reader refuses a
schema it doesn't know.

```text
dataset.json        rfpii/nn-dataset/1: what it is and how it was made
pages/<id>.<ext>    each page image
labels/<id>.json    its labels, rfpii/nn-labels/1
masks/<id>.png      its ink mask (optional)
index.jsonl         one line per page
splits.json         rfpii/nn-splits/1: the pages of train, val and test
SHA256SUMS          the SHA-256 of every other file
```

**`dataset.json`**: `schema`, `kind` (`teacher` or `synthetic`), `created`
and `updated` (UTC; `SOURCE_DATE_EPOCH` fixes them, so a dataset made twice
from one seed is the same file for file), `rfpii` (version and commit),
`parameters` (the last run's: seeds, count, templates, profile, sizes;
for a teacher dataset the manifests, originals and review folder),
`personal_data` (true for teacher datasets, false for synthetic ones),
`ink` (`exact`, `rules` or `none`), `mask_bits`, `classes`, `pages`,
`splits` (counts), `runs` (every run that wrote to it), `notes`.

**`pages/<id>.<ext>`**: the page as the pipeline sees it. A teacher page
from a JPEG (a KIEMS PDF's photo, a phone photo) is the original JPEG's
bytes, not recompressed; any other page is a PNG of its pixels as stored
(no EXIF turn applied). Synthetic pages are JPEGs.

**`labels/<id>.json`** (`rfpii/nn-labels/1`):

- `page`: `width`, `height`, `kind` (`form`, `blank`, `not_form`, or
  `unknown` for a held page), `template`, `form`, `printing` (the
  template), `year`, `capture` (`kiems`, `scan`, `photo`;
  `synthetic_scan`, `synthetic_photo`), `turn` (degrees clockwise the
  content stands turned: turn the image that much counter-clockwise to
  stand it up), `source` (teacher: the original's SHA-256, page number,
  path, the stored image's SHA-256), `kiems` (county, constituency,
  station, when known), `held` and `reason`.
- `split_key`, and `teacher` (the manifest's SHA-256 and tool version,
  the settings, seed, template fingerprint) or `synthetic` (seed,
  generator version, how the page was photographed, the homography from
  the drawing canvas to the image).
- `exhaustive`: the classes labelled completely on this page. Synthetic
  pages: all. Teacher pages read with a template: all but `name` (the
  pipeline never looks for names). Held pages and pages read without a
  template: none. Training must not count a missing box of a class that
  isn't listed as a miss.
- `boxes`: each has `class`, `box` [x0, y0, x1, y1] (image px, inside the
  image), `source` (`template_zone`, `blocks`, `vlm_found`, `spot_mask`,
  `stamp`, `protect`, `synthetic`), and where known `zone` (the template
  zone, rows as `agent_id[3]`), `role` (`officer`, `agent`, `unknown`),
  `polygon`, `cell` (the field's cell), `empty: true` (a field cell with
  nothing written in it; its box is the cell), `struck: true` (an empty
  cell crossed by a line drawn through unused rows), `slots` (each
  character's [x0, x1] for ID and phone numbers, on pages that are not
  turned), `char_boxes` (synthetic: each character's box), `rule` (`id`
  or `phone`), `circle` [cx, cy, r] (stamps), `under_stamp: true` (a field
  a stamp lies over), `approximate: true` (teacher: from blacked areas
  outside template zones), `redaction` (redacted pages, below).
- Classes: `signature`, `id_number`, `phone_number`, `name`, `stamp`,
  `results_region`, `agents_table`, `declaration`, `comments`.

**`masks/<id>.png`**: 8-bit, one value per pixel, bits: 1 print and rules,
2 pen, 4 stamp ink, 8 blacked out by redaction. Pen under a stamp sets 2
and 4. Synthetic masks are exact (`ink: "exact"`): pen is every pixel
drawn with the pen, stamp ink every pixel of a stamp at least a quarter
opaque, print what the pipeline's dark-ink rule finds on the template's
reference (so the reference's photographed shadows are not print). On a
smaller page a bit is set where it covers at least a quarter of the pixel.
Teacher masks are the pipeline's own ink rules (`ink: "rules"`): rules
can't tell pen from print, so all dark ink is bit 1 and pen (bit 2) is
never set; coloured ink is bit 4.

**`index.jsonl`**: per page `id`, `image`, `image_sha256`, `labels`,
`labels_sha256`, `mask`, `mask_sha256`, `split_key`, `split`, `kind`,
`held`, `template`, `form`, `year`, `capture`, `classes` (boxes per class,
empty cells left out), `empty` (empty cells), and `leaks` on redacted
pages.

**Splits** are fixed by each page's split key alone: the first 8 bytes of
SHA-256(split key), big-endian, as v: train if v·10 < 8·2⁶⁴, val if
v·10 < 9·2⁶⁴, else test (80/10/10). Adding pages never moves a page. A
teacher page's key is its county and constituency (KIEMS file name or
QR code), so no polling station or officer is in two splits; without
them, the folder the original is in. A synthetic page's key is its seed.

**`SHA256SUMS`**: every file but itself, `sha256  path`, sorted.
`rfpii dataset check` verifies it, the schemas, that every page's
labels and mask match its image's size, every box lies inside its image,
every slot inside its box, and that each page's split is its key's.

## Synthetic datasets

`rfpii dataset synth --templates DIR --out DATASET --count N [--seed S]`.
Sample i has seed S + i and depends on nothing else: the same seed gives
the same files, byte for byte. Each sample picks a template with fields
(Form 34A, the Form 34B blocks of layouts A, B and C) and starts from its
reference image, a real blank printing; a block is put on a whole page,
under a typed results table. On it, in template coordinates:

- ID numbers (7 or 8 digits) and phone numbers (10 digits, 07… or 01…,
  sometimes spaced) in the zones' cells, written character by character in
  a stroke font with its own height, width, slant, spacing, jitter and pen
  width, in blue or black; each character's span is recorded;
- signatures: splines with loops and peaks, initials with a trailing line,
  or tight scrawls; some with a flourish leaving the cell;
- names in the name columns (capitals, or a cursive script), parties and
  dates (digits that are not IDs), counts in results cells;
- empty rows, sometimes struck through;
- round stamps in violet, blue or red, with ring text and a date, patchy
  and see-through; usually by the officers' lines, a quarter of the time
  over an agent's number (pen under a stamp);
- in the Form 34A comments: words, and sometimes a signature, a number or
  a name.

Where the templates don't say (names, parties, dates, declarations, the
reference's own stamp), `rust/src/dataset/layout.rs` does, read off the
references. On layout C the synthetic forms write phone numbers and
signatures in the printed "Tel. Contact" and "Signature" columns, which
the template's `agent_phone` and `agent_signatures` zones are not on (see
NEURAL.md, "Where it stands").

Then the page is photographed or scanned (`--profile mixed`, the default:
40% photos with perspective and a background; scans otherwise; 12% turned
90, 180 or 270 degrees; folds; light; blur; noise; JPEG quality 60–95;
`clean`: light scans only; `photo`: photos only). `--negatives 0.12` (the
default share) adds results pages, forms nobody filled in, blank pages and
pages that are not forms. `--max-side 1280` makes the pages smaller, with
their labels and masks.

**Redacted pages** (`--redacted`), for the local reviewer (stage C): each
page is redacted by the pipeline as `rfpii redact` would (templates, rules,
leak check; the blocks blacked in the JPEG's coefficients). On 60% of
pages, one to three fields' masks are then undone or cut back on purpose:
a signature left whole, cut to one row of blocks or to its left half; a
number shown whole or with one hidden character too few. Each field with
writing gets `redaction`: `status` (`masked_ok`, `leak_signature`,
`leak_number`), `ink_hidden` (share of its ink under black),
`chars`/`chars_hidden` (numbers) or `middle_hidden` (signatures), and
`perturbed` (how its mask was cut back, or null: the pipeline's own
result). A number is `masked_ok` when at least 3 characters are hidden (a
phone number: 3 of its last 6); a character is hidden when half its ink is
under black. A signature is `masked_ok` when along its body, in 32 px
pieces, the ink between 40% and 60% of its height is 80% under black in
pieces holding 75% of the body's ink, and a quarter of all its ink is under
black (a flourish is not judged: the pipeline's band follows the body).
Pages the pipeline holds are left out (`parameters.held_by_pipeline`).
OCR must be available for Form 34A pages (their comments are read with
it); without it they are held.

**Size and speed** on a 4-core machine (NEURAL.md, "Where it stands"): a
full-size synthetic page takes about 1.1 MB (JPEG 1 MB, mask 0.1 MB,
labels 11 kB); at `--max-side 1280`, 212 kB (JPEG 160 kB, mask 36 kB,
labels 11 kB), so 10,000 pages take about 2.1 GB. `synth` writes 5 to 6
pages a second either way; `--redacted` about 0.3, as it runs the
pipeline on every page.

## Teacher datasets

`rfpii dataset build MANIFESTS... --originals DIR --templates DIR [--review DIR] --out DATASET`.

Manifests are found under the paths given (a run's `--out`); each
original is found by its SHA-256 among `--originals` (files, folders and
zip members), decoded exactly as the pipeline stored it, and checked
against the manifest's `source_image_sha256`. Labels:

| From the manifest | Gives |
|---|---|
| template zones placed by `alignment.H` | each field cell, rows expanded: class from the zone (signature, ID, phone), role from its mask record; `empty: true` where the masking found the cell empty |
| `blocks` (the blacked 8×8 blocks) in a cell's search area | the field's box: a number hidden whole is its blocks' box; a number with some characters hidden is fitted from where those characters are (`lines[].hidden`, which of how many), which also gives its slots (`slots_from: "hidden_blocks"`); a signature's band is the middle half of its height, so its box is the band grown to twice its height |
| `protected` | stamps (circle, polygon, how found) and results regions |
| the template and `layout.rs` | agents table, comments, declaration |
| `vlm_found`, `spot_masks` | boxes with that source |
| blacked areas in the comments and on pages read without a template | boxes, `approximate: true`, classed from the mask records or the nearest field label |
| `--review DIR/report.jsonl` | the pages held, with their reason and no field labels: the pool to learn from next |

What can't be recovered: names (never looked for); where a table column
was snapped to its printed rules or a field moved with its printed label
(only the page's alignment is recorded, so a cell can sit a few pixels off
where no blocks correct it); the extent of writing in a cell nothing was
masked in; the exact field boxes of free text and of pages read without a
template (only the blacked areas). The ink mask is the rules' (above).

`rfpii dataset compare TRUTH TEACHER` scores the teacher against synthetic
truth on the same pages; NEURAL.md, "Where it stands", has the numbers.

## The gold set

No person labels pages. The gold set has two parts, both planned in
`gold/plan.json` (`rfpii/nn-gold-plan/1`), both never trained on:

- **the synthetic gold set**: a synthetic dataset from its own seed range
  (by default 1,000,000,000 to 1,000,000,300; train with seeds below it),
  exact labels: what is measured against truth. `make-synthetic` makes it
  with the binary.
- **the reference set**: about 300 real pages sampled from teacher
  datasets, stratified by template (or form) and year × capture (KIEMS
  JPEG, scanned PDF, photo) × published or held; each stratum gets at
  least one page and the rest in proportion, picked by a fixed hash of the
  image. Its labels are the teacher's: it measures agreement with the
  pipeline, not truth.

A plan only grows: running `plan` again with more datasets adds pages and
raises the version (`gold/VERSION`, `history`); no page is taken out and
the synthetic seeds never move.

Every training reader goes through `Dataset.pages(split, exclude=...)` or
`training_pages(dataset, exclusion)`; `exclude` has no default, and
training passes `gold.Exclusion.load(gold_dir)`, which leaves out every
reference page (by image SHA-256, in any dataset) and every synthetic page
in the gold seed range.

## The viewer

`python3 -m rfpii_nn.view --gold DIR` or `--dataset DIR [--port 8765]`:
each page with its boxes (colour by class; leaks thick, in pink; empty
cells dashed; slots under numbers) and its mask, zoom and pan, next and
previous, filters (pages with a class, with a leak, held, with flags) and
the list of boxes. Read-only: nothing is drawn, edited or saved. A
marked place shows milestone 3's disagreement flags (`labels.flags`), read
only.

It listens on 127.0.0.1 only, serves only the pages it was given (asked for
by number, never by path; a page whose files would leave its dataset is
refused), answers only requests addressed to it (Host, and Origin when
present), only GET and HEAD, sends `Cache-Control: no-store` and a
Content Security Policy that allows nothing but its own files, and loads
nothing from anywhere else.

## Milestone 2: the rule stem and weight-space programming

NEURAL.md §5 and §11.2. M3's **rule stem** (`rfpii_nn/stem.py`): 684
weights in 20 small convolutions that approximate, from the colour page,
the pipeline's three ink rules: stamp ink (`stamps::color_ink`), dark ink
(`stamps::dark_ink`) and long thin rules (`masking::rule_lines` over the
dark ink). The architecture is fixed; its weights are written three ways
and scored the same way: by a local language model in a weight-space
session, by hand from the rules, and by gradient descent.

### The pipeline's masks: ink sets

```sh
B=rust/target/release/rfpii
# every page of some sources, or a list of chosen pages (JSON lines: source, page, key, group)
$B dataset ink --out nn/data/ink-synth nn/data/synth/pages --max-side 1280
$B dataset ink --out nn/data/ink-real --list pages.jsonl --max-side 1280 --personal-data
```

Each page is made 1,280 px on its long side (`INTER_AREA`, as the stamp
finder makes its working copy) and stored as a PNG, so a network reads
exactly the pixels the masks come from. `masks/<id>.png` has bit 1 for
dark ink, 2 for rules (an opening of the dark ink with a line a fortieth
of the long side, 32 px), 4 for stamp ink: each the pipeline's own
function. `index.jsonl` records the source, page, split key and split (the
datasets' rule: by constituency for real forms, by seed for synthetic
ones); `train` is for training and test runs, `val` and `test` together
are the held-out pages. Real pages are personal data (§10): keep their
ink sets out of the repository (`nn/data/` or a scratch folder).

### The stem and its scores

```sh
cd nn
python3 -m rfpii_nn.stem_hand --out stems/hand.npz                 # written by hand from the rules
python3 -m rfpii_nn.stem_train --ink A --ink B --out stems/trained.npz --minutes 45   # gradient descent
python3 -m rfpii_nn.wsp score stems/hand.npz --ink A --ink B --json scores.json       # training and held-out
python3 -m rfpii_nn.wsp export stems/hand.npz --out hand.onnx --ink A                # ONNX, checked
python3 -m rfpii_nn.wsp print stems/hand.npz --layer dark_raw                       # the printer
python3 -m rfpii_nn.wsp diff stems/hand.npz SESSION_DIR/written.npz
```

Training (`stem_train.py`) goes through a fixed rescaling of each layer,
so Adam moves every weight on its own scale, and starts from a
data-centred initialisation: pixels sit near 200 of 255, and from a plain
one every sigmoid starts saturated and training stalls at the base rate.

`score` reports, per output and per group of pages, the **IoU** of the
ink class (pixels both mark / pixels either marks), with recall, precision
and the **agreement** (the share of pixels where the stem and the pipeline
agree), and whether the stem passes **the test** (NEURAL.md §11.2): each
output's IoU over the training pages at least its threshold,
`inkset.THRESHOLDS`: 0.5 for stamp ink, 0.95 for dark ink and for rules
(an output the pages give no ink to find can't pass). Agreement is no
test: ink is a small share of a page (stamp ink about 0.5%), so a stem
that marks no stamp ink at all agrees on 99.5% of pixels, with IoU 0.
`nn/stems/scores.json` was measured on 9 November 2026 under the earlier
test (99% agreement, its `passes_99`); its `test_note` and `passes` give
the verdicts under this one, which follow from the IoUs it keeps (the
hand-written stem passes, the others do not). Its 48 synthetic pages,
made again from their seeds, reproduce its synthetic group to 5 decimals
and are re-scored under this test in `nn/stems/scores-synthetic.json`.

The ONNX file takes `image` (N, 3, H, W) float32, R, G, B 0-255, any size,
and gives `ink` (N, 3, H, W): stamp, dark and rule probabilities (a pixel
is marked above 0.5). Every convolution pads by repeating the edge pixels
(ONNX `Pad`, mode `edge`). The numpy reference (`stem.forward_numpy`) is
the definition; the tests check PyTorch and ONNX Runtime against it.

### The tools

In `rfpii_nn/wsp.py`, over the stem (any small part can be described the
same way):

- **print** (`wsp.text`): each layer's name, kind, kernel, activation and
  shapes, what it computes, the meaning of each input channel, and its
  weights to 4 significant figures (kernels as rows, 1x1 layers as a
  matrix with the bias); a layer of zeros in one line. In the sandbox the
  same weights are numpy arrays (`W`), and `SPEC` the layers as data.
- **probe** (`wsp.probe`): statistics of a candidate's activations on
  chosen training pages (at most 8 a call): each channel's quantiles, mean
  and share above 0.5; the outputs' counts against the pipeline (tp, fp,
  fn, tn); and, with `where="fn:stamp"` (or tp, fp, tn, pipe, nopipe,
  stem, nostem), how many such pixels there are and each channel's
  quantiles over just those, if there are at least 256. Never an image,
  nor any pixel's value or position: nothing in a probe can be put back
  together into a page, however many are asked for, and a session's
  probes return at most 50,000 numbers in all (`wsp.PROBE_VALUES`; a page
  at 1,280 px has 3.5 million).
- **try** (`wsp.Budget`): one test run, on a copy of the candidate, scored
  on every training page: IoU, recall, precision and agreement per output,
  whether it passes the test, IoU by group; 50 a session, then refused.
- **diff** (`wsp.diff`): how many weights two versions differ in, per
  layer, and the largest changes, old and new.

### A session

```sh
python3 -m rfpii_nn.session --ink A --ink B --model /home/user/nn-models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf \
    --out SESSION_DIR --tries 50 --hours 4.5
python3 -m rfpii_nn.wsp score SESSION_DIR/written.npz --ink A --ink B
```

The model is given the goal, the pipeline's source (the Rust functions,
read from this repository when the session starts, with their thresholds),
OpenCV's documented definitions of the calls they make, the stem as the
printer shows it, and the sandbox's tools. Each reply's last `python`
block runs in the sandbox, and what it printed comes back as the next
message, with the test runs left and the best so far. It ends when the
model calls `submit(W, reasons)` and writes DONE, when the test runs are
used up after a submission, or at the time or turn limit; the answer is the
stem submitted last, or else the best tried.

The model runs here, with llama.cpp (`llama-cpp-python`, built for the
CPU), driven token by token so its context only grows (Qwen3.5 has
recurrent layers, whose state can't be rolled back), with a budget of
thinking tokens per reply (`--think`, 400 by default, then it is told to
write its code) and of answer tokens (`--answer`); when the context nears
its end it is renewed with a summary of the test runs and the current
weights. Nothing is sent anywhere.

**The sandbox** (`sandbox.py`) is a persistent Python kernel in a
separate process: a new folder of its own at every start; a network
namespace with no interfaces and a process namespace of its own, so
nothing it starts outlives it (`unshare -n -p -f --kill-child`); the user
`nobody` with no new privileges (`setpriv`), who can't read the pages'
folders, which are owner-only; a clean environment (no proxy, no keys);
limits on memory (4 GB), file size and open files; a time limit per cell
(the kernel is restarted with the weights last kept); and an audit hook
that refuses sockets, new processes and threads, native calls, links,
opening folders and any file outside its folder and Python's own, and the
ways a cell could reach the hook (the collector's object lists, frames,
tracing, signal handlers, other interpreters). Everything the hook decides
by is bound inside it, where a cell can't change it. It has numpy, `W`,
`SPEC` and the tools; test runs and probes are answered by the parent,
which holds the pages.

Every layer is required: without root, `unshare` or `setpriv`, a session
refuses to start. `--unsafe-no-isolation` (`unsafe_no_isolation=True`)
runs it anyway, for tests and development on pages that are not personal
data only; the log records it, and it is never for real pages. The audit
hook is the second layer, not the boundary (numpy can rewrite the
process's own memory): the boundary is the user `nobody`, no network, and
the parent, which trusts nothing the kernel writes. It checks every line
(its length, JSON, its fields and the cell's nonce; a bad one restarts the
kernel), reads the kernel's files by name relative to its folder, without
following links, only plain files with one name and of `nobody`; and it
never writes into a folder `nobody` has had.

**Before a session** keep every folder of pages owner-only, so `nobody`
can't read it even past the hook: `rfpii dataset ink`, `build` and `synth`
make their folders 0700, but a folder made by hand or by a download is
not, so `chmod 700` the data root (for example `chmod 700
/home/user/nn-data`, where the corpus is downloaded). A session refuses an
ink set marked as personal data (`--personal-data`) that other users can
reach. The kernel imports `nn/rfpii_nn` from this checkout, which must stay
readable by `nobody` and holds no pages.

**The log** (in SESSION_DIR, made owner-only): `session.jsonl` (every
prompt, reply, cell and its output, tool call, test run and its scores,
with token counts, times and speeds), `transcript.md` (the same, to read),
`tries/try_NN.npz` (each candidate tried), `submitted.npz`, `written.npz`
(the answer) and `summary.json`. Logs hold the model's output and
statistics, never page pixels; their scores are of pages that may be
personal data, so keep them with the ink sets. `.gitignore` keeps
`session.jsonl`, `transcript.md`, `tries/` and any `.npz` outside
`nn/stems/` out of commits.

`--stub replies.json` drives the same loop with canned replies; the tests
do so (`tests/test_session.py`), so no language model is needed to test.

What milestone 2's session reached, and the three stems' scores, are in
NEURAL.md §12 ("Milestone 2"): with Qwen3.5-4B on this CPU, a session ran
4 h 12 min and 126 turns, used 39 test runs, and handed in a stem that
marks every pixel; the stem written by hand passes the test (IoU 0.58 for
stamp ink, 0.99 for dark ink and rules); the trained one, after 39
minutes, does not (no stamp ink; 0.85 and 0.81).

## Milestone 3: M1 and M2, stage A

NEURAL.md §11.3 and round 0 of §6: the teacher T0 frozen and scored on the
gold set, M1 (page classifier) and M2 (field detector) trained small on the
CPU from the teacher's labels and synthetic pages (student S_0), exported
to ONNX, run in the shadow of the pipeline on the corpus, and the first
disagreement report. What it reached is in NEURAL.md §12 ("Milestone 3").

| | |
|---|---|
| `nn/run.py` | runs an `rfpii_nn` module in isolated mode (`python3 -I nn/run.py rfpii_nn.X ...`): the current folder, `PYTHONPATH` and the user's site-packages stay off the import path, so nothing planted beside the data is imported |
| `rfpii_nn/corpus.py` | a stratified sample of a folder of county zips of KIEMS PDFs, and its safe extraction |
| `rfpii_nn/cache.py` | a compact page cache: each page upright, at most 1,280 px, as JPEG, with M1's and M2's targets |
| `rfpii_nn/pre.py` | M1's and M2's pre-processing, defined once (§4) |
| `rfpii_nn/models.py` | M1 and M2 (PyTorch), M2's training targets and its decoding (numpy, shared with ONNX) |
| `rfpii_nn/train.py` | the training recipes, ONNX export and the Python-against-ONNX check |
| `recipes/m1.json`, `recipes/m2.json` | the recipes' configs, each with its seed |
| `rfpii_nn/shadow.py` | stage A: M1 and M2 with ONNX Runtime over the pages the teacher read; repeatability |
| `rfpii_nn/disagree.py` | the disagreement report (§6.3): kinds, the rules that settle, flags, and the gate rule |
| `rfpii_nn/score.py` | the measures of §6.2 that apply to M1 and M2, for the student and the teacher, on the gold set |
| `registry.json`, `cards/` | every model version, its stage, its ONNX file's SHA-256 and where it is kept; a model card each (`rfpii_nn.registry add`, `check`) |
| `rfpii_nn/resume.py` | after a restart, before `redact --resume`: keeps only the documents a teacher run wrote whole |

The weights are not committed (`*.onnx`, `*.pt` stay with the run); the
registry names their SHA-256 and where they live.

### A round 0, step by step

Every command that reads real pages runs with `python3 -I` (through
`nn/run.py`), with the paths as arguments, from a folder that is neither
the data's nor the code's. `W` is an owner-only work folder outside the
repository (`chmod 700`); every file below it is personal data or derived
from it, and stays there.

```sh
B=rust/target/release/rfpii          # the teacher T0: copy the binary aside, so it stays frozen
R="python3 -I nn/run.py"

# 1. the sample: by county (each at least 20 pages, the rest in proportion), then by constituency in turn
$R rfpii_nn.corpus sample --zips CORPUS/form34a --out $W/sample-a.jsonl --count 3000
$R rfpii_nn.corpus extract --zips CORPUS/form34a --list $W/sample-a.jsonl --out $W/src-a --done $W/sample-a.done.jsonl
$R rfpii_nn.corpus sample --zips CORPUS/form34a --out $W/sample-b.jsonl --count 4000 --skip $W/sample-a.jsonl   # disjoint, for the shadow

# 2. the teacher over it (no cloud review, no --orient), and its labels
$B redact $W/src-a --templates templates --out $W/run-a/public --review $W/run-a/review --no-pdf-signature
#    after a restart: keep only documents written whole, then go on (exit 2 means some were held)
$R rfpii_nn.resume --run $W/run-a --sources $W/src-a --done $W/sample-a.done.jsonl --apply
$B redact $W/src-a --templates templates --out $W/run-a/public --review $W/run-a/review --no-pdf-signature --resume
$R rfpii_nn.resume --run $W/run-a --expected 3000
$B dataset build $W/run-a/public --originals $W/src-a --review $W/run-a/review --out $W/teacher-a
#    and the same over sample B (extracted to $W/src-b), for the shadow: $W/run-b, $W/teacher-b

# 3. the gold set: the reference set from the teacher's pages, the synthetic gold set
$R rfpii_nn.gold plan --gold $W/gold --reference $W/teacher-a
$R rfpii_nn.gold make-synthetic --gold $W/gold --rfpii $B

# 4. synthetic training pages (seeds far below the gold range) and the page cache
$B dataset synth --out $W/synth-train --count 2000 --seed 0 --max-side 1280
$R rfpii_nn.cache --dataset $W/teacher-a --dataset $W/synth-train --out $W/cache-train

# 5. train S_0 (every reader goes through the gold set's exclusion), export, check the export
$R rfpii_nn.train m1 --cache $W/cache-train --gold $W/gold --recipe nn/recipes/m1.json --out $W/s0
$R rfpii_nn.train m2 --cache $W/cache-train --gold $W/gold --recipe nn/recipes/m2.json --out $W/s0
$R rfpii_nn.train export --run $W/s0 --check-cache $W/cache-train

# 6. T0 on the synthetic gold set
$B redact $W/gold/synthetic/pages --templates templates --out $W/t0-gold-run/public --review $W/t0-gold-run/review --no-pdf-signature
$B dataset build $W/t0-gold-run/public --originals $W/gold/synthetic/pages --review $W/t0-gold-run/review --out $W/t0-gold

# 7. the shadow: S_0 beside the teacher on both samples, and on the synthetic gold set; repeatability
$R rfpii_nn.shadow --models $W/s0 --dataset $W/teacher-a --dataset $W/teacher-b --out $W/shadow.jsonl
$R rfpii_nn.shadow --models $W/s0 --dataset $W/gold/synthetic --out $W/shadow-gold.jsonl
$R rfpii_nn.shadow --models $W/s0 --dataset $W/teacher-a --dataset $W/teacher-b --only $W/shadow.jsonl --limit 500 --out $W/again.jsonl
$R rfpii_nn.shadow --compare $W/shadow.jsonl $W/again.jsonl

# 8. the disagreement report, and the scores on the gold set
$R rfpii_nn.disagree --shadow $W/shadow.jsonl --dataset $W/teacher-a --dataset $W/teacher-b \
    --manifests $W/run-a/public --manifests $W/run-b/public --templates templates --models $W/s0 \
    --trained $W/s0/m2_data_list.txt --out $W/report
$R rfpii_nn.score --gold $W/gold --models $W/s0 --student-synthetic $W/shadow-gold.jsonl \
    --teacher-synthetic $W/t0-gold --t0-manifests $W/t0-gold-run/public --student-reference $W/shadow.jsonl --out $W/scores.json

# 9. look at the flagged disagreements, read-only
python3 -I nn/run.py rfpii_nn.view --dataset $W/teacher-a --report $W/report/disagreements.jsonl

# 10. register the models (stage A), and check later that a run's ONNX files are the registered ones
$R rfpii_nn.registry add --run $W/s0 --version S_0 --stage A --round 0 --where "HOST:$W/s0"
$R rfpii_nn.registry check --run $W/s0
```

Step 2 takes hours (the teacher reads about half a page a second on four
cores: 7,000 pages, about 4 hours), step 5 an hour and a half, the rest
minutes. Once a sample's teacher dataset is built and checked, its
extracted PDFs can go; the zips stay.

### Restarts

The machine can restart under a long step. The teacher's runs go on with
`redact --resume`, which keeps a document whose PDF and manifest exist from
a run with the same settings; `rfpii_nn.resume` first removes any it did
not write whole (a manifest cut off, a PDF that isn't the manifest's, a
pair missing from the ledger), drops a ledger line cut off, and removes the
review folder, since `--resume` redoes every held document. Training saves
a checkpoint every `checkpoint_minutes` (10) and, started again with the
same recipe and data list, goes on from it to the same weights. Every
other step takes minutes and is redone whole.

### The corpus sample

`corpus sample` reads only the zips' member names. A KIEMS file name gives
the polling station's code, whose first six digits are the county and
constituency, so the sample is stratified without opening a page: every
county gets `--min-county` pages (or all it has), the rest go in proportion
to its size, and inside a county the constituencies take turns, each pick
ranked by a fixed hash of the file name; a station transmitted twice counts
once. `--skip` leaves out an earlier sample's files and stations. The list
is per-page data: it stays in the work folder.

`corpus extract` treats the zips as untrusted: it writes into a new or
empty folder, as `COUNTY/FILE`, owner-only (folders 0700, files 0600,
opened without following links), and refuses a member whose name is
absolute, climbs out (`..`), has a backslash or a drive, is a folder, a
link or a device, is encrypted, is not a KIEMS file name, is larger than
32 MB or compressed more than 200 to 1, or turns out larger than it said.

### M1 and M2 at reduced size

| | M1, page classifier | M2, field detector |
|---|---|---|
| backbone | MobileNetV3-Small's blocks at width 0.75 (inverted residuals, squeeze-and-excitation, hard-swish) | five stages of 3x3 convolutions (strides 2 to 32; residual blocks from stride 8), a feature pyramid down to stride 4, separable convolutions there |
| programmable parts (§2) | a 128-feature bottleneck and three linear heads: printing (`models.PRINTINGS`, 8 printings and "none"), turn (0, 90, 180, 270), kind (form, blank, not a form) | each class's final 1x1 convolution (`hm_out`), its score threshold (chosen on the validation pages, best F1 at IoU 0.3), the box-fusion rule (`models.decode`: 3x3 peaks, per-class suppression at IoU 0.5) |
| input | the page, 384 px on its long side, at the top left of a 384 px square | the page stood up by M1's turn, 768 px on its long side (not §2's 1,280: reduced size, §6.4), padded to a multiple of 32 |
| output | three sets of logits | per class a heatmap at stride 4 (TTFNet: a Gaussian at each box's centre) and the distances to the box's four edges |
| training | from scratch, each page shown at a random quarter turn, with light, contrast, blur and JPEG changes | from scratch, upright pages at a random scale and place, the same photometric changes; focal loss on the heatmaps, GIoU on the boxes |

Pre-processing (`pre.py`): the page decoded as stored (no EXIF turn), RGB,
made the model's size with OpenCV's `INTER_AREA`, scaled to
(v / 255 - 0.5) / 0.25, padded with 0. The Rust loader of stage B must
match it byte for byte (a golden-vector test, §4).

What a page teaches (`cache.py`): from the teacher, fields with writing are
boxes and cells read as empty are background, a cell read as empty whose
band across a stamp was blacked is ignored, and names, which the teacher
never labels, are not trained on at all on its pages; from synthetic
pages, every box but empty cells. Pages the teacher held have no labels and
are not trained on.

A run (`train.py`) writes, beside the weights (`m1.pt`, `m2.pt`), `run.json`:
the recipe and its seed, the code's commit, the library versions, the
counts of pages by source, the SHA-256 of the data list (`m1_data_list.txt`,
`m2_data_list.txt`: every training page's image SHA-256, which stay with the
run), the time, the losses, and the validation scores and M2's thresholds.
`export` writes `m1.onnx` and `m2.onnx` (opset 17; M2 takes any page size)
and checks each against PyTorch on pages and on random inputs: the largest
difference of any output, and whether the answers (M1's classes, M2's boxes
after decoding) are the same (`export.json`).

### The shadow and the disagreement report

`shadow` runs M1 and M2 with ONNX Runtime, one session each per process,
one thread per page and four pages at once, graph optimisations fixed at
the basic level. It records per page M1's answer, every M2 box scoring at
least 0.1 (the class thresholds are applied when comparing) and the time of
each step. `--compare` checks that two runs gave the same answers, times
left out: the repeatability of §6.2, on the same machine.

`disagree` compares the shadow with the teacher on every page the teacher
published, by the kinds of NEURAL.md §6.3, settles what the rules can and
flags the rest (its docstring and NEURAL.md §6.3 list the rules), and
writes `disagreements.jsonl` (each disagreement: page, station code, kind,
type, class, boxes, the rule that settled it or none) ranked by risk, kind
1 first, flagged before settled, and `summary.json` (counts by kind, type,
rule and class; pages with a kind-1 disagreement; the student's boxes on
held pages; by group: pages trained on, not trained on, and in the
constituencies of the validation and test splits; and `gates`, what the
flagged disagreements say for each stage under `disagree.gate`). Both stay
in the work folder: the counts by kind are what goes in the write-up.

The viewer shows a report's flags on its pages (`--report`): a dashed
amber box and a line each, read-only.

## Milestone 4: rounds to stage B and C, the local reviewer

NEURAL.md §11.4: the student trained again from the last round (S_1 from
S_0, then S_2), the networks wired into `rfpii` itself (the Rust loader,
stage B, stage C), the local reviewer R1, and a repair of M2's head by the
local language model each round, confirmed or rejected by the next
training round. What it reached is in NEURAL.md §12 ("Milestone 4").

| | |
|---|---|
| `rust/src/nn.rs` | the Rust loader: M1, M2 and R1 from a model folder whose ONNX files' SHA-256s must be versions in `nn/registry.json` (compiled in), at the stage asked or above; the pre-processing of `pre.py`, the decoding of `models.decode`; stage B's second opinion and stage C's review |
| `rfpii redact --nn-stage-b DIR` | stage B: M2's field boxes over writing the pipeline left visible are masked too (the union, never less), outside results regions and stamps, and in the comments box only a signature the model and the rules both take for one (the owner's policy); a page whose extra blocks pass §0's 5% margin is held; the manifest (`nn`, `nn_found`) and the ledger (`nn`) record the models and their SHA-256s, and `verify --rerun` replays the finds |
| `rfpii redact --vlm-audit --local-review DIR` | stage C: the local review in place of the cloud review (find with M2 on the published page, check each field's crop with R1; finds become spot masks); nothing leaves the machine |
| `--nn-unpromoted` | runs models registered below the stage asked, to measure them (the settings are off by default and refused below their stage otherwise) |
| job file `networks: {models: DIR, second_opinion: true, local_review: true}` | the same in `rfpii job`: stage B on every redact call, stage C in the review of the published pages |
| `rfpii_nn/review.py` | R1, the leak checker: crops (synthetic redacted pages; real published pages with leaks planted on a copy), training, export, and the review measured end to end |
| `rfpii_nn/promote.py` | the gate for stages B and C (the owner's decision): §6.2's targets on the gold set, the flagged-disagreement rule, and every leak planted on held-out real redacted pages found, at least 199 |
| `rfpii_nn/m2wsp.py` | the weight-space tools over M2's programmable part (print, probe, try, diff), a repair session with the local language model, and `apply` (S_k') |
| `rfpii_nn/golden.py`, `tests/fixtures/nn/` | golden vectors for `rust/tests/nn_golden.rs`: two synthetic pages, the tensors' SHA-256s and the models' outputs |
| `recipes/m1-r1.json`, `m2-r1.json`, `r1.json` | round 1's recipes (from the last round's weights) and R1's |

### A round k, step by step

As round 0, from the last round's weights (`--init`), with comments'
writing as a class of its own (`comment_text`, from the pen mask of
synthetic pages), teacher B's published pages and synthetic Form 34B
results pages:

```sh
# data: synthetic results pages for M1; redacted synthetic pages (for M2 and R1); both teachers cached
$B dataset synth --out $W/synth-results --count 400 --seed 20000 --max-side 1280 \
    --templates-only form34b_2022_results,form34b_2022_results_b,form34b_2022_results_layout_b,form34b_2022_results_layout_c
$B dataset synth --out $W/synth-red-0 --count 200 --seed 100000 --redacted --max-side 1280
$R rfpii_nn.cache --dataset $W/teacher-a --out $W/cache-a     # and teacher-b, and the synthetic sets
# train from the last round, export, shadow, report (against the last round's summary), scores
$R rfpii_nn.train m2 --cache $W/cache-a --cache $W/cache-b --cache $W/cache-s --gold $W/gold \
    --recipe nn/recipes/m2-r1.json --init $W/s0 --out $W/s1
$R rfpii_nn.train m1 ... --recipe nn/recipes/m1-r1.json --init $W/s0 --out $W/s1
$R rfpii_nn.train export --run $W/s1 --check-cache $W/cache-a
$R rfpii_nn.disagree ... --models $W/s1 --trained $W/s1/m2_data_list.txt --previous $W/report/summary.json --out $W/s1/report

# the local reviewer: crops, R1, its export, and the review measured on the test split
$R rfpii_nn.review crops --synthetic $W/synth-red-0 --synthetic $W/synth-red-1 --teacher $W/teacher-a --teacher $W/teacher-b \
    --manifests $W/run-a/public --manifests $W/run-b/public --templates templates --gold $W/gold --max-real 1500 --out $W/r1-crops
$R rfpii_nn.review train --crops $W/r1-crops --recipe nn/recipes/r1.json --out $W/s1
$R rfpii_nn.review export --run $W/s1
$R rfpii_nn.review measure --models $W/s1 --synthetic $W/synth-red-0 --synthetic $W/synth-red-1 --teacher $W/teacher-a \
    --teacher $W/teacher-b --manifests $W/run-a/public --manifests $W/run-b/public --templates templates --gold $W/gold \
    --split test --out $W/s1/review-test.json

# a repair of M2's head (§5): prepare, a session with the local model, S_k' (then shadow, report and scores as any version)
$R rfpii_nn.m2wsp prepare --run $W/s1 --shadow $W/s1/shadow.jsonl --report $W/s1/report \
    --dataset $W/teacher-a --dataset $W/teacher-b --fault comments_signature --out $W/s1-repair
$R rfpii_nn.m2wsp session --prep $W/s1-repair --model MODEL.gguf --out $W/s1-repair/session
$R rfpii_nn.m2wsp apply --run $W/s1 --edit $W/s1-repair/session/answer.json --out $W/s1r

# the gate for B and C (planted-leak tests; register at B or C only if it passes)
$R rfpii_nn.promote --run $W/s1 --review $W/s1/review-test.json

# register (stage A until the gate says otherwise), build rfpii with the registry, run it
$R rfpii_nn.registry add --run $W/s1 --version S_1 --stage A --round 1 --where "HOST:$W/s1" --reviewer $W/s1
(cd rust && CARGO_BUILD_JOBS=2 cargo build --release)
rust/target/release/rfpii redact $SRC --templates templates --out $OUT --nn-stage-b $W/s1 --vlm-audit --local-review $W/s1 --nn-unpromoted

# golden vectors, when pre.py or the models change on purpose (the committed
# ones were made with round 2's folder: S_2's M2 and R1, M1 of S_1)
$R rfpii_nn.golden --out nn/tests/fixtures/nn/golden.json --models $W/s2
RFPII_NN_MODELS=$W/s2 cargo test --release --test nn_golden    # without it, the outputs test skips and says so
```

### The Rust loader

`nn::check` reads a model folder's `m1.onnx`, `m2.onnx` (and `r1.onnx` for
stage C), hashes each and looks the hash up in the registry compiled into
the binary: a file that is no version of its model is refused, and so is a
version below the stage asked, unless `--nn-unpromoted`. M2's input side,
classes and thresholds, and R1's find and check thresholds, come from the
registry entry, not from the folder. Sessions are made once per worker
thread, one thread each, with ONNX Runtime's basic graph optimisations, as
in Python. The pre-processing is a port of `pre.py` (decoding as stored,
RGB, Python's rounding of sizes, `INTER_AREA` when shrinking, the scaling
in float32, zero padding); `tests/nn_golden.rs` checks each input tensor's
SHA-256 against Python's and, with the weights, each output within the
tolerance in `golden.json` (logits 1e-3, probabilities 1e-4, boxes 0.15 px,
scores 2e-4).

### Stage B: what is added

On each page the pipeline publishes, M2's field boxes (at its thresholds,
on the page stood up by M1, put back on the page as stored) are decided one
by one (`nn::second_opinion`, the counts in the manifest's `nn` record):
already masked by the pipeline; touching a results region (grown by 4 px
for a signature, 12 px otherwise) or inside a stamp: dropped, as the
protected-region gate would; no writing the leak check would read showing
in it: dropped; a signature in the comments box (at least half inside M2's
comments box or the template's comments area): added only when the model
and the rules both take it for one (the owner's policy: M2 doesn't read it
as the comments' writing, and the writing showing has the pipeline's shape
of a signature in the comments, `nn::rules_signature`), left as it is when
neither does (the comments' writing) or only one does (flagged in the
round's report); otherwise added, as a review's find is (a signature whole,
a number as any number). The page is redacted again with the additions;
every block the pipeline blacked must still be black, and a page whose new
blocks are more than 5% of the pipeline's is held for a person (§0's
margin).

### Stage C: the local review

On a published page, the review finds the fields with M2 at lower
thresholds for the field classes (R1's find thresholds, 0.15) and checks
each with R1, a 0.25 M-parameter CNN on a 64 x 256 crop (the box grown by
0.6% of the page's long side): `ok`, `leak_signature` or `leak_number`. A
field whose leak share reaches R1's check threshold (chosen on the
validation pages: the largest under which every validation leak is found)
is a find, masked as a spot mask, and the page is reviewed again, as with
the cloud review. In the comments box a find is kept only when the rules
take the writing showing for a signature too (as stage B; the spot's record
says which readings agreed); comment text stays readable. In `rfpii job`, the local reviewer takes the vision
model's place for every page the job reviews; its findings are
journalled as `local review` and need no transfer.

R1's crops: from synthetic redacted pages, each field labelled by what its
own ink shows; from real pages T0 published (its blacked blocks put back on
the original), with leaks planted on a copy: on 60% of pages one to three
masked fields have their mask undone or cut back (a signature half shown,
a number 70% shown), kept only where the writing the leak check reads then
shows. Splits follow the pages' constituencies (real) and seeds
(synthetic): R1 trains on `train`, picks its threshold on `val`, and is
measured on `test`, never seen.

### The repair session

`m2wsp` gives the tools of milestone 2 over M2's programmable part, the
head's last 1x1 convolution (32 features to 10 classes), its biases and the
thresholds: 340 numbers. `prepare` computes the head's features once on
the fault's pages (those with a flagged disagreement of the fault's kind)
and on 150 regression pages; the session shows the language model the part
as text, the fault in words, and statistics of the features at the fault's
boxes against agreed ones (never a page); each reply ends with an edit as
JSON (no code runs), which is tried on the prepared pages and scored:
fault boxes fixed, agreed fields lost, new field boxes. At most 1% of the
numbers may change (3). The best passing edit is applied to a copy of the
run (`apply`: `m2.pt`, the thresholds, a fresh ONNX export; M1 kept as it
was), registered as S_k', measured as any version, and the next training
round starts from it: the repair is kept if that round keeps the fix.

## Milestone 5: M3, M4 and stage D (held pages read locally)

NEURAL.md §11.5: M3, the ink segmenter (paper, print, pen, stamp per
pixel), and M4, the character slots (how many characters a number has, and
where each starts and ends; it never reads them), trained and wired into
`rfpii`; stage D, the pages the template pipeline holds read by the
networks on this machine and published only through every gate; the gate
for D the owner set (degraded-copy tests, no person); §0's margin at stage
B with agreed signatures exempt; and round 3. What it reached is in
NEURAL.md §12 ("Milestone 5").

| | |
|---|---|
| `rfpii_nn/m3.py` | M3: tiles (512 px, 64 px overlap, each pixel owned by one tile), the U-Net behind milestone 2's rule stem, training on synthetic truth and on real pages through the pipeline's masks, export, measures (`prepare`, `train`, `export`, `measure`) |
| `rfpii_nn/m4.py` | M4: a 48 px strip around a number's box, a 1-D CNN of 7,380 weights giving per column "inside a character" and "a cut between two", decoded into slots; synthetic slots exact, real ones only through the teacher's own splits; measures against the manifest's rules (`phone_tail`, `full_ids`, `full_phones`) |
| `rfpii_nn/m3wsp.py` | the weight-space tools over M3's head (44 weights, 4 biases) and a repair session with the local language model, as `m2wsp` |
| `rust/src/nn.rs` | M3 and M4 through the registry route (`nn::check_with`, `m3.onnx`, `m4.onnx`), the tiles and the strip ported from Python, and §0's margin with agreed signatures exempt |
| `rust/src/held.rs` | stage D: `read_held` (M1, M2, M4 on each number, M3 on the tiles around the fields) and `mask_held` (the stamp rule, the protected-region gate, the leak check, as on a page the templates read) |
| `rfpii redact --nn-stage-d DIR` | stage D: each page the pipeline holds is read by the networks and masked from what they read; it publishes only through every gate and is always reviewed (`--vlm-audit` with a reviewer, or the job's review); off by default, refused below D unless `--nn-unpromoted`; the manifest records the read (`nn_stage_d`: M1's answer, M2's boxes, M4's slots, M3's tile hashes) and keeps M3's mask beside the review's files (it shows the writing: never published), the ledger the models |
| job file `held_pages: local` with `networks: {models: DIR}` | the same in `rfpii job`: every redact call reads held pages with stage D; each page published so is re-run and reviewed in QA (by the cloud review, unless the local reviewer is at C) |
| `rfpii verify --rerun`, `--reinfer DIR` | `--rerun` replays stage D's recorded read (no network runs); `--reinfer` runs the recorded models again and says how close they come (M1's answer, boxes matched and their IoU, slot counts and boundaries, M3's tile hashes) |
| `rfpii dataset degrade` | degraded copies of a dataset's pages (turned, photographed, folded, blurred, faint), the teacher's masks and boxes moved through the same transform; `--manifests` gives the teacher's blacked blocks (a teacher dataset's own masks hold only the rules' ink) |
| `rfpii dataset synth --profile held` | synthetic pages made to look held (always photographed, often turned and folded, faint pen) |
| `rfpii_nn/stage_d.py` | stage D's gate: degraded copies scored block by block against the teacher, synthetic held-like pages' field recall, leaks planted on stage D's own output |
| `rfpii_nn/promote.py --stage-d DIR [--report DIR]` | the gate for D beside B and C; `--report` reads another disagreement report (the margin's exemption re-run) |
| `recipes/m3.json`, `m4.json`, `m2-r3.json` | M3's and M4's recipes; round 3's M2 (from S_2, with synthetic held-like pages) |

### Step by step

```sh
# M3: full-size synthetic pages (exact ink layers), tiles, training, export, measures
$B dataset synth --templates templates --out $W/synth-m3 --count 300 --seed 30000
$R rfpii_nn.m3 prepare --synthetic $W/synth-m3 --teacher $W/teacher-a --teacher $W/teacher-b --manifests $W/run-a/public \
    --manifests $W/run-b/public --templates templates --gold $W/gold --max-real 400 --per-page 8 --out $W/m3-tiles
$R rfpii_nn.m3 train --tiles $W/m3-tiles --recipe nn/recipes/m3.json --out $W/m3
$R rfpii_nn.m3 export --run $W/m3
$R rfpii_nn.m3 measure --run $W/m3 --synthetic $W/gold/synthetic --teacher $W/teacher-a --teacher $W/teacher-b \
    --manifests $W/run-a/public --manifests $W/run-b/public --templates templates --out $W/m3/measure.json
# a repair of M3's head (§5): measured, not promoted before a round confirms it
$R rfpii_nn.m3wsp prepare --run $W/m3 --tiles $W/m3-tiles --fault pen_on_rules --out $W/m3-repair
$R rfpii_nn.m3wsp session --prep $W/m3-repair --model MODEL.gguf --out $W/m3-repair/session
$R rfpii_nn.m3wsp apply --run $W/m3 --edit $W/m3-repair/session/answer.json --out $W/m3r

# M4: strips (synthetic slots exact; real numbers through the teacher's splits), training, export, measures
$R rfpii_nn.m4 prepare --synthetic $W/synth-train --synthetic $W/synth-m3 --teacher $W/teacher-a --teacher $W/teacher-b \
    --gold $W/gold --out $W/m4-strips
$R rfpii_nn.m4 train --strips $W/m4-strips --recipe nn/recipes/m4.json --out $W/m4
$R rfpii_nn.m4 export --run $W/m4
$R rfpii_nn.m4 measure --run $W/m4 --gold $W/gold --teacher-gold $W/t0-gold --teacher $W/teacher-a --teacher $W/teacher-b \
    --manifests $W/run-a/public --manifests $W/run-b/public --out $W/m4/measure.json

# round 3: synthetic held-like pages in the cache, M2 from S_2 (and from S_1, the repair's control), measured as any round
$RFPII dataset synth --templates templates --out $W/synth-held --count 300 --seed 500000 --profile held --max-side 1280
$R rfpii_nn.cache --dataset $W/synth-held --out $W/cache-h
$R rfpii_nn.train m2 --cache $W/cache-a --cache $W/cache-b --cache $W/cache-s --cache $W/cache-h --gold $W/gold \
    --recipe nn/recipes/m2-r3.json --init $W/s2 --out $W/s3
$R rfpii_nn.disagree ... --models $W/s3 --previous $W/s2-margin/summary.json --out $W/s3/report

# register M2, M3 and M4 (stage A), build rfpii with the registry, run stage D
$R rfpii_nn.registry add --run $W/s3 --version S_3 --stage A --round 3 --where "HOST:$W" --ink $W/m3 --ink $W/m4
(cd rust && CARGO_BUILD_JOBS=2 cargo build --release)
rfpii redact $HELD --templates templates --out $OUT --review $REV --nn-stage-d $W/d-s3 --nn-unpromoted \
    --vlm-audit --local-review $W/d-s3          # a folder with m1, m2, m3, m4 and r1.onnx
rfpii verify $OUT/F.pdf --manifest $OUT/F.manifest.json --original $HELD/F.jpg --rerun templates --reinfer $W/d-s3

# the gate for D (no person looks; register at D only if it passes)
$RFPII dataset degrade --from $W/teacher-a --ids IDS.txt --out $W/degraded-0 --seed 7000000 \
    --manifests $W/run-a/public --manifests $W/run-b/public
rfpii redact $W/degraded-0/pages ... --nn-stage-d $W/d-s3 --nn-stage-d-all --full-ids --full-phones --vlm-audit --local-review $W/d-s3
$R rfpii_nn.stage_d degraded $W/stage-d/degraded.json $W/degraded-0:$RUN0 [$W/degraded-1:$RUN1]
$R rfpii_nn.stage_d synthetic $W/stage-d/synthetic.json $W/synth-held-gate:$RUNS
$R rfpii_nn.stage_d plant $W/stage-d/plant.json $W/d-s3 degraded:$W/degraded-0:$RUN0 synthetic:$W/synth-held-gate:$RUNS
$R rfpii_nn.promote --run $W/s3 --review $W/s3/review-test.json --stage-d $W/stage-d

# golden vectors with M3's tiles and M4's strips (made with round 2's M2: d-s2 holds it with M3 and M4)
$R rfpii_nn.golden --out nn/tests/fixtures/nn/golden.json --models $W/s2 --ink $W/d-s2
RFPII_NN_MODELS=$W/d-s2 cargo test --release --test nn_golden
```

`--nn-stage-d-all` (hidden) reads every page with stage D, not only those
the pipeline holds: the degraded-copy test reads its pages as held pages.

### Stage D: what is masked

M1 says what the page is; a page it doesn't read as a form, of a printing
no template knows, of a printing with results regions on which M2 places
none, or with fields on which M2 places none, stays held. Otherwise each
signature M2 places is filled whole, grown over the pen ink M3 finds
joined to it (touching the box or within a tenth of its height, looked
for up to the box's height left and right and half of it above and below;
plus 4 px, as the pipeline fills a signature); each number
is cut into M4's slots and the manifest's rules choose the characters to
hide (`masking::choose_hidden`, the same rules and seed as on a page the
templates read), each hidden slot to the middle of the gap next to it; a
number whose count of slots is not one the rules know (6 to 9 for an ID,
9 to 11 for a phone number) is hidden whole. The stamps M2 places and
those the pipeline's own rules find go through the stamp rule; no mask may
touch a results region M2 places (or the page stays held); the leak check
reads each number as masked on the page stood up, and a signature with
pen ink of its own (M3's) still showing fails it, except on a stamp the
stamp rule keeps clear (the pipeline's signature check leaves that ink out
too). The review's finds are masked as on any page. A page stage D reads is
not tried with the templates again on each review round.

## Milestone 6: stage E (the networks as primary reader) and round 4

NEURAL.md §11.6: stage E, where the networks read every page and the
templates become a check against them; round 4 (M1, M2, M3 and M4 again,
with one county kept out of M1's and M2's training, real pen labels for M3
under the teacher's signature masks); shortcut tests and the reading of
the networks' programmable parts every round; stage E's gate; and the
owner's stamp rule (19 December 2026: a stamp counts against D and E only
where neither M2 nor the stage's own stamp finder places it). What it
reached is in NEURAL.md §12 ("Milestone 6").

| | |
|---|---|
| `rfpii redact --nn-stage-e DIR [--nn-stage-e-misses union\|hold]` | stage E: M1, M2, M3 and M4 read every page and it is masked from what they read (stage D's `mask_held` path, its gates); the templates and OCR read the page too, as a check: a block they black and the networks don't is a flagged miss (kind 2: a field the networks missed; kind 4: a mask the networks cut short), masked too (`union`, the default) or the page held (`hold`); where the templates can't read the page the networks alone decide, as at D, and the page is always reviewed. Off by default; refused below E unless `--nn-unpromoted`; the manifest records the read and the check (`nn_stage_e`: `read`, `check`), the ledger the models and the policy |
| job file `networks: {models: DIR, primary: true, misses: union}` | the same in `rfpii job`: every redact call reads with stage E; each page the networks alone decided is reviewed by the job (the cloud review, unless the local reviewer is at C: `local_review: true`) |
| `rfpii verify --rerun`, `--reinfer DIR` | as at D: `--rerun` replays stage E's recorded read and the templates' pass from the manifest's seed; `--reinfer` runs the recorded models again |
| `rfpii verify` without `--original` | a JPEG page's listed blocks are checked in luma (the DCT edit blacks luma blocks; a chroma block only partly masked keeps its colour) |
| `rfpii dataset stamps DS --out F.jsonl` | the stamps the stage's own stamp finder (`held::stage_stamps`, the rings, as at D and E) finds on each page of a dataset: for the owner's stamp rule on a shadow report |
| `rfpii_nn/disagree.py --stage-stamps NAME=F.jsonl [--stamp-rule real_misses\|all] [--rescore REPORT] [--held-out-county CODE]` | kind 3 (a stamp M2 misses) counts against D and E only where the stage's stamp finder misses it too (`real_misses`, the default) or always (`all`); `--rescore` applies it to an existing report; `--held-out-county` groups the pages of a county no round trained on |
| `rfpii_nn/stage_d.py [--pages-needed 5000] ... merge OUT WHAT PART...` | stage E's gate as stage D's (every teacher block black on every page published, no page missed, no results region touched, kind 3 under the stamp rule), plus the networks' own recall before the templates' blocks are added and the flagged misses by kind; `merge` adds the parts of batches scored one at a time |
| `rfpii_nn/promote.py --stage-e DIR [--stamp-rule R]` | the gate for E: ≥ 5,000 degraded pages, synthetic field recall 1.0, ≥ 199 planted leaks all found, §6.2's targets, no flagged miss of kind 2 or 4, the shortcut tests (`shortcuts.json`), the weight reading (`weights.json`), a round of live sampling reviewed by the cloud review (`live.json`; a lab round is reported, not counted), and a version trained from scratch without one county (`run.json`, and the county test in `shortcuts.json`) |
| `rfpii_nn/live.py OUT` | a job's round of live sampling (HARNESS.md §8 and §9) as E's gate reads it, from the job's `report.json`, counts only: who reviewed (`cloud`, `local` or `none`, from the report), and whether it passes: when every group meets its leak-rate condition, no pattern is open, the job was not stopped, every `verify` and `verify --rerun` passed and no held page went to a cloud model |
| `rfpii_nn/shortcuts.py` | each round's shortcut tests: the QR code, the header, the page border and the stamps covered with paper on the gold set's synthetic pages (no field under the cover counted), and a county no round trained on against the held-out constituencies |
| `rfpii_nn/reading.py` | the programmable parts read (M1's three heads, M2's `hm_out`, M3's head, M4 whole): statistics, then the local language model's claims, each tested (by a shortcut test or the weights) and dismissed or kept as a fault (`weights.json`) |
| `rfpii_nn/m3.py --init RUN`, real pen labels | M3 trained on from a version; real pen under the teacher's signature masks labelled sure pen (`SURE`) and measured (`signature_pen`) |
| `rfpii_nn/m4.py --init RUN`, `train.py --hold-out-county CODE` | M4 trained on from a version; M1 and M2 trained without a county's pages |
| `rfpii_nn/cache.py` on a degraded set | degraded copies of training pages cached with their moved labels |
| `recipes/m1-r4.json`, `m2-r4.json`, `m3-r4.json`, `m4-r4.json` | round 4's recipes |

### Step by step

```sh
# round 4's data: M1's confused printings, held-like pages, degraded copies of training pages (cached, then deleted)
$RFPII dataset synth --templates templates --out $W/synth-m1 --count 800 --seed 6000000 --max-side 1280 \
    --templates-only form34b_2022_block_c --templates-only results_layout_b ...
$RFPII dataset degrade --from $W/teacher-a --ids TRAIN-IDS.txt --out $W/degr-train-a --seed 9100000 --manifests $W/run-a/public
$R rfpii_nn.cache --dataset $W/degr-train-a --dataset $W/degr-train-b --out $W/cache-g
# M1 and M2 (one county kept out), M3 from S_3' and from S_3 (the repair's confirmation), M4
$R rfpii_nn.train m2 --cache ... --gold $W/gold --recipe nn/recipes/m2-r4.json --init $W/s3 --hold-out-county CCC --out $W/s4
$R rfpii_nn.m3 train --tiles $W/m3-tiles --recipe nn/recipes/m3-r4.json --init $W/m3r --out $W/m3-r4
$R rfpii_nn.m4 train --strips $W/m4-strips --recipe nn/recipes/m4-r4.json --init $W/m4 --out $W/m4-r4
# the report under the owner's stamp rule; an earlier round's again
$RFPII dataset stamps $W/teacher-a --out $W/stage-stamps/teacher-a.jsonl
$R rfpii_nn.disagree ... --stage-stamps teacher-a=$W/stage-stamps/teacher-a.jsonl --held-out-county CCC --out $W/s4/report
$R rfpii_nn.disagree --rescore $W/s3/report --stage-stamps teacher-a=... --out $W/s3-stamps
# shortcut tests and the reading of the programmable parts
$R rfpii_nn.shortcuts --models $W/s4 --gold $W/gold --templates templates --report $W/s4/report --out $W/s4/shortcuts.json
$R rfpii_nn.reading --m1 $W/s4 --m2 $W/s4 --m3 $W/m3-r4 --m4 $W/m4-r4 --model MODEL.gguf --shortcuts $W/s4/shortcuts.json --out $W/s4/reading

# stage E: a batch of degraded copies, read, scored, then deleted; the parts merged
rfpii redact $W/degraded-2/pages ... --nn-stage-e $W/e-s4 --nn-unpromoted --full-ids --full-phones --vlm-audit --local-review $W/e-s4
$R rfpii_nn.stage_d --pages-needed 5000 degraded $W/stage-e/parts/degraded-2.json $W/degraded-2:$RUN2
$R rfpii_nn.stage_d --pages-needed 5000 merge $W/stage-e/degraded.json degraded $W/stage-e/parts/degraded-*.json
# a round of live sampling: the job with stage E. In the lab the local reviewer reviews it, and the round is
# reported but not counted; the one that counts is a job the owner runs with the cloud review (no local_review)
rfpii job job.yaml            # networks: {models: $W/e-s4, primary: true, local_review: true, unpromoted: true}
$R rfpii_nn.live out > $W/stage-e/live.json     # the job's report.json, counts only
$R rfpii_nn.promote --run $W/s4 --review $W/s4/review-test.json --stage-d $W/stage-d --stage-e $W/stage-e
```

### Stage E: what is masked

The networks read the page and it is masked as stage D masks a held page
(the same signatures, slots, stamps, protected regions and leak check).
The templates' pass runs too, with its own seed, and its blocks are a
check: each 8×8 block the templates black and the networks don't is a
flagged miss, kind 2 where no networks' block touches its connected
region (a field the networks missed), kind 4 where one does (a mask cut
short). By default (`union`) those blocks are masked too and the page
goes on through the gates, the manifest recording them; with `hold` the
page is held. The results regions the templates protect are protected
too; after the stamp rule every block the templates black must still be
black, or the page is held. A page the templates can't read is decided by
the networks alone and is always reviewed (`--vlm-audit`, or the job's
review). No page is published with less hidden than the templates would
hide where they read it.

## Milestone 7: the field trial

NEURAL.md §11.7, as the owner defined it on 19 December 2026: stage E
run unpromoted, for measurement only, beside the templates on a held-out
real batch; leaks, held forms, speed and cost reported; whether to retire
the template path recommended to the owner, not made. No round, nothing
registered above stage A, no product default changed. What it found is in
NEURAL.md §12 ("Milestone 7").

Three readers read the same originals, each a `rfpii redact` run of one
binary built from main:

- **P**, the templates only, as the product runs them, with the seed
  stage E's templates' pass uses (hidden flag `--seed SE ^ 0x5354414745450001`
  for stage E's `--seed SE`), so P's blocks are exactly E's check;
- **E**, `--nn-stage-e DIR --nn-unpromoted` (union), with no review: a
  page the networks alone read is held for want of one; those pages again
  with `--vlm-audit --local-review DIR`, as a review would decide them;
- **N**, the networks alone: E's own blocks before the templates' are
  added and before the stamp rule (the manifest's
  `nn_stage_e.check.networks_grid`), measured, never published;

and T0, milestone 3's teacher, as the fixed reference.

| | |
|---|---|
| `rfpii_nn/trial.py compare OUT --p RUN --e RUN [--er RUN] [--t0 RUN] [--dataset DS --templates T] [--gold]` | the readers side by side: pages published and held (reasons grouped), how the outcomes cross, E's pages by how they were decided (templates read, networks alone, after the review); on the pages two readers publish the blocks each hides and how they agree each way (recall, the 5% margin, E's flagged misses); with P's teacher dataset (`dataset build` of P's run `--review`, for the page images and P's fields), what lies under the blocks one hides and another doesn't (writing by M3's pen or the rules' ink, or print and paper), the characters of P's ID and phone fields each hides, the results regions (P's protected, M2's) and stamp rings each touches; `--gold` on the gold set's synthetic pages: fields whose writing still shows, names and results regions touched |
| `rfpii_nn/trial.py review OUT --p RUN --e RUN [--er RUN] --dataset DS --templates T --models DIR` | the local reviewer (M1, M2, R1, as stage C runs it, comments policy included) on P's and E's published pages: finds by class, and on the pages both publish what it finds on one that the other hides; leaks planted on each reader's output as `stage_d plant` plants them (a field the reader masked, at least 0.3 of its box black, undone or cut back where the writing under its blocks then shows), each looked for; M2's name boxes on the originals and how many each reader touches |
| `rfpii_nn/trial.py job OUT JOB_OUT` | a job's report and journal counted: `live.summarise`, held reasons grouped, the review's pages by why, local review calls, findings by label, model requests and usage, elapsed time |
| `rfpii_nn/trial.py merge OUT PART...` | batches' counts as one, shares worked out again |

Every output is counts only: no page, station, constituency or county,
no id or file name, no text of a page (a held reason is grouped by its
first clause, numbers, paths and quoted words taken out).

### Step by step

```sh
B=rust/target/release/rfpii; R="python3 -I nn/run.py"; E=$W/e-s4
SE=6d370007; SP=5354414728720006    # SP = SE ^ 0x5354414745450001
# the readers on one batch's originals (extracted with `corpus extract`), each timed
$B redact $SRC --templates templates --out $W/runs/p/public --review $W/runs/p/review --no-pdf-signature --workers 4 --resume --seed $SP
$B redact $SRC ... --out $W/runs/e/public --review $W/runs/e/review ... --nn-stage-e $E --nn-unpromoted --seed $SE
# the pages E held for want of a review, again with the local review
$B redact $ER_SRC ... --out $W/runs/er/public ... --nn-stage-e $E --nn-unpromoted --seed $SE --vlm-audit --local-review $E
# P's teacher dataset: the page images, P's fields, the rules' ink
$B dataset build $W/runs/p/public --originals $SRC --templates templates --review $W/runs/p/review --out $W/ds/p
# the measures, per batch, then merged
$R rfpii_nn.trial compare $W/stats/compare.json --t0 $W/runs/t0 --p $W/runs/p --e $W/runs/e --er $W/runs/er --dataset $W/ds/p --templates templates
$R rfpii_nn.trial review $W/stats/review.json --p $W/runs/p --e $W/runs/e --er $W/runs/er --dataset $W/ds/p --templates templates --models $E
$R rfpii_nn.trial compare $W/stats/compare-gold.json --t0 $T0_GOLD --p $W/runs/p-gold --e $W/runs/e-gold --dataset $W/gold/synthetic --templates templates --gold
$R rfpii_nn.trial merge $W/stats/compare-all.json $W/stats/compare-00.json $W/stats/compare-01.json
# the job once with P and once with E (the local reviewer as its review; no model named)
rfpii job job-p.yaml    # networks: {models: $E, local_review: true, unpromoted: true}
rfpii job job-e.yaml    # networks: {models: $E, primary: true, misses: union, local_review: true, unpromoted: true}
$R rfpii_nn.trial job $W/stats/job-p.json job-p/out
```

Each run's wall and CPU time and peak memory are taken from `getrusage`
around it; `rfpii verify` checks every published document against its
manifest, original and ledger, `--rerun` a sample, `--reinfer` some of
E's. Once a batch is measured its extracted originals, runs, datasets
and job outputs are deleted by exact path; only the counts are kept.

## Personal data (NEURAL.md §10)

Teacher datasets and the reference set are personal data: names, ID and
phone numbers and signatures of officers and agents, processed for a new
purpose, training, which the DPIA must cover.

- Keep them on this machine's local disk, on an encrypted volume, with
  access for named people only, in owner-only folders (`chmod 700` the
  data root; `rfpii dataset` makes its folders 0700). Never commit them
  (`nn/data/` is ignored), copy them to a shared drive, or send them to a
  cloud model.
- Put them under the retention schedule as the review folder is: a class
  for each folder in `retention.yaml` (for example
  `{name: teacher datasets, path: nn/data/teacher, keep_days: 365}` and one
  for `nn/data/gold`), then `rfpii retain --policy retention.yaml`
  reports what is due and `--apply` deletes it.
- An erasure request reaches them too: remove the form's pages (by its
  SHA-256) from every teacher dataset and the reference set, and train the
  next round without them.
- Weights trained on them stay internal (§10). Synthetic datasets hold no
  personal data: the names and numbers are random, the stations made up.
- The viewer serves them to this machine only and tells the browser not to
  keep them.
