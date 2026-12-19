# A local neural network, programmed and trained to the same results

How rfpii comes to run on a neural network of its own, on the machine that
does the redaction, and how that network is brought, round by round, to
give the same results the current pipeline gives, then better ones: by
weight-space programming (a local language model reading and writing the
network's weights directly, §5) where it works, and by training where it
doesn't. This is a design; its first three milestones, the data, the
weight-space tools with their first test, and M1 and M2 in the pipeline's
shadow with the first disagreement report, are built (§12, "Where it
stands").

## 0. Why, and what "the same results" means

Today a page goes through hand-made templates, alignment, table snapping
and rules (DESIGN.md); pages without a template go through OCR and the
generic reader (GENERALIZING.md); and the cloud vision models review crops
and locate fields on held pages (HARNESS.md). Three things push towards a
network of our own:

- **Nothing leaves the machine.** The cloud review sends crops, and held
  pages, to a host abroad: transfers that need recording (reg. 41(2)) and
  that regulation 26 bears on for election data (`legal/`). A local model
  makes both questions go away.
- **The known limits are perception problems** (DESIGN.md, "Known limits"):
  pen against stamp ink, faint strokes, rules that look like strokes,
  numbers that can't be split into characters, writing outside template
  zones, pages that can't be aligned, new printings that need a template.
  These are what convolutional networks are good at.
- **Speed and cost.** OCR takes 8–15 s a page on one core; small networks
  take well under a second. Model calls are about two thirds of the
  measured cost of a form (PRICING.md).

**The same results** is defined as a test, not a feeling. On a page the
current pipeline publishes, the network-driven pipeline must:

1. hide every character and signature the current output hides (after both
   are rounded to 8×8 blocks: recall 1.0 on the teacher's masks);
2. hide no more than the teacher plus a set margin (5% more blacked blocks
   on the page; every extra block must be on a field the rules hide);
3. touch no protected region, keep every stamp's ring as now, and reach the
   same release decision (published, or held for the same reason class).

Better results, beyond that: fewer pages held, and the misses the cloud
review catches today caught locally (§7, stage C).

**How the network gets there.** Each model has a large part learned by
training and small parts kept legible enough to program by hand: by a
language model on the same machine, reading their weights and writing new
ones (weight-space programming, §5). The small parts start as the
pipeline's own rules written into weights, so the first network already
gives the pipeline's results where those rules apply; between training
rounds, faults that sit in one place (a threshold, a silenced input) are
repaired in the weights directly; and before each promotion the language
model reads the small parts and says what they respond to, as a pointer
for tests, not a verdict. Training does
the rest, and every change, programmed or trained, passes the same gate.

## 1. What does not change

The network only **proposes**: where the fields, the stamps and the ink
are. Everything that makes a published form trustworthy stays as it is:

- the rules (3 characters of an ID, 3 of a phone number's last 6, a band
  through each signature, stamp bands, `--full-ids`, `--full-phones`);
- the masking itself (deterministic code, whole 8×8 blocks, coefficient
  edits of the JPEG), the pre-publish self-check, the leak check and the
  gates, which fail closed;
- the manifest, the ledger, the signatures and `rfpii verify`;
- the release gate and the 0.5% leak-rate bound of a job (HARNESS.md §8–9).

A network's answer is recorded in the manifest, the way the vision
review's finds are (`vlm_found`), and `verify --rerun` replays it (§4).

## 2. The four models

Small convolutional networks, run on the CPU with ONNX Runtime, which
rfpii already loads for OCR (`ocr.rs`, the `ort` crate). Trained in
PyTorch, exported to ONNX.

| | Model | Input | Output | Replaces or helps |
|---|---|---|---|---|
| M1 | **Page classifier**: a MobileNetV3-Small or EfficientNet-Lite0 backbone with three heads | the page at 384 px | form type and printing (34A 2022, 34B layout B, 35A 2013, …), turn (0/90/180/270°), kind (form, tally sheet, blank, not a form, too faint) | the template choice, Clef's orientation check, held-page triage |
| M2 | **Field detector**: a single-stage, anchor-free detector (FCOS or CenterNet style) on a small CNN backbone with a feature pyramid, 3–8 M parameters | the page at 1,280 px long side | boxes with a class and a score: signature, ID number, phone number, name, stamp, results region, agents table, declaration, comments | finding fields outside template zones, locating fields on held pages, the cloud review's *find* step; placing tables on pages the alignment can't match |
| M3 | **Ink segmenter**: a U-Net with a light encoder | 512×512 tiles of the page at full resolution, overlapping | per pixel: paper, print and rules, pen, stamp ink | the ink extraction under the masking: rules against strokes, faint strokes, embossed backgrounds, and (to be measured) pen under a stamp |
| M4 | **Character slots**: a 1-D CNN over a field's crop, read left to right, with a boundary head | the crop of one ID or phone number, 48 px high | how many characters, and where each starts and ends | splitting a number into characters (no more numbers hidden whole because they couldn't be split) |

**Each model in two parts.** A **backbone**, trained by gradient descent,
turns pixels into features: millions of weights, too many to read. On top
of it, a few **programmable parts** of about 20,000 weights or fewer each,
small enough to show a language model whole (§5):

| Model | Programmable parts |
|---|---|
| M1 | the three heads (a linear layer each over a 128-feature bottleneck the backbone ends in: about 2,600 weights for 20 form types) and their thresholds |
| M2 | each class's final 1×1 convolution and score threshold; the box-fusion rule |
| M3 | a **rule stem** before the backbone: 1×1 and small convolutions that approximate, from the colour image, what the pipeline's ink rules compute today (stamp ink as a colour difference from the paper in Lab, dark ink by adaptive threshold, long thin rules by oriented kernels; the median filter and local thresholds are approximated, not reproduced), fed to the U-Net as extra channels; and the per-class output layer |
| M4 | the whole model (a 1-D CNN of about 8,000 weights over a 48 px strip) |

M4 finds **where** the characters are, never **what** they are. It is
trained on slot boundaries, not transcriptions, so the system never reads
an ID or phone number: the masking needs the positions only, and data
minimisation (s.25(d)) asks for no more.

## 3. Where the labels come from

| Source | What it gives | Quality |
|---|---|---|
| **The teacher**: the current pipeline's published pages | from each manifest: the masks (with zone, mode and role), the stamps (circle and polygon), the protected results regions, the vision review's finds and spot masks, the template, the turn | boxes good; ink masks only approximate (the pipeline's own ink extraction) |
| **Synthetic forms** | `synthetic.rs` extended: handwriting-like strokes, digits and signatures drawn on blank forms of each printing, stamps in several inks, folds, photos at an angle, blur, JPEG; every pixel's class known exactly | exact, but not real |
| **Adjudicated pages** | the disagreements of each round, settled (§6) | the best; few |
| **Gold set** | a synthetic gold set from its own seeds, and a reference sample of the teacher's pages; never trained on | the measure: of truth, and of agreement with the pipeline (§6.1) |

The corpus to start from: the 215 Forms 34A of 2022, the 6,608 published
pages of the 2013 Forms 34, the 2017 forms, and the pages each of them
held. The IEBC portal serves tens of thousands more forms per election;
downloading them for training is a new processing activity the DPIA must
cover (§10). Decided (9 November 2026): forms are downloaded for training
from the IEBC portal (forms.iebc.or.ke) and from the owner's Dropbox
archive. They are kept outside the repository, and a provenance file beside
them records each file's source, address, election, county, size, SHA-256
and time of retrieval, so a file can be traced, removed on an erasure
request, or excluded from a round.

Splits are by constituency, so no polling station or officer is in both
training and test. A page's labels carry the version of the teacher that
made them, so a fixed pipeline bug can relabel exactly what it touched.

## 4. Running the network inside rfpii

- **`rust/src/nn.rs`** loads the four ONNX files with ONNX Runtime, one
  session each, on the CPU, single-threaded per page (pages run in
  parallel), with graph optimisations fixed, so a run is repeatable on the
  same hardware.
- **Pre-processing is defined once and tested twice.** Python and Rust
  resize, pad and normalise the same way; a test feeds both a fixed image
  and compares the input tensors byte for byte (golden vectors). This is
  where ported models usually go wrong.
- **Each manifest records** the models (name, version, SHA-256 of the ONNX
  file, runtime version) and their outputs per page: M1's classes, M2's
  boxes, M4's slots, and a hash of M3's mask per tile (with the masks
  themselves stored beside the manifest, as the review keeps its crops).
- **`verify --rerun` replays the recorded outputs.** ONNX Runtime can round
  differently on another CPU (DESIGN.md already notes this for OCR), so the
  proof of a published form never depends on re-running a network. A new
  **`verify --reinfer`** runs the recorded models again and reports how
  close they come (box IoU, mask agreement): a check on the model, not on
  the form.
- **Which stage is on** (§7) is a setting, recorded in the manifest's
  `settings`, so a form says how it was read.

## 5. Weight-space programming

**What it is.** A language model is given a network's raw weights, as
text or in a Python session, with a goal in plain words, and answers with
new weights: it works out what the weights compute and edits them, or
writes a network from a specification, without a training loop. The term
comes from Takehi, Teoh, Zhang and Khattab (MIT CSAIL, 2 November 2026), a
report the authors call a blog post, not peer-reviewed.

**What has been shown**, all on MLPs and transformers (none on a
convolutional network yet):

| | Network | Setting | Result |
|---|---|---|---|
| Read | 4 game policies, MLP, 17,253 weights each | GPT-6 Astra, all weights as text, no tools | named the game of all 4 |
| Read | middle blocks of 3 character-level transformers, 7.2 M weights | Python over the weights, no running them | named each one's language; found every copying head and no other |
| Read | 2 fine-tunes of Gemma 3 270M, one sycophantic | weights and Python | **could not tell** which, in 4 attempts, until shown attention patterns |
| Fix | a car-control policy, 171,664 weights, stuck in a local minimum | weights, the scene, one episode, no tools, one reply | 1,024 of 1,024 episodes succeed, up from 0, by changing 3.5% of the weights |
| Write | 3 game policies, 600→32→32→6 | the game's rules and source code, no data, no tools | beat PPO trained for 100 M steps in all 3 |
| Write | a Go network, 1.48 M weights | a Python sandbox, up to 50 test runs | beat an equal-sized PPO network trained on 20 M games |
| Fix | Qwen3.5-0.8B, reasoning loops | a Python kernel, 10, 25 or 50 test runs | 131,072 weights (0.016%) changed; MATH-500 7.9% to 12.3%, 14.1%, **48.1%** with 50 runs |
| Fix | Gemma 3 270M, which doesn't loop | a Python kernel, 5 test runs | **no gain** (6.8% to 7.0%): it fixes a defect, it doesn't add ability |
| Audit | 18 small clinical networks with planted flaws, 433 to 4,801 weights (Nusrat and Nusrat, 3 November 2026) | Claude Opus 5.5, blind, no tools | named the broken rule in 16 of 18 and repaired each by changing a median of **3 weights** (fine-tuning changed nearly all of them); but **cleared only 2 of 5 healthy networks** and **found 1 of 3 hidden triggers**; testing against the protocol found every flaw, and plain black-box testing found the confounds and the shift faster |
| Local | the 4 game policies above | Qwen 3.8 27B (17 GB) on a laptop, as text, no tools (Willison, 3 November 2026) | named 3 of 4, missed Freeway; **46 to 65 minutes** each (43,506 reasoning tokens for one); needed a long context |

Critics point out that the report mixes two things: reading weights with
no tools, and editing them with code, where the language model takes the
steps an ML researcher would (Honnibal, Goedecke, as cited by Willison).

So: reading and repairing small networks works; writing a network from a
specification works; a defect that sits in one place can be fixed by
changing very few weights, even in a large model, given a sandbox and
enough test runs; it adds no ability a network lacks; its audits raise
false alarms and miss hidden triggers; and **testing finds what it finds,
faster**. The design takes each of these as given.

**Two modes.**

- **Whole, as text, no tools**: the part's weights in the prompt. For
  reading and small repairs, on parts of up to about 20,000 weights (what
  the no-tools experiments read).
- **Sandbox**: a Python session over the weights (numpy, no GPU), plus a
  budget of test runs, each a forward pass of the candidate on a set of
  pages, scored. For writing a part, and for repairs that need checking.
  The 0.8B fix needed 50 runs, and 10 or 25 barely helped, so a session gets
  50 runs.

**What it does here.** Three jobs, on the programmable parts (§2):

| Job | When | Goal given | Done by |
|---|---|---|---|
| **Write** | round 0 | "compute, as M3's rule stem, the stamp-ink, dark-ink and rule masks `stamps.rs` and `masking.rs` compute today", with that source code and its thresholds, as the game experiments gave rules and source code | sandbox mode; scored pixel by pixel against the pipeline's masks |
| **Repair** | between training rounds | a fault from the disagreement report, in words and with its pages ("M2 scores signatures on stamped pages too low: 41 misses, all with a ring under them") | the fewest weights that fix those pages and change no others; at most 1% of the part's weights, or it is treated as needing training |
| **Read** | before each promotion | "say what each output of this part responds to, and name any input it ignores or any feature it shouldn't use (the QR code, the page border, the KIEMS header)" | no tools; the reading goes into the model card |

Repair is for **defects**: a threshold off, an input silenced, a
class swapped. A new printing of a form, or a kind of page never seen, is
a gap in the data, and only training fills it.

**The reading is a pointer, never a verdict.** In the clinical study it
flagged 3 of 5 healthy networks and found 1 of 3 hidden triggers, and tests
found everything it found. So:

- each claim it makes is turned into a test before anyone acts on it (a
  claim that M2 relies on the QR code becomes an occlusion test: cover the
  QR code on the gold set and measure the change);
- the same checks run automatically every round, as plain statistics, which
  the clinical study found catch the same faults: an input channel whose
  weights have shrunk to near zero (silenced), a unit that never fires, a
  bias or threshold far from its neighbours;
- shortcut tests run every round whatever the reading says: occlusion of
  the QR code, the header, the page border and the stamps, and pages from a
  county the round never trained on;
- a reading can't clear a model for promotion, and its flags block one only
  once a test confirms them.

**How a session runs.**

1. A tool prints the part's weights: layer names, shapes, values to 4
   significant figures, the meaning of each input channel and output
   written beside them; in sandbox mode, the same as arrays.
2. The language model gets the goal, the weights and, in sandbox mode,
   **probe** (the part's activations on chosen pages, as numbers), **try**
   (one test run: apply a candidate edit to a copy and score it on the
   round's regression set; counted against the 50) and **diff**.
3. It answers with an edit: the weights changed, their new values and its
   reasons.
4. The edit becomes a new model version and goes through the whole gate
   (§6.2) like a trained one. Nothing it writes reaches a published form
   any other way. Its diff, usually a few weights, is kept beside the model
   card, where a person can read it.

**The language model runs on this machine** (the owner's decision, 9
November 2026, for every part, those trained on synthetic forms included).
Weights trained on real forms are derived from personal data (§10). The reference is an open model of the Qwen 3.8 27B class:
17 GB, so it fits a 24 GB GPU (the training GPU), with a context of at least
128,000 tokens. A reading of a 17,000-weight part takes about an hour, so a
round affords a handful of sessions. The published results used frontier
cloud models (GPT-6 Astra, Claude Opus 5.5), and the local model did less
well (3 of 4). No part is shown to a cloud model. Training runs on this
instance's CPU with 15 GB of memory (§6.4), where a 27 B model doesn't fit:
milestone 2 picks the largest local model that does, and measures it.

**Backbones.** Not by default. The 0.8B fix shows that a defect traced to
one direction inside a large network can be removed in the sandbox; if a
reading and a test point to such a defect in a backbone, a sandbox repair
may be tried as an experiment, behind the same gate. Otherwise backbones
are trained.

**Keeping a repair.** A repair fixes the weights now; the next training
round would undo it. So every repair also adds its pages to the training
set and to a **regression set** that every later version must pass, and the
repaired part is the starting point of the next round's training of that
part. A repair that keeps being undone means the fault is in the data, not
the part.

**A repair is promoted only after training confirms it** (the owner's
decision, 9 November 2026). A repaired version is scored and shadowed like
any other, but the gate (§6, step 11) promotes it only once the next
training round, started from the repaired part, has kept the fix and passes
the gate itself; what is promoted is that trained version.

**Whether it earns its place.** Each round records the faults repaired,
the repairs that passed the gate, those that survived the next training
round, the test runs and hours spent, against a training round's. If,
after three rounds, repairs pass the gate less often than retraining
fixes the same faults, repair stops and the design is training alone; if
the written rule stem misses its test (§11), the stem is trained. Nothing
else depends on weight-space programming.

## 6. The iterative process

```
round 0   freeze the teacher T0 (this pipeline) and score it on the gold set;
          write the rule stems from the pipeline's rules (§5, write);
          train the backbones on the teacher's labels: student S_0
round k   1. harvest   labels: the teacher's outputs + settled pages + synthetic
          2. train     student S_k from S_(k-1) (recipe, seed and data recorded)
          3. score     S_k and T on the gold set and the regression set
          4. shadow    run S_k beside the pipeline on the whole corpus
          5. compare   list every disagreement, ranked by risk
          6. settle    rules settle what they can; the rest is flagged
          7. diagnose  sort the settled faults: a gap in the data, or a fault
                       in one place
          8. repair    defects in one place: weight-space programming on the
                       part they sit in (§5, repair) -> S_k'
          9. fix       relabel; fix the teacher where it was wrong; add the
                       repaired pages to the training and regression sets
         10. read      read every programmable part (§5, read); turn each
                       claim into a test; run the statistics and shortcut
                       tests
         11. gate      promote S_k one stage if its scores pass (§7); a
                       repaired S_k' is promoted only once training has
                       confirmed it (§5, keeping a repair)
          until S_k matches T on the gold set two rounds running and
          disagreements fall below 0.5% of fields
```

Repairs are fast (hours) and narrow; training is slow (a day or more) and
broad. A round can end after step 8 with a repaired model and go straight to
step 3 again, without training, when only faults in one place were found;
the repaired model is then measured, not promoted, until a training round
confirms it.

Both sides get better: a disagreement the teacher loses is a pipeline bug
to fix, as every review round has been so far.

### 6.1 The gold set

No person labels pages (the owner's decision), so the gold set has two
parts, planned in `gold/plan.json` (nn/README.md):

- **the synthetic gold set**: synthetic forms made from a seed range of
  their own (by default 1,000,000,000 to 1,000,000,300), across every
  printing with a template, photos and scans, with exact labels and pen
  masks. It measures truth, on synthetic forms.
- **the reference set**: about 300 real pages sampled from the teacher's
  datasets, across templates and years, KIEMS photos, scans and photos,
  published and held. Its labels are the teacher's, so it measures
  agreement with the pipeline, not truth.

Neither is ever used for training (every training reader goes through the
gold set's exclusion), and the plan changes only by adding pages, each
change versioned, so scores stay comparable across rounds.

### 6.2 What a round measures

| Measure | On | Target to pass a stage |
|---|---|---|
| Field recall, by class (signature, ID, phone) | gold set | ≥ the teacher's, and ≥ 0.99 for IDs and phones |
| Teacher-mask recall (the same-results test, §0) | the teacher's published pages | 1.0 after block rounding, on every page |
| Extra blacked area | the same | ≤ 5% more blocks; none on a protected region |
| Collateral | gold set | masks on names, parties, results: no more than the teacher |
| Character slots | gold IDs and phones | exact count on ≥ 98%; each boundary within 4 px |
| Page class and turn | gold set | ≥ 99.5% |
| Pages held | corpus | fewer than the teacher, with every page it publishes passing all the gates |
| Leak rate | a job's random sample (HARNESS.md §8) | bounded below 0.5%, as now |
| Time per page | 4-core CPU | under 2 s for all four models |
| Repeatability | `verify --reinfer` on the same machine | identical outputs |

### 6.3 Settling a disagreement

Kinds, in order of risk:

1. **The student finds PII the teacher left visible** (a box with nothing
   masked under it): a possible leak in today's output. First.
2. **The teacher masks what the student doesn't see**: a student miss.
3. **They differ on a protected region, a stamp or a page's class or
   turn.**
4. **Masks that overlap but differ in extent.**

Rules settle what they can: whether a box overlaps a results region, what
the leak check says, whether a stamp's ring is intact. No person settles
the rest (the owner's decision): it is flagged, listed in the round's
report by kind and page, and shown read-only in the local viewer
(nn/README.md). Nothing goes to a cloud model; the vision review is not a
judge here, since the network is meant to replace it.

The rules, as milestone 3 applies them (`rfpii_nn/disagree.py`): a student
field box at least a fifth inside a region the template protects is not a
field (the protected-region gate would refuse any mask there); one at least
half inside a protected stamp is the stamp's own print (the stamp rule
decides what is hidden across a stamp); a student field box over nothing
blacked is read as the leak check reads a column, on the published page
(dark ink, less the template's print where the alignment puts it, less the
blacked blocks): a number with 5 written characters or more in a row
showing (8 for a phone number), or a signature with more than a stray mark
of ink, is a possible leak and flagged, anything less is settled; a
teacher field with no writing under it on the original is settled for the
student; M1's printing or turn against the template the teacher aligned is
settled for the teacher, as the alignment passed its gate; a stamp the
teacher doesn't protect is settled while no blacked block crosses its ring,
and the IEBC logo in the protected header is settled as the teacher's; a
field both see whose student box, grown by a block, covers every block the
teacher blacked in it differs only in extent, and is settled.

Milestone 4 adds **the comments box's policy** (the owner's decision of 19
December 2026: mask signatures only; comment text stays readable). A
student signature box with writing showing, at least half inside the
student's comments box or the template's comments area, is read twice
(`rfpii_nn/disagree.py`, `nn::second_opinion` and `nn::review` in Rust):

- **the model's reading**: a signature, unless the comments rule reads it
  as the comments' writing: at least half covered by the student's
  `comment_text` boxes (M2's tenth class, learnt from the pen of
  synthetic pages), the best of which scores higher than the signature;
- **the rules' reading**: a signature when the writing showing in the box
  has the shape the pipeline asks of a signature in the comments (DESIGN.md,
  "Comments on a templated form"): a joined stroke at least 1.4 text
  heights wide that isn't a straight line, and fewer than 8 letter-sized
  pieces, at the template's text height on the page. OCR's reading, which
  the pipeline also asks, is not repeated.

Both readings a signature: it is masked, as a signature anywhere else is;
the disagreement is settled for the student (today's output shows a
signature the policy hides, which the round's report lists for the owner),
stage B adds it and the local review keeps it as a find. Neither: the
comments' writing, settled, and left readable. Only one: it stays a
flagged kind-1 disagreement, as before the decision, and stage B and the
local review leave it as it is.

**How flagged disagreements count against a gate** (proposed by milestone
3; `disagree.gate`). A flagged disagreement is one no rule settled, and no
one will, so a gate counts every one against the student, as the error that
would do the most harm at the stage it guards:

- **kind 1, from stage B** (the student's boxes are added as masks): a
  false find, a mask with nothing to hide under it. Flagged kind-1 boxes
  must be under 0.5% of the student's field boxes on the shadow sample, and
  on no page may the blocks stage B would add (the flagged boxes outside
  the comments box and the comments' signatures both readings take for one,
  each box whole, an upper bound) exceed §0's margin of 5% more blacked
  blocks. A kind-1 box the
  results-region or stamp rule settled against the student is never masked
  (stage B drops any box the protected-region gate would refuse) and is
  reported as collateral;
- **kind 3, from stage D** (M1 classifies held pages): a wrong page class,
  turn, stamp or region, under 0.5% of pages;
- **kinds 2 and 4, at stage E** (a miss is a leak): misses. The
  same-results test asks for teacher-mask recall 1.0, so none may be
  flagged; they don't count before E, since B to D can only add;
- **at every stage**, the share of fields with a flagged disagreement of a
  kind the stage counts must be under 0.5%, §6's stopping rule, and no
  higher than the previous round's on the same pages.

Why pessimistic: without reviewers a flag can never be cleared, so counting
it in the student's favour would let an unexamined error through, while
counting it against the student only delays a promotion. A student is
expected to earn its stage by leaving fewer flags, round after round, not
by having its flags read kindly. Why by kind and stage: each stage can only
go wrong in its own way (B to D only add masks, so their risk is masking
too much; E can hide less, so its risk is a miss), and counting a kind
where it can't do harm would block safe stages for nothing. Why 0.5%: it is
§6's stopping rule and the leak rate bounded today (§6.2); a student need
not do better than the teacher is held to. In round 0 the per-page margin
is what binds (§12, milestone 3).

**Kind-1 pages are reported apart from any gate.** Each is a possible leak
in today's published output, found by the student and not settled by a
rule: the round's report lists them for the owner, at every stage including
A, as an incident to look into (HARNESS.md), not a promotion question. A
page found to leak is redacted again with the student's box as a spot mask
(`redact --spot-masks`), as a reviewer's find is, and handled as HARNESS.md
says for a single leak (remediation, and an incident once released).

### 6.4 Training, locally

- A `nn/` folder in the repository: the dataset builder (reads manifests,
  sources and synthetic forms), the four training recipes, ONNX export,
  the gold-set scorer and the read-only viewer.
- A recipe is code plus a config with its seed. A round records the data
  list (file SHA-256s), the recipe's commit and the library versions; the
  same inputs give the same weights where the libraries allow.
- **Hardware.** One local GPU with 16–24 GB trains each model in hours;
  M1 and M4 train on a CPU in a day, M2 and M3 are impractical without a
  GPU at full size. Inference needs only the CPU. Decided: training runs
  on the project's cloud instance, CPU only (4 cores, 15 GB of memory,
  about 5 GB of disk, not kept between sessions), so datasets are kept
  compact (JPEG pages, PNG masks, pages made 1,280 px long where that is
  enough) and M2 and M3 are trained small and at reduced size.
- Each model gets a **model card**: data, scores on the gold set, known
  failures, the round it came from. A registry (`nn/registry.json`) lists
  every version and its stage.

## 7. Promotion: what the network is trusted to do, stage by stage

Each stage is a setting, can be turned off at once, and needs the
targets of §6.2 met on the gold set and a check of its output. With no
reviewers, the owner decided on 19 December 2026 that **planted-leak
tests** replace a person's look at live output for stages B and C
(`rfpii_nn/promote.py`): known leaks are planted locally on held-out real
redacted pages (pages of constituencies no network or reviewer trained on;
a mask the teacher made undone or cut back on a copy, kept as a leak only
where the leak check then reads writing), and **every one must be found**,
by stage B's additions for B and by the local review for C, with at least
199 of them (the 95% lower bound on the recall, 0.05^(1/n) with all n
found, then reaches 0.985, the recall at which HARNESS.md §8's leak-rate
bound still holds: §12, milestone 4); together with §6.2's targets on the
gold set and the flagged-disagreement rule below, on all the shadow's
pages and on those of constituencies the round never trained on. No
person looks. A version is registered at B or C only when this gate
passes, and `rfpii` keeps the setting off unless asked for (and refuses a
version registered below the stage asked). Stages D and E still need a
person's check of live output. A version made by weight-space programming is promoted by the
same gate as a trained one, never on the language model's word: it can
find and repair faults but cannot certify a network (§5). Stage E also
needs every shortcut test (§5) passed, and every flag of the reading
either tested and dismissed or fixed.

| Stage | The network… | Can it hide less than today? |
|---|---|---|
| **A. Shadow** | runs beside the pipeline; its answers are recorded, compared, and used for nothing | no |
| **B. Second opinion** | adds masks where it finds a field the pipeline left visible: the union of both, never less | no: it can only add |
| **C. Local reviewer** | replaces the cloud review in `--vlm-audit` and the job's QA (find, then check, on crops): no model calls, no transfers abroad | no: the review only adds masks; the job's leak-rate sample stays |
| **D. Held pages** | classifies held pages (M1) and locates their fields (M2), locally; such pages publish only through every gate and are always reviewed | no: they were held |
| **E. Primary reader** | M1 picks the form, M2 places the fields, M3 gives the ink, M4 the characters; templates and OCR become checks against it | yes: from here a student miss is a leak, so this stage needs the strictest gate (teacher-mask recall 1.0 over at least 5,000 pages, and a full round of live sampling) |

Each gate also counts the round's flagged disagreements against the
student, as §6.3 sets out (milestone 3's rule): from B, flagged kind-1
boxes as false finds (under 0.5% of the student's field boxes, and within
§0's 5% margin on every page); from D, flagged page classes, turns, stamps
and regions (under 0.5% of pages); at E, every flagged miss (kinds 2 and 4),
of which there may be none; and at every stage, flagged disagreements of
the kinds it counts under 0.5% of fields and no more than the round
before.

Stages B to D are safe by construction: they can only hide more, or touch
pages that were held anyway. Stage C alone removes the transfers abroad
from ordinary jobs, and D removes them from held pages. Stage E is where
templates stop being needed for new printings.

## 8. What it would change in the product

- **Jobs** (HARNESS.md): a job with stage C needs no model host; model
  calls and their transfers disappear from the journal and the report.
- **The API** (API.md): the same endpoints; the price is set by the owner
  and doesn't change. The operator's cost per form falls (no tokens; about
  1–2 s more CPU per page, against 8–15 s less where OCR is no longer run).
- **verify**: unchanged for published forms (recorded outputs);
  `--reinfer` added.

## 9. Risks

- **Too few real labels of the hard cases.** Pen under a stamp and new
  printings are rare in 215 forms. Synthetic data, the 2013 and 2017
  corpora and portal downloads (once the DPIA covers them) are the answer;
  the gold set says whether it worked.
- **The student learns the teacher's mistakes.** That is why the gold set
  measures truth on synthetic forms with exact labels, not only agreement
  with the teacher (§6.1), and why kind-1 disagreements go first (§6.3).
- **Shift between years, counties and devices.** Splits by constituency,
  a gold set across years, and a pilot (HARNESS.md) before each new set.
- **A confident miss.** Networks fail without warning. Until stage E, a
  miss can't hide less than today; at stage E, the gates, the leak check
  and the job's random sample stay in force.
- **Floating point across machines.** Handled by recording outputs (§4).
- **Weight-space programming is a week old.** One unreviewed report, one
  preprint and one blog test; nothing yet on convolutional networks; the
  0.8B result fixed a defect (reasoning loops) and added no ability; the
  clinical audits raised false alarms and missed hidden triggers; and the
  local model was slower and weaker than the frontier ones (3 of 4, an hour
  each). So it works on small parts and defects, every edit passes the full
  gate, its readings are tested before they count, and the design works
  without it (§5).
- **A repair that fits its pages and breaks others.** The regression set
  and the whole gold set are scored for every repair, not only the pages it
  was made for.

## 10. Personal data in training

- Training data is personal data (names, IDs, phones, signatures of
  officers and agents), processed for a new purpose: training. The DPIA
  annex (`rfpii dpia-annex`) gains a section for it; the controller record
  names the purpose.
- It stays on the local machine: an encrypted disk, access for named
  people, and a retention schedule (`rfpii retain`) for the label store.
- **Weights may leave the machine** (the owner's decision, 9 November
  2026), those trained on real forms included: they can be stored and
  shared elsewhere. Detectors and segmenters don't reproduce their inputs
  the way generative models can, but this is not proven for every input,
  so the DPIA annex records the decision and its reasoning, and each model
  card says whether real forms were in its training data.
- M4 never reads characters (§2), and no model outputs text.
- The language model that reads and writes weights runs on this machine
  (§5); no cloud model reads or writes them. A probe shows it statistics
  of activations on chosen pages (quantiles and counts, each over at least
  256 pixels, at most 50,000 numbers a session), never an image, nor a
  pixel's value or position: it never sees a page, and no number of probes
  puts one back together. Its code runs in a sandbox, as a user who can't
  read the pages' folders (they are owner-only), with no network; without
  that isolation no session starts.
- An erasure request reaches the training set too: the form's labels are
  removed from the label store, and the next round trains without them.

## 11. Milestones

1. **Data:** the dataset builder from manifests, the synthetic generator
   extended (also to redacted pages that say what still shows, for the
   local reviewer), the gold set planned (synthetic and reference), and a
   read-only viewer of labelled pages.
2. **Weight-space tools and the first test of them:** the weight printer,
   probe, try and diff tools, the local language model, and M3's rule stem
   written from the pipeline's rules (§5, write). The test: over the
   training pages, is each of the written stem's masks close enough to the
   pipeline's, by IoU (pixels both mark / pixels either marks), at least
   0.95 for dark ink and for rules and 0.5 for stamp ink? If not, the stem
   is trained instead, and repair is tried later on smaller parts first.
   Why IoU and these thresholds: agreement (the share of pixels where the
   two agree) says nothing where ink is rare, and stamp ink is half a per
   cent of the pixels, so a mask with nothing in it agrees on 99.5% of
   them. Dark ink and rules are rules a convolution can follow almost
   exactly (written by hand from the source, 0.99 on every group of pages),
   so 0.95 leaves room for padding and rounding and none for a mask a pixel
   off. Stamp ink rests on a 31x31 median, which no convolution computes:
   with exact Lab and a mean in its place this architecture reaches 0.59 on
   the training pages, so its threshold is below that, at 0.5, the usual
   bar for "the same region" (half of the union shared). A mask the pages
   give nothing to find (no ink of that kind) can't pass.
3. **M1 and M2, stage A:** shadow runs on the corpus, the first
   disagreement report.
4. **Rounds to stage B and C:** the local reviewer replaces the cloud
   review, with repair measured each round (§5).
5. **M3 and M4, stage D:** held pages read locally.
6. **Stage E:** primary reader, templates as checks.

Each milestone ends with its round's scores on the gold set, written up
in this document as DESIGN.md does for the pipeline.

## 12. Where it stands

### Milestone 1: the data

Built (9 November 2026), as nn/README.md describes:

- **`rfpii dataset synth`** (`rust/src/dataset/`): synthetic forms on the
  four printings with a template (Form 34A; the Form 34B blocks of layouts
  A, B and C), drawn on the templates' reference images, with exact boxes,
  character slots and ink masks (print, pen, stamp ink drawn on separate
  layers), photographed or scanned, some turned, folded, blurred; and
  negatives (results pages, unfilled forms, blank pages, pages that are
  not forms). A seed gives the same files, byte for byte.
- **`synth --redacted`**: the same pages redacted by the pipeline itself,
  some masks then undone or cut back on purpose, every field labelled with
  what it still shows (`masked_ok`, `leak_signature`, `leak_number`): the
  training data for stage C, the local reviewer.
- **`rfpii dataset build`**: the teacher's labels from published manifests
  and their originals, and the held pages as an unlabelled pool;
  **`check`**, **`stats`**, **`compare`**.
- **`nn/`**: the dataset reader, the gold set's plan (synthetic gold set and
  reference set, §6.1) with the exclusion every training reader goes
  through, and a read-only viewer on 127.0.0.1.

**How good the teacher's labels are, where the truth is known.** 100
synthetic pages of each kind (about 25 per printing), redacted with
`rfpii redact`, labelled with `rfpii dataset build` and compared with the
truth they were drawn with (`rfpii dataset compare`), over all four
printings, layout C included. Light scans ("clean"), and photos and scans
as they come ("mixed": 41 photos, 12 pages turned). "Found" is recall at
the IoU given; "mean best IoU" averages, over the true boxes, the best
overlap any teacher box of the class has with each:

| | clean | mixed |
|---|---|---|
| pages published by the pipeline | 92 of 100 | 90 of 100 |
| agents table, comments, declaration: mean IoU | 0.99 | 0.99 |
| results regions: found; median best IoU | 0.70; 0.98 | 0.73; 0.99 |
| ID numbers: found at IoU 0.5 / 0.3; mean best IoU | 0.71 / 0.80; 0.57 | 0.69 / 0.83; 0.56 |
| phone numbers | 0.75 / 0.86; 0.58 | 0.72 / 0.82; 0.55 |
| signatures | 0.69 / 0.88; 0.54 | 0.66 / 0.86; 0.54 |
| stamps: found at IoU 0.5; mean best IoU (precision) | 0.88; 0.84 (0.69) | 0.83; 0.77 (0.76) |
| numbers with slots on both: same count; mean boundary error | 90%; 16.5 px | 91%; 17.9 px |

So the teacher places fields where they are, but its boxes are coarse:
they are drawn from whole 8×8 blocks, a signature's from its band (the
middle half, grown back to full height), a partly hidden number's from its
hidden characters, and a cell the masking found empty is the whole cell.
A detector trained on them should be scored at IoU 0.3 for fields, and
character slots should come from synthetic forms (M4), not the teacher.
The teacher's stamps include the IEBC logo in the 34A header and other
rings its search favours (it favours recall, by design); the synthetic
truth labels the stamp printed on the 34A reference, which the stamp
finder also finds. The results regions the truth has and the teacher
doesn't are the typed results tables above a Form 34B block, which no
template protects.

**Two things the measurement found in the pipeline itself.**

- **Layout C's phone column is not masked.** The `form34b_2022_block_c`
  template's `agent_phone` zone (x 1844–2158) lies on the printed
  "Signature" column and its `agent_signatures` zone (2164–2483) on the
  "Date" column; the printed "Tel. Contact" column is 1524–1839, and no
  zone covers it. On synthetic pages written in the printed columns, none
  of 54 phone numbers was found (recall 0.00, both runs), and on redacted
  pages all 18 were published whole; 27 of 63 signatures were only partly
  hidden. The other three templates' zones match their printed columns.
  The one published layout C document (Daadab) leaked nothing: its agents
  table is struck through and empty. **Fixed** (9 November 2026): the two
  zones now lie between the printed rules (phone x 1525–1839, signature
  1844–2159). On 30 synthetic layout C pages redacted with the same seeds,
  phone numbers published whole fell from 37 of 37 to 2 of 37, both cut
  back on purpose by the generator, and agents' signatures left showing
  from 32 of 33 to 8, 3 of them cut back on purpose; the other 5 have
  64–74% of their middle hidden, against the 75% the rule asks.
- **Faint numbers can be published whole.** Outside layout C, on 89
  redacted synthetic pages the pipeline's own masks (none cut back) left
  37 of 589 fields showing by the rules of nn/README.md: 6 of 204 IDs (3
  of them with no character hidden at all), 3 of 148 phone numbers and 28
  of 237 signatures (their middle not hidden along enough of them). In the
  teacher comparison, the written numbers the masking read as empty were,
  looked at one by one, mostly thin, light writing, published whole. The leak check rereads with the same ink rule, so a
  stroke too faint for one is too faint for the other (DESIGN.md, "Known
  limits"). How often real pens are that faint is not known; these are the
  misses the local reviewer is for.

**Size and speed** (4 cores): `synth` writes 5.2–5.7 pages a second at full
size or at 1,280 px; a page takes 1.1 MB at full size and 212 kB at
1,280 px (10,000 pages: about 2.1 GB). `synth --redacted` runs the pipeline
on every page: 0.27 pages a second, and the pipeline holds about one page
in ten. `build` labels 5.6 pages a second, the rules' ink mask included;
`rfpii redact` itself ran at 0.34 pages a second.

**What remains for milestone 1**: the teacher datasets and the reference
set, from the real corpus. It is on this machine (this section said
otherwise until milestone 2), outside the repository: the 2013 originals
and their latest published run with its manifests, the 2022 Forms 34B as
published with their originals, a run of 2022 Forms 34A, and the forms
downloaded from the owner's Dropbox archive (the Forms 34A of 2022, a zip
per county) and the IEBC portal, each file in the provenance file beside
them (§3). Run `rfpii dataset build` over each published run, then
`gold.py plan` and `make-synthetic` (nn/README.md). No person labels the gold set (§6.1).
Layout C pages published before the template's fix (above) are relabelled
by running them again. (Milestone 3 built the teacher datasets and the
reference set from the Forms 34A of 2022; the 2013 originals and the 2022
Forms 34B had been lost with a container reset by then.)

### Milestone 2: the weight-space tools and the rule stem

Built (9 November 2026), as nn/README.md describes:

- **The local language model**: Qwen3.5-4B (Qwen, February 2026), the
  newest Qwen of about 4 B parameters (Qwen 3.6 and 3.8 come at 27 B and
  up, which 15 GB can't hold), quantised to Q4_K_M as GGUF (Unsloth's
  file): 2.74 GB, kept outside the repository and checked against Hugging
  Face's SHA-256. It runs on llama.cpp, through llama-cpp-python 0.3.36
  built for this CPU. On the 4 cores it loads in 6 s, reads a prompt at 86
  tokens a second and writes 6.6 to 7.0 tokens a second with a short
  context (4.9 on average over a session, as the context grows); with a
  65,536-token context it holds 9 GB. Qwen3.5-9B at the same quantisation
  (5.7 GB) did not fit the disk left and would write about half as fast.
  Hugging Face now serves model files from us.aws.cdn.hf.co, which the
  environment did not allow; it was added.
- **The tools** (`nn/rfpii_nn/`): the printer, probe, try (50 a session)
  and diff of §5 (`wsp.py`); the sandbox the model's code runs in
  (`sandbox.py`: a new folder of its own at every start, network and
  process namespaces with no network, the user `nobody` with no new
  privileges, who can't read the pages' folders (owner-only), a clean
  environment, limits on memory, files and time, and an audit hook against
  sockets, processes, native calls, links and files outside its folder;
  without root, `unshare` and `setpriv` no session starts); and the session
  driver (`session.py`), which logs every prompt, reply, cell, tool call
  and score. Probes return statistics (quantiles and counts over many
  pixels), never images, pixel values or positions (§10).
- **The rule stem** (`stem.py`): 684 weights in 20 layers, as §2 has it:
  grey (1x1), the 3x3 Gaussian, the 25x25 mean (1x25 then 25x1), the
  threshold (1x1, sigmoid), the 2x2 opening (two 3x3 layers); the rules'
  openings by a 32 px line each way (1x33 and 33x1, twice each) and their
  union; Lab by a 1x1 layer of 16 units and a 1x1 layer of 3; the paper's
  colour by 31 px each way (depthwise 1x31 and 31x1) in place of the
  median; 16 tests on the difference from the paper (1x1), their
  combination (1x1) and the 2x2 opening. A numpy reference, PyTorch and
  ONNX (opset 17, edge padding): ONNX Runtime gives the reference's masks
  on the pages checked (for the hand-written stem, whose thresholds are
  steep, they differ on 2 of 3.5 million pixels, where a value sits on the
  threshold; the others agree to 3e-5 and on every pixel).
- **The pipeline's masks** (`rfpii dataset ink`): each page at 1,280 px,
  stored as PNG, with the pipeline's own `dark_ink`, `color_ink` and
  `rule_lines` (newly a function of its own, out of `ink_mask`) computed
  on those pixels. A Python replica with OpenCV gives the same masks (IoU
  1.000), so the rules are understood exactly.
- **The pages**: 106, at 1,280 px: 48 synthetic (`rfpii dataset synth`,
  seeds 7000–7047) and 58 real (22 of the 2013 Forms 34, scanned; 10 of
  the 2022 Forms 34B; 26 of the 2022 Forms 34A, KIEMS), from 40
  constituencies; split by constituency (synthetic pages by seed) into 74
  training pages and 32 held out. The real pages are personal data and
  stay outside the repository.

**The test** (§11.2): each mask's IoU with the pipeline's on the training
pages, at least 0.5 for stamp ink and 0.95 for dark ink and rules. IoU of
the ink class, then agreement:

| IoU / agreement | written by the local model | written by hand | trained |
|---|---|---|---|
| *training pages (74)* | | | |
| stamp ink (0.54% of pixels; test 0.5) | 0.005 / 0.54% | **0.58** / 99.70% | 0.00 / 99.46% |
| dark ink (13.8%; test 0.95) | 0.14 / 13.8% | **0.992** / 99.89% | 0.85 / 97.76% |
| rules (7.2%; test 0.95) | 0.07 / 7.2% | **0.989** / 99.92% | 0.81 / 98.43% |
| passes | no | **yes** | no |
| *held-out pages (32)* | | | |
| stamp ink (0.78%) | 0.008 / 0.78% | 0.77 / 99.80% | 0.00 / 99.22% |
| dark ink (14.4%) | 0.14 / 14.4% | 0.991 / 99.87% | 0.84 / 97.45% |
| rules (6.8%) | 0.07 / 6.8% | 0.990 / 99.93% | 0.79 / 98.39% |
| passes | no | **yes** | no |

These were measured on 9 November 2026, when the test was 99% agreement on
every mask (the same three verdicts). The test is now a function of the
IoUs alone, which `nn/stems/scores.json` keeps from that run, so the
verdicts above follow from them exactly; the scores themselves were not
re-run since, because the real pages are not on the machine the test was
changed on (`scores.json` says so). Of the 106 pages, the 48 synthetic ones
can be made again from their seeds; see `nn/stems/scores-synthetic.json`.

Written by hand: from the rules and OpenCV's definitions, every weight
(`stem_hand.py`); the colour layer is fitted to OpenCV's Lab formula on
colours, not pages. Trained: 8,000 steps of Adam on crops of the training
pages, 39 minutes on the 4 cores, from a data-centred initialisation (two
runs from a plain one stalled at the base rate); it never learned stamp
ink, a half of one per cent of pixels, and marks none. By group, held out,
written by hand: dark-ink IoU 0.98 to 0.996 and rules 0.98 to 0.994 in
every group (2013 scans, 2022 Forms 34A and 34B, synthetic); trained: dark
0.71 to 0.89, rules 0.70 to 0.85. The scores are in
`nn/stems/scores.json`.

**What the IoU says.** Agreement of 99% is reached by a stem that marks no
stamp ink at all (the pipeline marks 0.5% of pixels as stamp ink), which is
why the test is IoU (§11.2): the trained stem's stamp-ink mask agrees with
the pipeline's on 99.46% of the pixels and finds none of the ink. For dark
ink (14% of pixels) and rules (7%), written by hand from the rules, the
stem reproduces the pipeline: IoU 0.99, training and held out, every group
of pages. Stamp ink is
different: IoU 0.58 on the training pages and 0.77 held out, by hand, and
the cause is the architecture, not the weights: with exact Lab and a 31x31
mean in place of the median, the IoU is 0.59 on the training pages
(measured with OpenCV); the median keeps the paper's colour inside a
stamp's dense ink, where a mean takes on the ink's. A coarse median (7x7
over the page at a quarter size) reaches 0.86, but a median is not a
convolution. By group, stamp IoU is 0.88 to 0.92 on the 2013 scans (strong
colour), 0.30 to 0.49 on synthetic pages and the 2022 Forms 34B; the 2022
Forms 34A are grey scans with no colour ink at all (the pipeline's own
stamp-ink mask is empty there), so they say nothing about it. For M3 the
stamp channel is a hint to the U-Net, which sees the image too, not a copy
of the rule.

**The session.** Two sessions ran, each with the 74 training pages, a
budget of 50 test runs and a blank stem (every weight 0) to write. In the
first, the model's thinking restated the architecture, and its three
replies were the same 60-line cell, which re-created `W` from nothing each
time; it was stopped after 20 minutes. The driver then gained what agent
loops usually need with a small model: after each cell, the layers of `W`
still all zero; a cell that repeats the last one is not run again; a
400-token thinking budget; the complete lines of a reply cut off at its
token limit are run. The second session ran **4 h 12 min: 126 turns, 39 of
the 50 test runs, no probe**. It wrote the layers in order, a few a reply.
Five of the 20 came out as a person writes them: grey, the 25x25 mean's
two passes and the paper's two passes. The rest did not: the Gaussian sums
to 1.5, the threshold has a gain of 0.001 a grey level, and every erosion
and dilation is a kernel of positive weights with no bias, so each output
is above 0.5 on every pixel. Its first test run, at turn 22, showed
exactly that (each output's agreement equal to the pipeline's ink share);
it never probed, and spent 38 more runs adjusting the colour layers behind
outputs that could not change, every one scoring the same, before
submitting ("no further optimization possible without more test runs") as
its time ran out. A sixth of its cells failed on shapes or indices; seven
times `W` was refused as not a stem; seven cells repeated the last and
weren't run. It wrote 60,772 tokens at 4.9 a second on average (6.7 at the
start, less as the context grew to 52,000 tokens; it was renewed twice).
At that pace a session that used all 50 runs would take about 5 h 30 min.
Every prompt, reply, cell and score is in the session's log, outside the
repository with the pages; `nn/stems/session.json` keeps its summary.

**Which way it went.** The written stem misses the test by far, so, as
§11.2 says, **the stem is trained**. But the trained stem misses the test
too (IoU 0.85 for dark ink, 0.81 for rules, no stamp ink at all), while the stem
written by hand from the same source passes it, training pages and held
out, with IoU 0.99 on dark ink and rules. So the test is passable and the
rules can be written into these weights; what failed is the writer (the
reports in §5 used frontier models, and the one local model there, of 27
B, did less well than they did), and 40 minutes of training on this CPU is
not enough to rediscover thresholds the source states. Proposed, for the
owner to decide: M3's stem starts from the hand-written weights (written
from the source alone, no page or trained weight shown to anyone) and is
trained with the U-Net from there, as §0 has the programmable parts start
from the pipeline's rules.

**What it means for repair (milestone 4).** Repair asks more of the model
than writing did (read weights, find the fault, change few), and this
model could not keep a plan of five layers, misread its own arrays, and
drew no conclusion from 39 identical scores. So, for milestone 4: measure
repair first on faults planted in the hand-written stem (a threshold
moved, an input silenced, a kernel shifted), whose answers are known,
before real ones; use a stronger local model where the machine allows it
(here the next step is Qwen3.5-9B at 5.7 GB, if the disk has room; the 27
B reference needs a 24 GB GPU or about 20 GB of memory); keep the driver's
status line and repeat guard, which turned a copying loop into steady
work; tell the model, after two test runs with the same score, what its
outputs mark (the share above 0.5), since it never asked; and stop a
session after several unchanged runs rather than at its budget. The test
runs were never what ran out: turns did. §5's tally of whether it earns
its place starts at nought for one.

**Two things found in the pipeline.**

- **The ink masks sit a pixel off the ink.** OpenCV opens with an even
  kernel by eroding and dilating with the same anchor, so the result moves
  a pixel down and to the right: `dark_ink`'s and `color_ink`'s 2x2
  openings put each mask one pixel lower and to the right of the ink it
  marks (checked: a square at rows 2–4, columns 3–8 comes out at rows 3–5,
  columns 4–9), `ink_mask`'s 2x2 opening does the same, and an opening by
  an even line (`rule_lines`, `own_rule`'s 150 px) moves it a pixel along
  the line. At 8x8 blocks this rarely matters, and the leak check rereads
  with the same rule; the stamp finder's rings are fitted on these maps,
  off by a pixel at their working scale. Opening with an odd kernel, or
  dilating with the kernel reflected, would centre them, but every
  manifest's masks would change, so it is left for the owner to decide.
- **Stamp ink on the 2022 Forms 34A is never found by colour**: the KIEMS
  scans are grey (the largest colour difference on any of the 26 pages is
  5 levels), so `color_ink` finds nothing and the stamp finder works from
  dark ink alone there. Not a bug, but the stamp search's colour cue is
  absent for these forms (KIEMS scans, from the Dropbox archive and the
  portal alike).

**Fixed after the review of 9 November** (each with a test in `nn/tests/`
that failed before the fix):

- *The sandbox did not confine the model's code.* A cell could add `/` to
  the audit hook's allow-list through a tool's `__globals__` and read the
  corpus, which every user could read; and a cell could plant a link at
  `start.npz` and exit, so that the root parent wrote through it and gave
  the target to `nobody`. Now everything the hook decides by is bound
  inside it, out of the cell's reach, and the ways to reach it (the
  collector's object lists, frames, tracing, signal handlers, other
  interpreters, new hooks) are refused; the parent never writes into a
  folder the kernel's user has had (each start gets a new folder, written
  before it is handed over), reads the kernel's files by descriptor without
  following links, and checks every line the kernel writes (a forged or
  broken line restarts the kernel instead of being believed or crashing
  the session). The pages' folders are owner-only (`rfpii dataset ink`,
  `build` and `synth` make them so; a session refuses an ink set of
  personal data that other users can read; nn/README.md has `chmod 700`
  for the data root), so `nobody` can't read them even past the hook. The
  hook stays a second layer: numpy can rewrite the process's own memory.
- *Without root, the sandbox ran with no isolation.* It now refuses to
  start, unless `--unsafe-no-isolation` (`unsafe_no_isolation=True`) is
  given, for tests and development, and the log records it.
- *Probe samples carried positions.* Their seed was the probe's number, so
  with a stem that marks every pixel, 400 probes of 256 samples placed
  about 820,000 pixel values on a page (a test put 6,990 of a small page's
  12,288 back in place). Probes now return statistics only (quantiles and
  counts, each over at least 256 pixels), and at most 50,000 numbers a
  session (under 2% of one page's values at 1,280 px).
- *The test measured little*: it was 99% agreement; it is now IoU per
  output (§11.2).

Not done: a mount namespace, seccomp and limits on processes and CPU for
the kernel; the scores re-run on the real pages under the new test (the
verdicts follow from the IoUs kept, above).

### Milestone 3: M1 and M2 in the pipeline's shadow (stage A, round 0)

Built (18 December 2026), as nn/README.md describes ("Milestone 3"):

- **The corpus sample** (`rfpii_nn.corpus`): a sample stratified by county
  and constituency from the zips' member names alone (a KIEMS file name
  carries the polling station's code), and its extraction, which treats
  the zips as untrusted (every member name checked; owner-only files,
  opened without following links).
- **M1 and M2 at reduced size** (`models.py`, `pre.py`, `cache.py`,
  `train.py`, `recipes/`), trained on the CPU from the teacher's labels
  and synthetic pages, exported to ONNX and checked against PyTorch; a
  run records its recipe, seed, commit, library versions and data list,
  and a checkpoint every 10 minutes lets it go on after a restart to the
  same weights.
- **The registry and the model cards** (`nn/registry.json`, `nn/cards/`):
  each version, its stage, its ONNX file's SHA-256 and where it is kept;
  the weights are not in the repository.
- **The shadow** (`shadow.py`): M1 and M2 with ONNX Runtime beside the
  teacher, in Python. The Rust loader (`rust/src/nn.rs`) was not built:
  stage A asks nothing of `rfpii` itself, and the loader belongs with
  stage B, where its pre-processing must match `pre.py` byte for byte (a
  golden-vector test, §4).
- **The disagreement report** (`disagree.py`): every disagreement on the
  teacher's published pages by the kinds of §6.3, settled by the rules
  where they can (§6.3 lists them) and flagged otherwise, ranked kind 1
  first; and the gate rule it proposes (§6.3, §7). The viewer shows a
  report's flags (`view --report`).
- **The gold-set scores** (`score.py`) of §6.2 that apply to M1 and M2,
  for the student and for the teacher.
- **Resuming after a restart** (`resume.py`): the machine restarted during
  the teacher's first run; every document already written was checked
  whole (manifest, PDF, ledger) and the run went on with `redact
  --resume`.

**The data.** The 2013 originals and the 2022 Forms 34B this document
counted on (§3; milestone 1's "what remains") were lost with a container
reset before this milestone, so the teacher datasets and the reference set
come from the Forms 34A of 2022 alone: the owner's Dropbox archive, 48
county zips holding 46,172 KIEMS PDFs (49 county codes by station code,
292 constituencies, 46,147 polling stations). Two disjoint samples, one
page per station:

| | pages | per county | used for |
|---|---|---|---|
| A | 3,000 | at least 20 (median 57, at most 182), all 292 constituencies | the teacher dataset, the reference set, training, the shadow |
| B | 4,000 | the rest in proportion (7 to 267; the smallest county had 27 stations), all 292 constituencies | the shadow only: larger than the training sample, as §11.3 asks |

Why these sizes: the teacher T0 (`rfpii redact` at a1fd574, the binary
copied aside and checked by its SHA-256, without cloud review or
`--orient`) reads half a page a second on the 4 cores, so 7,000 pages took
about 4 hours of the budget; 3,000 give about 1,900 labelled real pages to
train on, which a small M1 and M2 can use in an hour and a half on the
CPU; and 4,000 more pages the student never saw make the shadow sample
larger than the training sample (7,000 pages against 3,000), with every
constituency in both. T0 held 529 of A
(17.6%) and 667 of B (16.7%). The datasets are compact: real pages as the
KIEMS JPEG they came in (1,654 x 2,340), the training cache at 1,280 px;
all of it, with the runs, 6.6 GB outside the repository, owner-only. The
extracted PDFs were deleted once labelled; the zips stay.

The gold set (plan version 1): 300 reference pages drawn from A by stratum
(247 the teacher published, 53 it held; the teacher's labels, agreement
only) and 300 synthetic pages (seeds 1,000,000,000 to 1,000,000,299, all
printings, photos and scans as they come), never trained on: every
training reader goes through `gold.Exclusion`.

**The student S_0.** Trained from scratch on 3,468 pages (1,906 real pages
T0 published, from A's training constituencies, less the reference set;
1,562 synthetic pages, seeds 0 to 1,999, all four printings), validated
on 377:

| | M1, page classifier | M2, field detector |
|---|---|---|
| size | 0.59 M parameters, 2.4 MB as ONNX | 1.15 M parameters, 4.6 MB as ONNX |
| input | 384 px square | 768 px on the long side, stood up by M1 |
| training | 1,300 steps, 27.5 minutes | 4,335 steps, 58 minutes |
| ONNX against PyTorch | largest difference 4.8e-6; same answers | 3.2e-4; same boxes |

**Scores on the gold set** (§6.2; fields at IoU 0.3, recall with
precision in brackets; T0's on the 197 synthetic pages it published, S_0's
on the same pages):

| | T0 | S_0 | target |
|---|---|---|---|
| signatures | 0.940 (0.786) | 0.920 (0.908) | ≥ T0 |
| ID numbers | 0.785 (0.728) | 0.963 (0.954) | ≥ T0 and ≥ 0.99 |
| phone numbers | 0.957 (0.796) | 0.957 (0.972) | ≥ T0 and ≥ 0.99 |
| the same on the 46 Form 34A pages T0 published: signature, ID, phone | 0.838, 0.863, 0.919 | 0.912, 0.978, 0.903 | |
| S_0 on all 300 pages, held ones included: signature, ID, phone | | 0.929, 0.965, 0.956 | |
| page class and turn, all 300 pages (a form T0 held counts as wrong) | 0.723 | 0.960 | ≥ 0.995 |
| collateral: names touched by a mask, of 785 on T0's published pages | 2 | 11 | ≤ T0 |
| collateral: results regions touched, of 483 | 0 | 0 | ≤ T0 |
| reference set (247 real pages T0 published), S_0 against T0's labels: signature, ID, phone | (reference) | 0.729, 0.878, 0.858 (precision 0.928, 0.953, 0.941) | |
| reference set: printing and turn as T0 aligned them | (reference) | 247 of 247 | |
| time per page, 4 cores (throughput) | 1.95 s | 0.030 s (one core: 0.119 s a page, median, M1 24 ms and M2 72 ms of it) | < 2 s for all four models |
| repeatability, 500 pages read again | | identical | identical |

On the synthetic gold set S_0 places IDs and phones more tightly and finds
IDs far better than T0 (whose number boxes are its hidden characters, a
block at a time). That set is drawn by the generator that drew 1,562 of
S_0's training pages, from other seeds, so it favours the student; on real
pages S_0 finds about four in five of the teacher's fields. M1's 12 errors
on the gold set are all on Form 34B results pages (12 of the 13 there),
rare among the synthetic training pages; it got every form's turn right.
S_0 meets §6.2's targets for time and repeatability and none of the
others: it stays at A.

**The shadow** ran S_0 on all 7,000 pages of A and B (3.5 minutes) and
`disagree` compared it with T0 on the 5,804 pages T0 published:

| kind (§6.3) | all | settled, by rule | flagged |
|---|---|---|---|
| 1: the student boxes a field the teacher didn't mask | 251 | 19 (no writing by the leak check 14, on a stamp 4, on a results region 1) | 232 (signatures 225, IDs 4, phones 3) |
| 2: the teacher masked a field the student misses | 10,806 | 2,167 (no writing under the teacher's field) | 8,639 (signatures 5,538, IDs 1,554, phones 1,547) |
| 3: stamps, regions, page class and turn | 1,999 | 1,564 (stamp ring intact 1,217, the IEBC logo in the protected header 315, results regions 29, turn by the alignment 3) | 435 (stamps missed 411, stamps extra 22, regions extra 2) |
| 4: extent and class | 5,682 | 1,896 (extent: the student's box covers every teacher block) | 3,786 (extent 2,550, a box over another field's mask 980, class 256) |

S_0 found 66,889 of T0's 82,397 fields (0.81) and the same share on the
pages it trained on, the pages it didn't, and those of the constituencies
held out for validation and test (0.81, 0.81, 0.80): what it misses, it
misses for want of skill, not of data it had seen. Its field boxes hold
84% of the blocks T0 blacked, all of them on 196 pages. M1 named T0's
printing on every published page. On the 1,196 held pages S_0 boxes
16,061 fields (all but 2 pages): what stage D would work from.

**Kind-1 pages.** 227 of the 5,804 published pages carry a kind-1
disagreement, 213 an unsettled one: each a field S_0 boxes over writing
that T0 published unmasked. All are in published output (held pages
publish nothing; S_0's boxes on them are counted apart). On 197 of them it
is in the comments box, where the rules can't tell a signature from
comment writing (the comments stay readable by design); on 16 it is in the
agents table or on the officers' signature lines, on 11 of these over a
cell T0 read as empty: the faint writing milestone 1 found T0 publishing
whole.
S_0's scores on these boxes sit just above its thresholds (median 0.34).
They are listed, by page and station, only in the local report, for the
owner to look at in the viewer.

**The gate, applied.** Under the rule proposed in §6.3, S_0 would pass
neither B nor anything after: its flagged kind-1 boxes are 0.32% of its
field boxes (under 0.5%) and the kinds B counts are 0.28% of fields, but
on 211 pages, nearly all of the 213 with one, they would black more than
§0's 5% more blocks (T0 blacks about 900 blocks a page, and a flagged
box, counted whole, adds 160 on average); D adds flagged stamps and
regions on 7.5% of pages; E counts 12,425 flagged misses and 15% of
fields. The margin is
what binds a student whose finds are mostly the comments box's writing.

**What it means.** The tools for a round now run end to end on the real
corpus with no cloud model and no person in the loop, and the rules settle
three disagreements in ten. A small student trained in an hour and a half
of CPU already agrees with the teacher on the page (the printing on every
published page, the turn on all but 3) and finds most fields, but misses one in five of
the teacher's: round 1 needs more real pages, M2 at a larger size (§2's
1,280 px) or longer training, and synthetic results pages for M1. The
comments box needs a rule or a class of its own, or its kind-1 flags will
keep binding the gate.

**Not done.** The Rust loader (above); the reading of §5 for the model
cards (no promotion was asked); any person's look at the flagged
disagreements, and so whether any of the 16 kind-1 pages outside the
comments box leaks (the owner's, in the viewer); M1 and M2 at full size;
the 2013 and Form 34B data, which would have to be fetched again.

### Milestone 4: rounds to stage B and C, the local reviewer

Built (19 December 2026), as nn/README.md describes ("Milestone 4"):

- **Rounds from the last round's weights** (`train --init`): a network
  grown by a class keeps its old rows; M2 at §2's **1,280 px**; teacher B's
  published pages in training beside A's; 400 synthetic **Form 34B results
  pages** for M1 (where all of S_0's errors were); the disagreement report
  against the round before (`disagree --previous`), and the gate over the
  pages of constituencies the round never trained on as well as over all.
- **The comments box**: the comments' handwriting as a class of M2's own
  (`comment_text`, learnt from the pen of synthetic pages, as real pages
  are labelled without it), and the owner's policy of §6.3: a signature in
  the comments box is masked where the model and the rules (DESIGN.md's
  shape test) both take it for one, the comments' writing stays readable,
  and a box only one of them calls a signature stays a flagged kind 1.
- **The Rust loader** (`rust/src/nn.rs`): M1, M2 and R1 from a model
  folder, through ONNX Runtime as the OCR is. Each ONNX file's SHA-256 must
  be a version of its model in `nn/registry.json`, compiled into the
  binary; any other file is refused, and so is a version registered below
  the stage asked, unless `--nn-unpromoted` says the run only measures it.
  M2's input size, classes and thresholds come from the registry, not from
  the folder. The pre-processing ports `pre.py`; a golden-vector test
  (`rust/tests/nn_golden.rs`) checks every input tensor against Python's
  byte for byte, and, when the weights are present, the models' outputs
  within a stated tolerance (two synthetic pages, committed; the weights
  are not; without them the test says it skipped the outputs).
- **Stage B** (`redact --nn-stage-b`, the job file's
  `networks.second_opinion`; off by default): on each page the pipeline
  publishes, M2's field boxes over writing the pipeline left visible are
  masked too (the union, never less), except where the protected-region
  gate or a stamp says no; in the comments box only a signature both
  readings of §6.3 take for one is added; every block the pipeline
  blacked must still be black, and a page whose added blocks pass §0's 5%
  margin is held for a person. The manifest records each page's decisions
  and finds (`nn`, `nn_found`) and the ledger the models, versions and
  SHA-256s, so `verify --rerun` replays the finds and reproduces the form.
- **Stage C** (`redact --vlm-audit --local-review`,
  `networks.local_review`; off by default): the local review in the cloud
  review's place, in `redact` and in the job's review of risky pages and
  its leak-rate sample, which stays. It finds the fields with M2 on the
  published page at lower thresholds and checks each field's crop with
  **R1**, a 0.25 M-parameter CNN (`rfpii_nn/review.py`); a find becomes a
  spot mask and the page is reviewed again. In the comments box a find is
  kept only where both readings take it for a signature, as stage B does.
  Nothing leaves the machine.
- **R1's data**: crops of redacted synthetic pages (`dataset synth
  --redacted`, labelled by what each field's ink shows) and of real pages
  T0 published, rebuilt from its blacked blocks, with leaks planted on a
  copy, locally: one to three masks per page undone or cut back, kept as a
  leak only where the leak check then reads writing.
- **Repair tools for M2** (`rfpii_nn/m2wsp.py`): milestone 2's printer,
  probe, try and diff over M2's programmable part (the head's last layer,
  biases and thresholds: 340 numbers), a session with the local language
  model, and `apply`, which makes the repaired version S_k' for the next
  round to train from.
- **The registry and cards** for every version (`nn/registry.json`,
  `nn/cards/`), each at the stage the gate gives, and a resumable driver
  (milestone 3's, with a restart's steps in the work folder).

**The data.** Round 1 trained on 6,704 pages: 4,718 real pages T0
published, from the training constituencies of both samples (round 0 used
A's alone), and 1,986 synthetic (round 0's, the 400 results pages, and
redacted pages); 400 pages validated M2 and 686 M1. The gold set, the
reference set and the constituencies held out for validation and test
stayed out of training (`gold.Exclusion`). Stage B and C were run in `rfpii`
itself on the **535 test documents** of both samples (the test
constituencies: no network or reviewer trained on them), extracted for the
runs and deleted after; T0 publishes 436 of them.

**The owner's decisions** (19 December 2026, during the milestone; §13):
planted-leak tests in place of a person's check for B and C (§7,
`rfpii_nn/promote.py`), and, in the comments box, a signature masked only
where the model and the rules both take it for one (§6.3, DESIGN.md). Both
were built into the report, stage B and the local review the same day, and
rounds 0 and 1 measured again under them; the numbers below are under the
policy unless said.

**Round 1, the student S_1.** M1 and M2 from S_0's weights, M2 at 1,280 px
with its tenth class (models: `nn/cards/m1-s1.md`, `m2-s1.md`):

| | M1, page classifier | M2, field detector |
|---|---|---|
| size | 0.59 M parameters, 2.4 MB as ONNX | 1.15 M parameters, 4.6 MB as ONNX |
| input | 384 px square | 1,280 px on the long side (S_0: 768) |
| training, from S_0 | 1,047 steps, 13.5 minutes | 3,600 steps, 118 minutes |
| ONNX against PyTorch | largest difference 9.5e-6; same answers | 1.5e-3 (logits); same boxes |

**Scores on the gold set** (§6.2; fields at IoU 0.3, recall with precision
in brackets, on the 197 synthetic pages T0 published):

| | T0 | S_0 | S_1 | S_2 | target |
|---|---|---|---|---|---|
| signatures | 0.940 (0.786) | 0.920 (0.908) | 0.953 (0.927) | 0.957 (0.940) | ≥ T0 |
| ID numbers | 0.785 (0.728) | 0.963 (0.954) | 0.975 (0.984) | 0.986 (0.971) | ≥ T0 and ≥ 0.99 |
| phone numbers | 0.957 (0.796) | 0.957 (0.972) | 0.977 (0.972) | 0.977 (0.977) | ≥ T0 and ≥ 0.99 |
| the 46 Form 34A pages T0 published: signature, ID, phone | 0.838, 0.863, 0.919 | 0.912, 0.978, 0.903 | 0.947, 0.957, 0.936 | 0.947, 0.971, 0.936 | |
| all 300 pages, held ones included: signature, ID, phone | | 0.929, 0.965, 0.956 | 0.953, 0.974, 0.974 | 0.958, 0.984, 0.978 | |
| page class and turn, all 300 pages | 0.723 | 0.960 (12 wrong) | 0.980 (6 wrong) | 0.980 (M1 of S_1) | ≥ 0.995 |
| collateral: names touched, of 785 | 2 | 11 | 5 | 9 | ≤ T0 |
| collateral: results regions touched, of 483 | 0 | 0 | 0 | 0 | ≤ T0 |
| reference set (247 real pages), against T0: signature, ID, phone | (reference) | 0.729, 0.878, 0.858 | 0.764, 0.879, 0.865 | 0.766, 0.880, 0.863 | |
| time per page, one core, median (M2 of it) | 1.95 s (4 cores) | 0.119 s (72 ms) | 0.247 s (169 ms) | 0.240 s (173 ms) | < 2 s |
| repeatability, 500 pages read again | | identical | identical | identical | identical |

M2 at 1,280 px reads a page in about 170 ms on one core, more than twice
S_0's time at 768 px, and well inside the budget. M1's 6 errors are the
rarest Form 34B results printing (3 of its 4 pages) and 3 Form 34B block
pages; the 400 synthetic results pages halved its errors but not past the
target.

**On the corpus** (the shadow of all 7,000 pages; `disagree` against T0 on
the 5,804 it published, each round against the round before):

| | S_0 | S_1 | S_1' (repaired) | S_2 |
|---|---|---|---|---|
| T0's fields found, of 82,397 | 66,889 (0.812) | 68,032 (0.826) | 68,032 | 68,080 (0.826) |
| T0's blacked blocks inside the student's field boxes | 0.841 | 0.845 | 0.845 | 0.844 |
| kind 1: all / settled / flagged | 251 / 121 / 130 | 273 / 173 / 100 | 273 / 163 / 110 | 230 / 127 / 103 |
| of kind 1, in the comments box: both readings a signature (masked) / only one (flagged) / neither (writing) | 102 / 106 / 0 | 157 / 72 / 1 | 127 / 82 / 21 | 113 / 73 / 1 |
| of kind 1, flagged outside the comments box | 24 | 28 | 28 | 30 |
| kind 2 flagged (student misses) | 8,639 | 8,450 | 8,450 | 8,492 |
| kind 3 flagged (stamps, regions, class, turn) | 435 | 223 | 223 | 314 |
| kind 4 flagged (extent, class) | 3,786 | 3,269 | 3,269 | 3,301 |
| published pages with a flagged kind-1 box | 120 | 89 | 99 | 90 |
| published pages showing a signature the policy masks | 100 | 154 | 125 | 113 |
| pages stage B would take past §0's margin | 117 | 168 | 139 | 134 |
| flagged share of fields, the kinds B and C count | 0.155% | 0.119% | 0.131% | 0.123% |
| the same, on pages of constituencies the round never trained on | 0.159% (3,898 pages) | 0.060% (1,086) | 0.102% (1,086) | 0.108% (1,086) |

S_1 finds more of T0's fields than S_0 on every group of pages, and the
same share on pages it trained on and on the constituencies held out
(0.827 and 0.818; S_2 0.828 and 0.819): what it misses it still misses
for want of skill. Before the policy, S_1 flagged 257 kind-1 boxes (S_0
232), 225 in the comments box; the policy settles most of them, either way.
Every page to which stage B would add a box passes §0's margin of 5% more
blacked blocks: a whole signature is about 160 blocks on a page T0 blacks
about 900 of. For S_2 that is 113 pages where the policy masks a
signature in the comments box and 21 with a flagged box elsewhere.

**The comments box under the policy.** Of milestone 3's 197 pages with a
flagged kind-1 box in the comments box (at least 30% inside the template's
comments area), read again with S_0's own boxes: on 97 the policy now masks
a signature (99 boxes the model and the rules both take for one), on 107 a
flag stays (105 boxes only the model calls a signature, S_0 having no class
for the comments' writing, and 5 boxes reaching less than half into the
comments box, which count as outside it), and 90 are left with nothing
flagged in the comments. S_1 boxes writing in the comments box on 62 of the
197 pages: it masks a signature on 40, keeps a flag on 22, and 175 of the
197 are left with nothing flagged there. Over the whole corpus, S_1's
comments box holds 157 signatures both readings take for one (on 154
published pages: today's output shows them, and the report lists them for
the owner, as kind-1 pages are), 72 boxes only the model calls a signature
(flagged) and one the model reads as the comments' writing (settled):
`comment_text`, learnt from synthetic pen alone, almost never outscores a
signature on real comment writing, so the rules' reading decides.

**The local reviewer R1** (`nn/cards/r1-s1.md`): a 0.25 M-parameter CNN on a
field's 64 x 256 crop, trained in 21 minutes on 38,924 crops (redacted
synthetic pages, and 3,000 real pages T0 published with leaks planted on a
copy), its check threshold chosen on the validation constituencies (at its
floor, 0.05). Measured end to end (M2 finds at 0.15, R1 checks) on the test
constituencies, which neither R1 nor the round trained on:

| on the 413 real test pages (200 with leaks planted, 341 leaks) | R1 S_1, before the policy | R1 S_1 | R1 S_2 |
|---|---|---|---|
| planted leaks found (the local review) | 307 (0.900) | 303 (0.889) | 293 (0.859) |
| signatures / IDs / phones found | 204 of 236 / 79 of 80 / 24 of 25 | 200 / 79 / 24 | 190 / 79 / 24 |
| masks undone / cut back found | 169 of 184 / 138 of 157 | 165 / 138 | 163 / 130 |
| found by the find step alone (M2 at 0.15) | 320 (0.938) | 320 (0.938) | 316 (0.927) |
| planted leaks stage B's additions cover (M2 at its thresholds) | 304 (0.892) | 301 (0.883) | 302 (0.886) |
| finds on the same pages as T0 published them, of the fields checked | 718 of 7,614, on 329 pages | 503, on 272 pages | 317 of 7,443, on 218 pages |
| of those, signatures in the comments box the policy masks | | 133 | 109 |
| synthetic redacted pages: leaks found | 37 of 48 | 37 | 37 |

(R1 S_1 is measured with S_1's M1 and M2, R1 S_2 with S_2's.) The find step
reaches 0.93 to 0.94 of the planted leaks; R1, at the floor of its check
threshold, then drops 13 to 23 of those, nearly all signatures. Training R1 longer halved its false finds and
cost recall. A find on T0's published page is a false find unless T0
missed something: the policy turns 109 to 133 of them into signatures T0
left visible in the comments box, the rest are masks over fields with
nothing to hide (hiding more, never less, but not a reviewer to say a page
is clean). The policy held back 4 planted leaks with R1 S_1 and 2 with R1
S_2: in the comments box, writing the rules don't take for a signature.

**The reviewer's recall and HARNESS.md's bound.** HARNESS.md §8 bounds a
group's leak rate below 0.5% from a random sample (700 pages with no leak,
1,150 with one, 1,550 with two): a group leaking at 0.5% passes at most
4.69% of the time. That assumes every leak in the sample is seen. A
reviewer that finds a leak with probability r sees a group leaking at p as
one leaking at p·r, so the sequence passes a 0.5% group more often:

| reviewer recall r | 1.0 | 0.99 | 0.985 | 0.98 | 0.95 | 0.90 | 0.80 |
|---|---|---|---|---|---|---|---|
| a 0.5% group passes | 4.69% | 4.89% | 4.99% | 5.10% | 5.76% | 7.08% | 10.7% |

The bound (at most 5%) holds while r ≥ 0.985 (exactly, r ≥ 0.9846).
Recall can only be estimated: with n planted leaks all found, the 95%
lower bound on r is 0.05^(1/n), which reaches 0.985 at n = 199. Hence the
gate's planted-leak test (§7): every one of at least 199 leaks planted on
held-out real pages found. A reviewer measured at a lower bound r_L under
0.985 could still take the sample's review if the samples grew by 1/r_L,
which keeps the same pass rate, since only p·r matters: 700, 1,150 and
1,550 pages become 737, 1,211 and 1,632 at 0.95; 778, 1,278 and 1,723 at
0.90; 875, 1,438 and 1,938 at 0.80 (an option for the owner, not built).
Planted leaks are masks the teacher made, undone or cut back, so they
stand for the leaks the pipeline makes when it misplaces a mask; a leak of
a kind the plants don't make (writing no template knows of) is not covered,
and the rule assumes the sample's leaks are like the planted ones.

**In `rfpii` itself** (the Rust loader, stage B and the local review, on
the 535 test documents: T0 alone publishes 436 and holds 99; 4 workers).
Round 1's runs used the binary built before the owner's decisions, whose
stage B and review took any signature box M2 didn't read as the comments'
writing; round 2's ran with the policy:

| | S_1, stage B | S_1, B and the local review | S_2, B and the local review (the policy) |
|---|---|---|---|
| documents published / held | 408 / 127 | 397 / 138 | 416 / 119 |
| held by stage B's margin / by the local review (unresolved after 3 rounds) | 28 / – | 28 / 10 | 18 / 1 |
| stage B: M2's field boxes on published pages / masks added (pages) | 5,602 / 29 (28) | 5,602 / 29 (28) | 5,595 / 19 (18): 13 signatures in the comments box both readings take, 6 elsewhere; 4 one-reading boxes left |
| blocks stage B added, against T0's on those pages | 5,261 against 24,283 | 5,261 against 24,154 | 3,617 against 16,148 |
| local review: page reviews / finds kept / pages with a find in the first round | | 881 / 933 / 347 of 436 | 690 / 387 / 225 of 436 |
| R1's finds in the comments box: kept (both readings) / held back (one reading) | | (no policy) | 115 / 272 |
| time a page, median: stage B / the local review | 184 ms / | 231 ms / 242 ms | 229 ms / 285 ms |
| time a document, the whole run (T0 alone: 1.54 s) | 1.66 s | 3.26 s | 2.71 s |
| `verify --rerun`, 40 documents with the review's finds | | 40 of 40 reproduced | 40 of 40 reproduced |

Stage B in `rfpii` does what the shadow said it would: it adds a few
whole boxes, every page it adds to passes §0's margin and is held (no
page published with stage B's addition), and every block the pipeline
blacked stays black. The local review in the cloud review's place costs
about a quarter of a second a page; with stage B the run takes 1.2 to 1.6 s
a document more than T0 alone, with nothing sent anywhere. It adds spot
masks on about half the pages in its first round (225 of 436 with S_2, 347
with S_1 before the policy), which the runs keep (hiding more, never less;
mostly over fields with nothing to hide, as on the planted-leak pages),
and `verify --rerun` reproduces every output it touched from the
manifest's record.

**The repair** (§5; `rfpii_nn/m2wsp.py`, `nn/cards/m2-s1-repaired.md`). The
fault: S_1's 97 flagged kind-1 signature boxes under the policy (72 in the
comments box that only the model calls a signature, 25 elsewhere), on 88
pages. `prepare` computed the head's features once on those pages and on
150 regression pages (2,853 fields S_1 and T0 agree on); the session showed
the local language model the 340 programmable numbers as text, the fault in
words and the features' and class scores' statistics at the fault's boxes
and at agreed signatures, never a page. In 63 minutes it made 22 tries
before its context was full (19,327 tokens, 5.6 a second); 2 passed the
session's test (no agreed field lost, no new field box, some fault boxes
fixed). The one applied changes **one weight**, feature 5's to
`comment_text` (0.060 to 0.25): on the prepared pages 20 of the 97 fault
boxes are now read as the comments' writing.

Measured as any version (S_1', stage A), it does what it was made for and
something it was not tested for: the model now reads 50 more comment boxes
as writing, 20 the rules don't take for signatures either (settled, left
readable) and 30 they do (flagged: only the rules call them signatures).
Its flags rise from 100 to 110 and it fails the rule that a round may not
flag more than the one before; the session's regression set held the
fields both models agree on, not the signatures the policy masks, so it
could not see this. Round 2 trained from S_1' (as the rule asks: a repair
is confirmed or rejected by the next training round), and kept the fix
where it was made but not overall:

| the repair's fault (S_1's 97 flagged signature boxes, on 88 pages) | S_1 | S_1' | S_2 |
|---|---|---|---|
| fault boxes still flagged on those pages | 97 | 77 | 64 |
| fault pages still flagged | 88 | 68 | 56 |
| the same kind of flag over the whole corpus | 97 | 107 | 99 |
| flagged share of fields (kinds B and C count) | 0.119% | 0.131% | 0.123% |

The repair is **not confirmed**: S_2 flags fewer on the fault's pages but
more over the corpus than S_1, and fails the not-worse rule. Without a
round trained from S_1 alone (no time for a third), how much of the fault
pages' gain is the repair's and how much training's can't be told.

**Round 2, the student S_2** (`nn/cards/m2-s2.md`): round 1 failed the gate
(below), so a second round ran. M2 trained from S_1' on round 1's pages,
1,500 steps at a lower rate (51 minutes), M1 kept (its errors are the rare
printings, which more steps on the same pages would not mend), and R1
trained again, longer (14 epochs against 8, `nn/recipes/r1-r2.json`). Its
scores are in the tables above: IDs reach 0.986 on the gold set (from
0.975), signatures 0.957, phones unchanged at 0.977; it touches 9 names
(S_1: 5); on the corpus it finds as many of T0's fields as S_1 and flags a
little more (103 kind-1 boxes, 0.123% of fields against 0.119%), with
fewer signatures for the policy to mask (113 pages against 154).

**The gate for B and C** (§7, as the owner decided; `rfpii_nn/promote.py`),
for each round's version:

| check | S_1 | S_2 | needed |
|---|---|---|---|
| signature recall, gold set | 0.953 pass | 0.957 pass | ≥ T0's 0.940 |
| ID recall | 0.975 fail | 0.986 fail | ≥ 0.99 |
| phone recall | 0.977 fail | 0.977 fail | ≥ 0.99 |
| page class and turn | 0.980 fail | 0.980 fail | ≥ 0.995 |
| names touched / results regions touched | 5 fail / 0 pass | 9 fail / 0 pass | ≤ T0's 2 / 0 |
| time a page, repeatability | 0.25 s, identical: pass | 0.24 s, identical: pass | < 2 s, identical |
| flagged kind-1 boxes, of the student's field boxes | 0.136% pass | 0.140% pass | < 0.5% |
| pages stage B would take past §0's margin | 168 fail | 134 fail | 0 |
| flagged share of fields | 0.119% pass | 0.123% pass | < 0.5% |
| not more than the round before | 0.119% ≤ 0.155% pass | 0.123% > 0.119% fail | ≤ |
| the same rule, untrained constituencies' pages (1,086) | margin 37 pages: fail | margin 22 pages: fail | |
| planted leaks found, stage B | 301 of 341 fail | 302 of 341 fail | all, ≥ 199 |
| planted leaks found, stage C (the local review) | 303 of 341 fail | 293 of 341 fail | all, ≥ 199 |
| **stage B / stage C** | **fail / fail** | **fail / fail** | |

S_1' is not a candidate (a repair waits for training to confirm it) and
would fail the same checks and the not-worse rule. Nothing passed: every
version stays at stage A in the registry, and stage B and the local
review stay off unless asked for, refused without `--nn-unpromoted`. What
passed for the latest round: signature recall, results regions, time and
repeatability on the gold set; flagged kind-1 boxes and flagged fields well
under 0.5%. What didn't: ID and phone recall (0.986 and 0.977 of 0.99),
page class and turn (0.980), names touched (9 of T0's 2), §0's margin
(every page stage B adds to), the not-worse rule, and the planted leaks
(302 and 293 of 341 found, where every one must be). Under the rule as it
stood before the decision, with a person's check no one could make, B and
C failed whatever the scores.

**What it means.** Two rounds, a repair and a local reviewer ran end to
end on the real corpus with no cloud model and no person in the loop. Each
round's student is better than the last on the gold set (signatures 0.920,
0.953, 0.957; IDs 0.963, 0.975, 0.986; phones 0.957, 0.977, 0.977; class
and turn 0.960, 0.980), and on the corpus it finds 0.83 of T0's fields
where S_0 found 0.81, but none has reached the targets that bind it: 0.99
for IDs and phones, 0.995 for class and turn, and no more names touched
than T0's 2. The owner's comments policy settles most of what kept S_0
flagged, either way, and turns the rest into signatures today's output
shows and stage B would mask: 113 to 154 published pages. Each of
those, a whole signature added to a page, passes §0's 5% margin, so the
margin, not the student's error, is what fails B on the corpus; with no
person to look at a held page, a stage B that holds every page it adds to
publishes less and hides nothing more (§13, still open). The local
reviewer's find step reaches 0.93 of planted leaks and R1 keeps 0.86 to
0.89 of them, where the gate asks for every one and HARNESS.md's bound
for 0.985: the gap is signatures, and masks cut back more than undone.
Stage C stays off; the cloud review stays the job's review.

**Not done.** A third round, to confirm or reject the repair, and a round
from S_1 without it to tell the two apart; M1 trained again (it kept S_1's
weights in round 2, its 6 errors being the rarest printings); a check
threshold for R1 that trades false finds for recall below its floor, or
crops of signatures larger than 64 x 256; `verify --rerun` replays the
manifest's recorded finds and doesn't run the networks again, so a
changed model file is caught by the registry's SHA-256, not by the
replay; a person's check for stages D and E (the owner's, §13), and any
look at the flagged pages, by page and station only in the local report;
the 2013 and Form 34B data, which would have to be fetched again.

## 13. Open decisions

Decided by the owner on 9 November 2026:

- **Training hardware:** this cloud instance, CPU only (§6.4).
- **Reviewers:** none. No person labels pages or settles disagreements;
  disagreements are flagged (§6.1, §6.3).
- **Target:** stage C, the local reviewer on published, redacted pages
  (§7).
- **More data:** yes, from the IEBC portal and the owner's Dropbox archive,
  with each file's provenance recorded (§3).
- **Weights:** they may leave the machine, those trained on real forms
  included (§10).
- **The weight-programming model:** it must run locally, for every part
  (§5).
- **Repairs:** a repaired version is not promoted before a training round
  confirms it (§5).

Decided by the owner on 19 December 2026:

- **The check before promotion to B and C:** planted-leak tests in place
  of a person's look at live output: every leak planted locally on
  held-out real redacted pages found (at least 199), with §6.2's targets
  and the flagged-disagreement rule (§7). No person looks.
- **The comments box:** mask signatures only. Comment text stays
  readable; ink the model and the rules both take for a signature inside
  the comments box is masked, as a signature anywhere else is; where only
  one of them calls it a signature, it stays a flagged kind-1
  disagreement (§6.3).

Still open:

- **A person's check for stages D and E** (§7): planted-leak tests cover
  what B and C can do (only add masks); D publishes held pages and E can
  hide less, which a planted test of masks the teacher made doesn't cover.
- **§0's margin at stage B:** every page to which stage B adds a whole
  signature passes the 5% margin and is held for a person, of whom there
  are none (§12, milestone 4).
- **The job's leak-rate sample under a local reviewer short of 0.985
  recall** (§12, milestone 4): wait for a reviewer that finds every
  planted leak, or grow HARNESS.md's samples by 1/r for a measured lower
  bound r, which keeps the same bound (at r = 0.90: 778, 1,278 and 1,723
  pages in place of 700, 1,150 and 1,550). Not built.

## Sources on weight-space programming

Read in full on 9 November 2026; the figures in §5 are from these.

- R. Takehi, J. Teoh, A. Zhang, O. Khattab, *Sparks of Weight-Space
  Programming: LLMs can natively read & write neural network weights*,
  MIT CSAIL, 2 November 2026, https://rikiyat.github.io/blog/weight-space-programming/
  (logs and prompts: GitHub `RikiyaT/lm_understand-logs`).
- H. Nusrat, O. Nusrat, *Weight-space programming for auditing clinical
  decision networks*, arXiv 2611.05341 [physics.med-ph], 3 November 2026,
  https://arxiv.org/abs/2611.05341 (code, networks and every model answer
  in its ancillary files).
- S. Willison, *Qwen 3.8 27B on my laptop can interpret model weights, too*,
  3 November 2026, https://simonwillison.net/2026/Nov/3/qwen-can-interpret-model-weights/
  (which also cites the criticism by Matthew Honnibal and Sean Goedecke).
- Not to be confused with *weight-space learning*, the older field of
  networks that take other networks' weights as input.
