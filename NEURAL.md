# A local neural network, programmed and trained to the same results

How rfpii comes to run on a neural network of its own, on the machine that
does the redaction, and how that network is brought, round by round, to
give the same results the current pipeline gives, then better ones: by
weight-space programming (a local language model reading and writing the
network's weights directly, §5) where it works, and by training where it
doesn't. This is a design; its seven milestones are built and run, to a
field trial of stage E beside the templates on real pages no sample had
drawn (§11, §12 "Where it stands"). No version has passed a gate above
stage A: the networks run in shadow, and the templates remain the
product's reader (§13).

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
- the release gate and the 0.5% leak-rate limit of a job (HARNESS.md §8–9).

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

As built (milestone 5, §12): M3 and M4 run only in stage D, on the pages
the pipeline holds. A page stage D reads records its read in the manifest
(`nn_stage_d.read`: M1's answer, M2's boxes, each number's M4 slots, each
signature's extent, and the hash of each M3 tile, rounded as recorded so
the page is masked from exactly what is recorded); M3's mask is stored
beside the review's files, never published (it shows the writing).
`verify --rerun` masks the page again from the recorded read without
running a network; `verify --reinfer DIR` runs the recorded models again
and reports M1's answer, the boxes matched and their IoU, the slot counts
and boundaries, and the tiles whose hash is the same. Each thread keeps its
sessions of up to three sets of models (stage D's and the review's
alternate page by page).

As built (milestone 6, §12): stage E (`redact --nn-stage-e DIR`, or a job
file's `networks: {primary: true}`) runs M1 to M4 on every page and masks
it from what they read, through stage D's masking and gates; the
templates' pass runs beside it with a seed of its own, and its blocks are
the check (§7). The manifest records both: `nn_stage_e.read` (as stage D's)
and `nn_stage_e.check` (whether the templates read the page, their blocks,
the networks' own blocks before the templates' were added, the flagged
misses by kind, the policy that settled them). `verify --rerun` masks the
page again from the recorded read and runs the templates' pass again from
its seed, so it reproduces both and their union without a network;
`verify --reinfer` is as at D.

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
| Leak rate | a job's review of every page, or its random sample (HARNESS.md §8) | at most 0.5%, as now |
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
  blocks. A whole signature the model and the rules (DESIGN.md's shape
  test, as in the comments box) both take for one is not counted toward
  the margin (the owner's decision of 19 December 2026; stage B in `rfpii`
  and `disagree.py` alike); every other addition is, every block the
  pipeline blacked stays black, and the protected-region and stamp rules
  still apply. A kind-1 box the
  results-region or stamp rule settled against the student is never masked
  (stage B drops any box the protected-region gate would refuse) and is
  reported as collateral;
- **kind 3, from stage D** (M1 classifies held pages): a wrong page class,
  turn, stamp or region, under 0.5% of pages. A stamp counts only where
  the stage would lose it: one neither M2 nor the stage's own stamp finder
  (the rings `held::stage_stamps` finds, as stages D and E run it) places
  (the owner's decision of 19 December 2026; `disagree.py --stage-stamps`,
  `stage_d.py`'s stamps on what the stage publishes). A stamp M2 misses
  and the finder places is still reported, by kind and page, but does not
  count;
- **kinds 2 and 4, at stage E** (a miss is a leak): misses. The
  same-results test asks for teacher-mask recall 1.0, so none may be
  flagged; they don't count before E, since B to D can only add. At E
  they are also found live, on every page the templates read: each block
  the templates black and the networks don't is a flagged miss, kind 2
  where no block of the networks' own touches its region (a field missed),
  kind 4 where one does (a mask cut short), recorded in the manifest
  (`nn_stage_e.check`);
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
version registered below the stage asked). For stages D and E the owner
decided the same day that **degraded-copy tests** replace a person's check
of live output (`rfpii_nn/stage_d.py`, `promote --stage-d`): held-out real
published pages (of constituencies no round trained on) are degraded as
held pages are (turned, photographed in perspective, folded, blurred, made
faint: `rfpii dataset degrade`), the teacher's masks moved through the very
same transform, and read as held pages; every block the teacher blacked
must be black on what the stage publishes, on no page may one be missed,
and no results region may be touched, over at least 600 published pages
for D and 5,000 for E. With them, synthetic held-like pages (`dataset
synth --profile held`) must give field recall 1.0, and leaks planted on the
stage's own output must all be found by the review, at least 199. These
sit beside §6.2's targets and the flagged-disagreement rule; no person
looks, and a version is registered at D (or E) only when this gate passes.
The local reviewer stays off (stage C) until it finds every planted leak;
the cloud review remains the job's review, and HARNESS.md's samples are
not grown to make up for a weaker reviewer (the owner, the same day).

What the degraded-copy tests cover, and what they leave out next to a
person's look: they test, block by block against the teacher, that stage D
finds and hides on a page that looks held everything the templates hid on
the same page when it did not, and that it touches no results region; that
it finds every field on synthetic pages made to look held (whose truth is
exact); and that the review catches a mask of its own undone. They do not
test pages that are held for what they are rather than how they look (a
printing no template knows, a form filled in an unusual way, a page with
no fields where the teacher found none either): a degraded copy of a page
the templates read is still a page the templates could read. The teacher's
own misses are not leaks to them (they score against the teacher, whose
recall on the gold set is 0.79 to 0.96 by field), and no one looks at what
the stage publishes for the harm a box can't name (a name written in the
margin, a signature on the back of a photo). Where a person would judge a
page as a whole, they score blocks and fields.

A version made by weight-space programming is promoted by the
same gate as a trained one, never on the language model's word: it can
find and repair faults but cannot certify a network (§5). Stage E also
needs every shortcut test (§5) passed, and every flag of the reading
either tested and dismissed or fixed.

As built (milestone 6; `promote --stage-e`): E's gate is D's over at least
5,000 degraded pages, scored against the teacher on what stage E publishes
(its networks and the templates' check together), with the stamps under
the owner's rule; synthetic held-like pages at field recall 1.0; at least
199 leaks planted on stage E's own output, all found; §6.2's targets; no
flagged miss of kind 2 or 4 in the round's report; the shortcut tests
(`rfpii_nn.shortcuts`: the QR code, the header, the page border and the
stamps covered on the gold set's synthetic pages, and a county no round
trained on); the reading of the programmable parts (`rfpii_nn.reading`),
every claim tested and dismissed or a fault; and a full round of live
sampling: a job (HARNESS.md §8) with stage E, its risk-ranked pages and
its random leak-rate sample reviewed, the leak rate bounded in every
group. In the lab the job's review is the local reviewer (nothing leaves
the machine); in the product it is the cloud review unless the local
reviewer is at C, so the lab's round tests the networks and the job, not
the cloud reviewer on these pages.

| Stage | The network… | Can it hide less than today? |
|---|---|---|
| **A. Shadow** | runs beside the pipeline; its answers are recorded, compared, and used for nothing | no |
| **B. Second opinion** | adds masks where it finds a field the pipeline left visible: the union of both, never less | no: it can only add |
| **C. Local reviewer** | replaces the cloud review in `--vlm-audit` and the job's QA (find, then check, on crops): no model calls, no transfers abroad | no: the review only adds masks; the job's leak-rate condition stays |
| **D. Held pages** | classifies held pages (M1), locates their fields (M2), gives their ink (M3) and splits their numbers (M4), locally; such pages publish only through every gate and are always reviewed (in a job by the cloud review, unless the local reviewer is at C) | no: they were held |
| **E. Primary reader** | M1 picks the form, M2 places the fields, M3 gives the ink, M4 the characters; templates and OCR become checks against it: a block they black and the networks don't is a flagged miss, masked too (`union`, the default) or the page held (`hold`); a page they can't read is the networks' alone, and always reviewed | yes: from here a student miss is a leak, so this stage needs the strictest gate (teacher-mask recall 1.0 over at least 5,000 degraded pages, the owner's degraded-copy test, a full round of live sampling reviewed by the product's cloud review, and a version trained from scratch without one county, §13). As built, no page publishes with less hidden than the templates would hide where they read it; the risk is on the pages they can't read |

Each gate also counts the round's flagged disagreements against the
student, as §6.3 sets out (milestone 3's rule): from B, flagged kind-1
boxes as false finds (under 0.5% of the student's field boxes, and within
§0's 5% margin on every page, a whole signature the model and the rules
(DESIGN.md's shape test) both take for one not counted: the owner's
decision of 19 December 2026; every other addition counts, and every
block the pipeline blacked stays black); from D, flagged page classes, turns, stamps
and regions (under 0.5% of pages; a stamp only where neither M2 nor the
stage's stamp finder places it, the owner's decision of 19 December 2026); at E, every flagged miss (kinds 2 and 4),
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
  and the job's review and leak-rate condition stay in force.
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
   read-only viewer of labelled pages. *Built (milestone 1).*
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
   give nothing to find (no ink of that kind) can't pass. *Built
   (milestone 2): the stem written by hand from the rules passed for dark
   ink and rules; the language model's stem and the trained one did not.*
3. **M1 and M2, stage A:** shadow runs on the corpus, the first
   disagreement report. *Built (milestone 3); every version at A.*
4. **Rounds to stage B and C:** the local reviewer replaces the cloud
   review, with repair measured each round (§5). *Built (milestone 4);
   neither gate passed.*
5. **M3 and M4, stage D:** held pages read locally. *Built (milestone
   5); the gate not passed.*
6. **Stage E:** primary reader, templates as checks. *Built (milestone
   6); the gate not passed.*
7. **Field trial and write-up:** the networks at the stage their gates
   give, in jobs on new forms under HARNESS.md, with the round's
   measures, and the write-up of what the design reached. As the owner
   defined it on 19 December 2026: stage E run unpromoted, for
   measurement only, beside the templates on a held-out real batch; leaks,
   held forms, speed and cost reported; and a recommendation on whether to
   retire the template path, put to the owner, not made. No training
   round, nothing registered above stage A. *Done (milestone 7; §12, §13).*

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

### Milestone 5: M3, M4 and stage D (held pages read locally)

Built (19 December 2026), as nn/README.md describes ("Milestone 5"):

- **M3, the ink segmenter** (`rfpii_nn/m3.py`, `nn/cards/m3-s3.md`): a
  U-Net of 90,216 parameters behind milestone 2's rule stem, which stays
  fixed (the pipeline's own stamp-ink, dark-ink and rule-line rules); the
  head reads the U-Net's last 8 features with the stem's 3 maps and gives
  paper, print, pen and stamp per pixel. A page is read in 512 px tiles
  overlapping by 64 px, each pixel owned by one tile, so a tile's hash is
  well defined and the same in Python and Rust.
- **M4, the character slots** (`rfpii_nn/m4.py`, `nn/cards/m4-s3.md`): a
  1-D CNN of 7,380 weights over a 48 px strip of one number, which says
  per column whether it is inside a character and whether it is a cut
  between two; the slots and their count follow. It is trained on where
  characters are, never on which: synthetic numbers drawn character by
  character (exact), real ones only where the teacher split a number
  itself (fitted from its hidden blocks), weighted 0.3.
- **Repair tools for M3** (`rfpii_nn/m3wsp.py`): the printer, try and diff
  over M3's head (44 weights and 4 biases), and a session with the local
  language model, as `m2wsp` for M2.
- **M3 and M4 in `rfpii`** (`rust/src/nn.rs`): through the registry route
  as M1, M2 and R1 (a file whose SHA-256 is not a registered version is
  refused); the golden vectors (`rust/tests/nn_golden.rs`) now check M3's
  tiles and M4's strips byte for byte, and, with the weights, their
  outputs.
- **Stage D** (`rust/src/held.rs`; `redact --nn-stage-d DIR`, the job
  file's `held_pages: local`; off by default, refused below D unless
  `--nn-unpromoted`): each page the pipeline holds is read by the networks
  (M1 its printing and turn, M2 its fields, results regions and stamps, M4
  each number's slots, M3 the ink around each field) and masked from what
  they read, under the same rules, seed and gates as a page the templates
  read: a signature filled whole over the pen ink joined to it, a number
  hidden slot by slot as the job's setting says (or whole where M4's count
  is not one the rules know), the stamp rule, no mask on a results region,
  the leak check, the document rules. A page that is not a form, of a
  printing no template knows, or with no field or no results region where
  its printing has them, stays held. Every page stage D publishes is
  reviewed: in `redact` by its review, in a job by the job's review (the
  cloud review, unless the local reviewer is at C). The manifest records
  the read (M1's answer, M2's boxes, M4's slots, M3's tile hashes, the
  models' versions and SHA-256s; the ledger the models); `verify --rerun`
  masks the page again from it without a network, and `verify --reinfer`
  runs the recorded models again and says how close they come (§4).
- **The gate for D** (`rfpii_nn/stage_d.py`, `promote --stage-d`) as the
  owner set it (§7): degraded copies of held-out published pages
  (`rfpii dataset degrade`, the teacher's blacked blocks taken from its
  manifests and moved with the page), synthetic pages made to look held
  (`dataset synth --profile held`), and leaks planted on stage D's own
  output.
- **§0's margin at stage B** with agreed signatures exempt (the owner's
  decision), in stage B (`nn.rs`) and in the disagreement report
  (`disagree.py`), which counts pages over the margin with and without the
  exemption.
- **Round 3** of M2 with 300 synthetic held-like pages in its data
  (`nn/recipes/m2-r3.json`), from S_2 (S_3) and from S_1 (S_3n, the
  repair's control).

**The owner's decisions** (19 December 2026, during the milestone; §13,
§7, §6.3): degraded-copy tests in place of a person's check for stages D
and E; §0's margin at stage B not counting a whole signature both readings
take for one; and the local reviewer kept to all planted leaks found, the
cloud review staying the job's review. Each was built the same day;
nothing was registered above stage A before the answer, and nothing passed
a gate after it.

**M3** (`nn/cards/m3-s3.md`): trained 2,000 steps in 55 minutes on 5,144
tiles, 1,944 of 300 full-size synthetic pages (exact layers) and 3,200 of
real pages the teacher published (the pipeline's ink as truth: its rule
lines and the template's printing as print, the rest of the dark ink as
pen, told apart only roughly, so the loss counts the two there mostly as
"dark ink"; its colour rule as stamp, which on these pages finds no stamp
ink at all, so real tiles taught "no stamp"). Measured on 120 synthetic
gold pages (exact) and 60 real test pages (against the pipeline's masks):

| | M3 | the pipeline's rules | pages |
|---|---|---|---|
| print, IoU (recall, precision) | 0.713 (0.865, 0.803) | | synthetic |
| pen | 0.549 (0.866, 0.600) | | synthetic |
| stamp | 0.368 (0.400, 0.821) | colour ink 0.155 (0.517, 0.181) | synthetic |
| dark ink, print or pen | 0.736 | 0.652 | synthetic |
| faint strokes marked pen (dark) | 0.736 | 0.666 | synthetic |
| pen on a printed rule marked pen (dark) | 0.447 | 0.935 | synthetic |
| pen under a stamp marked pen (dark) | 0.869 | 0.909 | synthetic |
| printed rule pixels marked pen | 0.002 | | synthetic |
| dark ink, IoU | 0.903 | (truth) | real |
| rule lines marked print | 0.964 | (truth) | real |
| writing off the printing marked pen, IoU | 0.144 (0.161, 0.587) | (truth) | real |
| a whole page, one thread (median) | 4.45 s (synthetic 7.50, real 3.61) | | budget 2 s |

M3 separates ink from paper better than the rules (dark ink 0.736 against
0.652 on exact truth, faint strokes 0.736 against 0.666), and tells print
from pen on synthetic pages, but on real pages it calls most handwriting
print: real tiles taught print and pen mostly as "dark ink", the
pipeline's split of them being rough. Pen on a printed rule is its weakest
case (0.447: it stays print), stamps its weakest class. A whole page takes
4.5 s on one thread, over the budget; stage D reads only the tiles around
the fields M2 places (about 7 a page), about 1 s a page with M1, M2 and
M4.

**M3's repair** (`nn/cards/m3-s3-repaired.md`; §5): the weakest case, pen
on a printed rule, given to the local language model with M3's head as
text (never a page). In 7 minutes it made 2 tries: the first (pen's weight
on the stem's rule lines, -0.528 to 0.5) fixed 887 of 20,000 fault pixels
but cost the 40,000 guard pixels more than allowed; the second, -0.528 to
0.1, fixed 580 and broke none. Measured as any version: pen on a rule
0.447 to 0.474, faint strokes 0.736 to 0.740, pen under a stamp 0.869 to
0.884; pen's IoU on whole pages falls by 0.006 (0.549 to 0.543) and
printed rule pixels marked pen rise from 0.0022 to 0.0032, which the guard
pixels did not see. Registered as M3 S_3' at stage A, not promoted: no
training round of M3 has followed to confirm it, and stage D reads with
S_3.

**M4** (`nn/cards/m4-s3.md`): 22,657 strips (8,456 synthetic, 14,201 real
where the teacher split the number itself). A first run of 8,000 steps
gave an exact count on 0.853 of the gold set's numbers; four times longer
(32,000 steps, 17 minutes), 0.913:

| synthetic gold set | numbers | exact count | boundaries within 4 px | mean boundary error |
|---|---|---|---|---|
| ID numbers | 904 | 0.908 | 0.876 | 2.25 px |
| phone numbers | 486 | 0.922 | 0.838 | 2.63 px |
| §6.2's target | | ≥ 0.98 | every boundary | |

On the numbers the teacher split on the same pages (359 IDs, 178 phones)
M4's count is as often exact as the teacher's (0.939 and 0.966, the
teacher 0.939 and 0.961). Its boundaries are closer to the truth: 0.876
and 0.838 of them within 4 px over all the gold set's numbers, where the
teacher, fitting them from 8 px blocks, has 0.567 and 0.433 on the numbers
it split. On the real pages the teacher published it hid 3,574 numbers
whole because it could not split the line; M4 gives a count the rules know
(6 to 9 for an ID, 9 to 11 for a phone) on 136 of them (100 IDs, 36
phones), and on those the characters the rules then choose meet the job's
setting every time, as the teacher's run recorded it and with `full_ids`
and `full_phones`; on 3,123 it finds fewer than 4 slots (joined writing),
and stage D hides those whole, as the pipeline does. 0.2 ms a number.

**Stage D on real held pages** (`rfpii redact --nn-stage-d` with the local
review, 4 workers): the 180 pages the teacher held in the validation and
test constituencies of both samples (no round trained on them), with S_2's
or S_3's M2 (M1 and the local reviewer as in round 2) and this milestone's
M3 and M4. The pipeline itself publishes 2 of them (with S_3's review, 1:
the other is held by the review); stage D reads the other 178. With S_3 it
also read the 1,016 pages the teacher held in the training constituencies
(no round trained on these pages, but on published pages of the same
constituencies): the pipeline publishes 5 and holds 1 by the review, and
stage D reads 1,010.

| | S_2 | S_3 | S_3, training constituencies |
|---|---|---|---|
| read by stage D / published / held | 178 / 169 / 9 | 178 / 171 / 7 | 1,010 / 925 / 85 |
| held: a mask would touch a results region / the review still finds PII after 3 rounds | 7 / 2 | 7 / 0 | 68 / 13 (4 other) |
| fields M2 placed (on the 178 pages) / results regions / stamps | 2,570 / 711 / 403 | 2,585 / 711 / 394 | 13,835 / 4,026 / 2,338 |
| on the published pages: signatures / numbers | 1,085 / 1,349 | 1,116 / 1,374 | 5,626 / 6,836 |
| numbers hidden by M4's slots / whole (a count the rules don't know) | 802 / 547 | 784 / 590 | 4,008 / 2,828 |
| the local review's first round: pages with a find / finds | 110 of 171 / 195 | 96 of 171 / 154 | 481 of 944 / 741 |
| finds kept, all rounds | 223 | 172 | 872 |
| first-round finds on the published pages: a field stage D did not place / over one it masked / touching one | 111 / 57 / 14 | 85 / 56 / 13 | 475 / 172 / 41 |
| of those it did not place: signatures / phones / IDs | 73 / 27 / 11 | 59 / 13 / 13 | 378 / 57 / 40 |
| time a page read by stage D (M1, M2, M4, M3 tiles), median (90th centile) | 1.08 s (1.60) | 0.95 s (1.37) | 1.05 s (1.50) |
| the local review, a page (median) | 0.23 s | 0.21 s | 0.23 s |
| time a document, the whole run | 3.1 s | 2.8 s | 2.7 s |
| `verify --rerun`, 40 documents / `--reinfer`, 20 | 40 reproduced / 20 identical | 40 reproduced / 20 identical | not run |

The templates alone take 2.9 s a document on 24 of these pages (they hold
them): stage D adds little time. `--reinfer` gets M1's answer, every box,
every slot and every M3 tile hash again (S_2: 178 numbers and 146 tiles;
S_3: 176 and 150). Stage D publishes 92% to 96% of the pages the templates
hold, but only because every one is reviewed: the local review finds
something on half of them or more in its first round, most often a field
M2 never placed (signatures above all), and in the lab that review is the
local one, which finds 0.77 to 0.78 of planted leaks (below). In the
product a page stage D publishes goes to the job's review, which is the
cloud review (the local reviewer is not at C).

**§0's margin at stage B, with agreed signatures exempt** (the owner's
decision). S_2's disagreement report again under the exemption (its shadow
unchanged): of the 134 published pages to which stage B would have added
more than 5% more blacked blocks, 14 still go past the margin (1 of the
1,086 pages of untrained constituencies, where there were 22): 123 whole
signatures both readings take for one no longer count, and stage B's other
additions come to 3,444 blocks over the corpus (21,953 with the
signatures). S_3: 10 pages (none untrained), 178 without the exemption,
2,753 blocks. The margin no longer fails B on most pages; it still does on
10 to 14.

**Round 3** (`nn/recipes/m2-r3.json`, `nn/cards/m2-s3.md`): M2 trained on
round 2's pages and 300 synthetic held-like pages (photographed, turned,
folded, blurred, faint: 6,946 pages), 1,500 steps at round 2's rate (52
minutes), M1 and R1 kept (round 2's), from S_2 (S_3) and, as the repair's
control, from S_1 without it (S_3n). The same measures as milestones 3 and
4:

| | S_2 | S_3 | S_3n | needed |
|---|---|---|---|---|
| signature recall (precision), gold set, T0's published pages | 0.957 (0.940) | 0.965 (0.953) | 0.960 (0.942) | ≥ T0's 0.940 |
| ID recall | 0.986 | 0.976 | 0.975 | ≥ 0.99 |
| phone recall | 0.977 | 0.975 | 0.975 | ≥ 0.99 |
| Form 34A pages: signature / ID / phone | 0.947 / 0.971 / 0.936 | 0.952 / 0.957 / 0.936 | 0.952 / 0.957 / 0.936 | |
| names touched / results regions touched | 9 / 0 | 8 / 0 | 9 / 0 | ≤ T0's 2 / 0 |
| reference set (real), against T0: signature / ID / phone | 0.766 / 0.880 / 0.863 | 0.764 / 0.880 / 0.866 | 0.768 / 0.880 / 0.867 | |
| corpus: T0's fields found (untrained constituencies) | 0.826 (0.819) | 0.827 (0.820) | 0.827 (0.819) | |
| T0's blacked blocks in its field boxes | 0.844 | 0.846 | 0.845 | |
| flagged kind 1 / 2 / 3 / 4 | 103 / 8,492 / 314 / 3,301 | 117 / 8,433 / 352 / 3,286 | 111 / 8,464 / 267 / 3,252 | |
| flagged share of fields (B and C's kinds) | 0.123% | 0.140% | 0.132% | < 0.5%, ≤ the round before |
| pages past §0's margin, agreed signatures exempt (without) | 14 (134) | 10 (178) | 12 (158) | 0 |
| time a page, M1 and M2 (median) | 0.24 s | 0.23 s | 0.24 s | < 2 s |

S_3 is S_2 a round on, with pages like stage D's: signatures up (0.957 to
0.965), IDs down (0.986 to 0.976), phones and the corpus about the same,
and more flagged (0.140% of fields against 0.123%), so it fails the
not-worse rule as S_2 did. S_3n, the same round from S_1, lands between
them (signatures 0.960, IDs and phones 0.975, 0.132% of fields flagged, 12
pages past the margin): one round from S_1 does about what two did. S_3n
fails the same checks of B's gate as S_3 (its planted-leak test was not
run), and is not registered: a control, its weights stay with its run
(`/home/user/nn-data/work/m5/s3n`).

**Milestone 4's repair, a round on** (§5, §13): the repair (S_1', round 1)
moved signatures in the comments box that only one reading called a
signature. Flagged such boxes, on the 88 pages of its fault and over the
whole corpus:

| | S_1 | S_1' (repaired) | S_2 (from S_1') | S_3 (from S_2) | S_3n (from S_1, no repair) |
|---|---|---|---|---|---|
| on the fault's 88 pages | 97 | 77 | 64 | 66 | 78 |
| everywhere | 97 | 107 | 99 | 114 | 108 |

The fix held where it was made. S_3n is S_3's round (the same pages, seed
and steps) from S_1; S_2 was trained as many steps at the same rate from
the repaired S_1', on the same pages but the 300 held-like ones. On the
fault's pages the line with the repair leaves 12 to 14 fewer boxes flagged
than the line without it, either way they are compared: S_2 64 and S_3 66
against S_3n's 78. Training alone took S_1's 97 to 78; the repair's share,
which milestone 4 could not tell from training's, is about 14 boxes of the
88 pages, and it lasts a second round. Over the whole corpus it is not
settled: S_2 flags fewer such boxes than S_3n (99 against 108; 0.123% of
fields against 0.132%), but S_2 had no held-like pages, and S_3, a round
further on, flags more (114). The repair is confirmed where it was made,
not as a gain overall, and the line that carries it fails the gate as the
line without it does: confirmed is not promoted (§5).

**The gate for D** (§7; `rfpii_nn/stage_d.py`, `promote --stage-d`), all
three tests run with `--full-ids --full-phones` (the teacher hid digits
chosen at random by its own seed; stage D must cover every one of them)
and the local review, on copies and pages no round trained on: 885
degraded copies of the published pages of the held-out constituencies
(each with one or more of the five looks), 200 synthetic held-like pages
at full size, and leaks planted on what stage D published of both.

| | S_2, the first window | S_2 | S_3 | needed |
|---|---|---|---|---|
| degraded copies: published / read | 709 / 885 | 700 / 885 | 706 / 885 | ≥ 600 |
| held: a mask would touch a results region / other | 167 / 9 | 177 / 8 | 171 / 8 | |
| the teacher's blacked blocks black on what stage D publishes | 0.826 | 0.831 (441,505 of 531,533) | 0.833 (445,289 of 534,280) | 1.0 |
| published pages with none missed | 4 | 5 | 5 | all |
| the teacher's fields: all covered / partly / missed whole | 0.674 / 0.218 / 0.108 | 0.684 / 0.209 / 0.107 | 0.692 / 0.201 / 0.107 | |
| published pages where a results region lost a block | 2 | 2 | 3 | 0 |
| synthetic held-like pages (200): published | 137 | 133 | 137 | |
| fields whose writing no longer shows | 0.896 | 0.906 | 0.917 | 1.0 |
| the same, ink on a stamp the stamp rule keeps clear not counted | 0.916 | 0.925 | 0.931 | |
| M2's boxes at IoU 0.3 (§6.2's recall) on those pages | 0.686 | 0.691 | 0.708 | |
| leaks planted on stage D's output: found by the local review | 705 of 921 | 697 of 911 (0.765) | 708 of 906 (0.781) | all, ≥ 199 |
| found by its find step (M2 at 0.15) | 850 | 825 | 818 | |
| §6.2's targets, the flagged rules (B's, and kind 3 under 0.5% of pages) | fail | fail | fail | pass |
| **stage D** | **fail** | **fail** | **fail** | |

"The first window" is stage D as first run: a signature's ink followed
half the box's height around it. On synthetic pages 61 signatures showed
with stage D's own box over them, their strokes running past it, so the
window became the box's height left and right (half above and below) and a
stroke lifted less than a tenth of the box's height from the ink is joined
to it: field recall 0.896 to 0.906, at the cost of 9 more degraded copies
held (for a results region). What stage D misses on degraded copies, by
look and class: every look loses about as much as any other. Of the copies
stage D published, all but a handful miss a block of the teacher's
whatever their look (S_3: photographed 434 of 437, turned 243 of 245,
folded 363 of 366, blurred 345 of 348, faint 268 of 269; a copy has one
look or more), and the fields it misses whole are signatures above all
(657 of 1,057; IDs 238, phones 162). Of the 88,991 blocks it leaves,
77,635 are away from anything it blacked: fields M2 did not place, not
masks cut short (11,356 are next to its own black). It blacks 1,172,669
blocks, 612,322 of them where the teacher blacked none (signatures grown
over their ink, numbers hidden whole, stamps). Kind 3, the flagged rule D
adds (page classes, turns, stamps and regions under 0.5% of pages), fails
on its own: 5.4% of published pages for S_2 and 6.1% for S_3, every one a
stamp (mostly stamps the rules find and M2 does not: 331 of S_3's 352).

**The gate for B and C, again** (§7; with the margin's exemption):

| check | S_2 | S_3 | needed |
|---|---|---|---|
| signature / ID / phone recall, gold set | 0.957 pass / 0.986 fail / 0.977 fail | 0.965 pass / 0.976 fail / 0.975 fail | ≥ 0.940 / 0.99 / 0.99 |
| page class and turn | 0.980 fail | 0.980 fail | ≥ 0.995 |
| names touched / results regions touched | 9 fail / 0 pass | 8 fail / 0 pass | ≤ 2 / 0 |
| flagged share of fields; not more than the round before | 0.123% pass; > 0.119% fail | 0.140% pass; > 0.123% fail | < 0.5%; ≤ |
| pages past §0's margin, agreed signatures exempt | 14 fail | 10 fail | 0 |
| the same rules, untrained constituencies' pages | margin 1 page: fail | pass | |
| planted leaks found, stage B / stage C | 302 / 293 of 341 fail | 301 / 291 of 341 fail | all, ≥ 199 |
| **stage B / stage C** | **fail / fail** | **fail / fail** | |

With the margin's exemption, B and C fail on the same checks as in
milestone 4, save one: on the pages of untrained constituencies, S_3's
flagged rule passes (no page past the margin). What fails is §6.2's
targets (IDs and phones under 0.99, class and turn 0.980, names touched),
the not-worse rule (each round flags a little more than the last: 0.119%,
0.123%, 0.140% of fields), the margin on 10 pages, and the planted leaks
(stage B finds 301 of 341, the local review 291). Nothing is registered
above stage A; stages B, C and D stay off unless asked for, refused
without `--nn-unpromoted`.

**What it means.** The two new networks do their parts. M4 counts and
places characters as well as the teacher where the teacher could, and
hides nothing on its word: a count the rules don't know means the number
is hidden whole. M3 tells ink from paper better than the rules, and pen
from print on synthetic pages, but not on real ones, where it learnt from
masks whose pen is told from print only roughly. Stage D runs end to end
in `rfpii` with every gate and record of a page the templates read: it
publishes 92% to 96% of the real pages the templates hold,
`verify --rerun` reproduces them from the manifest, and `--reinfer` gets
the same answers again. But it is not trustworthy without its review. On
copies of published pages degraded as held pages are, what it publishes
covers 0.83 of the blocks the teacher blacked on the same pages, about
what M2's boxes cover on clean pages in the shadow (0.84): the degradation
costs little, and M2's recall against the teacher is the gap, signatures
first. On synthetic held-like pages, made harsher than the copies, its
boxes find only 0.69 to 0.71 of the fields at §6.2's IoU (0.96 to 0.98 on
the gold set's clean pages), and stage D's masks, grown over the ink, hide
the writing of 0.91 to 0.92. Training on held-like pages (round 3) moved
these by little (0.831 to 0.833 on the copies, 0.906 to 0.917 on synthetic
held-like pages). The review closes part of the gap (on real held pages it
finds something on half of them or more), and itself finds 0.77 to 0.78 of
the leaks planted on stage D's output. The gate asks for 1.0, 1.0 and
every leak, beside §6.2's targets, which no round has met, and a
flagged-stamp rule that stage D fails more than tenfold: D stays at A, off
unless asked for and refused without `--nn-unpromoted`; held pages stay
held, or go to the cloud review as today. §0's margin with agreed
signatures exempt no longer fails B on most pages (10 to 14 of the
corpus's 5,804), but B and C fail on the gold set's targets, the not-worse
rule and the planted leaks all the same. Milestone 4's repair held a round
and a second on: on its fault's pages the line with it leaves 64 and 66
boxes flagged where the line without it leaves 78: confirmed where it was
made, not as a gain overall.

**Not done.** M3 trained with better pen on real pages (the pipeline's is
rough; the ink under the teacher's signature masks would give pen it can
trust), and a training round of M3 to confirm or reject its repair; M1
trained again (it keeps S_1's weights: class and turn 0.980); a round
aimed at IDs, phones and stamps rather than held-like pages; stage D
measured on a fresh sample of held pages, and stage E's 5,000 degraded
pages; stage D in `rfpii job` beyond its tests, since a job's review of
real pages would be the cloud review, which the lab does not use; any look
at what stage D publishes, which no one makes.

### Milestone 6: stage E (the networks as primary reader) and round 4

Built (19 December 2026), as nn/README.md describes ("Milestone 6"):

- **Stage E** (`rust/src/held.rs`, `process.rs`; `redact --nn-stage-e
  DIR`, the job file's `networks: {primary: true}`; off by default,
  refused below E unless `--nn-unpromoted`): M1, M2, M3 and M4 read every
  page and it is masked from what they read, through stage D's masking
  and gates (§12, milestone 5). The templates and OCR read the page too,
  with a seed of their own, as a check: each 8×8 block they black and the
  networks don't is a flagged miss, kind 2 where no block of the networks'
  own touches its region (a field the networks missed), kind 4 where one
  does (a mask cut short). By default (`--nn-stage-e-misses union`) those
  blocks are masked too, the page going on through every gate, and the
  manifest records them; with `hold` the page is held. The results regions
  the templates protect are protected too, and after the stamp rule every
  block the templates black must still be black or the page is held: no
  page is published with less hidden than the templates would hide where
  they read it. A page the templates can't read (no alignment, a leak
  check failed, a label not found) is decided by the networks alone, as
  at D, and always reviewed: in `redact` by its review, in a job by the
  job's review (the cloud review unless the local reviewer is at C). The
  manifest records the read and the check (`nn_stage_e`: whether the
  templates read the page, their blocks, the networks' own blocks, the
  flagged misses by kind, the policy), the settings and ledger the models
  and the policy; `verify --rerun` reproduces the networks' read, the
  templates' pass and their union, `--reinfer` runs the models again.
- **`verify` without the original** checked every channel of a blacked
  JPEG block; the edit blackens luma and greys only the chroma blocks
  wholly masked, so on colour photos a black block at a mask's edge can
  carry a tint, and every such page failed, and with it the job's crops
  for its review. It now checks luma there (VERIFYING.md). Found running
  stage E in a job; it affected any job with a review of colour pages.
- **The owner's stamp rule** (§13; `disagree.py --stage-stamps`,
  `stage_d.py`, `promote --stamp-rule`): a stamp counts against D or E as
  a flagged kind 3 only where neither M2 nor the stage's own stamp finder
  places it. `rfpii dataset stamps` lists the finder's rings on a
  dataset's pages, so a shadow report can be scored under the rule and an
  earlier one rescored (`--rescore`).
- **The gate for E** (`stage_d.py --pages-needed 5000`, `merge`;
  `promote --stage-e`): D's degraded-copy tests over at least 5,000 pages,
  scored batch by batch and merged (each batch's copies and outputs then
  deleted), with stage E's own measures beside (the networks' recall
  before the templates' blocks are added; flagged misses by kind); no
  flagged miss of kind 2 or 4; the shortcut tests; the weight reading;
  and a round of live sampling (a job, HARNESS.md §8; `rfpii_nn/live.py`
  reads the job's report as counts). Since 22 December 2026 (§13) that
  round counts only if the cloud review made it, and the version must have
  been trained from scratch without one county.
- **Shortcut tests** (`rfpii_nn/shortcuts.py`), every round: the QR code,
  the header, the page border and the stamps covered with paper on the
  gold set's synthetic pages (fields under the cover not counted), the
  drop in field recall and in M1's answers measured; and a county kept
  out of M1's and M2's training (`train.py --hold-out-county`) against the
  held-out constituencies (`disagree.py --held-out-county`).
- **The weight reading** (`rfpii_nn/reading.py`): the programmable parts
  (M1's three heads, M2's `hm_out`, M3's head, M4 whole) printed with
  their statistics for the local language model, which makes claims (an
  output ignores or relies on an input, an outlier, a shortcut); each is
  tested (a shortcut claim by the shortcut tests, an input claim by the
  weights, an outlier by the statistics) and dismissed or kept as a fault.
- **Round 4's data and tools**: M3 trained on from a version (`--init`)
  with real pen it can trust (the ink under the signature masks the
  teacher blacked, labelled sure pen); M4 from S_3; 800 synthetic pages of
  the printings M1 confuses, 600 more held-like pages and 1,500 degraded
  copies of training pages (cached with their moved labels, then
  deleted).

Results (19 and 20 December 2026). Every real page stayed on the instance;
the local language model ran there; outputs, page images and degraded
copies were deleted by exact path once measured, the counts kept.

**Round 4** (`nn/recipes/m1-r4.json`, `m2-r4.json`; `nn/cards/m1-s4.md`,
`m2-s4.md`): M1 from S_1 and M2 from S_3, on round 3's pages and 1,500
degraded copies of training constituencies' published pages (their moved
labels cached, the copies deleted), 600 more synthetic held-like pages and
800 synthetic pages of the printings M1 confused; one county kept out of
both (9,401 training pages, 6,064 real; M1 1,762 steps in 23 minutes, M2
2,400 steps in 80).

| | S_0 | S_2 | S_3 | **S_4** | needed |
|---|---|---|---|---|---|
| signature recall (precision), gold set, T0's published pages | 0.920 | 0.957 (0.940) | 0.965 (0.953) | **0.960** (0.973) | ≥ T0's 0.940 |
| ID recall | 0.963 | 0.986 | 0.976 | **0.979** (0.985) | ≥ 0.99 |
| phone recall | 0.957 | 0.977 | 0.975 | **0.985** (0.949) | ≥ 0.99 |
| Form 34A pages: signature / ID / phone | | 0.947 / 0.971 / 0.936 | 0.952 / 0.957 / 0.936 | 0.939 / 0.957 / 0.952 | |
| page class and turn (M1: S_0, S_1, S_1, **S_4**) | 0.960 | 0.980 | 0.980 | **0.993** (2 wrong of 300) | ≥ 0.995 |
| names touched / results regions touched | 11 / 0 | 9 / 0 | 8 / 0 | **4** / 0 | ≤ T0's 2 / 0 |
| reference set (real), against T0: signature / ID / phone | 0.729 / 0.878 / 0.858 | 0.766 / 0.880 / 0.863 | 0.764 / 0.880 / 0.866 | 0.741 / 0.870 / 0.867 | |
| corpus: T0's fields found | 0.812 | 0.826 | 0.827 | 0.812 | |
| T0's blacked blocks in its field boxes | 0.84 | 0.844 | 0.846 | 0.839 | |
| flagged kind 1 / 2 / 3 / 4 | 232 / 8,639 / 435 / 3,786 | 103 / 8,492 / 314 / 3,301 | 117 / 8,433 / 352 / 3,286 | 57 / 8,698 / 281 / 3,980 | |
| flagged share of fields (B and C's kinds) | | 0.123% | 0.140% | **0.068%** | < 0.5%, ≤ the round before |
| pages past §0's margin, agreed signatures exempt (without) | | 14 (134) | 10 (178) | 10 (92) | 0 |
| time a page, M1 and M2 (median) | | 0.24 s | 0.23 s | 0.24 s | < 2 s |

M1's validation pages (856 at four turns): printing 0.998, turn 0.996,
kind 1.0 (S_1: 0.992, 0.994, 1.0); on the reference set it names T0's
printing and turn on all 247 pages. M2's validation recall: signature
0.815, ID 0.910, phone 0.914 (S_3: 0.810, 0.897, 0.896). The comments box
holds 77 signatures both readings take for one (S_3: 167), 32 only the
model does (88) and none only the rules do (2). Repeatable: 500 pages
read again, the same boxes.

What round 4 bought: M1 a third of the way to the target (2 pages wrong
where S_1 had 6), phones up a point, names touched halved, kind 1 halved;
what it cost: the real pages moved the other way (T0's fields found
0.827 → 0.812, the reference set's signatures 0.764 → 0.741), the
degraded copies pulling M2 toward pages that look held and away from the
clean scans most of the corpus is. No target that failed in round 3
passes in round 4.

**The owner's stamp rule on milestone 5's reports** (`disagree.py
--rescore` with the stage's stamp finder over all 7,000 pages): of the
stamps M2 misses and the report flags, the finder places about half.

| | S_2 | S_3 | S_4 |
|---|---|---|---|
| stamps M2 misses, flagged | 294 | 331 | 250 |
| placed by the stage's stamp finder (kept clear on what D or E publishes) | 148 | 167 | 116 |
| real misses (pages) | 146 (137) | 164 (155) | 134 (125) |
| found as a ring / as text / near a mask: placed by the finder | 146 of 188 / 0 of 83 / 2 of 23 | 165 of 207 / 0 of 99 / 2 of 25 | 115 of 151 / 0 of 79 / 1 of 20 |
| kind 3 share of pages, every stamp counted | 5.41% | 6.07% | 4.84% |
| **kind 3 share of pages, real misses only** (D's limit 0.5%) | **2.86%** | **3.19%** | **2.84%** |

The rule halves the count and D's flagged rule still fails, by six times:
the finder finds rings, and a third of what M2 misses is a stamp the
report found as text (a stamp's words with no ring), none of which the
finder places.

**M3, round 4, and its repair confirmed** (`nn/recipes/m3-r4.json`,
`nn/cards/m3-s4.md`; §5): M3 trained 900 steps (21 minutes) on 8,392
tiles (4,552 synthetic, 3,840 real, of which 1,972 carry the new real
label: the ink under a signature mask the teacher blacked, called pen
where the rules don't call it a printed rule, as sure as a synthetic
pixel), twice: from S_3' (milestone 5's repaired head) and, as the
control, from S_3. The repair is kept only if the round trained from it
still does its fault (pen on a printed rule) at least as well as S_3' did
and as the control, and is no worse than the control on real and
synthetic pen, all within 0.005.

| | S_3 | S_3' (repaired) | S_4n (from S_3) | **S_4** (from S_3') |
|---|---|---|---|---|
| pen on a printed rule marked pen (the fault), synthetic | 0.447 | 0.474 | 0.472 | **0.486** |
| printed rule pixels marked pen | 0.002 | 0.003 | 0.002 | 0.003 |
| pen, IoU, synthetic | 0.549 | 0.543 | 0.554 | 0.550 |
| stamp ink, IoU, synthetic | 0.368 | 0.368 | 0.523 | 0.530 |
| pen under a stamp marked pen, synthetic | 0.869 | 0.884 | 0.765 | 0.770 |
| faint pen marked pen, synthetic | 0.736 | 0.740 | 0.749 | 0.753 |
| **real writing off the printing marked pen, IoU** | **0.144** | 0.146 | 0.233 | **0.235** |
| real pen under the teacher's signature masks, IoU (the pipeline's dark ink there: 0.598) | 0.240 | 0.245 | 0.400 | 0.400 |
| real dark ink, IoU / rule lines marked print | 0.903 / 0.964 | 0.903 / 0.964 | 0.910 / 0.977 | 0.907 / 0.971 |
| a whole page, one thread (median; budget 2 s) | 3.47 s | 3.58 s | 3.51 s | 3.45 s |

The repair is confirmed: a training round on, the version trained from it
still has its fault fixed better than the control (0.486 against 0.472),
and within 0.005 of it everywhere else. S_4 of M3 is the one from S_3'. The real
label did what milestone 5 asked of it: real pen IoU from 0.144 to 0.235,
and under the teacher's signature masks from 0.240 to 0.400; it is still
under the pipeline's dark ink there (0.598), which doesn't tell print from
pen at all, so M3 is now finding pen on real pages, not yet most of it.
Stamp ink improved by half (0.368 → 0.530) at some cost to pen under a
stamp (0.869 → 0.770).

**M4, round 4** (`nn/recipes/m4-r4.json`, `nn/cards/m4-s4.md`): from S_3,
40,000 steps (20 minutes) on 24,313 strips (10,112 synthetic, 400 more
full-size Form 34A pages; 14,201 real, weighted 0.3). Exact count on the
gold set's 1,390 numbers 0.923 (S_3: 0.913; IDs 0.918, phones 0.932),
boundaries within 4 px 0.865 (0.860); on the numbers T0 split itself, M4's
count is exact on 0.953 of the IDs and 0.961 of the phones (T0's: 0.939,
0.961). The target (0.98) is not met; the gain is a point a round. On the
numbers the teacher hid whole, M4 gives a count the rules can mask by on
107 IDs and 36 phones, and on those the rules' choice meets the job's
setting every time (143 of 143).

**M2's repair, round 4** (§5; `m2wsp`, the local language model): the
fault, S_4's 54 flagged kind-1 signature boxes (writing in the comments
box read as a signature; 46 pages, 150 pages beside them to guard
against regressions). Twenty tries in 46 minutes: no edit passed. Every
edit that fixed some of the fault (lowering the signature bias or raising
its threshold fixes up to 27 of 54) lost agreed signatures elsewhere (5 to
137); every edit that lost none fixed none or made new boxes. There is no
S_4' to confirm. (The same fault is half what it was: S_3's report
flagged 117 kind-1 boxes, S_4's 57, by training alone.)

**Stage E on degraded copies** (the gate's main test; `rfpii redact
--nn-stage-e` with S_4, the local review as the run's review, `--full-ids
--full-phones`; `rfpii_nn.stage_d --pages-needed 5000`): the teacher's
published pages of untrained constituencies, degraded as held pages are
(photographed, turned, folded, blurred, faint) with the teacher's masks
moved with them: milestone 5's 885 (the same lists and seeds) and the
4,482 the teacher published of the six fresh batches T0 read for this
milestone (5,400 pages; the batches' page
images deleted after scoring). Stage D with S_4 on milestone 5's 885 for
comparison.

| | stage E, S_4 | stage D, S_4 (885) | stage D, S_3 (885, milestone 5) | needed for E |
|---|---|---|---|---|
| degraded copies: published / read | 4,101 / 5,367 | 683 / 885 | 706 / 885 | ≥ 5,000 published |
| held: a mask would touch a results region / the review still finds PII / other | 1,224 / 31 / 11 | | 171 / 8 | |
| pages the templates read / the networks decided alone | 3,375 / 726 | (all alone) | (all alone) | |
| the teacher's blacked blocks black on what the stage publishes | 0.881 (2,762,495 of 3,134,889) | 0.835 | 0.833 | 1.0 |
| the same, the networks' own blocks before the templates' are added | 0.847 | | | |
| published pages with none missed | 193 | 12 | 5 | all |
| the teacher's fields: all covered / partly / missed whole | 0.762 / 0.169 / 0.069 | 0.716 (all covered) | 0.692 | |
| fields missed whole: signatures / IDs / phones | 2,588 / 842 / 583 | | | |
| published pages where a results region lost a block | 2 | 0 | 3 | 0 |
| stamps M2 misses / real misses, the owner's rule (pages) | 743 / 624 (595, 14.5%) | 115 / 101 (96, 14.1%) | 260 / 239 (211, 29.9%) | under 0.5% of pages |
| flagged misses found live: pages / kind 2 regions / kind 4 regions | 3,216 / 4,569 / 8,559 | | | none |
| synthetic held-like pages (200): published / field recall | 137 / 0.926 (0.939 with stamp-kept ink) | 138 / 0.914 | 137 / 0.917 | 1.0 |
| leaks planted on the stage's output: found by the local review | 1,084 of 1,412 (0.768) | 682 of 866 (0.788) | 708 of 906 (0.781) | all, ≥ 199 |
| the same, by its find step | 1,251 | 789 | 818 | |
| time a document, the whole run (4 workers) | 2.7 s (the templates' pass 5.6 s a page, M1 to M4 1.0 s, medians) | 0.68 s (S_3 again: 0.63 s) | | |

Where E publishes, the union with the templates lifts the networks'
recall from 0.847 to 0.881; it is still a long way from every block. Of the blocks left, a
sixth lie next to a block E blacked (a mask cut short) and the rest away
from any (a field not found); signatures are two thirds of the fields
missed whole. The templates read 82% of the degraded pages; on those the
union cannot hide less than the templates, but a degraded copy read by
the templates is not the original read by the teacher, and the templates
themselves leave blocks there. The 726 pages the networks decide alone
are each reviewed (the local review in the lab; the job's review in a
job). Each degradation costs about the same (published pages with a
block missed: photographed 2,327 of 2,443, folded 2,017 of 2,120, turned
1,422 of 1,472).

Stage D with S_4 against S_3 on the same 885: a little more covered
(0.835 against 0.833), more pages whole (12 against 5), no results region
touched (3), half the real stamp misses; milestone 5's S_2 and S_3 runs
were reproduced exactly (700 and 706 published, 0.831 and 0.833).

**D's stamps under the owner's rule.** On degraded copies the stage's
stamp finder places few of the stamps M2 misses (S_2: 26 of 238; S_3: 21
of 260; S_4: 14 of 115): the rings it looks for are hard to find on a
photographed or faded page. So the owner's rule changes the degraded
test's count little (S_3: 31.9% of pages → 29.9%; S_2: 29.4% → 27.0%),
where it halves the shadow report's (above). D's flagged-stamp test fails
under the rule on S_2, S_3 and S_4 alike.

**Stage E against T0 on the same pages** (each run as the product would
run it, with the default number policy):

| | T0 | stage E (S_4) |
|---|---|---|
| batch 00's 900 real originals: published / held | 728 / 172 | 820 / 80 |
| published by both / by T0 only / by E only / by neither | 673 / 55 / 147 / 25 | |
| pages the templates read / the networks decided alone (E's published) | | 674 / 146 |
| blocks blacked (all published pages) | 687,905 | 1,757,348 |
| on the 673 pages both publish: blocks blacked | 629,627 | 1,449,334 |
| ID numbers: hidden whole / characters hidden of those split | 72 / 7,731 of 19,782 | 920 / 7,784 of 15,026 |
| phone numbers: hidden whole / digits hidden of those split | 55 / 7,650 of 24,568 | 1,507 / 6,683 of 15,232 |
| flagged misses found live on its published pages: pages / kind 2 / kind 4 regions | | 662 / 864 / 2,693 |
| time a page (4 workers) | 1.6 s | 2.8 s |
| gold set's 300 synthetic pages: published / held | 197 / 103 | 234 / 66 |
| fields with writing still showing (the review's test): signatures / IDs / phones | 827 / 437 / 8 of 2,584 | 188 / 309 / 8 of 3,072 |
| names touched (of those on its published pages) / results regions touched | 2 of 785 / 0 | **48 of 969** / 0 |
| time a page (the gold set) | 4.3 s | 4.5 s |

What this says. E publishes more than T0 (820 against 728 of 900): the
147 pages T0 held and E publishes are, all but one, pages the templates
can't read, which E's networks read alone and the review checks. It blacks two and a
half times as many blocks: its masks are the networks' boxes filled over
the ink M3 finds, wider than a template's zone, and it hides a number
whole where M4's count is not one the rules know (a third of the IDs and
half the phones, against T0's 2 to 3%). On the gold set, where the truth is
known, that leaves far fewer signatures with writing showing than T0 does
(188 against 827; the IDs are mostly the policy's three hidden characters
leaving the rest, as it means to), and touches far more names: 48 of 969
against T0's 2 of 785. The names are what §0's collateral test keeps
readable (with the results); on its own masks E would fail it.

T0's blocks on real pages are not a fixed truth to measure E by: the
number rule hides three characters chosen with a seed drawn per document
(DESIGN.md), and the comments box's policy has changed since T0. On the
673 pages both publish E blacks 0.969 of T0's blocks; the pipeline as
built today, run alone on the same originals, blacks 0.889 of them; and E
blacks 0.970 of today's pipeline's, every one of those pages read by E's
templates too. What E leaves of the pipeline's blocks there is where its
own templates' pass, with its own seed, chose other characters to hide.

**The gates, round 4** (§7; `promote --stage-d --stage-e`, under the
owner's stamp rule; every test above, read as the gate reads it):

| check | stage E, S_4 | stage D, S_4 | needed |
|---|---|---|---|
| §6.2's targets, the gold set | fail (IDs 0.979, phones 0.985, class and turn 0.993, names touched 4) | fail (the same) | all |
| the flagged rule, all pages: kind 1 / pages past the margin | 0.08% pass / 10 fail | 0.08% pass / 10 fail | < 0.5% / 0 |
| kind 3 (stamps, real misses only) | 2.84% of pages fail | 2.84% fail | < 0.5% |
| kinds 2 and 4 in the round's report | 12,678 regions, 15.2% of fields: fail | (not counted for D) | none |
| the same rules, untrained constituencies' pages | kind 3 2.90% fail; kinds 2 and 4 2,805 fail | kind 3 2.90% fail | |
| degraded copies: published, every block black, results regions | 4,101 of 5,367 fail; 0.881 fail; 2 pages fail | 683 of 885 pass; 0.835 fail; 0 pass | ≥ 5,000 (E), ≥ 600 (D); 1.0; 0 |
| stamps M2 misses, real misses only (degraded copies) | 14.5% of pages fail | 14.1% fail | < 0.5% |
| E's own check: flagged misses on its pages | 13,128 regions on 3,216 pages fail | | none |
| synthetic held-like pages: field recall | 0.926 fail | 0.914 fail | 1.0 |
| leaks planted on the stage's output | 1,084 of 1,412 fail | 682 of 866 fail | all, ≥ 199 |
| the shortcut tests | fail (stamps) | | pass |
| the weight reading | pass (17 dismissed, 18 untestable) | | pass |
| a round of live sampling (the lab's: `rfpii job` on batch 00's 900 pages, the local reviewer as its review) | fail: 3 patterns open, the random sample not bounding the leak rate; nothing released | | pass |
| **the stage** | **fail** | **fail** | |

| check | S_3 | S_4 | needed |
|---|---|---|---|
| signature / ID / phone recall, gold set | 0.965 pass / 0.976 fail / 0.975 fail | 0.960 pass / 0.979 fail / 0.985 fail | ≥ 0.940 / 0.99 / 0.99 |
| page class and turn | 0.980 fail | 0.993 fail | ≥ 0.995 |
| names touched / results regions touched | 8 fail / 0 pass | 4 fail / 0 pass | ≤ 2 / 0 |
| flagged share of fields; not more than the round before | 0.140% pass; > 0.123% fail | 0.068% pass; < 0.140% pass | < 0.5%; ≤ |
| pages past §0's margin, agreed signatures exempt | 10 fail | 10 fail | 0 |
| the same rules, untrained constituencies' pages | pass | pass | |
| planted leaks found, stage B / stage C | 301 / 291 of 341 fail | 297 / 293 of 341 fail | all, ≥ 199 |
| **stage B / stage C** | **fail / fail** | **fail / fail** | |

**D's gate under the owner's stamp rule, S_2 and S_3 again** (milestone 5's
runs, their degraded copies and shadow reports rescored; `--stamp-rule
all` is the rule before it):

| | S_2, owner's rule | S_2, every stamp | S_3, owner's rule | S_3, every stamp |
|---|---|---|---|---|
| kind 3, the round's report | 2.86% fail | 5.41% fail | 3.19% fail | 6.07% fail |
| stamps on degraded copies (pages) | 27.0% fail | 29.4% fail | 29.9% fail | 31.9% fail |
| the rest of D's gate | fail (as milestone 5) | fail | fail | fail |
| **stage D** | **fail** | **fail** | **fail** | **fail** |

**The round of live sampling** (`rfpii job`, HARNESS.md §8 and §9: stage E
with S_4 primary, `local_review` and `unpromoted`, on batch 00's 900 real
originals, as one group; 2 hours 17 minutes). The job published 777 pages
and held 74; every page it published passed `verify` (777) and every
`verify --rerun` it ran (510); nothing went to a cloud model (no request
made, no held page sent). Its QA reviewed every published page one way or
another (570 above the risk threshold, 138 the networks decided alone,
each also run again, 63 in the random sample, 6 in the pilot), and the local
reviewer made 798 findings: it finds something on 222 of 413 real redacted
pages with nothing planted on them (S_4's review test), so three of a kind
came quickly, the job wrote three patterns with their defects and
quarantine, spot-masked and ran pages again, and the patterns stayed open.
The group fails the release gate on two of its conditions (4, the random
sample bounds the leak rate; 5, no pattern open) and nothing is released.
That is a fail for E's live round. With a reviewer that finds something
on half the clean pages, the pipeline alone would very likely fail it too
(not run): the round measures the local reviewer in a job as much as
stage E. The product would send the pages the networks decide
alone, the risky pages and the sample to the cloud review, which is what
this round leaves untested.

No stage's whole gate passes, so nothing is registered above A: S_4's four
versions are at stage A, and stages B to E stay off unless asked for,
refused without `--nn-unpromoted`. The owner's rule halves kind 3 in the
round's report but leaves it five to six times its limit, and changes the
degraded test's count by two points: the stamps M2 misses on a held page
are mostly ones the stage's finder misses too. (S_4 under the rule before
the owner's: kind 3 4.84% of pages; stamps on degraded copies 15.8% of
pages for D, 17.0% for E. Every gate fails the same way under either rule.)

**What it means.** Stage E works as built: the networks read every page,
the templates read where they can as a check with their own seed, and the
page is published only through every gate a page the templates read goes
through, with the check, M1's printing and the policy recorded in the
manifest, and `verify --rerun` and `--reinfer` reproducing it (40 of 40,
20 of 20; in the job, 510 of 510 reruns). Where the templates read, E
hides at least what they hide; on the gold set it leaves the writing of
far fewer signatures showing than T0 (188 against 827, of the 3,072 and
2,584 fields on the pages each publishes) at the cost of names (48
touched against 2). Where they don't, it publishes on the networks' word
and the review's: 147 of batch 00's 900 real pages that T0 held, and 726
of the degraded copies, every one reviewed. That word is not yet good
enough. On degraded copies E leaves blocks of the teacher's on 95% of what
it publishes; its own check flags thousands of misses; the review finds
three quarters of the leaks planted on its output; the stamps shortcut
test fails. Round 4 moved the networks a point or two where it was aimed
(class and turn 0.980 → 0.993, phones 0.975 → 0.985, M3's real pen 0.144
→ 0.235, M4's counts 0.913 → 0.923, kind 1 halved), and nowhere near the
gates. Every stage stays at A; held pages stay held, or go to the cloud
review as today.

**What it would take to reach E**, plainly. Stage E as built never
publishes a page with less hidden than the templates would hide where
they read it, so the risk E adds is on the pages the templates can't read
and on what the templates themselves miss on a page that looks held. The
gate asks for more than that, and every part of it is far off:

1. **Every block the teacher blacks, black.** On degraded copies E covers
   0.881 of the teacher's blocks, and on 3,908 of the 4,101 pages it
   publishes at least one is left. The networks alone cover 0.847; the
   templates' check lifts that, but the templates on a degraded copy are
   not the teacher on the original. Closing the gap is M2 finding every
   field the teacher finds on a page that looks held (it finds 0.81 of
   them on clean real pages today, and its boxes hold 0.85 of the
   teacher's blocks on degraded ones), and M3 covering every stroke of
   what it finds. Round 4 moved these by less than a point. At this rate E's recall target is not a matter of rounds of this
   kind: it needs labels the teacher can't give (what a held page's fields
   really are), more of the pages E fails on, or a stage E that holds what
   the templates can't read instead of publishing it on the networks'
   word.
2. **§6.2's targets**, which no round has met: IDs and phones at 0.99
   (S_4: 0.979, 0.985), page class and turn at 0.995 (0.993), names
   touched no more than T0's 2 (4).
3. **No flagged miss of kind 2 or 4**: 4,569 kind 2 and 8,559 kind 4 regions on E's degraded pages alone,
   12,678 in the round's report. Counted as written, this asks the
   networks to match the templates everywhere, which makes E the templates
   again; whether only the misses on the pages the networks decide alone
   count is the owner's (§13).
4. **Every planted leak found** on E's output: the local reviewer finds
   1,084 of 1,412. A page the networks alone decide is always reviewed, so the
   review is E's last line; it is at C's level (0.86 on real pages), not
   at 1.0.
5. **The shortcut tests**: the stamps test fails (M1 names another
   printing on 13 of 230 pages with the stamps covered).
6. **5,000 degraded pages published**: 4,101 of 5,367 read; at this
   publish rate a gate run needs about 6,600 pages read.
7. **A round of live sampling with the job's review**: in the lab the
   local reviewer, whose round fails (three patterns open, the leak rate
   not bounded) because it finds something on most pages whatever
   publishes them; in the product the cloud review, which no lab round
   can stand in for (§13).

**What milestone 7 (the field trial) should run.**

1. The networks at the stage their gates give, and no higher: today stage
   A for every version, so in a field trial the networks run in shadow
   beside the pipeline and publish nothing. Every setting above A stays
   off, and the job file does not set `unpromoted`.
2. Jobs on new forms under HARNESS.md, as the product runs them: the
   cloud review as the job's review (the owner's jobs, on forms the lab
   hasn't seen), its pilot, its risk-ranked and random samples, its
   patterns and quarantine. Beside each job, stage E in shadow: its read
   and its check recorded, nothing published from it, so its flagged
   misses, the pages it would publish that the templates hold, and its
   recall against what the job publishes are measured on new forms.
3. A round from each job: the pages the job publishes become a teacher
   sample (§3, their provenance recorded); §6.2's measures on the gold set
   and on that sample, the disagreement report under the owner's rules,
   the shortcut tests and the reading, as every milestone has run them; a
   version registered at a stage only when its gate passes.
4. For D and E, rounds aimed at what fails here: real pages that look
   held (degraded copies of published pages are the only real ones today),
   the stamps M2 reads as text, the printings M1 still confuses, and the
   stamp shortcut; the owner's answers to §13's open questions.
5. The write-up of what the design reached against §0's same-results
   test, stage by stage.

**Not tested here:** the cloud review on any page stage E publishes (the
lab never sends a real page abroad; a job's review here is the local
reviewer); a person's look at any output; real Form 34B pages; real held
pages as they are (only degraded copies of published ones); a county no
version has ever seen (S_4 starts from versions that saw every county).

### Milestone 7: the field trial

Run on 20 December 2026, as the owner defined the milestone on 19
December 2026 (§11.7): stage E run unpromoted, for measurement only,
beside the templates on a held-out real batch; leaks, held forms, speed
and cost reported; and a recommendation on the template path put to the
owner, not made. No training round ran and nothing was registered above
stage A; no setting or default of the product changed. Built, as
nn/README.md describes ("Milestone 7"):

- **The trial's measures** (`rfpii_nn/trial.py`): the readers' `redact`
  runs of the same originals read side by side, counts only. `compare`:
  pages published and held, held reasons grouped, how the outcomes cross;
  on the pages two readers publish, the blocks each hides and how they
  agree each way; what lies under the blocks one hides and another
  doesn't (writing, by M3's pen or the rules' ink, inside or outside the
  fields the templates read, or print and paper); the characters of the
  templates' ID and phone fields each reader hides; the results regions
  and stamp rings each touches; on the gold set, the fields whose writing
  still shows and the names touched. `review`: the local reviewer on each
  reader's published pages, leaks planted on each reader's output as
  stage D's gate plants them, M2's names on the originals. `job`: a job's
  report and journal counted. `merge`: batches added.
- **One fix in `rfpii`** (`rust/src/job/run.rs`): a job whose review is
  the local reviewer now counts its random sample, which the trial found
  uncounted ("The job", below). The readers and the jobs ran on one
  binary built from main at the start, before the fix; P with the seed
  stage E's templates' pass uses (`--seed`), so that P's blocks on a page
  are exactly the check E made there, which a preflight confirmed page by
  page.

**The batch.** The owner asked for every page of the held-out
constituencies (validation and test) that no sample had drawn, or at
least 1,500. Fewer were left than milestone 6 expected: of those 46
constituencies' 7,247 polling stations, samples A and B and milestone 6's
fresh batch had drawn 6,465 (milestone 6's estimate of about 1,800 left
forgot A's and B's), and 12 of the constituencies had none left. So the
trial reads two batches, reported apart:

- **H**, held out: all 782 pages left, one a station (398 of validation
  constituencies, 384 of test), from 34 constituencies in 21 counties,
  12 to 86 pages a county (12, 13, 17, 19, 20, 20, 20, 22, 26, 33, 33, 37,
  39, 42, 42, 44, 50, 60, 70, 77, 86). No version trained on any of their
  constituencies.
- **U**, unseen pages: 718 pages no sample had drawn, of 245 training
  constituencies in 48 counties (1 to 56 a county, median 14), to bring
  the trial to 1,500. New pages, but of constituencies the networks
  trained on.

The archive holds the 2022 Forms 34A only (46,172 files, every one of
the one printing), so the probe of a new printing (up to 300 Forms 34A of
another election) had nothing to run on and was not run.

**The readers**, on the same originals, each a `redact --resume` run of
the two batches with 4 workers:

- **P, the templates**, the pipeline as the product runs it: templates
  only, no network, no review.
- **E, stage E**: `--nn-stage-e` with S_4's models and `--nn-unpromoted`,
  the settings in force (misses union, every flagged miss counted, a page
  the networks decide alone held when the run has no review). Those held
  pages were then run again with the local reviewer as their review
  (`--vlm-audit --local-review`, R1 at C's settings), as a job reviews
  them. "E" below is the two together; "E, no review" is the first run
  alone.
- **N, the networks alone**: E's networks' own blocks, before the
  templates' are added and before the stamp rule (the manifest's
  `nn_stage_e.check.networks_grid`), on the pages E publishes after its
  templates read them. Measured, never published.
- **T0**, milestone 3's teacher binary, as the fixed reference.

**Published and held.**

| | T0 | P | E, no review | E |
|---|---|---|---|---|
| H, 782 pages: published / held | 645 / 137 | 645 / 137 | 608 / 174 | 734 / 48 |
| U, 718 pages: published / held | 603 / 115 | 604 / 114 | 589 / 129 | 691 / 27 |
| both, 1,500 pages: published / held | 1,248 / 252 | 1,249 / 251 (83.3%) | 1,197 / 303 (79.8%) | 1,425 / 75 (95.0%) |
| published on the networks' word alone, reviewed | | | | 228 |
| held: the networks decide alone, no review | | | 233 | |
| held: a mask would touch a results region / M2 places none | 3 / – | 3 / – | 67 / 3 | 72 / 3 |

P holds a page for the leak check (190: characters of a number left in a
row after masking), a table whose rules it can't place (27: the agents'
IDs 18, phones 8, signatures 1), a low alignment score (16), a weak
match (14), a mask that would touch a results region (3) or a form that
projects out of shape (1); T0 the same, with one leak check more. Of the
233 pages E's networks decided alone, the review cleared 228; 5 stayed
held (a mask would touch a results region).

How the outcomes cross: T0 and P reach the same outcome on 1,497 of the
1,500 pages. P and E both publish 1,197 and both hold 23. E publishes 228
that P holds, every one on the networks' word and the review's (P held
them for the leak check 171, alignment or match 28, a table 25, a results
region 3, the projection 1); P publishes 52 that E holds (a mask of the
networks' would touch a results region 50, M2 places no results region
2).

**On the 1,197 pages both publish** (every one read by E's templates
too):

| | P | E | N |
|---|---|---|---|
| blocks hidden | 1,085,977 | 2,393,692 (2.20 × P's) | 2,315,765 (2.13 ×) |
| P's blocks hidden: share / pages with all of them | | 1.0 / 1,197 | 0.841 / 16 |
| pages within §0's margin (at most 5% more blocks than P) | | 0 | 4 |
| P's blocks left: E's flagged misses | | 0 (masked: the union) | 173,006 on 1,181 pages |
| of them kind 2 (a field missed) / kind 4 (a mask cut short) | | | 1,698 regions, 114,646 blocks / 4,617 regions, 58,360 blocks |
| ID characters hidden, of the 14,566 in the ID fields P reads | 6,786 (0.466) | 12,019 (0.825) | 11,693 (0.803); 199 of P's left |
| phone characters hidden, of 16,728 | 6,989 (0.418) | 14,420 (0.862) | 14,340 (0.857); 33 of P's left |
| numbers hidden whole: IDs / phones | 77 of 4,409 / 45 of 4,262 (its 1,249 pages) | 1,273 of 3,998 / 2,147 of 4,034 | |

The two batches agree within a point on every row (E over P 2.21 on H
and 2.20 on U; N's share of P's blocks 0.843 and 0.838; misses on 597 of
608 pages and 584 of 589): the networks do no better on the new pages of
constituencies they trained on than on constituencies they never saw.

**What lies under the blocks one hides and the other doesn't** (writing:
M3's pen, or dark ink outside the template's print as the rules see it,
4 pixels or more in an 8×8 block; "P's fields": the fields P read, a
block around):

| | E, not P | N, not P | P, not N |
|---|---|---|---|
| blocks | 1,307,715 | 1,402,794 | 173,006 |
| print or paper | 835,657 (0.64) | 877,459 (0.63) | 112,433 (0.65) |
| writing, in P's fields | 398,011 | 419,312 | 53,975 |
| writing, outside them (pages) | 74,047 (1,186) | 106,023 (1,187) | 6,598 (621) |
| the writing seen by M3 and the rules / M3 only / the rules only | 201,671 / 61,306 / 209,081 | 230,711 / 71,654 / 222,970 | 8,766 / 2,745 / 49,062 |

What E hides beyond P is two thirds print and paper. Of the writing under
it, five sixths lies in the fields P reads, where the templates hide three
characters of an ID, three of a phone's last six and a band through a
signature, and the networks hide the field whole: the policy's
difference, not a leak of P's. The rest, writing E hides outside every
field P read (74,047 blocks, on all but 11 of the pages), is where a leak
of P's could be; what it is (comments, writing near a field, a field the
template doesn't have) no measure here says. What the networks leave of
P's blocks (P, not N) is every one of E's flagged misses: a third of it
over writing, nearly all in P's fields and most of it ink the rules see
and M3 doesn't. In characters, the networks alone leave 199 of the 6,786
ID characters P hides and 33 of its 6,989 phone digits. E masks them all
(the union); a reader of the networks alone would not.

**Regions, rings, names, `verify`.**

- **Results regions**: none touched by any reader, by P's regions or by
  M2's (on 1,249 pages of P's, 1,425 of E's). E holds the page instead
  when a mask would touch one (72).
- **Stamp rings** (§0: each kept as now): P keeps all 2,722 on its pages.
  On the pages both publish E's blocks cross 710 of P's 2,610 rings: 702
  only within E's own field bands across the stamp (the stamp rule's
  lines, wider where the networks' fields are), and 8 outside them, where
  E places the stamp a little smaller (its radius 0.86 to 1.0 of P's).
  E's own rings are intact on every page (`verify`); which placing is
  right, nothing here says. N is measured before the stamp rule, so its
  rings say nothing.
- **Names**: M2's names on the originals are touched by no reader (P 0 of
  1,057, T0 0 of 1,056, E 0 of 1,224); for E that is M2 judging M2, and
  says little. On the gold set, where the names are known: P 2 of 794, T0
  2 of 785, E 34 of 993 (N 21 of 745). §6.2's collateral test (names and
  results regions touched, no more than the teacher's 2 and 0) passes for
  P and fails for E; milestone 6 found E at 48 of 969.
- **`verify`** passes on every published page (P 1,249, E 1,197 and the
  228 with the review); `verify --rerun` on 40 a batch reproduced every
  one (P 80, E 80, E with the review 80), and `--reinfer` on 20 a batch
  ran the networks again to the same read (40 and 40).

**The gold set** (milestone 3's 300 synthetic pages, the truth known; T0's
run of milestone 3 beside new runs of P and E). Published: T0 197, P 200,
E 239 (183 read by its templates, 56 by the networks alone and the
review). The test is stage D's: a field shows when 5 characters of an
ID, 8 of a phone or 60 pixels of a signature are left visible. The
templates' policy leaves 5 of an ID's 8 characters and the tops and
bottoms of a signature by design, so for P and T0 only the phones test a
leak: 13 of 577 show on P's pages, 8 of 569 on T0's, 6 of 705 on E's (N 3
of 538). IDs and signatures showing, the policy's: P 455 of 948 and 842
of 1,101; E 332 of 1,114 and 200 of 1,336. Stage D's field recall: P
0.501, T0 0.508, E 0.830, N 0.832 (1.0 needed). Of the fields on pages
both publish, writing shows on E's page and not P's on 2 (an ID and a
phone, where E hides every block P hides), on P's and not E's on 816 (the
policy's difference). No results region touched.

**Leaks: what is a measure, and what only a candidate.**

Measures, each against a truth:

1. **Leaks planted on each reader's published pages** (as stage D's gate
   plants them: a mask undone or cut back over writing), found by the
   local reviewer: on P's pages 970 of 1,187 (0.817), on E's 1,479 of
   1,812 (0.816; on the pages the networks decided alone 280 of 337).
   Its find step (M2 at 0.15) reaches 1,077 and 1,585. This measures the
   review, and it is the same on both readers' pages: a fifth of the
   leaks are missed whichever reader made the page. The gate asks for
   every one (at least 199).
2. **The gold set**: phones showing (P 13, E 6), names touched (P 2, E
   34), results regions (none); the truth is known, but the pages are
   synthetic.
3. **The networks against the templates' blocks** (P, not N): 173,006
   blocks, 199 ID characters and 33 phone digits. A miss by §0's
   definition, whatever lies under it.

Candidates, with no truth to settle them:

4. **The local reviewer's findings on the real pages**: something on 658
   of P's 1,249 pages (signatures 843, IDs 70, phones 140) and on 637 of
   E's 1,425 (555, 71, 334; on the pages the networks decided alone 22 of
   228, which the same reviewer had cleared in E's run). On the 1,197
   pages both publish: of P's findings where writing shows, 808, E hides
   that writing on 194; of E's, 556, P hides it on none. The reviewer
   finds something on half the clean pages it is shown (222 of 413,
   milestone 6), so most findings are not leaks; which are, no one has
   looked.
5. **The disagreement under the blocks**: writing E hides outside P's
   fields (74,047 blocks), a candidate of P's leaks; writing under P's
   blocks the networks leave (60,573 blocks), a candidate of the networks'.
6. **The job's findings and patterns** (below): each finding is the
   reviewer's, so a candidate; what the job measures is its release gate.

What none of them can see: writing no reader hides and the reviewer
doesn't find, in a place no reader reads as a field (no block hides it,
so no disagreement points at it); a leak unlike the ones planted; what
the cloud review would find on these pages, or a person; real held pages
as the product would rescue them; and new printings (none to try).

**The job, P against E** (`rfpii job` on both batches' 1,500 originals,
planned as one group, run twice with the same binary: with the templates
only, and with stage E primary, misses union; both with `local_review`
(R1 at C's settings as the job's review) and `unpromoted`; no model
named, no key in the job's environment, the model host a closed local
port, and held pages sent nowhere. Everything else as HARNESS.md runs it:
the pilot, the run, QA with every page verified, a sample run again, the
risk-ranked pages and the random sample reviewed, patterns and
quarantine, the release gate. Nothing released; the outputs deleted once
counted):

| | job with P | job with E |
|---|---|---|
| published / held / quarantined | 1,188 / 257 / 55 | 1,350 / 94 / 56 |
| held: the leak check / a table / alignment or match / a results region / other | 192 / 27 / 30 / 7 / 1 | – / – / – / 91 / 3 (M2 places no region) |
| published pages above the risk threshold | 725 (61%) | 1,235 (91%) |
| reviewed: risk-ranked / random sample / pilot / decided by the networks alone | 705 / 457 of 478 / 26 / – | 1,003 / 108 of 118 / 25 / 214 |
| the local reviewer's calls: pilot / QA / remediation | 43 / 1,222 / 814 (2,079) | 55 / 1,400 / 1,038 (2,493) |
| findings, every phase: signatures / IDs / phones | 943 / 121 / 269 (1,333) | 1,087 / 128 / 581 (1,796) |
| the pilot | went on | a leak it could not clear: the group set to review only |
| patterns open (no signal shared, so none quarantined) | 3 | 3 (IDs 74 leaks, signatures 18, phones 7) |
| `verify` / `verify --rerun` | 1,188 of 1,188 / 624 of 624 | 1,350 of 1,350 / 907 of 907 |
| the release gate | fails 4 (the sample) and 5 (patterns); nothing released | fails 4 and 5; nothing released |
| held pages sent abroad / model requests | 0 / 0 | 0 / 0 |
| time; CPU a page; pages an hour | 2 h 57 min; 21.2 s; 508 | 4 h 2 min; 27.3 s; 372 |
| peak memory | 3.6 GB | 4.3 GB |

The two jobs fail the release gate the same way. With the templates
alone, as with E, the local reviewer finds something on most pages it
reads (on E's, 661 of 1,111 the templates read and 127 of 210 the
networks decided alone), three findings of a kind make a pattern, and
with no risk signal shared the patterns stay open. So milestone 6's
failed live round was the reviewer's, not stage E's: the lab's round
measures the local reviewer, and with this one no job passes, whatever
reads the pages.

Condition 4 failed in both for another reason too, a bug the trial found
in `rfpii job`: with the local reviewer as the job's review and no vision
model named, the pages below the risk threshold were all reviewed but the
random sample was recorded as none ("0 of 478 pages reviewed at random"),
so the leak-rate bound could never be met. The review's own guard knew
the local reviewer; the sample's didn't. Fixed, with a test, in its own
commit (`rust/src/job/run.rs`); milestone 6's live round failed condition
4 the same way. Counted after the fact, it would not have changed either
outcome: 64 of the 110 pages of E's job below the threshold (scored after
the job) that its QA reviewed have a finding, and three stop the sample; P's job's outputs
were deleted before the bug was found, and the reviewer finds something
on half of P's pages.

What differs is the load. E's job publishes 162 more pages and holds 163
fewer, but sends far more to review: its whole-number masks are a risk
signal (HARNESS.md §8, "a field hidden whole"), so 91% of its pages rank
risky against 61% of the templates', and every page the networks decided
alone is reviewed besides. It takes 37% longer, finds more (phones above
all: 581 against 269), and its pilot left a leak it could not clear. In
a group this size every published page was reviewed either way (700
pages or fewer below the threshold are reviewed whole); in a large group
every page above the threshold is reviewed, the templates' 61% or E's
91%, and 700 of the rest.

**Speed and cost** (this machine: 4 cores, 15 GB; the runs' own
`getrusage`):

| | P | E | E, and the review of the pages its networks decide alone | T0 |
|---|---|---|---|---|
| CPU seconds a page | 6.92 | 9.57 | 11.13 | 7.20 |
| wall seconds a page, 4 workers | 1.92 | 2.62 | 3.07 | 1.97 |
| pages an hour | 1,872 | 1,372 | 1,171 | 1,831 |
| peak memory | 3.8 GB | 4.4 GB | 4.7 GB | 3.8 GB |
| server time a page at PRICING.md's rate ($0.05985 a vCPU-hour) | $0.000115 | $0.000159 | $0.000185 | $0.000120 |

By E's manifests the networks' read (M1 to M4) takes 1.3 s a page and its
templates' check 6.8 s: E costs the templates and the networks together.
The models are 8.4 MB (M1 2.4 MB, 587,754 parameters; M2 4.6 MB,
1,151,262; M3 0.4 MB, 90,216; M4 31 kB, 7,380; R1 1.0 MB, 248,987).
The review of a networks-alone page ran the page again with the local
review: 10.1 CPU-s a page, the read included. At Lineserve's rate
(PRICING.md, about $0.022 a vCPU-hour) every figure is about 0.37 of
these.

**Review load, and its price.** In a job, with everything HARNESS.md
runs and the local reviewer as its review, the templates cost 21.2 CPU-s
a page (508 pages an hour) and E 27.3 (372), the review included (the
job, above). In the two jobs every published page was reviewed (1,188
and 1,350), and remediation reviewed again what was found: 2,079 and
2,493 calls of the local reviewer. In the product these go to the cloud
review, and the held pages (257 and 94) to its triage and location. At
the tokens PRICING.md measured (a published form's review, `gemma4:31b`
1,027 in and 73 out: $0.000173; a held form's triage and location, 1,014
in and 515 out: $0.000348), that is $0.36 and $0.43 of review and $0.09
and $0.03 of held pages for the 1,500 pages; the orchestrator's calls
(the policy, the pilot note, the remedies) are the job's, not the
page's, and come on top. With the jobs' own server time at PRICING.md's
rate ($0.53 and $0.68, the local reviewer's work included), about
$0.00065 a page with the templates and $0.00076 with E. The local
reviewer costs no money and sends nothing abroad; it finds four planted
leaks in five.

**The operating cost of each path.**

- **The templates**: a new printing needs its template. `rfpii learn`
  learns one from 5 to 20 of its pages (GENERALIZING.md: the 2022 Form
  34A from 40 pages, in about 2 minutes on 4 cores), or one is drawn by
  hand from a blank or cleaned copy (DESIGN.md, "Adding a form type"). No
  training data is kept and §10 doesn't apply.
- **The networks**: a round. By the drivers' logs on this machine, the
  steps of milestones 3 to 6 took 5.1, 9.4, 7.0 and 17.8 hours (milestone
  6: training M1 to M4 about 3 hours, the teachers' runs 3, the gate's
  degraded copies 4.5, the live job 2.3, the reading and the repair 1.8);
  the gate and the shortcut tests each round; and §10's rules for as long
  as real pages are training data (an encrypted disk, named access,
  retention, erasure reaching the label store, the DPIA annex). A round
  still needs the templates: the teacher's labels are the templates'
  output, and the synthetic pages are drawn on the templates' references.
  A new printing needs a template either way, and then a round.

**Not tested here:** the cloud review on any page (the lab sends nothing
abroad; a job's review here is the local reviewer); a person's look at any
output; real held pages as the product rescues them; a new printing (the
archive has none); real Forms 34B; E with `misses: hold`; any stage above
A in the product's own settings.

**The template path: the options** (put to the owner, who chose the
first on 21 December 2026, §13; nothing in the product changed).

1. **Keep the templates only, the networks in shadow at A** (in force).
   *Leaks:* the product as it is. Measured: on the gold set 13 of its 577
   phone fields show (E's 6 of 705; 11 show on P's page and not on E's);
   the review finds the same share of the leaks planted on P's pages as on
   E's (0.82). Candidates: the writing E hides outside the fields P reads,
   on nearly every page, and 194 of the reviewer's findings on P's pages
   where E hides the writing; no measure here says whether they are leaks.
   *Held:* 251 of 1,500 (17%), which a job sends to the cloud review's
   triage and location. *Speed and cost:* the cheapest reader, 6.9 CPU-s a
   page (1,872 pages an hour). In a job with the local reviewer, 21.2
   CPU-s a page, 61% of its pages above the risk threshold. *First:*
   nothing.
2. **Keep both: the templates primary, the networks a second reader once B
   or C passes.** *Leaks:* a second reader can only add: B masks where the
   networks find a field the templates don't, C reviews with the local
   reviewer. The most B could add is the writing outside P's fields, and
   only within §0's margin, past which S_4's B still takes 10 pages of the
   corpus (milestone 6). *Held:* as option 1 (B and C publish nothing the
   templates hold; D would, once its gate passes). *Speed and cost:* the
   networks' read, about 1.3 CPU-s a page more; at C, the local review in
   place of the cloud review (2,079 calls for the 1,500 pages in the
   trial's job with P, CPU only), with no transfer abroad. *First:* B's or
   C's gate: §6.2's targets (IDs and phones 0.99, the best round 0.986 and
   0.985; class and turn 0.995, 0.993; names touched 2, 4), no page past
   the margin (10), every planted leak found (302 and 303 of 341 at best).
   Four rounds have met none of them.
3. **Retire the templates: stage E primary.** *Leaks:* E as built is not
   the templates retired: they run inside it as its check (6.8 of its 9.6
   CPU-s), and it is safe where they read because of them: the union masks
   the 173,006 blocks the networks miss. Retiring them in earnest leaves
   the networks alone, which miss a sixth of the templates' blocks on
   1,181 of 1,197 pages, writing under a third of those, and 199 ID
   characters. On the gold set E touches 34 names against P's 2. The 228
   pages E publishes on the networks' word rest on a review that finds
   0.83 of the leaks planted on them. *Held:* 75 of 1,500 (5%) against
   251, but only by publishing those 228 pages, each of which the product
   sends to the cloud review (a page the networks decide alone is always
   reviewed), and E holds 52 pages P publishes. *Speed and cost:* 9.6
   CPU-s a page (1,372 an hour), 38% more than P; 11.1 with the review of
   the networks' pages. In a job, 27.3 CPU-s a page; 91% of its pages rank
   above the risk threshold (its whole-number masks are a risk signal),
   against the templates' 61%, and every page the networks decide alone is
   reviewed besides: 2,493 reviews against 2,079. The networks alone would
   read at 1.3 s a page, but no one has measured them safe. Operating
   cost: rounds of about 18 machine-hours with §10's rules, and the
   templates kept for the labels anyway. *First:* E's gate (§7), which S_4
   fails on every test but the reading: D's tests over 5,000 degraded
   pages (0.881 of the teacher's blocks), no flagged miss of kind 2 or 4
   (here 6,315 regions on real pages), the shortcut tests, a live round
   that passes (the trial's job with E fails it, as the job with the
   templates does); and for the templates to go in earnest, the networks
   alone hiding every block the templates hide (0.841 here).

**The recommendation, in plain words: keep the templates.** Don't retire
them; on this trial, don't plan to. Stage E is safe where the templates
read only because it carries them, at 38% more compute and twice the
blacking, which fails §0's margin on every page; the networks alone miss a
sixth of what the templates hide; and the pages E saves from holding are
published on a review that misses one leak in five, which the product
would send to the cloud review anyway. Where the trial measured the
templates leaking and the networks not, it is small and synthetic (11
phone fields of 538 on the gold set); the rest are candidates (writing
outside the templates' fields, the reviewer's findings), worth a person's
look, which is the owner's to ask for. That is a second reader's work: the
networks adding masks where they find writing the templates leave (stage
B) and reading the pages the templates hold (stage D), each through its
own gate. The jobs decide nothing between the readers: with either, the
local reviewer fails the release gate the same way. So: the templates
primary; every network at A, in shadow; a network into the product only as
the second reader its gate allows; and the question of retiring the
templates asked again only when E's gate passes and the networks alone
hide every block the templates hide on real pages.

### What the design reached

§0 asks of a page the pipeline publishes: every block it hides hidden;
no more than 5% more, every extra block on a field the rules hide; no
protected region touched, every stamp ring kept, the same release
decision. Stage by stage, with the gate §7 asks (as the owner decided on
19 December 2026), the best any version reached, and what passed:

| Stage | The gate asked | Best reached (version) | Passed | What it would take | §13's decisions that would change it |
|---|---|---|---|---|---|
| **A. Shadow** | nothing: the networks run beside the pipeline and decide nothing | every version (S_0 to S_4, R1), milestones 3 to 7 | yes; every version is registered here | | |
| **B. Second opinion** | §6.2's targets on the gold set (signatures T0's 0.940, IDs and phones 0.99, class and turn 0.995, names touched T0's 2, no results region, under 2 s and repeatable); the flagged rule (under 0.5% of fields, no page past §0's margin with agreed signatures exempt, no more than the round before); every leak planted on B's output found by B's additions (at least 199) | signatures 0.965 (S_3), IDs 0.986 (S_2), phones 0.985 (S_4), class and turn 0.993 (S_4), names 4 (S_4), regions 0 (all); flagged 0.068% of fields (S_4); 10 pages past the margin (S_3, S_4); 302 of 341 leaks (S_2) | signatures, regions, time, the flagged share; not the stage | M2 at 0.99 on numbers and M1 at 0.995, names as T0, no page past the margin, B's boxes finding every planted leak: rounds aimed at numbers and the printings M1 confuses, with a larger M2 or longer training | none open (the margin's exemption and the comments box are decided) |
| **C. Local reviewer** | B's targets, and every leak planted found by the local review (at least 199) | 303 of 341, 0.89 (R1 with S_1); in this trial 0.82 of the leaks planted on P's output and on E's | no | a reviewer that finds every leak: its find step reaches 0.91 of those planted on P's pages and its check keeps 0.82; what it misses is mostly signatures and masks cut back | the owner's of 19 December (every planted leak; HARNESS.md's samples not grown for a weaker reviewer): growing the samples by 1/r would let a reviewer of known recall r stand in |
| **D. Held pages** | at least 600 degraded copies published, every teacher block black on them, no results region touched; synthetic held-like pages at field recall 1.0; every planted leak found; §6.2's targets and the flagged rules, kind 3 (stamps, the owner's rule) under 0.5% of pages | 709 of 885 published (S_2, the first window); 0.835 of the teacher's blocks and no region touched (S_4); field recall 0.917 (S_3); 682 of 866 leaks (S_4); kind 3 2.84% of pages, stamps M2 misses on 14.1% of degraded pages (S_4) | pages published, regions; not the stage | M2 finding every field the teacher finds on a page that looks held, M3 covering every stroke of it, a review that finds every leak, the stamps found on held pages: none moved more than a point a round. Labels the teacher can't give (what a held page's fields really are) | none open (the stamp rule is decided) |
| **E. Primary reader** | D's tests over at least 5,000 degraded pages; no flagged miss of kind 2 or 4; the shortcut tests; the weight reading; a round of live sampling with the job's review | S_4: 4,101 of 5,367 published, 0.881 of the teacher's blocks, 13,128 flagged misses, field recall 0.926, 1,084 of 1,412 leaks; the stamps shortcut failed; the reading passed; the live round failed (milestone 6). In this trial, on real pages, the networks alone hide 0.841 of the templates' blocks, with 6,315 flagged regions on 1,181 of 1,197 pages; the job with E fails the release gate as the job with the templates does | the weight reading; not the stage | everything D needs; the networks alone hiding every block the templates hide (or the owner has since decided that every flagged miss counts, 22 December); a review of those pages that finds every leak; a live round with the cloud review that passes; a version trained from scratch without one county | none open (decided on 22 December 2026, §13; the template path on 21 December: keep the templates) |

Against §0's test on the trial's real pages, part by part: (1) the
networks alone hide 0.841 of the blocks the templates hide (E, with the
templates inside it, all of them); (2) they hide 2.1 times as many, and no
page of E's is within the 5% margin; (3) no reader touches a results
region; E keeps the templates' stamp rings but for 8 of 2,610, where it
places the stamp smaller; and E reaches the templates' decision (publish
or hold) on 1,220 of 1,500 pages (it publishes 228 they hold and holds 52
they publish).

So the design reached stage A. Its networks read every page in shadow,
repeatably (`verify --reinfer` identical) and in about 1.3 s of CPU a
page, touch no results region, and have gates that measure every part of
§0 and every planted leak without a person. It did not reach the same
results: the networks hide twice what the templates hide and miss a
sixth of it, and the review that would stand behind them finds four
leaks in five. Better results than the pipeline's (fewer pages held, the
cloud review's catches made locally) wait on the same results first.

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
- **The check before promotion to D and E:** degraded-copy tests in place
  of a person's look (§7): held-out real published pages degraded as held
  pages are, the teacher's masks moved with them, read as held pages:
  every block the teacher blacked covered, no page missed, no results
  region touched, over at least 600 pages from untrained constituencies
  for D and 5,000 for E; synthetic held-like pages at field recall 1.0;
  leaks planted on the stage's own output all found, at least 199. Beside
  §6.2's targets and the flagged-disagreement rule; no person looks. A
  version is registered at D only when this gate passes; the setting stays
  off by default and is refused below its stage.
- **§0's margin at stage B:** a whole signature the model and the rules
  (DESIGN.md's shape test) both take for one doesn't count toward the 5%
  margin; every other addition does, every pipeline-blacked block stays
  black, and the protected-region and stamp rules still apply (§6.3; the
  same exemption wherever stage D uses a margin).
- **The local reviewer:** all planted leaks found, as before. Stage C stays
  off until the local reviewer finds every planted leak (at least 199);
  the cloud review remains the job's review, and HARNESS.md's samples are
  not grown by 1/r for a weaker reviewer. A page stage D publishes is
  reviewed by the job's review, which is the cloud review unless the local
  reviewer is at C.
- **Stamps in the flagged rule of D and E** (the question milestone 5
  left): **count only real misses.** A stamp counts against D or E as a
  flagged kind 3 only when neither M2 nor the stage's own stamp finder
  places it; one M2 misses and the finder places is kept clear on what the
  stage publishes, and is reported but not counted (§6.3, §7; a parameter
  of the gate, `--stamp-rule`, whose default is this rule).

Milestone 6 left five questions, answered by the owner on 22 December 2026
(below); as they were put, with the safe choice in force until then:

- **Kinds 2 and 4 at stage E.** §7 asks that no flagged miss of kind 2 or
  4 be left in the round's report before E. With the union (the default),
  a block the templates black and the networks don't is masked anyway on
  every page the templates read; counted as written, the rule asks the
  networks to match the templates everywhere, which makes stage E a copy
  of the templates. The alternative: count only the misses on pages the
  networks decide alone (the templates can't read them), where nothing
  catches a miss but the review. The safe choice, in force: count them all.
- **Union or hold at E.** On a page the templates read, a flagged miss is
  masked (union, the default) or holds the page (hold). Union publishes
  more and never hides less than the templates; hold publishes no page
  the two readings disagree on. In force: union, with every page the
  networks decide alone reviewed.
- **Live sampling for E in the lab.** HARNESS.md's live sampling is a
  job's review; the product's review of real pages is the cloud review,
  which the lab may not use on real pages (nothing from them goes to a
  cloud service). The lab's round runs the job with the local reviewer as
  its review; whether that round counts for E's gate, or E waits for a
  round with the cloud review on a job the owner runs, is the owner's. In
  force: the gate reads the lab's round and records that its review was
  the local reviewer. Milestone 6's round failed (three patterns open, the
  leak rate not bounded), the local reviewer finding something on most
  pages; with that reviewer no lab round is likely to pass, whatever the
  networks do. No version has come near E's other tests, so it hasn't yet
  decided anything.
- **The county test.** Every county has constituencies in training, so
  the untrained-county test keeps one county out of M1's and M2's round 4
  only; S_4 starts from S_3 and S_1, which saw it. A clean test needs a
  run from scratch without the county, or a county the corpus lacks.
- **E's 5,000 pages: read or published.** The decision of 19 December
  asks for degraded-copy tests "over at least 5,000 pages" for E. The gate
  counts the pages E publishes (as D's counts its 600), the stricter
  reading; at E's publish rate on degraded copies (76%) that means about
  6,600 read. In force: published.

Decided by the owner on 21 December 2026, after milestone 7's trial:

- **The template path: keep the templates.** The options were to keep the
  templates as the product's reader, keep them with the networks as a
  second reader once a version passes B or C, or retire them for stage E
  as the primary reader (§12, milestone 7: the options and what the trial
  says of each). The owner took the trial's recommendation: the templates
  stay the product's reader, primary, with every network in shadow at
  stage A; a network comes into the product only as the second reader
  its gate allows (B's added masks, C's local review, D's held pages);
  and retiring the templates is asked about again only once E's gate
  passes and the networks alone hide every block the templates hide on
  real pages (0.841 in the trial). In force: the templates only; every
  network at A; stages B to E off unless asked for, refused without
  `--nn-unpromoted`; no product default changed.

The trial settled none of milestone 6's five questions above. It bore on
the third (live sampling for E in the lab): run with the templates alone,
the lab's job fails the same way as with E (three patterns open, the local
reviewer finding something on most pages), so a lab round measures the
local reviewer, not stage E; and the random sample was never counted under
the local reviewer (a bug, fixed), which would not have changed the
outcome.

Decided by the owner on 22 December 2026, milestone 6's five questions:

- **Kinds 2 and 4 at stage E: count them all.** Every block the templates
  black and the networks don't is a flagged miss, on every page the
  templates read, and none may be left. As in force before.
- **Union or hold at E: mask both.** The union stays the default: a block
  either reading blacks is blacked, and a flagged miss doesn't hold its
  page. As in force before.
- **Live sampling for E: a job with the cloud review.** Stage E waits for a
  job the owner runs with the product's own review, which sees redacted
  crops only. A lab round with the local reviewer is still run and
  reported, and doesn't count. `rfpii_nn/live.py` reads who reviewed from
  the job's report (`review`), and `promote --stage-e` counts a passing
  round only when the cloud review made it.
- **The county test: a clean run before E.** A version must be trained from
  scratch without one county before it can reach stage E, and read that
  county as well as others it never trained on. The gate reads the version's
  own `run.json` (M1 and M2 each started from no earlier weights, the same
  county kept out of both) and the county test in `shortcuts.json`. The run
  is made only once a version passes everything else: nothing is trained
  for it now.
- **E's 5,000 pages: published.** As in force before.

No version is near E, so none of this changes what is registered. S_4,
which failed E's gate already, fails the two new checks too: it starts from
S_3 and S_1, which saw the county, and its live round was the lab's.

The same day the owner made every page's review the default of a job, with
its own leak limit (HARNESS.md §8 and §14). It applies to the local reviewer
too, where a job uses one: stage C would review every page, unless the job
file asks for the sample.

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
