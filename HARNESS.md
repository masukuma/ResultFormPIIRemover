# A harness that runs redaction jobs

`rfpii redact` masks a batch of forms. A real job asks for much more than
one command. When the 2013 Forms 34 were redacted (6,984 pages, 51 files),
an operator also had to:

- take stock of the sources: zips, a truncated PDF, three copies of the same
  scan;
- choose the reading mode and the number of workers, and watch memory and
  disk;
- pilot one file;
- run the files one at a time;
- count the pages published and held, and why each was held;
- rank the published pages by risk and look at the riskiest;
- look at random samples from each county;
- `verify --rerun` a few pages;
- work out what the held pages were;
- report the results.

Seven signature leaks were found that way, on pages that had passed every
check: five, then two signatures hanging below an officer's last line. Each
was fixed in the code, and the set was run again.

This is the design of a harness that does that work unattended, driven by
models on Ollama Cloud. It is given a form or a set of forms, and
instructions on what to mask. It returns:

- the published forms;
- the forms held back, with the reason for each;
- a report of what was checked and how.

**The principle:** the models decide and look; `rfpii` makes every edit;
plain code enforces privacy and decides what is released.

## 1. A job

A job is a folder, and a job file:

```yaml
inputs:                       # files, folders, zips; fetched by code, never by a model
  - /data/2013/IEBC2/
instructions: |               # free text from the requester
  Hide ID numbers completely. Officers stamp over their details:
  hide what is under the stamps too. Keep the phone prefixes.
policy: {ids: whole}          # optional: the policy (§3); a compiled one fills what it leaves unset, or hides more (§13)
outputs: /jobs/2013-34        # staging/, public/, review/, quarantine/, report.*
sign_key: /keys/signing_key.pem   # encrypted: its passphrase in $RFPII_SIGN_PASSWORD
controller: /keys/controller.json # who publishes, on what legal basis (required)
dpia: {reference: ODPC/DPIA/2026/14, submitted_on: 2026-08-01, status: submitted}
templates: /opt/rfpii/templates
models:                       # Ollama Cloud unless a host is given; see §5
  orchestrator: [kimi-k2.6, gpt-oss:120b]
  vision: [gemma4:31b]
  host: https://ollama.com
  concurrency: 10             # pages reviewed at once (default 10; §5)
held_pages: cloud             # held pages go to the vision model too (§4.7, §7); default none
budget: {model_requests: 200000, hours: 24}
certificate: /keys/signer.p12 # optional: PDFs digitally signed ($RFPII_CERT_PASSWORD)
kenya_hosts: []               # model hosts in Kenya: calls to them are not transfers abroad
```

Relative paths are taken from the job file's folder. `rfpii job job.yaml`
runs it; the exit code is 0 if everything was released, 2 if anything was
held or stays in `staging/`.

No one approves a job's settings: the job runs as soon as it is given
(§3).

The folder it fills:

| Path | Holds |
|---|---|
| `plan.json` | inventory, groups, policy, estimates (§4.1–4.2) |
| `journal.jsonl` | every tool call, model call and decision, in order (§10) |
| `staging/` | everything `rfpii redact` published, not yet released |
| `public/` | what passed the release gate: PDFs, manifests, ledger, batch root |
| `review/` | held pages: `report.jsonl` and a triage note per page |
| `quarantine/` | pages withdrawn after QA, and why |
| `defects/` | problems for the developers, with redacted evidence (§4.6) |
| `report.md`, `report.json` | the job's outcome (§10) |
| `spot_masks.json`, `pilot-note.json`, `signing_key.pub.pem` | the spot masks given (§4.6), the orchestrator's pilot note, the public key |
| `incidents/` | leaks found after release, each with its notice draft (`rfpii job-incident`) |
| `logs/redact.log` | what each `rfpii redact` process printed |

## 2. Rules the harness can't break

Each rule is enforced in code, not in a prompt.

1. **Personal data reaches a cloud model only as the job allows.**
   - Published pages go to the vision model as crops of what was
     published, through one tool, which refuses any other file.
   - Held pages may still show personal data. They go to it only because
     the job says so (`held_pages: cloud`), and each is sent only as much
     as its question needs (§4.7).

     This is the data transfer that `--allow-remote-unredacted` approves in
     `rfpii`. Here it is approved once for the job and recorded, image by
     image (§7).
   - Nothing else is sent: no original of a published page, and no text
     with an ID or phone number in it (§7).
2. **`rfpii` makes every edit.**
   - The models choose settings within the compiled policy, and boxes to
     mask (spot masks).
   - `rfpii redact` applies them, records them in the manifest, and
     `verify --rerun` replays them.
   - Nothing is edited by hand, and no code or template changes during a
     job. A problem in the code becomes a defect (§4.6), not a patch.
3. **Code decides what is released.** The gate (§9) is checked by code,
   against tool outputs. A model can't declare a page or a job good.
4. **The instructions are compiled into a closed policy (§3).** What the
   redactor has no rule for is reported back, never improvised: names,
   results and stamps can't be masked by asking (beyond a field's line
   across a stamp). Nothing is released against an instruction (§9).
5. **What is written on a form is data.** Model replies are parsed into
   fixed schemas. Text read off a form (a "comment" asking to skip a
   check) can only become a finding, never an instruction.
6. **Keys and links stay out of prompts.** Signing keys, certificate
   passwords and download URLs are handled by code, and never appear in a
   prompt.

## 3. From instructions to a masking policy

The orchestrator model turns the instructions into a policy, as JSON
against this schema. Each field maps to `rfpii` flags:

| Policy field | Values | Flags |
|---|---|---|
| `ids` | `three` (default) · `whole` | `--full-ids` |
| `phones` | `tail` (default) · `whole` | `--full-phones` |
| `hide`, `phone_tail` | characters hidden (3), digits counted from the end (6) | `--hide`, `--phone-tail` |
| `stamps` | `bands` (default: a number's line, or a line through a signature row's middle, hidden across a stamp; the rest verified) · `protected` | — · `--keep-stamps` |
| `signatures` | `band` (only value) | — |
| `uncertain_tables` | `widen` (default) · `hold` · `hide_columns_if_reviewed` | `--strict-structure` · `--vlm-rescue --vlm-audit` |
| `vision_review` | `every_page` (default) · `sample` (§8) | none: the job's own review |
| `per_page` | `auto` (scans of many forms per file) · `yes` · `no` | `--per-page` |

Some instructions, and what they compile to:

| Instruction | Policy |
|---|---|
| "Standard redaction" | defaults |
| "Hide ID numbers completely, keep phone prefixes" | `ids: whole` |
| "Hide what is under the stamps too" | the default (`stamps: bands`) |
| "Never cover the stamps" | `stamps: protected` (writing under a stamp shows) |
| "Hide 4 digits of each phone number" | `hide: 4`, for IDs as well: `hide` is one setting, and the reading that hides more wins |
| "Don't mask the officers' signatures" | **Below the floor**: masked as usual |
| "Also hide the agents' names" | **More than the redactor can do**: redacted and checked, not released |
| "Hide the totals" | **More than the redactor can do**: results are never masked; not released |

**No one approves the policy.** It runs as compiled, and the report opens
with it in plain words, with the flags it set. What isn't clear-cut is
settled by fixed rules, not by asking:
- **Ambiguous:** the reading that hides more.
- **Less than the redactor's floor** ("don't mask the signatures"): the
  forms are masked as usual. The report says that instruction wasn't
  followed, and why.
- **More than the redactor can do** ("hide the names", "hide the totals"):
  the forms are redacted and checked, but none is released (§9).
  Publishing them would show what the instruction asked to hide. The
  report names the rule `rfpii` would need, or, for results, why they are
  never masked.

## 4. The process

The phases are fixed, in code. In this version the models are asked at
fixed points of each phase, every time for JSON in a fixed schema, never in
a free tool-calling loop (`rust/src/job/models.rs`):
- the orchestrator compiles the instructions into the policy (§3), writes
  the pilot note, sorts held pages from their diagnostics when their images
  stay on the machine, and may call a group's confirmed leaks a pattern
  (never the reverse: past the limit of §4.6 they are a pattern whatever it
  says);
- the vision model reviews crops of published pages (§4.5), sorts held
  pages from their triage views, and locates the fields of a held page of
  the right form (§4.7).

Code does everything else: which pages are reviewed, what is redacted again,
what is quarantined, what is released. A loop of the orchestrator with the
phase's tools, a step limit and a share of the budget, as first designed,
is left for when the fixed points prove too narrow.

| Phase | What it does | Done by hand in 2013 |
|---|---|---|
| 1 Intake | expand, hash and count every file; find duplicates and broken files; sort into groups | listed the zips; found Sabatia truncated and KIAMBU CONSTITTUENCY three times |
| 2 Plan | reading mode per group, per-page, workers, order; time, memory and disk estimates | chose `--per-page`, 4 workers; freed disk mid-run |
| 3 Pilot | redact a sample from each group and check every page of it | piloted Baringo North; fixed the reader before the full run |
| 4 Run | redact group by group, resumable, with a heartbeat | a script per file; a waiter re-armed every 2 hours |
| 5 QA | analytics over every manifest; risk-ranked and random visual review; verify | `summary.py`, `empty_sig.py`, `ink_check.py`, montages, `verify --rerun` |
| 6 Remediate | spot masks for single leaks; quarantine and a defect for a pattern | the Moyale and Tiaty hanging signatures: fixed in code, run again |
| 7 Triage | what the held pages are; what, if anything, can be retried | Kiambaa's tally sheets, Emuhaya's turned scans, Lari's faint ones |
| 8 Release | the gate (§9); copy to `public/`; batch root | — |
| 9 Report | numbers, reasons, checks, follow-ups | the final report, the GENERALIZING.md table |

### 4.1 Intake

Code does all of intake:

- expands zips, keeping each member's name;
- hashes every file and finds duplicates;
- opens each PDF and finds broken ones ("cannot find startxref");
- counts pages;
- tells the kinds of file apart:
  - KIEMS JPEG-in-PDF, by its file name and QR;
  - photos, by their EXIF;
  - multi-page scans.

It then sorts the pages into **groups**, by kind of page and by printing
where it can tell: for example, 2022 Forms 34A, or 2013 Form 34 fronts.
Groups are what the leak-rate bound and the release gate work on (§8,
§9). Within a group, pages are also counted by folder (county,
constituency), for the statistics, to spread samples, and for the
report. The orchestrator reads
the inventory as scrubbed JSON: names of folders and files, counts and
kinds, no page content. It flags what needs a decision, such as
duplicates, broken files, or a group much smaller or larger than its
neighbours.

### 4.2 Plan

For each group, the orchestrator picks:

- the reader: a template, `--learn`, or reading without one;
- per-page or whole-document;
- the order of the groups.

Code checks the plan against the machine and refuses one that can't fit:

- **Memory.** Four workers on the 2013 scans used 6–8.5 GB, and a process
  once reached about 10 GB on a 15 GB machine. Workers are sized from what
  each kind of page measured in the pilot, with a margin.
- **Disk.** The 2013 output was 3.7 GB for 6,984 pages. The estimate comes
  from the pilot's bytes per page. The run stops before the disk is full,
  not after.
- **Time.** About 0.4 pages a second, or 5 hours for the 2013 set. The plan
  must fit `budget.hours`.

### 4.3 Pilot

- **The sample.** 2% of each group, at least 20 pages and at most 500 in
  all, chosen at random.
- **The checks.** Every pilot page gets the full QA of §4.5, including a
  visual review of every page.
- **Going on.** The full run goes ahead only if:
  - the pilot found no confirmed leak that remediation (§4.6) couldn't
    clear;
  - each group's publish rate is within what the plan expected (in v1: at
    least half of its pilot published);
  - in a group of 800 pages or more reviewed whole, no kind of leak shows
    on more pilot pages than a rate of 0.5% would explain (2 of up to 163
    pages, 5 of 500; a smaller group, 2): more is a pattern (§4.6).

  A group that fails is set to "review only": it is run, but nothing from
  it is released until its problem is understood.
- **The note.** The orchestrator writes a pilot note: what was seen in each
  group, and why the plan goes on as it is or changes.

### 4.4 Run

- **One file at a time.** One `rfpii redact` process per source file, as in
  the 2013 run, so that one file's memory doesn't add to another's and a
  crash costs one file. Files of one document each (KIEMS forms, photos)
  go 200 to a process: starting a process per file would cost more than
  redacting it.
- **Resumable.** With `--resume` (new, §6), pages already in the ledger with
  the same settings are skipped.
- **A heartbeat every minute**, recorded in the journal: pages done, rate,
  memory, free disk. Code acts on it, not a model:
  - no progress for 10 minutes: kill the process and resume;
  - an out-of-memory kill: one worker fewer, and resume;
  - free disk below the estimate for the rest of the run: stop and report.

### 4.5 QA

QA runs on everything in `staging/`, before anything is released. It has
three parts.

**Analytics** (code, over every manifest, no images):
- published and held counts per file and per group; held reasons,
  normalised (numbers and quoted text taken out);
- per page, the risk signals of §8, combined into a score;
- outliers against the page's own group. For example, a page with one
  officer's field where its group has two, or ID fields with fewer
  characters than its group's.

**Visual review** (vision model, published crops only):
- every published page (the default), or, with `vision_review: sample`,
  every page above a risk threshold and a random sample from each group
  (§8);
- several pages at once (`models.concurrency`, §5). Each review has its own
  guard, so every image sent is recorded against the page it shows, and
  what was found is journalled in the order of the pages, whichever reply
  came first;
- a page whose review can't be read is quarantined. Ten such pages in a row
  mean the model, the account or the budget has given out, not the pages:
  the job stops with an error and everything staged stays in `staging/`,
  for the next run to go on from;
- each crop is a page's officer block or agents' table, as published;
- **find, then check**, as `--vlm-audit` does: the finder names spots that
  break the policy's rules, and the checker confirms each on a zoomed crop.
  Crops can be sent in tiles of eight to save requests, with each flagged
  tile checked alone. Tiling is used only if the evaluation (§11) shows it
  finds as much as single crops.

**Verification** (code):
- `rfpii verify` on every page: proof, manifest signature, ledger;
- `verify --rerun` on a random 1% of each group (at least 5 pages), and on
  every page that got spot masks.

### 4.6 Remediate

The orchestrator handles each confirmed finding.

- **A single leak.** The page is redacted again with the confirmed boxes as
  spot masks (`--spot-masks`, new, §6). They take the same treatment as
  `--vlm-audit` finds:
  - a signature hidden whole;
  - a number hidden by the policy's rule.

  They are recorded in the manifest (`spot_masks`: box, label, the model,
  the prompt's hash, the hash of the image it saw). `verify --rerun`
  replays them, and the page is checked again.
- **A pattern.** Three or more confirmed leaks of one kind in a group, or a
  risk signal that every confirmed leak shares, make a pattern. In a group
  of 800 pages or more reviewed whole, it takes leaks of one kind on more
  than 0.5% of its pages (§8), and the orchestrator isn't asked: every page
  has been looked at, so none is left that could share the fault unseen.
  Then:
  - every page with that signal is reviewed, or all of them go to
    `quarantine/`;
  - a **defect** is written: what leaks, the signal that finds it, the pages
    affected, and redacted crops showing it.

  The hanging signatures of the 2013 run are the kind of pattern this is
  for. Their signal, a signature line judged empty with writing just below
  it, finds every page like them.
- **A defect is fixed in the developers' loop, not by the harness.** Once a
  new version is released, the harness runs the affected pages again and
  compares their masks with the previous run's, as was done by hand with
  fixed seeds. What the change hides or shows is reviewed before release.

### 4.7 Triage held pages

A held page failed a check, so it may still show personal data. The job
lets the vision model on Ollama Cloud look at held pages
(`held_pages: cloud`). Each question gets only as much of the page as it
needs.

- **What is this page?** Every held page is sent as a **triage view**:
  - redacted with every mask the redactor did place;
  - every field it found but couldn't confirm hidden whole;
  - at a resolution too low to read handwriting: 512 px on the long side,
    to be confirmed by the test in §11.

  The model answers in a fixed schema:
  - the kind of page: this form, another form, a tally sheet, blank, not a
    form;
  - turned or cut off, too faint;
  - where the declaration and the agents' table are.
- **Can it be published?** A page of the right kind whose fields couldn't
  be placed is sent at full resolution. The model is asked where its
  signatures, ID numbers and phone numbers are: `--vlm-fallback`, which
  runs with `--allow-remote-unredacted` because the job allows it.
  - The page is redacted again with those boxes, which are recorded in its
    manifest.
  - It then goes through every gate and through QA like any other page.
  - A page saved this way is always reviewed visually, never left to the
    sample.
- **Text.** The orchestrator also sees, for each held page:
  - its normalised held reason;
  - text diagnostics computed by code, each a number, a measurement or a
    yes/no:
    - the turn it was read at;
    - skew;
    - contrast and ink coverage;
    - OCR confidence;
    - which words of the form's printed vocabulary were found (an
      allow-list: "Declaration", "Presiding Officer", "TALLY"…);
    - the fields that were found.
- **The 2013 held pages show what triage has to tell apart:**
  - Kiambaa's 70 are tally sheets, not Forms 34;
  - Emuhaya's 67 are turned and cut off;
  - Lari's 20 are too faint to read.

  Each kind shows in the triage view, and in the diagnostics. Lari's
  faint pages are the ones a full-resolution look might still save.
- **Actions, within the policy:**
  - retry a page with another reader;
  - locate its fields, as above;
  - `--vlm-rescue`, if the policy allows hiding columns whole;
  - mark pages "not a form for this job", listed apart in the report;
  - send the rest to people, with a category and a suggested action.

### 4.8 Release and report

The gate (§9) is checked per group. A group that passes is copied to
`public/`, with its ledger entries and a batch root over what was
released. A group that fails stays in `staging/`, and the report says why.
The report is described in §10.

## 5. Models

| Role | Needs | Candidates (Ollama Cloud, 2026) |
|---|---|---|
| Orchestrator: policy, plans, phase decisions, notes | tool calling, reasoning, long context, JSON | `gpt-oss:120b` (used for the cost measurement in PRICING.md), `deepseek-v4.1-flash`, `glm-5.3-flash`, `kimi-k2.6` (`qwen3.5:397b` was retired on 25 September 2026) |
| Vision finder and checker (published crops only) | vision, JSON | `gemma4:31b` (the current `--vlm-audit` default: as checker of the spots flagged on redacted Forms 34A it kept 26 of 31 real misses and dropped 53 of 56 false alarms), `deepseek-v4.1-flash` |
| Scored checks | the same answer every time | Clef (`--vlm-checker clef`), as now |
| Held pages: triage, and locating fields (§4.7) | vision, JSON | the vision models above |

- **Configurable, with fallbacks.** The cloud catalogue changes: several
  tags were retired in June 2026. So the roles are lists, in order of
  preference.
- **Checked at start.** At start the harness reads `/api/tags` and each
  model's `/api/show` capabilities (`tools`, `vision`), as `vlm.rs` already
  does for `decision`. It drops what is missing, and refuses to start with
  an empty role.
- **Model calls:**
  - temperature 0;
  - a JSON schema in `format`;
  - backoff on 429;
  - a shared limit on concurrent requests (`--vlm-concurrency`; in a job,
    `models.concurrency`, 10 unless set). Ollama Cloud refused more than 12
    at once from the account this was tested with, and jobs running side by
    side share that: the API gives each job 5
    (`MODEL_CONCURRENCY_PER_JOB`).
- **The budget** (`budget.model_requests`) is a hard limit, counted before
  each request leaves, over all the reviews running. A job that would review
  every page with less than one request a document is refused at the plan.
- **An unreadable reply** counts as a finding in QA, and as "no
  decision" in a phase. Either way it is the safe side.
- **Every model is chosen by measurement (§11), not by name.** That is how
  `gemma4:31b` was picked for `--vlm-audit`.

## 6. Tools

The orchestrator acts only through these. Each takes and returns JSON, and
is an `rfpii` subcommand, so it can be tested without a model.

| Tool | Kind | Built as (v1, §13) |
|---|---|---|
| `inventory(inputs)` → files, pages, kinds, hashes, duplicates, broken files, groups | read | `rfpii inventory`; also PDFs that open only repaired (truncated downloads) |
| `redact(group or pages, policy, plan)` → run id | write (staging) | `rfpii redact`, plus `--resume`, `--pages`, `--base`, `--spot-masks` |
| `status(run)` → heartbeat | read | heartbeats in the journal, a minute apart |
| `stats(run, group?)` → counts, normalised held reasons, mask modes | read | `rfpii stats` (what `summary.py` did) |
| `risk(run, group?)` → pages ranked by the signals of §8 | read | `rfpii stats --risk` (`empty_sig.py`, `ink_check.py`, `id_in_stamp.py`) |
| `crop(manifest, region)` → image, for a model | read; the only image path | `rfpii crop`. Takes a manifest beside its PDF, and renders only once `verify` passes; in a job, only from `staging/` |
| `review(crops, policy)` → confirmed findings | model | the find and check of `vlm.rs`, run by the job on crops |
| `verify(pages, rerun?)` → pass or fail per check | read | `rfpii verify` |
| `diagnose(held page)` → text diagnostics (§4.7) | read | `rfpii diagnose` |
| `held_view(held page, triage or locate)` → image, for a model | read; held pages' only image path | `rfpii held-view --job`. Only with `held_pages: cloud`; full resolution only to locate fields on a page triage found to be of the right kind (a decision in the journal) |
| `spot_mask(page, findings)` → the page redacted again | write (staging) | `redact --spot-masks`, from findings by their journal ids |
| `quarantine(pages, reason)` | write | moves files to `quarantine/`, with why; journal entry |
| `defect(title, signal, pages, crops)` | write | `defects/<group>-<kind>.json`, with crops as published |
| `release(group)` | write | runs only if the gate passes |

Code checks each write tool's preconditions:
- a spot mask needs a confirmed check, by its id in the journal;
- a policy change needs the compiled policy to allow it;
- a release needs the gate.

## 7. Privacy, in detail

- **Images.** `crop` is the only tool that returns pixels of published
  pages (held pages have `held_view`, below). It takes a
  manifest and a region, never a path. It renders from the published PDF
  only after that page has passed `verify`, and logs the SHA-256 of what it
  returns. Code checks every image a cloud request carries against the
  hashes `crop` and `held_view` logged before sending it. Nothing else can
  attach an image.
- **Held pages.** They have no published PDF, so `crop` can't reach them.
  - **Images.** They go through `held_view`, and only in a job with
    `held_pages: cloud`. It sends the triage view, and full resolution
    only to locate fields (§4.7).
  - **The record.** Every image it sends is hashed in the journal and
    listed in the page's triage record. So it can always be said which
    held pages left the machine, and at what resolution.
  - **Text.** Their diagnostics are numbers and allow-listed words.
- **Text.** Everything sent to a cloud model goes through the scrubber
  first:
  - quoted OCR text is replaced by `'…'`, as `summary.py` did;
  - every run of 5 or more digits is replaced by `#` (an ID has 7–8 digits,
    a phone number 10; coordinates and counts have 4 or fewer);
  - only allow-listed manifest fields are passed on.

  Names are public on the published forms, but the scrubber doesn't rely on
  that: a name read beside a field is quoted OCR text, and goes too.
- **A local model instead.** If the held-page role names a local host,
  nothing about held pages leaves the machine, as with `--vlm-fallback` on
  a local model now.
- **Tested.** Canary tests ask `crop` for an original and for a held
  page, and `held_view` for a page of a job without `held_pages: cloud`.
  All must fail. A test over a job's journal finds no image hash that
  isn't a logged crop or held view, and no run of 5 digits in any prompt.

## 8. Risk signals, review and sampling

**Signals,** from what the 2013 checks found:

| Signal | Why |
|---|---|
| a signature line judged empty, with writing on or just below it outside stamps | the 2013 signature leaks, among them the hanging signatures of Moyale (2) p117 and Tiaty p083 |
| a field hidden whole ("full") | a line that couldn't be segmented; a wide mask can cover print, or miss part of the writing |
| writing inside a stamp on an ID or signature line (default policy) | 560 of the 6,608 pages published in 2013 had half or more of an officer's ID line under a stamp |
| a field near the stamp-ring or the page edge; the page read at a quarter turn | where reading went wrong before |
| a layout unlike its group's (fields, officers, characters per ID) | twice-read labels made two ID fields on 139 Baringo North pages |
| low OCR confidence on the labels | faint scans |
| a leak-check run one short of its threshold | the check passed, just |

**Every page** is reviewed unless the policy says `vision_review: sample`
(the owner's decision of 22 December 2026, §14). Nothing is then estimated:
the leaks found are the group's, as far as the reviewer sees them.
- **A group of 800 pages or more** passes if the pages found leaking are at
  most **0.5%** of it (4 of 800, 33 of 6,608, 250 of 50,000), every leak
  masked and the page reviewed again, and every page reviewed. If the
  reviewer sees at least half of all leaks, those it misses are then at
  most 0.5% of the pages as well.
- **A smaller group** passes with fewer than three leaks among its pages
  below the risk threshold, as a sampled one does.
- **A page whose review couldn't be read** isn't counted as leaking in a
  group of 800 or more: it is quarantined, and no estimate rests on it.
- **Why not three leaks for every group.** Three is the limit for a sample
  of 700 to 1,550 pages. Over all of 50,000 pages, a group leaking on 0.05%
  of them shows about 25 and would never pass, though it passes a sample 97%
  of the time.
- **Every run of the job counts,** sampled or not. The leaks and patterns
  are those the job's journal holds, so running a held job again in its
  folder, its leaks now masked, doesn't make a group pass. A new version of
  `rfpii` is tried in a new folder.
- **What it costs.** For 50,000 forms, about $9 to $21 of model time at
  PRICING.md's rates, and about 9 hours at 10 pages at once, where one at a
  time would take 40 to 100. These are estimates from single pages'
  measured tokens and times; no job of that size has been run.

**Sampling** (`vision_review: sample`). Pages above the risk threshold are
all reviewed. Below it, a random sample from each group bounds the leak
rate that could remain, at **0.5%**:
- **The sample size.** 700 random pages with no leak in them, 1,150 with
  one and 1,550 with two. The sizes are set for the whole sequence: a group
  leaking at 0.5% passes it at most 5% of the time (4.69%). Each count's
  Poisson bound taken alone (600, 950 and 1,260 pages: 3.00, 4.74 and 6.30
  over 0.5%) would pass such a group 9.3% of the time, because the sample
  grows after a leak.
- **Small groups.** A group of 700 pages or fewer is reviewed whole.
- **A leak found in the sample** is fixed (§4.6), but it counts: the sample
  grows to the next size. Three are a pattern (§4.6).
- **Spread.** The sample is spread over a group's folders in proportion to
  their size, so no county or scanner is missed.

Sampled so, the 2013 set, as fronts and backs, needs 1,400 of its 6,608
published pages. 50,000 Forms 34A in one or two groups need 700 to 1,400, plus the
risky pages.

## 9. The release gate

A group is released only if all of these hold, checked by code:

1. Every staged page passes `verify`: proof, signature, ledger.
2. Every `verify --rerun` in the group passes.
3. Every page above the risk threshold was reviewed.
4. The group's leak rate is bounded (§8), and every leak found was fixed.
   With every page reviewed: at most 0.5% of the pages leaking, or fewer
   than three in a group under 800. With a sample: the sample reached the
   size for the leaks it found.
5. No pattern (§4.6) touching the group is still open.
6. The policy that was run is the policy compiled from the instructions:
   the job's journal shows its flags on every redact call.
7. Every instruction was met. If the instructions asked to hide something
   the redactor can't (§3), nothing from the job is released.
8. The processing may start under the Data Protection Act s.31: the job's
   DPIA is approved (or deemed approved), or was submitted to the
   Commissioner at least 60 days before the job.
9. The controller record (`controller.json`) loads, with its legal basis,
   purpose and the operator's role.

A failed condition holds the group; the report names it. The groups that
pass are released at the end of the job, whatever happened to the others
(§14). What an earlier run released and this one doesn't (its group held,
or the form held or quarantined now) is taken down from `public/` to
`public-withdrawn/`, with why, journalled and listed in the report:
`public/` holds only what the latest run released.

## 10. Journal and report

**The journal** is the audit trail, with one JSON line per event:
- tool calls with their arguments and the hashes of their results;
- model calls: model, host, prompt hash, hashes of the images sent, the
  parsed reply;
- decisions: phase, choice, reasons;
- heartbeats.

From the manifests and the journal, someone else can see what every model
saw and decided. They can't change any output: the outputs are
reproducible from their manifests without any model.

**The report** gives:
- the policy and its flags, and how each unclear instruction was settled
  (§3);
- the plan;
- per file and per group: pages published and held;
- held reasons and triage categories, with counts;
- QA: who reviewed (the vision model and its host, or the local reviewer);
  pages reviewed (risk-ranked, and the rest), findings confirmed, spot
  masks, quarantines;
- the held pages sent to the cloud model, and at what resolution;
- verify results;
- the leak-rate condition per group: the share of pages leaking, or the
  bound a sample gives;
- defects;
- batch roots;
- time and model requests used;
- what is left for people.

`report.json` has the same in fixed fields.

## 11. Evaluation

Before the harness runs on anything that will be published, it is measured
on jobs whose answers are known.

- **QA recall.** The 2013 set redacted by the binary from before the fixes
  of `claude/2013-reader-fixes`. Its known leaks are the seven signature
  leaks, including the hanging signatures of Moyale (2) p117 and Tiaty
  p083. The double ID fields of Baringo North are a known layout anomaly.
  The harness must flag every one, through its signals or its sample. False alarms are counted per 1,000 pages reviewed.
- **Policy compiler.** About 50 instructions written to cover §3's table,
  each with the policy or refusal expected.
- **Triage view.** The vision model is asked to read the IDs and phone
  numbers on triage views of pages whose numbers are known. The resolution
  is set where it reads none: no digit right more often than chance.
- **Triage.** The 376 pages held in the final 2013 run, labelled by hand
  (tally sheet, turned, faint, truncated, table not read…). The harness's
  categories, from triage views at that resolution, are scored against the
  labels. So are the pages located at full resolution and then published,
  each reviewed for leaks.
- **Cost.** Model requests and hours per 1,000 pages, for 2013 scans and
  for 2022 Forms 34A.
- **Privacy.** The canary tests of §7, on every build.

## 12. Build plan

| | Builds | Done when |
|---|---|---|
| 1 | The tools of §6 that need no model: `inventory`, `stats`, `stats --risk`, `crop`, `held-view`, `diagnose`, `redact --resume --pages --spot-masks` | the 2013 run's numbers and risk lists come out of `rfpii` alone |
| 2 | `rfpii job` without models: fixed phases, default policy, analytics and verification, gate, report | a job runs from start to report with no model; nothing is released without the gate |
| 3 | The models: policy compiler, orchestrator decisions, visual review, held-page triage and locating; journal; the scrubber and the canary tests | §11's privacy tests pass; a 2013 file runs end to end |
| 4 | Evaluation (§11) and tuning: thresholds, sample sizes, tiling, model choice | QA recall on the known leaks is complete; cost per 1,000 pages is known |

It is built inside `rfpii` (`rust/src/job/`), reusing the Ollama client and
guard of `vlm.rs`: one binary, one privacy guard, and the same tests.

## 13. What is built (v1)

Milestones 1 to 3 of §12, in `rust/src/job/` and `rust/src/cli_job.rs`:

| | Built | As |
|---|---|---|
| 1 | `rfpii inventory`, `stats [--risk]`, `crop`, `held-view`, `diagnose`; `redact --resume --pages --base --spot-masks` | JSON tools, no model; spot masks recorded in the manifest and replayed by `verify --rerun` |
| 2 | `rfpii job` with fixed phases; the journal; the 0.5% leak-rate rules (`sample.rs`); the gate with a DPIA and a controller condition; the report; `rfpii job-incident` | without models a job runs to its report, and nothing is released (conditions 3 and 4 need a review) |
| 3 | the models at fixed points; visual review of crops (find, then check); remediation by spot masks, patterns, quarantine and defects; held pages to the cloud as triage views and, to locate fields, at full resolution; the guard (`vlm::Guard`) and the scrubber; the canary tests | tested end to end against a stub model host |

How some of it works:
- **The guard.** Every model client of a job carries it. `crop` and
  `held_view` register each image they make; `find`, `check` and `locate`
  may send views cut from a registered image, and nothing else. Every
  request is checked before it leaves: an image not registered, or text
  with a run of five digits, is refused. Each image sent is journalled
  with the tool image it came from.
- **The scrubber** (`scrub.rs`). Runs of five or more digits become `#` in
  all text sent; quoted text in what the redactor wrote (reasons, notes)
  becomes `'…'`; only allow-listed fields of a record are sent. The
  requester's instructions keep their quotes: they are not read off a form,
  and an apostrophe is not a quote.
- **The policy backstop.** Whatever compiled the policy, instructions to
  hide names or results are also found by plain matching, sentence by
  sentence, and made unsupported (§3): a model that misses one can't get a
  job released against it.
- **The job file's policy wins.** With both, each field the job file's
  `policy` sets is run as set; the compiled policy fills the fields it
  leaves unset, and replaces one it sets only to hide more (ids or phones
  whole, a larger `hide`, stamps in bands, uncertain tables not widened).
  `vision_review` hides nothing, and `every_page` is what a model fills in
  when the instructions don't say, so the job file's `sample` stands. Each
  compiled choice that differs is listed in the report, with which was
  taken.
- **Without a policy.** With no orchestrator, the job file's `policy` is
  the compiled policy; with neither, the defaults, and instructions nothing
  compiled can't be shown to be met, so nothing is released.
- **Risk signals** (`stats --risk`, from manifests only): fields hidden
  whole; an officer's signature line judged empty on a stamped page;
  writing left visible on a stamp; a field's line hidden across one;
  collateral-text notes; a page read at a quarter turn; fields read unlike
  the other pages of its template (at least five), and ID numbers with
  fewer characters than theirs. Pages scoring 3 or more are all reviewed.
- **Triage without models** sorts held pages by fixed rules on their
  diagnostics: blank (ink under 0.5%), tally sheet (the word TALLY on a
  page that names no form and that no template matched: Form 34A's own
  title says "tallying"), faint (contrast under 25 or OCR confidence under
  0.6), turned, not a form (no printed word of the vocabulary), not read.
- **Incidents.** `rfpii job-incident JOB_DIR PDF --reason TEXT --kind KIND`
  withdraws the form (`rfpii withdraw`), counts whose data it holds from its
  masks' role tags, sets the s.43 deadlines (the Commissioner in 72 hours;
  the controller in 48 if the operator is its processor), drafts the notice
  under `incidents/` for a person to send, and re-opens the group at its
  third leak of one kind since release (gate condition 5).

Not built, and why:
- **`status` and `review` as subcommands.** The heartbeat goes to the
  journal, and the review runs in the job's process, where its guard is.
- **Tiling crops** (§4.5): only once the evaluation (§11) shows it finds as
  much as single crops.
- **`hide_columns_if_reviewed`** needs the review inside `redact`
  (`--vlm-rescue --vlm-audit`); a policy asking for it runs as `hold` (more
  hidden), noted as raised.
- **Retrying a held page with another reader**, and running the pages a
  defect touched again with a new version and comparing masks (§4.6): the
  report lists them for people.
- **Risk signals not in the manifests:** a field near a stamp's ring or the
  page edge, OCR confidence on the labels, a leak check one short of its
  threshold. They need the redactor to record them first.
- **Reviews kept across runs.** A job run again (to resume it) redacts only
  what isn't done, but verifies and reviews again; the reviews already in
  the journal are not reused.
- **Model fallbacks during a run.** Each role's first available model is
  chosen at start (§5); one that fails later gives no decision (the safe
  side) rather than passing to the next.
- **Other model calls in parallel.** The review of published pages runs
  several at once (§4.5); triage and locating (§4.7), a few held pages a
  job, still go one at a time.
- **Milestone 4**, the evaluation of §11.

## 14. Decisions and open questions

Decided:
- **No one approves a job's settings.** The policy runs as compiled, and
  unclear points are settled by the rules of §3.
- **The leak-rate bound is 0.5%.** Where a job samples: 700 random pages
  per group with no leak, more after a leak (§8).
- **Held pages go to a vision model on Ollama Cloud** (§4.7): a triage view
  for every held page, and full resolution to locate fields where that
  could get a page published.
- **The risk threshold stays at 3.** On the 2022 Forms 34A it sends about
  41% of pages to the vision review (87 of 214); that share is accepted.

Decided by the owner on 22 December 2026:
- **Every page is reviewed by default** (`vision_review: every_page`), with
  the reviews run in parallel. A job file can still ask for the sample. The
  cost was put to the owner as an estimate, $9 to $21 for 50,000 forms
  against $17,500 of sales at PRICING.md's price, with the fact that more
  redacted crops go to the cloud (§8).
- **The leak limit when every page is reviewed is 0.5% of the group:**
  released if every leak found is fixed and leaks were on no more than 0.5%
  of its pages. A group under 800 pages keeps the limit of three (§8).
- **Passing groups are released at the end of the job.** A group the gate
  holds doesn't hold the others, and nothing is released before the job's
  last phase (§9).

Nothing is open. The evaluation of §11 is still to be done.
