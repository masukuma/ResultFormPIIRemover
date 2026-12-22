//! `rfpii job JOB.yaml`: a whole job, in fixed phases (HARNESS.md §4):
//! intake, plan, pilot, run, QA, remediation, triage, release, report.
//! Every tool call, model call and decision goes in the journal. Models
//! are asked at fixed points (`models.rs`); without them the run is
//! deterministic: samples are drawn from a seed the inputs give, and
//! decisions follow fixed rules. Nothing leaves `staging/` but through the
//! release gate.

use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::exec::Redact;
use super::journal::Journal;
use super::models::Models;
use super::plan::{Plan, Unit};
use super::policy::{Note, Policy, Review};
use super::spec::{HeldPages, JobFile};
use super::view::{self, Region};
use super::{inventory, sample, stats};
use crate::legal::Controller;
use crate::templates::Template;

/// Units in one `redact` process, at most, when each is a whole file.
const BATCH: usize = 200;

/// A group whose pilot publishes less than this share is held for review.
pub const PILOT_PUBLISH: f64 = 0.5;

/// What QA found on one document.
#[derive(Serialize, Clone, Debug, Default)]
pub struct Check {
    /// `verify` passed (None: not verified)
    pub verified: Option<bool>,
    pub problems: Vec<String>,
    /// `verify --rerun` passed (None: not re-run)
    pub rerun: Option<bool>,
    pub score: f64,
    pub signals: Vec<String>,
    /// why it was looked at by the vision model: risk, sample, pilot...
    pub reviewed: Option<String>,
    /// confirmed findings, each with its journal id and whether it was fixed
    pub findings: Vec<Value>,
    pub quarantined: Option<String>,
    /// published after its fields were located on it (triage): always
    /// reviewed
    pub located: bool,
}

impl Check {
    /// Findings not fixed yet.
    pub fn open(&self) -> Vec<&Value> {
        self.findings.iter().filter(|f| f["fixed"] != true).collect()
    }
}

/// What a group came to.
#[derive(Serialize, Clone, Debug, Default)]
pub struct GroupState {
    /// set: nothing of the group is released until this is understood
    pub review_only: Option<String>,
    /// documents below the risk threshold, and how many of them were
    /// reviewed at random, with the leaks found; in a large group reviewed
    /// whole (`sample::by_share`), all its documents, those reviewed, and
    /// those leaking
    pub population: usize,
    pub sampled: usize,
    pub sample_leaks: usize,
    pub patterns: Vec<Value>,
    pub released: usize,
    pub gate: Vec<(String, bool, String)>,
    /// what an earlier run released and this one didn't, taken down from
    /// `public/` (document, why, where it went)
    pub withdrawn: Vec<Value>,
}

/// A held page and what triage made of it.
#[derive(Serialize, Clone, Debug)]
pub struct Held {
    pub unit: Unit,
    pub reason: String,
    pub category: String,
    pub action: String,
    pub sent: Vec<Value>,
}

pub struct Job {
    pub spec: JobFile,
    pub dir: PathBuf,
    pub journal: Journal,
    pub(super) exe: PathBuf,
    pub controller: Controller,
    pub(super) key: ed25519_dalek::SigningKey,
    pub models: Option<Models>,
    pub pubkey: PathBuf,
    pub templates: Vec<Template>,
    pub started: String,
    pub inventory: Value,
    pub policy: Policy,
    pub plan: Plan,
    pub checks: BTreeMap<String, Check>,
    pub groups: BTreeMap<String, GroupState>,
    pub held: Vec<Held>,
    /// every held page sent to the cloud model, and the views sent
    pub cloud: Vec<Value>,
    pub stopped: Option<String>,
    pub batch_root: Option<String>,
    /// stage C: the local reviewer, when the job file asks for it
    pub local: Option<std::sync::Arc<crate::nn::Checked>>,
}

/// The folders a job fills (HARNESS.md §1).
pub const FOLDERS: [&str; 5] = ["staging", "public", "review", "quarantine", "defects"];

/// Pages in a row whose review fails before the job stops. A page with no
/// readable review is quarantined, which is right for one page and wrong for
/// a model host that is down, or a budget or an account that has run out:
/// every page left would go the same way.
const UNANSWERED: usize = 10;

/// Something the vision review found still showing on a page (`rect` in
/// page px; None for a reply that couldn't be read).
struct Spot {
    label: String,
    page: usize,
    rect: Option<[f64; 4]>,
    crop: String,
    detail: Value,
}

/// What a vision review needs of the job, shared by those running at once.
struct Look<'a> {
    m: &'a Models,
    journal: &'a Journal,
    templates: &'a [Template],
    pubkey: &'a Path,
    staging: &'a Path,
    ms: &'a crate::masking::MaskSettings,
}

impl Look<'_> {
    /// Crop each page of `u`, register the crop with a guard of this
    /// review's own, review it; what was found.
    fn at(&self, phase: &str, u: &Unit) -> Result<Vec<Spot>> {
        let manifest = u.at(self.staging, ".manifest.json");
        let pages = crate::manifest::read_json(&manifest)?["pages"].as_array().map(|a| a.len()).unwrap_or(1);
        let Some(rv) = self.m.reviewer_alone() else { bail!("no vision model") };
        let Some(guard) = rv.finder.guard.clone() else { bail!("a review needs a guard") };
        let mut out = Vec::new();
        for k in 1..=pages {
            let v = view::crop(&view::CropArgs { manifest: &manifest, region: Region::Declaration, page: k, templates: self.templates, max_side: 1800,
                                                 pubkey: Some(self.pubkey), within: Some(self.staging), format: "jpg" })?;
            let (sha, px) = guard.register(&v.image, &v.encoded)?;
            self.journal.write(phase, "tool", json!({"tool": "crop", "args": {"document": u.name(), "page": k, "region": "declaration"}, "image_sha256": sha, "pixels_sha256": px}))?;
            let page = u.page.unwrap_or(k);
            match self.m.review(&rv, &v, self.ms, &u.name(), page, phase, self.journal) {
                Ok(r) => out.extend(r.found.iter().map(|f| Spot { label: f.label.clone(), page, rect: Some(v.to_page(f.rect)), crop: sha.clone(), detail: r.record["find_prompt_sha256"].clone() })),
                Err(e) => out.push(Spot { label: "unreadable".into(), page, rect: None, crop: sha, detail: json!(format!("{:#}", e)) }),
            }
        }
        Ok(out)
    }
}

impl Job {
    pub fn staging(&self) -> PathBuf {
        self.dir.join("staging")
    }

    pub fn review_dir(&self) -> PathBuf {
        self.dir.join("review")
    }

    /// The last `redact` result of each unit, by name.
    fn results(&self) -> BTreeMap<String, Value> {
        let by_key: BTreeMap<(String, Option<u64>), Value> = stats::last_results(&self.review_dir()).into_iter().map(|r| ((r["file"].as_str().unwrap_or("").to_string(), r["page"].as_u64()), r)).collect();
        self.plan.units().filter_map(|u| by_key.get(&(u.src.clone(), u.page.map(|p| p as u64))).map(|r| (u.name(), r.clone()))).collect()
    }

    /// Whether `u` was quarantined, in this run or an earlier one.
    pub fn quarantined(&self, u: &Unit) -> bool {
        self.checks.get(&u.name()).is_some_and(|c| c.quarantined.is_some()) || u.at(&self.dir.join("quarantine"), ".json").exists()
    }

    /// The units published to staging (and not quarantined), by group.
    pub fn published(&self) -> BTreeMap<String, Vec<Unit>> {
        let results = self.results();
        let mut out: BTreeMap<String, Vec<Unit>> = BTreeMap::new();
        for u in self.plan.units() {
            let ok = results.get(&u.name()).is_some_and(|r| r["ok"] == true) && u.at(&self.staging(), ".manifest.json").exists();
            if ok && !self.quarantined(u) {
                out.entry(u.group.clone()).or_default().push(u.clone());
            }
        }
        out
    }

    /// The units held, with their reasons.
    pub fn held_units(&self) -> Vec<(Unit, String)> {
        let results = self.results();
        self.plan.units().filter_map(|u| results.get(&u.name()).filter(|r| r["ok"] == false).map(|r| (u.clone(), r["reason"].as_str().unwrap_or("").to_string()))).collect()
    }

    pub(super) fn check(&mut self, u: &Unit) -> &mut Check {
        self.checks.entry(u.name()).or_default()
    }

    /// What QA found on `u` so far.
    pub(super) fn looked(&self, u: &Unit) -> Check {
        self.checks.get(&u.name()).cloned().unwrap_or_default()
    }

    /// `redact` for `units`: per source file a process (its pages listed
    /// when page by page), whole files in batches; units already run are
    /// left out unless `again`, and quarantined ones always.
    pub(super) fn redact(&self, phase: &str, units: &[Unit], again: bool) -> Result<()> {
        let results = self.results();
        let todo: Vec<&Unit> = units.iter().filter(|u| (again || !results.contains_key(&u.name())) && !self.quarantined(u)).collect();
        let mut by_page: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
        let mut whole: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
        for u in &todo {
            match u.page {
                Some(k) => by_page.entry((u.src.clone(), u.base.clone())).or_default().push(k),
                None => whole.entry((u.base.clone(), u.group.clone())).or_default().push(u.src.clone()),
            }
        }
        let spots = self.dir.join("spot_masks.json");
        let r = Redact {
            exe: &self.exe,
            common: self.common_flags(spots.exists().then_some(spots.as_path())),
            workers: self.plan.workers,
            journal: &self.journal,
            report: self.review_dir().join("report.jsonl"),
            log: self.dir.join("logs").join("redact.log"),
            disk_floor: Some((todo.len() as f64 * super::plan::BYTES_PER_PAGE, self.dir.clone())),
        };
        for ((src, base), pages) in by_page {
            let extra = vec!["--base".into(), base, "--per-page".into(), "--pages".into(), super::format_pages(&pages)];
            r.run(phase, &[src], &extra)?;
        }
        for ((base, _), srcs) in whole {
            for chunk in srcs.chunks(BATCH) {
                r.run(phase, chunk, &["--base".into(), base.clone()])?;
            }
        }
        Ok(())
    }

    /// The flags every `redact` call of the job carries: its folders, key,
    /// controller, templates, the policy's flags, and spot masks if any.
    fn common_flags(&self, spots: Option<&Path>) -> Vec<String> {
        let p = |x: &Path| x.to_string_lossy().into_owned();
        let mut f: Vec<String> = vec![
            "--templates".into(), p(&self.spec.templates),
            "--out".into(), p(&self.staging()),
            "--review".into(), p(&self.review_dir()),
            "--sign-key".into(), p(&self.spec.sign_key),
            "--controller".into(), p(&self.spec.controller),
            "--resume".into(),
        ];
        match &self.spec.certificate {
            Some(c) => f.extend(["--certificate".into(), p(c)]),
            None => f.push("--no-pdf-signature".into()),
        }
        for h in &self.spec.kenya_hosts {
            f.extend(["--kenya-host".into(), h.clone()]);
        }
        f.extend(self.policy.flags());
        if let Some(n) = self.spec.networks.as_ref().filter(|n| n.second_opinion) {
            f.extend(["--nn-stage-b".into(), p(&n.models)]);
        }
        // stage E: every page read by the networks, the templates a check;
        // the job reviews each page the networks alone decided before it
        // releases it (`qa`). It reads held pages too, so it takes stage D's
        // place
        if let Some(n) = self.spec.networks.as_ref().filter(|n| n.primary) {
            f.extend(["--nn-stage-e".into(), p(&n.models), "--nn-stage-e-job-review".into()]);
            f.extend(["--nn-stage-e-misses".into(), n.misses.clone().unwrap_or_else(|| "union".into())]);
        } else if let Some(n) = self.spec.networks.as_ref().filter(|_| self.spec.held_pages == HeldPages::Local) {
            // stage D: held pages read by the networks; the job reviews each
            // page published so before it releases it (`qa`)
            f.extend(["--nn-stage-d".into(), p(&n.models), "--nn-stage-d-job-review".into()]);
        }
        if self.spec.networks.as_ref().is_some_and(|n| n.unpromoted && (n.second_opinion || n.primary || self.spec.held_pages == HeldPages::Local)) {
            f.push("--nn-unpromoted".into());
        }
        if let Some(s) = spots {
            f.extend(["--spot-masks".into(), p(s)]);
        }
        f
    }

    /// The source of `u` as a file `verify` can read: itself, or a zip's
    /// member written out under the job's `tmp/`.
    fn original(&self, u: &Unit) -> Result<PathBuf> {
        if !u.src.contains(crate::io::ZIP_SEP) {
            return Ok(PathBuf::from(&u.src));
        }
        let ext = Path::new(&u.rel).extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default();
        let p = self.dir.join("tmp").join(format!("{}.{}", u.sha256, ext));
        if !p.exists() {
            std::fs::create_dir_all(p.parent().unwrap())?;
            std::fs::write(&p, crate::io::read_bytes(&u.src)?)?;
        }
        Ok(p)
    }

    /// `verify` on a staged unit against its original, and with `rerun`
    /// the redaction repeated from its manifest.
    pub fn verify(&mut self, phase: &str, u: &Unit, rerun: bool) -> Result<bool> {
        let orig = self.original(u)?;
        let ledger = self.staging().join("ledger.jsonl");
        let rep = crate::verify::verify(&crate::verify::VerifyArgs {
            redacted: &u.at(&self.staging(), ".pdf"),
            manifest: None,
            original: Some(&orig),
            pubkey: Some(&self.pubkey),
            ledger: Some(&ledger),
            overlay_dir: None,
            rerun_templates: rerun.then_some(self.spec.templates.as_path()),
            trust: &[],
        })?;
        let problems: Vec<String> = rep.checks.iter().filter(|(ok, _)| !ok).map(|(_, m)| m.clone()).collect();
        self.journal.tool(phase, "verify", json!({"document": u.name(), "rerun": rerun}), &json!({"ok": rep.ok(), "failed": problems}))?;
        let c = self.check(u);
        if rerun {
            c.rerun = Some(rep.ok());
        }
        c.verified = Some(c.verified.unwrap_or(true) && rep.ok());
        c.problems.extend(problems);
        Ok(rep.ok())
    }

    /// The risk signals of every staged page, onto the checks.
    fn rank(&mut self, phase: &str) -> Result<()> {
        let s = stats::stats(&self.staging(), Some(&self.review_dir()), true)?;
        self.journal.tool(phase, "stats", json!({"out": "staging", "review": "review", "risk": true}), &s)?;
        let by_manifest: BTreeMap<String, Unit> = self.plan.units().map(|u| (u.at(&self.staging(), ".manifest.json").to_string_lossy().into_owned(), u.clone())).collect();
        for r in s["risk"].as_array().into_iter().flatten() {
            if let Some(u) = by_manifest.get(r["manifest"].as_str().unwrap_or("")) {
                let c = self.check(u);
                c.score = c.score.max(r["score"].as_f64().unwrap_or(0.0));
                for sig in r["signals"].as_array().into_iter().flatten().filter_map(Value::as_str) {
                    if !c.signals.iter().any(|x| x == sig) {
                        c.signals.push(sig.to_string());
                    }
                }
            }
        }
        Ok(())
    }

    /// Every unit of `units` checked as QA checks (HARNESS.md §4.5):
    /// verified, the riskiest and a sample reviewed, and `rerun` re-run.
    /// A page stage D read and published is always re-run and reviewed.
    fn qa(&mut self, phase: &str, units: &[Unit], rerun: &BTreeSet<String>) -> Result<()> {
        let mut located = Vec::new();
        for u in units {
            let d = self.read_by_stage_d(u);
            if d {
                self.check(u).located = true;
                located.push(u.clone());
            }
            self.verify(phase, u, d || rerun.contains(&u.name()))?;
        }
        self.review(phase, &located, "located", false)
    }

    /// Whether a page of a staged unit was decided by the networks alone:
    /// read by stage D (its manifest records `nn_stage_d`), or by stage E
    /// where the templates could not read it (`nn_stage_e`, its check's
    /// templates not ok).
    fn read_by_stage_d(&self, u: &Unit) -> bool {
        crate::manifest::read_json(&u.at(&self.staging(), ".manifest.json"))
            .map(|m| {
                m["pages"].as_array().into_iter().flatten().any(|p| p.get("nn_stage_d").is_some() || p.get("nn_stage_e").is_some_and(|e| e["check"]["templates"]["ok"] != true))
            })
            .unwrap_or(false)
    }

    /// Whether the job has a review: the local reviewer (stage C) or a
    /// vision model.
    fn has_review(&self) -> bool {
        self.local.is_some() || self.models.as_ref().is_some_and(|m| m.has_vision())
    }

    /// The vision review of `units` (HARNESS.md §4.5): each page cropped
    /// from the declaration down, as published and verified, and reviewed;
    /// what the checker confirms is a finding, in the journal and on the
    /// unit's check. A reply that can't be read is a finding too (with no
    /// box). Units already reviewed are not sent again, unless `again`.
    /// Without a review (no vision model, no local reviewer) nothing is
    /// reviewed, and the report says so. The vision model is asked about
    /// `models.concurrency` units at once (`review_many`), the local
    /// reviewer, which uses this machine's cores, about one at a time.
    pub(super) fn review(&mut self, phase: &str, units: &[Unit], why: &str, again: bool) -> Result<()> {
        if !self.has_review() {
            if !units.is_empty() {
                self.journal.decision(phase, "not reviewed", json!(["no vision model in the job"]), json!({"documents": units.len(), "would_be": why}))?;
            }
            return Ok(());
        }
        let todo: Vec<&Unit> = units.iter().filter(|u| again || self.checks.get(&u.name()).is_none_or(|c| c.reviewed.is_none())).collect();
        if let Some(c) = self.local.clone() {
            for u in todo {
                self.review_local(phase, u, why, &c)?;
            }
            return Ok(());
        }
        self.review_many(phase, &todo, why)
    }

    /// The vision review of `todo`, `models.concurrency` units at once. Each
    /// call is journalled, and its transfer recorded, as it is made; what
    /// was found goes in the journal and on the checks in the order of
    /// `todo`, so the findings and what follows from them don't depend on
    /// which reply came first. An error (a page that no longer verifies, a
    /// record that can't be written) stops the rest, and so do
    /// `UNANSWERED` pages in a row without a review.
    fn review_many(&mut self, phase: &str, todo: &[&Unit], why: &str) -> Result<()> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
        let (staging, ms) = (self.staging(), self.policy.mask());
        let workers = self.spec.models.concurrency.clamp(1, todo.len().max(1));
        let Job { models: Some(m), journal, templates, pubkey, checks, .. } = self else { return Ok(()) };
        let look = Look { m, journal, templates, pubkey, staging: &staging, ms: &ms };
        let model = m.reviewer.as_ref().map(|r| r.finder.s.model.clone());
        let (next, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            for _ in 0..workers {
                let (tx, look, next, stop) = (tx.clone(), &look, &next, &stop);
                s.spawn(move || {
                    while !stop.load(SeqCst) {
                        let i = next.fetch_add(1, SeqCst);
                        let Some(u) = todo.get(i) else { break };
                        let r = look.at(phase, u);
                        if r.is_err() {
                            stop.store(true, SeqCst);
                        }
                        if tx.send((i, r)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            // replies ahead of their turn wait for it
            let mut early: BTreeMap<usize, Result<Vec<Spot>>> = BTreeMap::new();
            let (mut turn, mut unanswered) = (0, 0);
            let done = || -> Result<()> {
                for (i, r) in rx {
                    early.insert(i, r);
                    while let Some(r) = early.remove(&turn) {
                        let u = todo[turn];
                        turn += 1;
                        let c = checks.entry(u.name()).or_default();
                        let spots = r?;
                        let failed = spots.iter().find(|f| f.rect.is_none()).map(|f| f.detail.clone());
                        unanswered = if failed.is_some() { unanswered + 1 } else { 0 };
                        if unanswered >= UNANSWERED {
                            bail!("{} pages in a row could not be reviewed (the last: {}); nothing staged is lost: run the job again once the vision model answers, or with a larger budget", unanswered, failed.unwrap_or_default().as_str().unwrap_or(""));
                        }
                        for f in spots {
                            let id = journal.decision(phase, "finding", json!([format!("the checker confirmed a {} still showing", f.label)]), json!({"document": u.name(), "page": f.page, "label": f.label, "box": f.rect, "crop_sha256": f.crop}))?;
                            c.findings.push(json!({"id": id, "label": f.label, "page": f.page, "box": f.rect, "crop_sha256": f.crop, "model": model, "detail": f.detail, "fixed": false}));
                        }
                        c.reviewed = Some(why.to_string());
                    }
                }
                Ok(())
            };
            // (`done` ends with the channel, or at the first error)
            let r = done();
            if r.is_err() {
                stop.store(true, SeqCst);
            }
            r
        })
    }

    /// The local review of `u` (stage C): each page as published and
    /// verified, whole, read by M1 and M2 and each field checked by R1, on
    /// this machine; finds from the declaration down count, as the vision
    /// review looks there. Nothing is sent anywhere, so nothing is spent.
    fn review_local(&mut self, phase: &str, u: &Unit, why: &str, c: &crate::nn::Checked) -> Result<()> {
        let manifest = &u.at(&self.staging(), ".manifest.json");
        let m = crate::manifest::read_json(manifest)?;
        let pages = m["pages"].as_array().map(|a| a.len()).unwrap_or(1);
        for k in 1..=pages {
            let v = view::crop(&view::CropArgs { manifest, region: Region::Page, page: k, templates: &self.templates, max_side: i32::MAX,
                                                 pubkey: Some(&self.pubkey), within: Some(&self.staging()), format: "jpg" })?;
            let (w, h) = (opencv::prelude::MatTraitConst::cols(&v.image), opencv::prelude::MatTraitConst::rows(&v.image));
            let area = view::region_rect(Region::Declaration, &m["pages"][k - 1], &self.templates, w, h);
            let at = u.page.unwrap_or(k);
            // the comments box's policy reads the writing showing on the
            // published page (the manifest's blocks, template and alignment)
            let pg = crate::nn::ReviewPage::from_manifest(&v.image, &m["pages"][k - 1], &self.templates).ok();
            let found: Vec<(String, Option<[f64; 4]>, Value)> = match crate::nn::review(c, &v.image, pg.as_ref()) {
                Ok(r) => {
                    self.journal.write(phase, "tool", json!({"tool": "local review", "args": {"document": u.name(), "page": at}, "area": area, "reply": r.record}))?;
                    r.found.iter().filter(|f| crate::nn::centre_in(&f.rect, area)).map(|f| (f.label.clone(), Some(v.to_page(f.rect)), json!("local reviewer"))).collect()
                }
                Err(e) => vec![("unreadable".to_string(), None, json!(format!("{:#}", e)))],
            };
            let model = json!(c.r1.as_ref().map(|r| format!("R1 {}", r.version())));
            for (label, rect, detail) in found {
                let id = self.journal.decision(phase, "finding", json!([format!("the local reviewer confirmed a {} still showing", label)]), json!({"document": u.name(), "page": at, "label": label, "box": rect, "image_sha256": v.sha256}))?;
                self.check(u).findings.push(json!({"id": id, "label": label, "page": at, "box": rect, "crop_sha256": v.sha256, "model": model, "detail": detail, "fixed": false}));
            }
        }
        self.check(u).reviewed = Some(why.to_string());
        Ok(())
    }

    /// Phase 3: a sample of each group redacted first and checked whole.
    fn pilot(&mut self) -> Result<()> {
        let sizes = sample::pilot_sizes(&self.plan.groups.iter().map(|g| g.units.len()).collect::<Vec<_>>());
        let mut picked: Vec<Unit> = Vec::new();
        for (g, &k) in self.plan.groups.iter().zip(&sizes) {
            let items: Vec<(String, Unit)> = g.units.iter().map(|u| (u.folder.clone(), u.clone())).collect();
            picked.extend(sample::spread(&items, k, sample::seed(self.plan.seed, &format!("pilot:{}", g.id))));
        }
        self.journal.decision("pilot", "sample", json!([format!("2% of each group, at least 20, at most 500 in all: {} documents", picked.len())]), json!({"documents": picked.iter().map(Unit::name).collect::<Vec<_>>()}))?;
        let t0 = std::time::Instant::now();
        self.redact("pilot", &picked, false)?;
        let secs = t0.elapsed().as_secs_f64();
        let published = self.published();
        let names: BTreeSet<String> = picked.iter().map(Unit::name).collect();
        let pilot_pub: Vec<Unit> = published.values().flatten().filter(|u| names.contains(&u.name())).cloned().collect();
        let all: BTreeSet<String> = pilot_pub.iter().map(Unit::name).collect();
        self.qa("pilot", &pilot_pub, &all)?;
        self.rank("pilot")?;
        let t0 = std::time::Instant::now();
        self.review("pilot", &pilot_pub, "pilot", false)?;
        // the run reviews every page as the pilot did, unless it samples
        let secs = if self.every_page() { secs + t0.elapsed().as_secs_f64() } else { secs };
        self.remediate("pilot")?;
        // going on: a group publishing less than half its pilot, or with a
        // leak remediation couldn't clear, is held for review; the pilot
        // note may hold more, never fewer
        let mut figures = Vec::new();
        for g in self.plan.groups.clone() {
            let tried = picked.iter().filter(|u| u.group == g.id).count();
            let ok = pilot_pub.iter().filter(|u| u.group == g.id && !self.quarantined(u)).count();
            let open = pilot_pub.iter().filter(|u| u.group == g.id).filter(|u| self.checks.get(&u.name()).is_some_and(|c| !c.open().is_empty() || c.quarantined.is_some())).count();
            let rate = if tried == 0 { 1.0 } else { ok as f64 / tried as f64 };
            let why = if rate < PILOT_PUBLISH { Some(format!("its pilot published {} of {} documents", ok, tried)) } else if open > 0 { Some(format!("{} pilot document(s) leaked and couldn't be cleared", open)) } else { None };
            self.journal.decision("pilot", if why.is_some() { "review only" } else { "go on" }, json!([format!("{} of {} pilot documents published", ok, tried)]), json!({"group": g.id}))?;
            let held: Vec<String> = self.held_units().iter().filter(|(u, _)| u.group == g.id).map(|(_, r)| crate::annex::normalise_reason(r)).collect();
            figures.push(json!({"group": g.id, "kind": g.kind, "piloted": tried, "published": ok, "held": tried - ok.min(tried), "held_reasons": held,
                                "at_risk": pilot_pub.iter().filter(|u| u.group == g.id && self.checks.get(&u.name()).is_some_and(|c| c.score >= stats::RISK_THRESHOLD)).count(), "leaks": open}));
            self.groups.entry(g.id.clone()).or_default().review_only = why;
        }
        if let Some(note) = self.models.as_ref().and_then(|m| m.pilot_note(&json!(figures), &self.journal)) {
            for g in note["groups"].as_array().into_iter().flatten().filter(|g| g["go_on"] == false) {
                if let Some(state) = self.groups.get_mut(g["group"].as_str().unwrap_or("")) {
                    state.review_only.get_or_insert_with(|| format!("the pilot note: {}", g["why"].as_str().unwrap_or("")));
                }
            }
            std::fs::write(self.dir.join("pilot-note.json"), serde_json::to_string_pretty(&note)?)?;
        }
        // estimates again, from what the pilot measured
        let bytes: u64 = pilot_pub.iter().map(|u| std::fs::metadata(u.at(&self.staging(), ".pdf")).map(|m| m.len()).unwrap_or(0)).sum();
        if !picked.is_empty() && !pilot_pub.is_empty() {
            self.plan.remeasure(secs / picked.len() as f64, bytes as f64 / pilot_pub.len() as f64, &self.dir);
            self.write_plan()?;
        }
        Ok(())
    }

    fn write_plan(&self) -> Result<()> {
        let plan = json!({
            "schema": "rfpii/job-plan/1",
            "created_at": self.started,
            "held_pages": self.spec.held_pages.name(),
            "templates": self.spec.templates,
            "controller": self.spec.controller,
            "sign_key": self.spec.sign_key,
            "policy": {"compiled": self.policy, "flags": self.policy.flags(), "settings": self.policy.settings(), "words": self.policy.words()},
            "plan": self.plan,
            "inventory": self.inventory,
        });
        std::fs::write(self.dir.join("plan.json"), serde_json::to_string_pretty(&plan)?)?;
        Ok(())
    }

    /// Phase 5: QA over everything staged: risk ranked, every page
    /// verified, a sample of each group re-run, the riskiest pages and a
    /// random sample reviewed.
    fn qa_all(&mut self) -> Result<()> {
        let published = self.published();
        self.rank("qa")?;
        for (gid, units) in &published {
            let n = units.len();
            let items: Vec<(String, Unit)> = units.iter().map(|u| (u.folder.clone(), u.clone())).collect();
            let mut rerun: BTreeSet<String> = sample::spread(&items, sample::rerun_size(n), sample::seed(self.plan.seed, &format!("rerun:{}", gid))).iter().map(Unit::name).collect();
            rerun.extend(units.iter().filter(|u| self.spot_masked(u)).map(Unit::name));
            let todo: Vec<Unit> = units.iter().filter(|u| self.checks.get(&u.name()).is_none_or(|c| c.verified.is_none() || (rerun.contains(&u.name()) && c.rerun.is_none()))).cloned().collect();
            self.qa("qa", &todo, &rerun)?;
            // the riskiest pages, then a random sample of the rest
            let risky: Vec<Unit> = units.iter().filter(|u| self.checks.get(&u.name()).is_some_and(|c| c.score >= stats::RISK_THRESHOLD)).cloned().collect();
            let rest: Vec<(String, Unit)> = items.iter().filter(|(_, u)| !risky.contains(u)).cloned().collect();
            self.review("qa", &risky, "risk", false)?;
            let (sampled, leaks) = self.sample(gid, &rest)?;
            let counted = if sample::by_share(n, self.every_page()) {
                // the whole group, its riskiest pages too
                let looked = units.iter().filter(|u| self.looked(u).reviewed.is_some()).count();
                let leaked = self.leaked();
                (n, looked, self.plan.units().filter(|u| u.group == *gid && leaked.contains_key(&u.name())).count())
            } else {
                (rest.len(), sampled, leaks)
            };
            let state = self.groups.entry(gid.clone()).or_default();
            (state.population, state.sampled, state.sample_leaks) = counted;
        }
        Ok(())
    }

    /// The documents a review confirmed a leak on, and of which kinds, in
    /// this run or an earlier one of the job, from the journal: a held job
    /// run again finds its leaks masked, which doesn't make its groups
    /// cleaner. A page whose review couldn't be read is quarantined, not
    /// released on an estimate, so it isn't one.
    pub(super) fn leaked(&self) -> BTreeMap<String, BTreeSet<String>> {
        let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for e in self.journal.events().iter().filter(|e| e["choice"] == "finding" && e["label"] != "unreadable") {
            if let (Some(d), Some(k)) = (e["document"].as_str(), e["label"].as_str()) {
                out.entry(d.into()).or_default().insert(k.into());
            }
        }
        out
    }

    /// Whether every published page is reviewed (the policy's default), not
    /// the riskiest and a sample.
    pub(super) fn every_page(&self) -> bool {
        self.policy.vision_review == Review::EveryPage && self.has_review()
    }

    /// Why the budget can't take a review of every page, if it can't: a
    /// page the review can't be asked about is quarantined, so a budget
    /// short of one request a page is refused before anything runs.
    fn review_refusal(&self) -> Option<String> {
        let budget = self.spec.budget.model_requests? as usize;
        let n = self.plan.units().count();
        (self.every_page() && self.local.is_none() && budget < n).then(|| format!("reviewing every page takes at least one model request each for {} documents and the budget is {}: raise budget.model_requests, or set policy.vision_review to sample", n, budget))
    }

    /// The random sample of a group's pages below the risk threshold
    /// (HARNESS.md §8): `sample::SAMPLE` pages (700, or all of 700 or
    /// fewer), grown to 1,150 after a leak and 1,550 after two, the new
    /// pages drawn from those not yet drawn; three leaks stop it (a
    /// pattern). Pages reviewed and leaks found among them.
    /// With no review the pages are recorded as not reviewed and nothing is
    /// sampled; the local reviewer, when it is the job's review (stage C),
    /// samples as the vision review does. Under `every_page` all are drawn.
    /// A page an earlier run of the job found leaking counts as it did then.
    fn sample(&mut self, gid: &str, rest: &[(String, Unit)]) -> Result<(usize, usize)> {
        if !self.has_review() {
            self.review("qa", &rest.iter().map(|(_, u)| u.clone()).collect::<Vec<_>>(), "sample", false)?;
            return Ok((0, 0));
        }
        let (every, before) = (self.every_page(), self.leaked());
        let mut drawn: Vec<Unit> = Vec::new();
        let mut leaks = 0;
        loop {
            let want = if every { Some(rest.len()) } else { sample::sample_size(rest.len(), leaks) };
            let Some(k) = want.filter(|&k| k > drawn.len()) else { break };
            let left: Vec<(String, Unit)> = rest.iter().filter(|(_, u)| !drawn.contains(u)).cloned().collect();
            let more = sample::spread(&left, k - drawn.len(), sample::seed(self.plan.seed, &format!("review:{}:{}", gid, drawn.len())));
            self.review("qa", &more, if every { "every page" } else { "sample" }, false)?;
            drawn.extend(more);
            leaks = drawn.iter().filter(|u| !self.looked(u).findings.is_empty() || before.contains_key(&u.name())).count();
            let (choice, how) = if every { ("every page", "below the risk threshold reviewed") } else { ("sample", "reviewed at random") };
            self.journal.decision("qa", choice, json!([format!("{} of {} pages {}, {} with leaks", drawn.len(), rest.len(), how, leaks)]), json!({"group": gid}))?;
        }
        Ok((drawn.len(), leaks))
    }

    /// Whether spot masks were given for `u`.
    fn spot_masked(&self, u: &Unit) -> bool {
        let spots = crate::process::read_spot_masks(&self.dir.join("spot_masks.json")).unwrap_or_default();
        spots.iter().any(|s| s["sha256"].as_str() == Some(u.sha256.as_str()) && u.page.is_none_or(|p| s["page"].as_u64() == Some(p as u64)))
    }

    /// Phases 1 and 2, intake and plan, from a job file: the job's folders,
    /// its controller record and key checked, its models chosen.
    pub fn start(job_file: &Path, exe: &Path) -> Result<Job> {
        let spec = JobFile::load(job_file)?;
        let dir = spec.outputs.clone();
        for f in FOLDERS {
            std::fs::create_dir_all(dir.join(f))?;
        }
        let journal = Journal::open(&dir.join("journal.jsonl"))?;
        let controller = Controller::load(&spec.controller).context("the job's controller record")?;
        let key = crate::manifest::load_private(&spec.sign_key)?;
        let pubkey = dir.join("signing_key.pub.pem");
        std::fs::write(&pubkey, ed25519_dalek::pkcs8::EncodePublicKey::to_public_key_pem(&key.verifying_key(), ed25519_dalek::pkcs8::spki::der::pem::LineEnding::LF).map_err(|e| anyhow::anyhow!("{e}"))?)?;
        let templates = super::templates(&spec.templates)?;
        let started = crate::process::utc_now();
        journal.write("intake", "start", json!({"job": job_file, "held_pages": spec.held_pages.name(), "controller_sha256": controller.sha256}))?;
        // 1 intake
        let inv = inventory::inventory(&spec.inputs)?;
        journal.tool("intake", "inventory", json!({"inputs": spec.inputs}), &inv)?;
        // 2 plan: the models, the policy, then the groups
        let models = Models::start(&spec, &journal, dir.join("staging").join("transfers.jsonl"))?;
        let (policy, by) = Self::policy(&spec, models.as_ref(), &journal)?;
        journal.decision("plan", "policy", json!(policy.words()), json!({"policy": policy, "flags": policy.flags(), "compiled_by": by}))?;
        let plan = Plan::new(&inv, &policy, &spec.templates, &dir);
        for g in &plan.groups {
            journal.decision("plan", if g.per_page { "page by page" } else { "whole files" }, json!([format!("{} {} documents", g.units.len(), g.kind)]), json!({"group": g.id}))?;
        }
        let local = Self::networks(&spec, &journal)?;
        Ok(Job { spec, dir, journal, exe: exe.to_path_buf(), controller, key, models, pubkey, templates, started, inventory: inv, policy, plan, checks: BTreeMap::new(), groups: BTreeMap::new(), held: vec![], cloud: vec![], stopped: None, batch_root: None, local })
    }

    /// The job's own networks (NEURAL.md §7), checked against the registry
    /// before anything runs: stage B's models (its `redact` calls load them
    /// again), and the local reviewer, loaded here.
    fn networks(spec: &JobFile, journal: &Journal) -> Result<Option<std::sync::Arc<crate::nn::Checked>>> {
        let Some(n) = &spec.networks else { return Ok(None) };
        let reg = crate::nn::registry()?;
        if n.second_opinion {
            let c = crate::nn::check(&n.models, &reg, "B", false, n.unpromoted)?;
            journal.decision("plan", "stage B", json!(["rfpii's own networks add masks where they find a field the pipeline left visible (the union of both)"]), c.record())?;
        }
        if n.primary {
            let c = crate::nn::check_with(&n.models, &reg, "E", false, true, n.unpromoted)?;
            journal.decision(
                "plan",
                "stage E",
                json!(["rfpii's own networks read every page on this machine, the templates checking them: a block the templates black and the networks don't is masked too or the page held; a page the networks alone decide is always reviewed"]),
                json!({"models": c.record(), "misses": n.misses.clone().unwrap_or_else(|| "union".into())}),
            )?;
        } else if spec.held_pages == HeldPages::Local {
            let c = crate::nn::check_with(&n.models, &reg, "D", false, true, n.unpromoted)?;
            journal.decision("plan", "stage D", json!(["held pages are read by rfpii's own networks on this machine; a page published so is always reviewed"]), c.record())?;
        }
        if !n.local_review {
            return Ok(None);
        }
        let c = crate::nn::check(&n.models, &reg, "C", true, n.unpromoted)?;
        crate::nn::with_nets(&c, |_| Ok(()))?;
        journal.decision("plan", "stage C", json!(["the local reviewer reviews published pages in place of the vision model: nothing is sent abroad"]), c.record())?;
        Ok(Some(std::sync::Arc::new(c)))
    }

    /// The policy (HARNESS.md §3): compiled by the orchestrator from the
    /// instructions if there are both, under the job file's policy (what
    /// the operator wrote there wins; the compiled policy fills the rest,
    /// and may hide more, never less); else the job file's, or the
    /// defaults. A reply that isn't a policy can't show the instructions
    /// met. Whatever compiled it, instructions to hide names or results are
    /// caught. With what compiled it.
    fn policy(spec: &JobFile, models: Option<&Models>, journal: &Journal) -> Result<(Policy, &'static str)> {
        match models.filter(|m| m.has_orchestrator() && !spec.instructions.trim().is_empty()) {
            Some(m) => {
                let mut p = match m.compile(&spec.instructions, journal) {
                    Some(p) => Policy::with_job_file(p, spec.policy.as_ref())?,
                    None => {
                        let mut p = Policy::without_model("", spec.policy.as_ref())?;
                        p.unsupported.push(Note { instruction: "the instructions as a whole".into(), settled: "the orchestrator's reply could not be read as a policy, so it can't be shown they were met".into() });
                        p
                    }
                };
                p.backstop(&spec.instructions);
                Ok((p, if spec.policy.is_some() { "the orchestrator model, from the instructions, under the job file's policy" } else { "the orchestrator model, from the instructions" }))
            }
            None => Ok((Policy::without_model(&spec.instructions, spec.policy.as_ref())?, if spec.policy.is_some() { "the job file's policy" } else { "the defaults" })),
        }
    }

    /// Phases 3 to 9, from pilot to report; the exit code: 0 if everything
    /// was released, 2 if anything was held or stays in staging.
    pub fn run(&mut self) -> Result<i32> {
        self.write_plan()?;
        match self.plan.refusal(self.spec.budget.hours).or_else(|| self.review_refusal()) {
            Some(why) => {
                self.journal.decision("plan", "stop", json!([why.clone()]), json!({}))?;
                self.stopped = Some(why);
            }
            None => {
                self.pilot()?;
                match self.plan.refusal(self.spec.budget.hours) {
                    Some(why) => {
                        self.journal.decision("pilot", "stop", json!([why.clone()]), json!({}))?;
                        self.stopped = Some(why);
                    }
                    None => {
                        let all: Vec<Unit> = self.plan.units().cloned().collect();
                        self.redact("run", &all, false)?;
                        self.qa_all()?;
                        self.remediate("remediate")?;
                        self.triage()?;
                    }
                }
            }
        }
        super::gate::release(self)?;
        super::report::write(self)?;
        Ok(if self.stopped.is_none() && self.held.is_empty() && super::gate::all_released(self) { 0 } else { 2 })
    }

    pub fn key(&self) -> &ed25519_dalek::SigningKey {
        &self.key
    }
}

/// `rfpii job JOB.yaml`.
pub fn run(job_file: &Path, exe: &Path) -> Result<i32> {
    if !job_file.exists() {
        bail!("no job file {}", job_file.display());
    }
    let mut job = Job::start(job_file, exe)?;
    job.run()
}
