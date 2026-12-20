//! One document, start to finish, with the evidence to back it.
//!
//! Used by `rfpii redact` (on worker threads) and by `rfpii verify --rerun`,
//! which repeats a redaction from its manifest and must get the same result.

use anyhow::Result;
use opencv::core::Mat;
use opencv::prelude::*;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

use crate::align::AlignSettings;
use crate::io::{self, PageImage, SourcePage};
use crate::kiems;
use crate::masking::MaskSettings;
use crate::pipeline::{Found, PageOptions, PageResult};
use crate::proof;
use crate::pyjson::{np_round, round_n};
use crate::pyrand::PyRandom;
use crate::templates::Template;
use crate::util;

pub const SCHEMA: &str = "rfpii/manifest/1";
pub const TOOL_NAME: &str = "resultform-pii";

#[derive(Clone)]
pub struct Config {
    pub templates: String,
    pub out: String,
    pub review: String,
    pub align: AlignSettings,
    pub mask: MaskSettings,
    pub strict_structure: bool,
    pub generic: bool, // read pages no template matches
    /// review every redacted page with `reviewer` before publishing
    pub vlm_audit: bool,
    pub vlm_fallback: bool,
    pub reviewer: Option<std::sync::Arc<crate::vlm::Reviewer>>,
    /// a page whose columns couldn't be placed: those columns hidden whole,
    /// published only if the review then finds nothing
    pub vlm_rescue: bool,
    /// what the review finds is masked and the page reviewed again, this
    /// many times at most
    pub vlm_rounds: usize,
    /// digitally sign the published PDFs with this certificate
    pub pdf_signer: Option<std::sync::Arc<crate::pdfsign::Signer>>,
    /// a decision model (Clef) asked which way up each published page of a
    /// photo with no EXIF orientation tag stands
    pub orient: Option<std::sync::Arc<crate::vlm::Ollama>>,
    /// who publishes and on what legal basis (`controller.json`)
    pub controller: Option<std::sync::Arc<crate::legal::Controller>>,
    /// where every transfer of a page to a model host abroad is recorded
    pub transfers: Option<std::sync::Arc<crate::legal::Transfers>>,
    /// model hosts the operator names as in Kenya (not a transfer abroad)
    pub kenya_hosts: Vec<String>,
    /// manifests of withdrawn forms this run republishes (matched by source
    /// and page)
    pub supersedes: Vec<Value>,
    /// write a redaction notice on each page, below it, outside the image
    pub notice: bool,
    /// boxes to mask as well, each naming its source (SHA-256) and page
    /// (`read_spot_masks`)
    pub spot_masks: Vec<Value>,
    /// stage B (NEURAL.md §7): rfpii's own networks, checked against the
    /// registry, add masks where they find a field the pipeline left
    /// visible (`nn::second_opinion`): the union of both, never less
    pub nn_second_opinion: Option<std::sync::Arc<crate::nn::Checked>>,
    /// stage C: the local reviewer (`nn::review`) reviews in place of the
    /// vision models, with `vlm_audit`: no model call, no transfer abroad
    pub local_review: Option<std::sync::Arc<crate::nn::Checked>>,
    /// stage D (NEURAL.md §7): a page the pipeline holds is read by the
    /// networks (M1 to M4, `held::read_held`), masked from what they read
    /// and published only through every gate, always reviewed
    pub nn_stage_d: Option<std::sync::Arc<crate::nn::Checked>>,
    /// the review stage D needs is the job's (`held_pages: local`), made
    /// before the page is published, not this run's `vlm_audit`
    pub nn_stage_d_job_review: bool,
    /// for measuring stage D (its gate's degraded copies, synthetic
    /// pages): every page is read by it, as if the pipeline held it
    pub nn_stage_d_all: bool,
    /// stage E (NEURAL.md §7): every page is read by the networks (M1 to
    /// M4) and masked from what they read; the templates read it too, as a
    /// check (`held::mask_primary`): a block they black and the networks
    /// don't is masked too or the page held (`nn_stage_e_misses`). A page
    /// the templates can't read is the networks' alone, and always reviewed
    pub nn_stage_e: Option<std::sync::Arc<crate::nn::Checked>>,
    /// the review stage E's pages need is the job's (`networks.primary`)
    pub nn_stage_e_job_review: bool,
    pub nn_stage_e_misses: crate::held::Misses,
}

/// The line written below each published page: that it is a redacted copy,
/// under what law, that the results are unchanged, which original it was
/// made from and how to check it.
pub fn notice_text(controller: Option<&str>, source_sha: &str, out_name: &str) -> String {
    let by = controller.map(|c| format!("Published by {}. ", c)).unwrap_or_default();
    format!(
        "{}REDACTED COPY: personal data masked under Kenya's Data Protection Act 2019; results unchanged. Original SHA-256 {}. Check it: rfpii verify {} --original <the original form>",
        by,
        &source_sha[..16.min(source_sha.len())],
        out_name
    )
}

impl Config {
    /// The settings a manifest records, which `redact --resume` compares
    /// with the rest of `same_run`.
    pub fn settings(&self) -> Value {
        let mut s = json!({"hide": self.mask.hide, "phone_tail": self.mask.phone_tail, "mask_stamps": self.mask.masks_stamps(), "stamps": self.mask.stamps.name(),
               "full_ids": self.mask.full_ids, "full_phones": self.mask.full_phones,
               "strict_structure": self.strict_structure, "generic": self.generic,
               "align": self.align.to_json()});
        // only when on, so a run without it records what it always did
        if let Some(c) = &self.nn_second_opinion {
            s["nn_stage_b"] = c.record();
        }
        if let Some(c) = &self.nn_stage_d {
            s["nn_stage_d"] = c.record();
            s["nn_stage_d"]["review"] = json!(if self.nn_stage_d_job_review { "job" } else { "run" });
            if self.nn_stage_d_all {
                s["nn_stage_d"]["every_page"] = json!(true);
            }
        }
        if let Some(c) = &self.nn_stage_e {
            s["nn_stage_e"] = c.record();
            s["nn_stage_e"]["review"] = json!(if self.nn_stage_e_job_review { "job" } else { "run" });
            s["nn_stage_e"]["misses"] = json!(self.nn_stage_e_misses.name());
        }
        s
    }

    /// The review a run makes before it publishes (`--vlm-audit` with its
    /// models and threshold, `--vlm-rescue`, its rounds) and the model that
    /// turns photos upright (`--orient`): a manifest records it, and
    /// `redact --resume` redoes a document reviewed otherwise.
    pub fn review_settings(&self) -> Value {
        let model = |c: &crate::vlm::Ollama| json!({"model": c.s.model, "host": crate::vlm::host_name(&c.s.host), "check_threshold": c.s.check_threshold});
        let mut s = json!({"vlm_audit": self.vlm_audit, "vlm_rescue": self.vlm_rescue, "vlm_rounds": self.vlm_rounds,
               "finder": self.reviewer.as_ref().map(|r| model(&r.finder)), "checker": self.reviewer.as_ref().map(|r| model(&r.checker)),
               "orient": self.orient.as_ref().map(|o| model(o))});
        if let Some(c) = &self.local_review {
            let (find, check) = c.review_thresholds();
            let mut r = c.record();
            r["find_thresholds"] = json!(find);
            r["check_threshold"] = json!(check);
            s["local_review"] = r;
        }
        s
    }

    /// The spot masks for page `at` (as the source numbers it) of the
    /// source with SHA-256 `sha`, as a manifest records them.
    pub fn spots_for(&self, sha: &str, at: usize) -> Vec<Value> {
        self.spot_masks
            .iter()
            .filter(|s| s["sha256"].as_str() == Some(sha) && s["page"].as_u64() == Some(at as u64))
            .map(|s| json!({"label": s["label"], "box": s["box"], "source": s["source"]}))
            .collect()
    }

    /// Record a page sent to a model host, if it is abroad: the transfer's
    /// id and the host's region (local, kenya, foreign).
    pub fn transfer(&self, t: crate::legal::Transfer) -> Result<(Option<String>, &'static str)> {
        let region = crate::legal::host_region(t.host, &self.kenya_hosts);
        let id = match &self.transfers {
            Some(tr) => tr.record(&t, &self.kenya_hosts, self.controller.as_deref())?,
            None => None,
        };
        Ok((id, region))
    }
}

/// Version and exact code revision, so a scrutineer can run the same code.
pub fn tool_info() -> Value {
    let commit = option_env!("RFPII_COMMIT").filter(|c| !c.is_empty());
    json!({"name": TOOL_NAME, "version": env!("CARGO_PKG_VERSION"), "commit": commit})
}

/// The SHA-256 of a run's whole set of templates, each by name and
/// fingerprint (its YAML and reference image), in any order: which
/// template a page matches, and where its fields lie, depend on all of
/// them.
pub fn templates_sha256(templates: &[Template]) -> String {
    let mut v: Vec<(&str, &str)> = templates.iter().map(|t| (t.name.as_str(), t.fingerprint.as_str())).collect();
    v.sort();
    proof::sha256(serde_json::to_string(&v).unwrap_or_default().as_bytes())
}

/// Whether manifest `m` records a run of its document like the one `cfg`
/// would make now, so `redact --resume` may keep it: the same source file
/// (`source_sha`, its SHA-256 now), settings, spot masks, templates (the
/// whole set, by content: `templates_sha`), tool version and review. A
/// manifest from before the templates and review were recorded is never
/// alike: its document is redone.
pub fn same_run(m: &Value, cfg: &Config, templates_sha: &str, source_sha: &str, page: Option<usize>) -> bool {
    let spots = m["pages"].as_array().into_iter().flatten().enumerate().all(|(i, p)| {
        let at = page.unwrap_or(i + 1);
        p["spot_masks"].as_array().cloned().unwrap_or_default() == cfg.spots_for(source_sha, at)
    });
    m["source"]["sha256"].as_str() == Some(source_sha)
        && m["settings"] == cfg.settings()
        && m["tool"] == tool_info()
        && m["templates_sha256"].as_str() == Some(templates_sha)
        && m["review_settings"] == cfg.review_settings()
        && spots
}

/// Where forms taken down from a published folder go: the folder beside
/// it named after it with "-withdrawn", as `rfpii withdraw` does (out of
/// the published folder, and out of whatever reads it).
pub fn withdrawn_dir(root: &Path) -> Result<PathBuf> {
    let root = std::fs::canonicalize(root)?;
    match root.file_name() {
        Some(n) => Ok(root.with_file_name(format!("{}-withdrawn", n.to_string_lossy()))),
        None => anyhow::bail!("{}: no folder beside it to take forms down to", root.display()),
    }
}

/// A file moved from `from` to `to`: renamed, or across file systems
/// copied and then removed.
fn move_file(from: &Path, to: &Path) -> Result<()> {
    if let Some(d) = to.parent() {
        std::fs::create_dir_all(d)?;
    }
    if std::fs::rename(from, to).is_err() {
        std::fs::copy(from, to)?;
        std::fs::remove_file(from)?;
    }
    Ok(())
}

/// Take a published form down: its PDF (`pdf_rel` under `root`), then its
/// manifest, moved to the same place under `withdrawn_dir(root)`, the PDF
/// first, so a failure part way leaves no PDF published without its
/// manifest; and a note beside them, `why` and when. Where they went, or
/// None if neither was there.
pub fn take_down(root: &Path, pdf_rel: &Path, why: &Value) -> Result<Option<PathBuf>> {
    let pdf = root.join(pdf_rel);
    let manifest = pdf.with_extension("manifest.json");
    if !pdf.exists() && !manifest.exists() {
        return Ok(None);
    }
    let to = withdrawn_dir(root)?.join(pdf_rel);
    for (from, dest) in [(&pdf, to.clone()), (&manifest, to.with_extension("manifest.json"))] {
        if from.exists() {
            move_file(from, &dest)?;
        }
    }
    let mut note = why.clone();
    note["at"] = json!(utc_now());
    std::fs::write(to.with_extension("withdrawn.json"), crate::pyjson::pretty(&note, 1, true))?;
    Ok(Some(to))
}

/// Checks across the pages of one document: one form type; exactly one page
/// matching a `once` template (the Form 34B declaration block) per form.
pub fn document_rules(pages: &[PageResult], templates: &[Template]) -> Vec<String> {
    let used: Vec<Option<&Template>> = pages.iter().filter(|p| p.ok).map(|p| templates.iter().find(|t| t.name == p.template)).collect();
    let mut forms: Vec<String> = used.iter().flatten().filter(|t| !t.form.is_empty()).map(|t| t.form.clone()).collect();
    forms.sort();
    forms.dedup();
    let mut problems = Vec::new();
    if forms.len() > 1 {
        problems.push(format!("pages match different forms: {}", forms.join(", ")));
    }
    for form in &forms {
        let blocks: Vec<&Template> = templates.iter().filter(|t| t.once && &t.form == form).collect();
        if blocks.is_empty() {
            continue;
        }
        let found: Vec<String> = used.iter().flatten().filter(|u| u.once && &u.form == form).map(|u| u.name.clone()).collect();
        if found.len() != 1 {
            let names = if found.is_empty() { blocks.iter().map(|t| t.name.clone()).collect::<Vec<_>>().join(" / ") } else { found.join(", ") };
            problems.push(format!("Form {}: declaration block ({}) found on {} pages (expected exactly 1)", form, names, found.len()));
        }
    }
    problems
}

pub struct Outcome {
    pub ok: bool,
    pub report: Value,           // for review/report.jsonl
    pub manifest: Option<Value>, // unsigned; signed by the caller
    pub pdf: Option<Vec<u8>>,
    pub redacted_pages: Vec<Mat>,
    pub source_pages: Vec<SourcePage>,
}

/// `datetime.now(timezone.utc).isoformat(timespec="seconds")`.
pub fn utc_now() -> String {
    utc_at(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0))
}

/// Seconds since 1970 as `utc_now` writes a time.
pub fn utc_at(secs: i64) -> String {
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // civil from days (H. Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}+00:00", y, m, d, rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Where a document's output goes, under the output folder: its source's
/// path with `ext`; for one page of a source, with ".p012" before it.
pub fn output_rel(rel: &str, page: Option<usize>, ext: &str) -> PathBuf {
    match page {
        None => with_suffix(rel, ext),
        Some(k) => with_suffix(rel, &format!(".p{:03}{}", k, ext)),
    }
}

/// `Path(rel).with_suffix(ext)`.
pub fn with_suffix(rel: &str, ext: &str) -> PathBuf {
    let p = Path::new(rel);
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let name = format!("{}{}", stem, ext);
    match p.parent() {
        Some(par) if !par.as_os_str().is_empty() => par.join(name),
        _ => PathBuf::from(name),
    }
}

fn new_seed() -> Result<u64> {
    let mut b = [0u8; 8];
    crate::manifest::getrandom_fill(&mut b)?;
    Ok(u64::from_le_bytes(b) >> 1) // 63 bits
}

fn page_report(p: &PageResult) -> Value {
    let count = |m: &str| p.masks.iter().filter(|r| r.get("mode").and_then(|v| v.as_str()) == Some(m)).count();
    let mut v = json!({"template": p.template, "ok": p.ok, "inliers": p.inliers, "score": round_n(p.score, 3),
                       "reason": p.reason, "ms": round_n(p.ms, 1),
                       "cells": {"partial": count("partial"), "full": count("full"), "empty": count("empty")}});
    if !p.notes.is_empty() {
        v["notes"] = json!(p.notes);
    }
    v
}

/// A template rectangle (x, y, w, h) on a `w` x `h` page aligned by `hh`:
/// the image px x, y, w, h around it, clipped to the page; None if less
/// than 32 px either way is left.
pub fn area_on_page(rect: [f64; 4], hh: &[[f64; 3]; 3], w: i32, h: i32) -> Option<[i32; 4]> {
    let [x, y, rw, rh] = rect;
    let c: Vec<[f64; 2]> = [[x, y], [x + rw, y], [x + rw, y + rh], [x, y + rh]].iter().map(|&q| util::project(hh, q)).collect();
    let x0 = c.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min).max(0.0) as i32;
    let y0 = c.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min).max(0.0) as i32;
    let x1 = (c.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max).ceil() as i32).min(w);
    let y1 = (c.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max).ceil() as i32).min(h);
    (x1 - x0 > 32 && y1 - y0 > 32).then_some([x0, y0, x1 - x0, y1 - y0])
}

/// The part of a page the review looks at: the template's `review_area`
/// where it has one, else the whole page. Image px x, y, w, h.
fn review_area(p: &PageResult, templates: &[Template], w: i32, h: i32) -> [i32; 4] {
    let t = templates.iter().find(|t| t.name == p.template);
    match (t.and_then(|t| t.review_area), p.h) {
        (Some(r), Some(hh)) => area_on_page(r, &hh, w, h).unwrap_or([0, 0, w, h]),
        _ => [0, 0, w, h],
    }
}

/// The spot masks of a `redact --spot-masks` file: a JSON list of boxes,
/// each with the SHA-256 of its source file, the page (from 1, as the
/// source numbers it), a label (signature, id_number, phone_number), a box
/// (image px x0, y0, x1, y1 of the page as stored) and where it came from
/// (`source`: who found it, and on what).
pub fn read_spot_masks(path: &Path) -> Result<Vec<Value>> {
    let v = crate::manifest::read_json(path)?;
    let list = v.as_array().ok_or_else(|| anyhow::anyhow!("{}: a list of spot masks expected", path.display()))?;
    for (i, s) in list.iter().enumerate() {
        let ok = s["sha256"].as_str().is_some_and(|h| h.len() == 64)
            && s["page"].as_u64().is_some_and(|p| p >= 1)
            && crate::vlm::LABELS.contains(&s["label"].as_str().unwrap_or(""))
            && s["box"].as_array().is_some_and(|b| b.len() == 4 && b.iter().all(|x| x.is_number()))
            && !s["source"].is_null();
        if !ok {
            anyhow::bail!("{}: spot mask {} needs sha256, page, label ({}), box [x0, y0, x1, y1] and source", path.display(), i, crate::vlm::LABELS.join(", "));
        }
    }
    Ok(list.clone())
}

/// Share of `f`'s box inside the page's protected stamps.
fn on_stamps(f: &Found, protected: &[Value]) -> f64 {
    let circles: Vec<[f64; 3]> = protected
        .iter()
        .filter(|p| p.get("kind").and_then(|k| k.as_str()) == Some("stamp"))
        .filter_map(|p| {
            let c: Vec<f64> = p.get("circle")?.as_array()?.iter().filter_map(|v| v.as_f64()).collect();
            (c.len() == 3).then(|| [c[0], c[1], c[2]])
        })
        .collect();
    let [x0, y0, x1, y1] = f.rect;
    let mut inside = 0;
    for i in 0..10 {
        for j in 0..10 {
            let (x, y) = (x0 + (x1 - x0) * (i as f64 + 0.5) / 10.0, y0 + (y1 - y0) * (j as f64 + 0.5) / 10.0);
            if circles.iter().any(|c| (x - c[0]).hypot(y - c[1]) <= c[2]) {
                inside += 1;
            }
        }
    }
    inside as f64 / 100.0
}

/// What a run's report says of a page stage D read: M1's answer, how many
/// fields M2 placed, how long the networks took.
fn stage_d_report(r: &crate::held::HeldRead) -> Value {
    json!({"m1": r.m1.to_value(), "fields": r.fields.len(), "results_regions": r.regions.len(), "stamps": r.stamps.len(), "m3_tiles": r.tiles.len(), "ms": round_n(r.ms, 1)})
}

/// The seed of stage E's pass of the templates over a document, apart from
/// the document's own (`process_document`): the check is made once, before
/// any review round, and replays the same.
const STAGE_E_TEMPLATES_SEED: u64 = 0x5354_4147_4545_0001;

/// `page`: only that page of the source (from 1) is the document (a
/// scanned batch of many forms, each page published on its own).
///
/// `replay`: the manifest of an earlier run of this document, whose review
/// findings, columns hidden whole and turns are applied again instead of
/// asking any model (a re-run must give the same output).
#[allow(clippy::too_many_arguments)]
pub fn process_document(src: &str, rel: &str, page: Option<usize>, templates: &[Template], cfg: &Config, seed: Option<u64>, data: Option<Vec<u8>>, replay: Option<&Value>) -> Result<Outcome> {
    let data = match data {
        Some(d) => d,
        None => io::read_bytes(src)?,
    };
    let source_sha = proof::sha256(&data);
    let mut report = json!({"file": src, "ok": false, "sha256": source_sha});
    let (pages, of) = match page {
        None => (io::source_pages(src, Some(&data))?, None),
        Some(k) => {
            report["page"] = json!(k);
            let (p, n) = io::source_page(src, &data, k)?;
            (vec![p], Some(n))
        }
    };
    // pages as the source numbers them
    let number = |i: usize| page.unwrap_or(i + 1);
    if pages.is_empty() {
        report["reason"] = json!("no pages");
        return Ok(Outcome { ok: false, report, manifest: None, pdf: None, redacted_pages: vec![], source_pages: vec![] });
    }

    // Recorded seed: the hidden characters are random, and the same seed
    // (with the same code, templates and input) reproduces the same output.
    let seed = match seed {
        Some(s) => s,
        None => new_seed()?,
    };
    opencv::core::set_rng_seed((seed % (1u64 << 31)) as i32)?;

    let stem = Path::new(rel).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let name = kiems::parse_name(&stem);
    let payload = kiems::decode_qr(&util::gray(&pages[0].pixels)?);
    let qr = payload.as_deref().map(kiems::parse_qr).unwrap_or_else(|| json!({}));
    let qr_empty = qr.as_object().map(|m| m.is_empty()).unwrap_or(true);
    let form: Option<String> = qr.get("form").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(String::from).or_else(|| name.as_ref().map(|n| n.form.clone()));
    let meta = json!({"form": form, "kiems": name.as_ref().map(|n| n.to_value()), "qr": payload,
                      "qr_fields": if qr_empty { Value::Null } else { qr.clone() }});
    for (k, v) in meta.as_object().unwrap() {
        report[k] = v.clone();
    }

    let pixels: Vec<Mat> = pages.iter().map(|p| p.pixels.clone()).collect();
    let n = pixels.len();
    let mut found: Vec<Vec<Found>> = vec![vec![]; n];
    let mut whole: Vec<Vec<String>> = vec![vec![]; n];
    // stage B's finds, and what it read on each page
    let mut nn_found: Vec<Vec<Found>> = vec![vec![]; n];
    let mut nn_pages: Vec<Option<Value>> = vec![None; n];
    // stage D: what the networks read on each held page
    let mut nn_d: Vec<Option<crate::held::HeldRead>> = vec![None; n];
    // spot masks: given for this run, or recorded by the one replayed
    let mut spots: Vec<Vec<Value>> = (0..n).map(|i| cfg.spots_for(&source_sha, number(i))).collect();
    if let Some(m) = replay {
        for (i, p) in m["pages"].as_array().into_iter().flatten().enumerate().take(n) {
            found[i] = p["vlm_found"].as_array().map(|a| a.iter().filter_map(Found::from_value).collect()).unwrap_or_default();
            whole[i] = p["whole_columns"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
            spots[i] = p["spot_masks"].as_array().cloned().unwrap_or_default();
            nn_found[i] = p["nn_found"].as_array().map(|a| a.iter().filter_map(Found::from_value).collect()).unwrap_or_default();
            nn_pages[i] = p.get("nn").cloned();
            nn_d[i] = p.get("nn_stage_d").and_then(|d| crate::held::HeldRead::from_value(&d["read"]));
        }
    }
    let spot_found: Vec<Vec<Found>> = spots.iter().map(|s| s.iter().filter_map(Found::from_value).collect()).collect();
    // Stage E (NEURAL.md §7): every page read by the networks (or the reads
    // a manifest recorded), and the templates' pass over the same pages, the
    // check, made once with a seed of its own and without the review's finds
    // (the networks' masks take those), so every round and a replay see the
    // same check.
    let mut nn_e: Vec<Option<crate::held::HeldRead>> = vec![None; n];
    match (replay, cfg.nn_stage_e.as_deref()) {
        (Some(m), _) => {
            for (i, p) in m["pages"].as_array().into_iter().flatten().enumerate().take(n) {
                nn_e[i] = p.get("nn_stage_e").and_then(|d| crate::held::HeldRead::from_value(&d["read"]));
            }
        }
        (None, Some(c)) => {
            for i in 0..n {
                nn_e[i] = Some(crate::held::read_held(c, &pixels[i])?.as_recorded());
            }
        }
        _ => {}
    }
    let e_templates: Vec<Option<PageResult>> = if nn_e.iter().any(|r| r.is_some()) {
        let es = seed ^ STAGE_E_TEMPLATES_SEED;
        let mut trng = PyRandom::new(es);
        opencv::core::set_rng_seed((es % (1u64 << 31)) as i32)?;
        let po = PageOptions { form: form.clone(), strict: cfg.strict_structure, generic: cfg.generic, ..Default::default() };
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(if nn_e[i].is_some() { Some(crate::pipeline::redact_page_at(&pixels[i], i, templates, &cfg.align, &cfg.mask, &mut trng, &po)?) } else { None });
        }
        v
    } else {
        (0..n).map(|_| None).collect()
    };
    // what each run's check found on each page stage E read
    let e_checks: std::cell::RefCell<Vec<Option<Value>>> = std::cell::RefCell::new(vec![None; n]);
    // Every pass starts from the seed: the output depends only on the seed
    // and what is masked, however many passes the review took. Spot masks
    // are masked as the review's finds are.
    // Stage D's pages are masked from what the networks read, after the
    // rest, from the same seed (`held::mask_held`); the templates are not
    // tried on them again.
    let run = |found: &[Vec<Found>], nn: &[Vec<Found>], whole: &[Vec<String>], d: &[Option<crate::held::HeldRead>]| -> Result<Vec<PageResult>> {
        let mut rng = PyRandom::new(seed);
        opencv::core::set_rng_seed((seed % (1u64 << 31)) as i32)?;
        let found: Vec<Vec<Found>> = found.iter().zip(nn).zip(&spot_found).map(|((f, b), s)| f.iter().chain(b).chain(s).cloned().collect()).collect();
        let po = PageOptions { form: form.clone(), strict: cfg.strict_structure, generic: cfg.generic, found, whole: whole.to_vec(), ..Default::default() };
        let mut doc: Vec<Option<PageResult>> = Vec::with_capacity(pixels.len());
        for (i, p) in pixels.iter().enumerate() {
            doc.push(if d[i].is_none() && nn_e[i].is_none() { Some(crate::pipeline::redact_page_at(p, i, templates, &cfg.align, &cfg.mask, &mut rng, &po)?) } else { None });
        }
        for (i, r) in d.iter().enumerate() {
            if let (Some(r), None) = (r, &nn_e[i]) {
                let t = templates.iter().find(|t| t.name == r.m1.printing && form.as_ref().is_none_or(|f| &t.form == f));
                doc[i] = Some(crate::held::mask_held(&pixels[i], r, &po.found[i], t, &cfg.mask, &mut rng, po.verify)?);
            }
        }
        let mut checks: Vec<Option<Value>> = vec![None; pixels.len()];
        for (i, r) in nn_e.iter().enumerate() {
            if let (Some(r), Some(tp)) = (r, &e_templates[i]) {
                let t = templates.iter().find(|t| t.name == r.m1.printing && form.as_ref().is_none_or(|f| &t.form == f));
                let chk = crate::held::TemplateCheck { page: tp, misses: cfg.nn_stage_e_misses };
                let (page, rec) = crate::held::mask_primary(&pixels[i], r, &po.found[i], t, &cfg.mask, &mut rng, po.verify, &chk)?;
                doc[i] = Some(page);
                checks[i] = Some(rec);
            }
        }
        *e_checks.borrow_mut() = checks;
        Ok(doc.into_iter().map(|p| p.expect("every page masked")).collect())
    };
    // with --nn-stage-d-all every page is read by stage D from the start
    if let (Some(c), None, true) = (cfg.nn_stage_d.as_deref(), replay, cfg.nn_stage_d_all) {
        for i in 0..n {
            nn_d[i] = Some(crate::held::read_held(c, &pixels[i])?.as_recorded());
        }
    }
    let mut doc = run(&found, &nn_found, &whole, &nn_d)?;

    // Stage D (NEURAL.md §7): each page the pipeline holds is read by the
    // networks and masked from what they read; it publishes only through
    // every gate, and is always reviewed: by this run's review, or the
    // job's (`held_pages: local`).
    let mut nn_d_held: Vec<String> = Vec::new();
    if let (Some(c), None) = (cfg.nn_stage_d.as_deref(), replay) {
        let held: Vec<usize> = (0..n).filter(|&i| nn_d[i].is_none() && !doc[i].ok).collect();
        if !held.is_empty() {
            for &i in &held {
                nn_d[i] = Some(crate::held::read_held(c, &pixels[i])?.as_recorded());
            }
            doc = run(&found, &nn_found, &whole, &nn_d)?;
        }
    }
    let reviewed_here = cfg.vlm_audit && (cfg.reviewer.is_some() || cfg.local_review.is_some());
    if replay.is_none() && !cfg.nn_stage_d_job_review && !reviewed_here {
        for i in 0..n {
            if nn_d[i].is_some() && nn_e[i].is_none() && doc[i].ok {
                nn_d_held.push(format!("page {}: read by stage D, which is always reviewed, and this run has no review (--vlm-audit, or the job's)", number(i)));
            }
        }
    }
    // Stage E: a page the templates can't read is the networks' alone, as at
    // stage D, and always reviewed
    if replay.is_none() && !cfg.nn_stage_e_job_review && !reviewed_here {
        for i in 0..n {
            if nn_e[i].is_some() && doc[i].ok && !e_templates[i].as_ref().is_some_and(|t| t.ok) {
                nn_d_held.push(format!("page {}: read by stage E's networks alone (the templates can't read it), which is always reviewed, and this run has no review (--vlm-audit, or the job's)", number(i)));
            }
        }
    }

    // Stage B, the second opinion (NEURAL.md §7): on a page the pipeline
    // publishes, the networks' field boxes over writing it left visible
    // are masked as well, as a review's finds are; boxes a mask of which
    // would touch a results region, inside a stamp, the comments' writing
    // or over no writing the leak check reads are dropped (`nn::second_opinion`).
    // Every block the pipeline blacked stays black, and a page whose extra
    // blocks pass §0's margin (5%) is held for a person.
    // A whole signature the model and the rules both take for one doesn't
    // count toward the margin (the owner's decision of 19 December 2026).
    let mut nn_held: Vec<String> = Vec::new();
    let mut nn_agreed: Vec<Vec<[f64; 4]>> = vec![Vec::new(); n];
    if let (Some(c), None) = (cfg.nn_second_opinion.as_deref(), replay) {
        if doc.iter().all(|p| p.ok) {
            let teacher: Vec<Option<crate::util::Grid>> = doc.iter().map(|p| p.blocks.clone()).collect();
            for (i, p) in doc.iter().enumerate() {
                if nn_d[i].is_some() || nn_e[i].is_some() {
                    continue; // stage D or E masked what the networks read there
                }
                let t0 = std::time::Instant::now();
                let (mut rec, add, agreed) = crate::nn::second_opinion_page(c, &pixels[i], p, templates)?;
                rec["ms"] = json!(round_n(t0.elapsed().as_secs_f64() * 1000.0, 1));
                nn_pages[i] = Some(rec);
                nn_found[i] = add;
                nn_agreed[i] = agreed;
            }
            if nn_found.iter().any(|f| !f.is_empty()) {
                doc = run(&found, &nn_found, &whole, &nn_d)?;
                for i in 0..n {
                    if nn_found[i].is_empty() {
                        continue;
                    }
                    if let (Some(t), Some(b), Some(rec)) = (&teacher[i], &doc[i].blocks, nn_pages[i].as_mut()) {
                        let exempt = crate::nn::blocks_of(&nn_agreed[i], b.rows, b.cols);
                        let (extra, kept, within) = crate::nn::margin(t, b, &exempt);
                        rec["extra_blocks"] = json!(extra);
                        rec["teacher_blocks"] = json!(t.count());
                        if !kept {
                            nn_held.push(format!("page {}: stage B lost a block the pipeline blacked", number(i)));
                        } else if !within {
                            nn_held.push(format!("page {}: stage B would black {} more blocks than the pipeline's {}, over §0's margin of 5%: held for a person", number(i), extra, t.count()));
                        }
                    }
                }
            }
        }
    }

    // The review sees only redacted pages. What it finds still showing is
    // masked (signatures whole, numbers as any number) and the pages are
    // reviewed again; a page is published once a review finds nothing.
    let mut reviews: Vec<Value> = Vec::new();
    let mut unresolved: Vec<String> = Vec::new();
    let local = cfg.local_review.as_deref();
    if let (true, true, None) = (cfg.reviewer.is_some() || local.is_some(), cfg.vlm_audit, replay) {
        // Pages held only because a column's place or masking couldn't be
        // confirmed: those columns (and their table's signatures) hidden
        // whole, then reviewed like any other.
        if cfg.vlm_rescue && doc.iter().any(|p| !p.ok) && doc.iter().all(|p| p.ok || !p.unsure.is_empty()) {
            for (i, p) in doc.iter().enumerate() {
                if !p.ok {
                    whole[i] = p.unsure.clone();
                }
            }
            doc = run(&found, &nn_found, &whole, &nn_d)?;
        }
        if doc.iter().all(|p| p.ok) {
            let mut clean = false;
            for round in 0..=cfg.vlm_rounds {
                let mut fresh = false;
                for (i, p) in doc.iter().enumerate() {
                    let img = p.image.as_ref().unwrap();
                    let area = review_area(p, templates, img.cols(), img.rows());
                    let mut rec = json!({"page": i + 1, "round": round + 1});
                    let r = match local {
                        // stage C: on this machine, on the area the review looks at
                        Some(c) => {
                            let t0 = std::time::Instant::now();
                            // the comments box's policy reads the writing
                            // showing: the original less the blocks now blacked
                            let pg = match p.blocks.as_ref() {
                                Some(b) => Some(crate::nn::ReviewPage::new(&pixels[i], b, &p.template, p.h.as_ref(), templates)?),
                                None => None,
                            };
                            let mut r = crate::nn::review(c, img, pg.as_ref())?;
                            rec["ms"] = json!(round_n(t0.elapsed().as_secs_f64() * 1000.0, 1));
                            r.found.retain(|f| crate::nn::centre_in(&f.rect, area));
                            for (k, x) in r.record.as_object().unwrap() {
                                rec[k] = x.clone();
                            }
                            rec["area"] = json!(area);
                            rec["host_region"] = json!("local");
                            r
                        }
                        None => {
                            let rv = cfg.reviewer.as_deref().unwrap();
                            let r = rv.finder.find(img, area, &rv.checker, &cfg.mask)?;
                            for (k, x) in r.record.as_object().unwrap() {
                                rec[k] = x.clone();
                            }
                            // spots already black are not asked about: no crop sent
                            let checked = r.record["spots"].as_array().map(|s| s.iter().filter(|x| !x["what"].as_str().unwrap_or("").ends_with("already black")).count()).unwrap_or(0);
                            let (id, region) = cfg.transfer(crate::legal::Transfer {
                                host: &rv.finder.s.host,
                                model: &format!("{} (checks: {})", rv.finder.s.model, rv.checker.s.model),
                                purpose: "review",
                                data: format!("the redacted page from the declaration down, and zoomed crops of it around {} spot(s): names and parties of officers and agents, ID and phone numbers and signatures masked as the manifest's settings record", checked),
                                document: rel,
                                page: number(i),
                                images: r.record["image_sent_sha256"].as_str().map(|s| vec![s.to_string()]).unwrap_or_default(),
                            })?;
                            rec["host_region"] = json!(region);
                            if let Some(id) = id {
                                rec["transfer"] = json!(id);
                            }
                            r
                        }
                    };
                    // with stamps kept, writing on a stamp stays visible
                    // (the stamp rule lifts any mask there): not the
                    // review's to mask. Otherwise every spot found is
                    // masked, its band across a stamp included.
                    let kept = cfg.mask.stamps == crate::masking::StampRule::Protected;
                    let (stamped, found_now): (Vec<Found>, Vec<Found>) = r.found.into_iter().partition(|f| kept && on_stamps(f, &p.protected) >= 0.5);
                    if !stamped.is_empty() {
                        rec["on_stamps"] = json!(stamped.iter().map(|f| f.to_value()).collect::<Vec<_>>());
                    }
                    reviews.push(rec);
                    for f in found_now {
                        let (cx, cy) = ((f.rect[0] + f.rect[2]) / 2.0, (f.rect[1] + f.rect[3]) / 2.0);
                        if !found[i].iter().any(|g| g.rect[0] - 4.0 <= cx && cx <= g.rect[2] + 4.0 && g.rect[1] - 4.0 <= cy && cy <= g.rect[3] + 4.0) {
                            found[i].push(f);
                            fresh = true;
                        }
                    }
                }
                if !fresh {
                    clean = true;
                    break;
                }
                if round == cfg.vlm_rounds {
                    break;
                }
                doc = run(&found, &nn_found, &whole, &nn_d)?;
                if !doc.iter().all(|p| p.ok) {
                    break;
                }
            }
            if !clean && doc.iter().all(|p| p.ok) {
                let who = if local.is_some() { "the local review" } else { "the vision review" };
                unresolved.push(format!("{} still finds PII after {} round(s) of masking it", who, cfg.vlm_rounds));
            }
        }
    }

    let mut problems: Vec<String> = doc.iter().enumerate().filter(|(_, p)| !p.ok).map(|(i, p)| format!("page {}: {}", number(i), p.reason)).collect();
    let mismatch = kiems::check(name.as_ref(), &qr);
    if !mismatch.is_empty() {
        problems.push(mismatch);
    }
    problems.extend(document_rules(&doc, templates));
    problems.extend(unresolved);
    problems.extend(nn_held);
    problems.extend(nn_d_held);

    report["pages"] = Value::Array(doc.iter().map(page_report).collect());
    if nn_e.iter().any(|r| r.is_some()) {
        let checks = e_checks.borrow();
        report["nn_stage_e"] = json!(nn_e
            .iter()
            .zip(checks.iter())
            .map(|(r, c)| r.as_ref().map(|r| {
                let mut v = stage_d_report(r);
                v["check"] = c.clone().unwrap_or(Value::Null);
                v
            }))
            .collect::<Vec<_>>());
    }
    if !problems.is_empty() {
        report["reason"] = json!(problems.join("; "));
        if !reviews.is_empty() {
            report["vlm_review"] = Value::Array(reviews);
        }
        if nn_pages.iter().any(|r| r.is_some()) {
            report["nn"] = json!(nn_pages);
        }
        if nn_d.iter().any(|r| r.is_some()) {
            report["nn_stage_d"] = json!(nn_d.iter().map(|r| r.as_ref().map(|r| stage_d_report(r))).collect::<Vec<_>>());
        }
        let redacted = doc.iter().filter_map(|p| p.image.clone()).collect();
        return Ok(Outcome { ok: false, report, manifest: None, pdf: None, redacted_pages: redacted, source_pages: pages });
    }

    // Apply the block grid to the *stored* image and check the result bit for
    // bit before anything is written: nothing but the listed blocks, nothing
    // but black.
    let mut reds = Vec::new();
    let mut mpages = Vec::new();
    for (i, (sp, p)) in pages.iter().zip(&doc).enumerate() {
        let blocks = p.blocks.as_ref().unwrap();
        let (red, cmp) = if sp.kind == "jpeg" {
            let d = sp.data.as_ref().unwrap();
            let red = proof::redact_jpeg(d, blocks)?;
            let cmp = proof::compare_jpeg(d, &red.data, Some(&red.luma_blocks))?;
            (red, cmp)
        } else {
            let red = proof::redact_pixels(&sp.pixels, blocks)?;
            let cmp = proof::compare_pixels(&sp.pixels, &io::decode_bytes(&red.data)?, Some(&red.luma_blocks))?;
            (red, cmp)
        };
        if !cmp.ok {
            report["reason"] = json!(format!("page {}: self-check failed: {}", number(i), cmp.problems.join("; ")));
            return Ok(Outcome { ok: false, report, manifest: None, pdf: None, redacted_pages: vec![], source_pages: vec![] });
        }
        // and as `verify` will check it: no blacked block inside a
        // protected region, less the bands recorded across its stamps
        let hits = crate::verify::protected_hits(&p.protected, &red.luma_blocks, sp.pixels.rows(), sp.pixels.cols())?;
        if hits > 0 {
            report["reason"] = json!(format!("page {}: self-check failed: {} blacked block(s) inside protected results regions or stamps", number(i), hits));
            return Ok(Outcome { ok: false, report, manifest: None, pdf: None, redacted_pages: vec![], source_pages: vec![] });
        }
        let (h, w) = (sp.pixels.rows(), sp.pixels.cols());
        let src_sha = match &sp.data {
            Some(d) => proof::sha256(d),
            None => proof::sha256(&util::bytes(&sp.pixels)?),
        };
        let hv = p.h.map(|m| json!(m.iter().map(|r| r.iter().map(|&x| np_round(x, 8)).collect::<Vec<_>>()).collect::<Vec<_>>()));
        let mut mp = json!({
            "index": i + 1,
            "source_ref": sp.reference,
            "proof": if sp.kind == "jpeg" { "jpeg-dct" } else { "pixels" },
            "source_image_sha256": src_sha,
            "output_image_sha256": proof::image_digest(red.kind, &red.data)?,
            "width": w, "height": h, "block": proof::BLOCK,
            "blocks": proof::pack(&red.luma_blocks),
            "blocks_blacked": red.luma_blocks.count(),
            "blocks_unchanged": cmp.identical_blocks,
            "protected": p.protected,
            "template": p.template,
            "alignment": {"inliers": p.inliers, "score": round_n(p.score, 4), "H": hv},
            "notes": p.notes,
            "masks": p.masks,
        });
        if let Some(l) = &p.layout {
            mp["layout"] = l.clone();
        }
        if !found[i].is_empty() {
            mp["vlm_found"] = json!(found[i].iter().map(|f| f.to_value()).collect::<Vec<_>>());
        }
        if !whole[i].is_empty() {
            mp["whole_columns"] = json!(whole[i]);
        }
        if !spots[i].is_empty() {
            mp["spot_masks"] = json!(spots[i]);
        }
        if let Some(r) = &nn_pages[i] {
            mp["nn"] = r.clone();
        }
        if !nn_found[i].is_empty() {
            mp["nn_found"] = json!(nn_found[i].iter().map(|f| f.to_value()).collect::<Vec<_>>());
        }
        // M3's mask is kept with the review's files, never published: it
        // shows the writing
        let m3_mask = |r: &crate::held::HeldRead| -> Result<Option<Value>> {
            let (Some(m), None) = (&r.mask, replay) else { return Ok(None) };
            let rel_mask = output_rel(rel, Some(number(i)), ".m3.png");
            let path = Path::new(&cfg.review).join("nn").join(&rel_mask);
            if let Some(par) = path.parent() {
                std::fs::create_dir_all(par)?;
            }
            let png = crate::io::encode(m, "png", 0)?;
            std::fs::write(&path, &png)?;
            Ok(Some(json!({"file": Path::new("nn").join(&rel_mask).to_string_lossy(), "sha256": proof::sha256(&png)})))
        };
        if let Some(r) = &nn_d[i] {
            let mut d = json!({"read": r.to_value()});
            if let Some(v) = m3_mask(r)? {
                d["m3_mask"] = v;
            }
            mp["nn_stage_d"] = d;
        }
        if let Some(r) = &nn_e[i] {
            let mut d = json!({"read": r.to_value(), "check": e_checks.borrow()[i].clone().unwrap_or(Value::Null)});
            if let Some(v) = m3_mask(r)? {
                d["m3_mask"] = v;
            }
            mp["nn_stage_e"] = d;
        }
        mpages.push(mp);
        reds.push(red);
    }
    let out_rel = output_rel(rel, page, ".pdf");
    let out_path = Path::new(&cfg.out).join(&out_rel);
    if let Some(par) = out_path.parent() {
        std::fs::create_dir_all(par)?;
    }
    let decoded: Vec<Option<Mat>> = reds.iter().map(|r| if r.kind == "jpeg" { Ok(None) } else { io::decode_bytes(&r.data).map(Some) }).collect::<Result<_>>()?;
    // A photo with no orientation tag is shown as stored, which may be on
    // its side: Clef is asked which way up the page stands, as published
    // (redacted), and the page is turned to show it upright.
    let mut turns = vec![0i64; pages.len()];
    for (i, sp) in pages.iter().enumerate() {
        let rec = match (replay, cfg.orient.as_deref()) {
            (Some(m), _) => m["pages"][i].get("orientation").cloned(),
            (None, Some(clef)) if sp.untagged => {
                let img = match &decoded[i] {
                    Some(m) => m.clone(),
                    None => io::decode_bytes(&reds[i].data)?,
                };
                let mut rec = clef.orient(&img)?.1;
                let images: Vec<String> = rec["asked"].as_array().map(|a| a.iter().filter_map(|q| q["image_sent_sha256"].as_str().map(String::from)).collect()).unwrap_or_default();
                let (id, region) = cfg.transfer(crate::legal::Transfer {
                    host: &clef.s.host,
                    model: &clef.s.model,
                    purpose: "orientation",
                    data: format!("the redacted page at most 1024 px long, in {} turn(s): names and parties visible, ID and phone numbers and signatures masked", images.len()),
                    document: rel,
                    page: number(i),
                    images,
                })?;
                rec["host_region"] = json!(region);
                if let Some(id) = id {
                    rec["transfer"] = json!(id);
                }
                Some(rec)
            }
            _ => None,
        };
        if let Some(r) = rec {
            turns[i] = r["turn"].as_i64().unwrap_or(0);
            if turns[i] != 0 {
                report["pages"][i]["turned"] = json!(turns[i]);
            }
            mpages[i]["orientation"] = r;
        }
    }
    let items: Vec<_> = reds
        .iter()
        .zip(&decoded)
        .zip(&pages)
        .zip(&turns)
        .map(|(((r, dm), sp), turn)| {
            let img = match dm {
                Some(m) => PageImage::Pixels(m),
                None => PageImage::Jpeg(r.data.as_slice()),
            };
            (img, sp.page_size, sp.place, (sp.rotate + turn).rem_euclid(360))
        })
        .collect();
    let out_name = out_rel.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let notice = cfg.notice.then(|| notice_text(cfg.controller.as_ref().and_then(|c| c.raw["controller"]["name"].as_str()), &source_sha, &out_name));
    let pdf = io::build_pdf_with(&items, notice.as_deref())?;
    let created = utc_now();
    let pdf = match &cfg.pdf_signer {
        Some(s) => crate::pdfsign::sign_pdf(&pdf, s, &created)?,
        None => pdf,
    };
    std::fs::write(&out_path, &pdf)?;

    let mut used: Vec<&str> = doc.iter().map(|p| p.template.as_str()).collect();
    used.dedup();
    let mut tmap = Map::new();
    for t in templates {
        if used.contains(&t.name.as_str()) {
            tmap.insert(t.name.clone(), json!(t.fingerprint));
        }
    }
    let mut source = json!({"name": Path::new(rel).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
                            "path": rel, "sha256": source_sha});
    for (k, v) in meta.as_object().unwrap() {
        source[k] = v.clone();
    }
    // one page of the source published on its own: which, of how many
    if let (Some(k), Some(n)) = (page, of) {
        source["page"] = json!(k);
        source["pages"] = json!(n);
    }
    let manifest = json!({
        "schema": SCHEMA,
        "tool": tool_info(),
        "created_at": created,
        "source": source,
        "output": {"file": out_rel.to_string_lossy(), "pdf_sha256": proof::sha256(&pdf), "notice": notice},
        "seed": format!("{:x}", seed),
        "settings": cfg.settings(),
        "controller": cfg.controller.as_ref().map(|c| c.summary()),
        "supersedes": cfg.supersedes.iter().find(|o| o["source"]["sha256"] == source["sha256"] && o["source"]["page"] == source["page"])
            .map(|o| json!({"manifest_sha256": crate::manifest::digest(o), "output_sha256": o["output"]["pdf_sha256"], "name": o["output"]["file"]})),
        "templates": tmap,
        "templates_sha256": templates_sha256(templates),
        "review_settings": cfg.review_settings(),
        "pages": mpages,
        "vlm_review": if reviews.is_empty() { Value::Null } else { Value::Array(reviews) },
    });
    let mut manifest = manifest;
    // OCR read the page (no template), or a template's free-text areas
    if used.contains(&"generic") || mpages.iter().any(|p| p["layout"].get("free_text").is_some()) {
        manifest["ocr"] = crate::ocr::info()?;
    }
    if let Some(s) = &cfg.pdf_signer {
        manifest["output"]["pdf_signature"] = crate::pdfsign::describe(s.certificate())?;
    }
    report["ok"] = json!(true);
    report["output"] = json!(out_path.to_string_lossy());
    Ok(Outcome { ok: true, report, manifest: Some(manifest), pdf: Some(pdf), redacted_pages: vec![], source_pages: vec![] })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spots_on_a_stamp_are_measured_by_their_area_inside_it() {
        let stamp = [json!({"kind": "stamp", "circle": [100.0, 100.0, 50.0]}), json!({"kind": "results", "rect": [0, 0, 400, 400]})];
        let spot = |x0: f64, x1: f64| Found { label: "signature".into(), rect: [x0, 90.0, x1, 110.0] };
        assert_eq!(on_stamps(&spot(80.0, 120.0), &stamp), 1.0);
        assert_eq!(on_stamps(&spot(160.0, 200.0), &stamp), 0.0);
        let half = on_stamps(&spot(100.0, 200.0), &stamp);
        assert!(0.4 < half && half < 0.6, "{half}");
        assert_eq!(on_stamps(&spot(80.0, 120.0), &stamp[1..]), 0.0); // only stamps count
    }

    fn config() -> Config {
        Config {
            templates: String::new(), out: String::new(), review: String::new(), align: AlignSettings::default(), mask: MaskSettings::default(),
            strict_structure: false, generic: true, vlm_audit: false, vlm_fallback: false, reviewer: None, vlm_rescue: false, vlm_rounds: 2,
            pdf_signer: None, orient: None, controller: None, transfers: None, kenya_hosts: vec![], supersedes: vec![], notice: true, spot_masks: vec![],
            nn_second_opinion: None, local_review: None, nn_stage_d: None, nn_stage_d_job_review: false, nn_stage_d_all: false,
            nn_stage_e: None, nn_stage_e_job_review: false, nn_stage_e_misses: crate::held::Misses::Union,
        }
    }

    #[test]
    fn resume_keeps_only_what_the_same_source_templates_tool_and_review_made() {
        let cfg = config();
        let sha = "a".repeat(64);
        let m = json!({"source": {"sha256": sha}, "settings": cfg.settings(), "tool": tool_info(), "templates_sha256": "t1",
                       "review_settings": cfg.review_settings(), "pages": [{"template": "x"}]});
        assert!(same_run(&m, &cfg, "t1", &sha, None));
        // other templates (the layout C fix), another source under the same
        // name, another version of the tool
        assert!(!same_run(&m, &cfg, "t2", &sha, None));
        assert!(!same_run(&m, &cfg, "t1", &"b".repeat(64), None));
        let mut older = m.clone();
        older["tool"]["version"] = json!("0.0.1");
        assert!(!same_run(&older, &cfg, "t1", &sha, None));
        // reviewed before publishing now, or not any more
        assert!(!same_run(&m, &Config { vlm_audit: true, ..config() }, "t1", &sha, None));
        assert!(!same_run(&m, &Config { vlm_rescue: true, ..config() }, "t1", &sha, None));
        // settings and spot masks, as before
        assert!(!same_run(&m, &Config { strict_structure: true, ..config() }, "t1", &sha, None));
        let spot = json!({"sha256": sha, "page": 1, "label": "signature", "box": [0, 0, 10, 10], "source": "review"});
        assert!(!same_run(&m, &Config { spot_masks: vec![spot], ..config() }, "t1", &sha, None));
        // a manifest from before templates and review were recorded: redone
        let mut old = m.clone();
        old.as_object_mut().unwrap().remove("templates_sha256");
        assert!(!same_run(&old, &cfg, "t1", &sha, None));
        let mut old = m.clone();
        old.as_object_mut().unwrap().remove("review_settings");
        assert!(!same_run(&old, &cfg, "t1", &sha, None));
    }

    #[test]
    fn the_templates_hash_is_of_the_whole_set_in_any_order() {
        let t = |n: &str, f: &str| Template { fingerprint: f.into(), ..crate::testutil::bare_template(n, "", false, 0) };
        let both = templates_sha256(&[t("a", "1"), t("b", "2")]);
        assert_eq!(both, templates_sha256(&[t("b", "2"), t("a", "1")]));
        assert_ne!(both, templates_sha256(&[t("a", "1"), t("b", "3")]));
        assert_ne!(both, templates_sha256(&[t("a", "1")]));
    }

    #[test]
    fn a_form_taken_down_goes_beside_the_published_folder_with_why() {
        let d = crate::testutil::tmpdir("take-down");
        let out = d.join("out");
        std::fs::create_dir_all(out.join("A")).unwrap();
        std::fs::write(out.join("A/x.pdf"), b"%PDF").unwrap();
        std::fs::write(out.join("A/x.manifest.json"), b"{}").unwrap();
        assert!(take_down(&out, Path::new("A/y.pdf"), &json!({})).unwrap().is_none());
        let to = take_down(&out, Path::new("A/x.pdf"), &json!({"why": "held"})).unwrap().unwrap();
        assert_eq!(to, std::fs::canonicalize(&d).unwrap().join("out-withdrawn/A/x.pdf"));
        assert!(!out.join("A/x.pdf").exists() && !out.join("A/x.manifest.json").exists());
        assert!(to.exists() && to.with_extension("manifest.json").exists());
        let note: Value = serde_json::from_str(&std::fs::read_to_string(to.with_extension("withdrawn.json")).unwrap()).unwrap();
        assert!(note["why"] == "held" && note["at"].is_string());
    }

    #[test]
    fn paths_and_time() {
        assert_eq!(with_suffix("a/b/x.PDF", ".pdf"), PathBuf::from("a/b/x.pdf"));
        assert_eq!(with_suffix("x.tar.gz", ".pdf"), PathBuf::from("x.tar.pdf"));
        assert_eq!(with_suffix("noext", ".json"), PathBuf::from("noext.json"));
        let t = utc_now();
        assert_eq!(t.len(), 25);
        assert!(t.ends_with("+00:00"));
    }
}

#[cfg(test)]
#[path = "tests/process.rs"]
mod py_tests;
