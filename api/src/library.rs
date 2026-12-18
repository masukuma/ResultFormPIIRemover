//! The public library: the released forms of jobs that asked to be shown
//! there (`"library": true`, from an account in LIBRARY_PUBLISHERS).
//!
//! When such a job ends, and before its originals are deleted, each form it
//! released is published: `rfpii pages` makes the page images of its
//! redacted PDF and of the original it was made from (found by its
//! manifest, checked by SHA-256), which are kept with the redacted PDF and
//! its manifest under `data/library/{id}/`, and its description is indexed
//! for search. The reader shows the pages LIBRARY_PAGES names; the only
//! file anyone can download is the redacted PDF.

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::config::Config;
use crate::jobs::JobRow;
use crate::server::AppState;
use crate::storage;
use crate::worker::JobPaths;

/// Where the library's documents are kept.
pub fn root(data_dir: &Path) -> PathBuf {
    data_dir.join("library")
}

/// A document's folder.
pub fn doc_dir(data_dir: &Path, id: &str) -> PathBuf {
    root(data_dir).join(id)
}

/// Whether the job asked for its released forms to be published.
pub fn requested(job: &JobRow) -> bool {
    job.request["library"].as_bool().unwrap_or(false)
}

/// Whether `account`'s jobs may publish in the library.
pub fn may_publish(cfg: &Config, account: &str) -> bool {
    cfg.library_publishers.iter().any(|a| a == "*" || a == account)
}

/// Kenya's counties by their code (the order of the Constitution's First
/// Schedule, which IEBC's codes follow).
const COUNTIES: [&str; 47] = [
    "Mombasa",
    "Kwale",
    "Kilifi",
    "Tana River",
    "Lamu",
    "Taita Taveta",
    "Garissa",
    "Wajir",
    "Mandera",
    "Marsabit",
    "Isiolo",
    "Meru",
    "Tharaka-Nithi",
    "Embu",
    "Kitui",
    "Machakos",
    "Makueni",
    "Nyandarua",
    "Nyeri",
    "Kirinyaga",
    "Murang'a",
    "Kiambu",
    "Turkana",
    "West Pokot",
    "Samburu",
    "Trans Nzoia",
    "Uasin Gishu",
    "Elgeyo-Marakwet",
    "Nandi",
    "Baringo",
    "Laikipia",
    "Nakuru",
    "Narok",
    "Kajiado",
    "Kericho",
    "Bomet",
    "Kakamega",
    "Vihiga",
    "Bungoma",
    "Busia",
    "Siaya",
    "Kisumu",
    "Homa Bay",
    "Migori",
    "Kisii",
    "Nyamira",
    "Nairobi",
];

/// A county's name from its code ("007", "7"): Garissa.
pub fn county_name(code: &str) -> Option<&'static str> {
    code.trim().parse::<usize>().ok().filter(|n| (1..=47).contains(n)).map(|n| COUNTIES[n - 1])
}

/// Every county, by code ("001") and name.
pub fn counties() -> impl Iterator<Item = (String, &'static str)> {
    COUNTIES.iter().enumerate().map(|(i, n)| (format!("{:03}", i + 1), *n))
}

/// What a published form is, from its manifest.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Meta {
    pub title: String,
    pub form: Option<String>,
    pub election: Option<String>,
    pub year: Option<String>,
    pub county: Option<String>,
    pub constituency: Option<String>,
    pub ward: Option<String>,
    pub station: Option<String>,
    pub captured_at: Option<String>,
    pub source_name: String,
    pub source_sha256: String,
    pub pdf_sha256: String,
    /// fields masked, by kind (signature, id, phone, comment, block, other)
    pub masked: BTreeMap<String, i64>,
}

/// A text field of `v`, trimmed, if not empty.
fn text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// A code as three digits when it is a number ("7" is "007").
fn code3(s: String) -> String {
    match s.parse::<u32>() {
        Ok(n) if s.len() <= 3 => format!("{n:03}"),
        _ => s,
    }
}

/// The kind of personal data a mask covers, from its zone's name and mode:
/// signature, id, phone, comment, block (a whole block blacked out: the
/// names, ID numbers, phone numbers and signatures in it) or other.
fn kind_of(zone: &str, mode: &str) -> &'static str {
    let z = zone.to_lowercase();
    let last = z.rsplit([':', '/']).next().unwrap_or(&z);
    if mode == "signature" || last.contains("signature") {
        "signature"
    } else if last.contains("phone") {
        "phone"
    } else if last == "id" || last.ends_with("_id") || last.contains("passport") {
        "id"
    } else if last.contains("comment") {
        "comment"
    } else if mode == "blackout" {
        "block"
    } else {
        "other"
    }
}

/// What a manifest says the form is, where it is from and what was masked.
pub fn describe(m: &Value) -> Meta {
    let src = &m["source"];
    let (k, q) = (&src["kiems"], &src["qr_fields"]);
    let first = |vals: &[&Value]| vals.iter().find_map(|v| text(v));
    let form = first(&[&src["form"], &k["form"], &q["form"]]).map(|f| f.to_uppercase());
    let election = first(&[&k["election_type"], &q["election"]]).map(|e| e.to_lowercase());
    let captured_at = text(&k["captured_at"]);
    let year = text(&q["year"]).or_else(|| captured_at.as_ref().map(|c| c.chars().take(4).collect()));
    let county = first(&[&k["county"], &q["county"]]).map(code3);
    let constituency = first(&[&k["constituency"], &q["constituency"]]).map(code3);
    let ward = text(&k["ward"]);
    let station = first(&[&k["station"], &q["station"]]);
    let source_name = text(&src["name"]).unwrap_or_else(|| "form".into());
    let mut masked: BTreeMap<String, i64> = BTreeMap::new();
    for p in m["pages"].as_array().into_iter().flatten() {
        for mk in p["masks"].as_array().into_iter().flatten() {
            *masked.entry(kind_of(mk["zone"].as_str().unwrap_or(""), mk["mode"].as_str().unwrap_or("")).into()).or_default() += 1;
        }
        for s in p["spot_masks"].as_array().into_iter().flatten().chain(p["vlm_found"].as_array().into_iter().flatten()) {
            *masked.entry(kind_of(s["label"].as_str().unwrap_or(""), "").into()).or_default() += 1;
        }
    }
    let what = form.as_ref().map(|f| format!("Form {f}")).unwrap_or_else(|| "Election result form".into());
    let place = match (county.as_deref().and_then(county_name), &station, &constituency) {
        (Some(c), Some(s), _) => Some(format!("{c} County, polling station {s}")),
        (Some(c), None, Some(n)) => Some(format!("{c} County, constituency {n}")),
        (Some(c), None, None) => Some(format!("{c} County")),
        (None, Some(s), _) => Some(format!("polling station {s}")),
        (None, None, _) => None,
    };
    let title = match place {
        Some(p) => format!("{what} — {p}"),
        None if form.is_some() => format!("{what} — {source_name}"),
        None => source_name.clone(),
    };
    Meta {
        title,
        form,
        election,
        year,
        county,
        constituency,
        ward,
        station,
        captured_at,
        source_name,
        source_sha256: text(&src["sha256"]).unwrap_or_default(),
        pdf_sha256: text(&m["output"]["pdf_sha256"]).unwrap_or_default(),
        masked,
    }
}

impl Meta {
    /// The words search finds the document by.
    pub fn search_body(&self) -> String {
        let mut words: Vec<String> = Vec::new();
        if let Some(f) = &self.form {
            words.push(format!("form {f} {f}"));
        }
        for v in [&self.election, &self.year, &self.county, &self.constituency, &self.ward, &self.station, &self.captured_at].into_iter().flatten() {
            words.push(v.clone());
        }
        if let Some(c) = self.county.as_deref().and_then(county_name) {
            words.push(format!("{c} county"));
        }
        words.push(self.source_name.replace(['_', '-', '.'], " "));
        words.join(" ")
    }
}

/// A document of the library.
#[derive(Clone, Debug)]
pub struct Doc {
    pub id: String,
    pub account_id: String,
    pub job_id: String,
    pub meta: Meta,
    pub pdf_bytes: i64,
    /// page sizes of the original and of the redacted PDF
    pub pages: Value,
    pub views: i64,
    pub downloads: i64,
    pub published_at: i64,
}

const COLUMNS: &str = "id, account_id, job_id, title, form, election, year, county, constituency, ward, station, captured_at, source_name, source_sha256, \
    pdf_sha256, pdf_bytes, masked_json, pages_json, views, downloads, published_at";

fn from_row(r: &Row) -> rusqlite::Result<Doc> {
    let json = |s: String| serde_json::from_str::<Value>(&s).unwrap_or(Value::Null);
    let masked: BTreeMap<String, i64> = serde_json::from_str(&r.get::<_, String>(16)?).unwrap_or_default();
    Ok(Doc {
        id: r.get(0)?,
        account_id: r.get(1)?,
        job_id: r.get(2)?,
        meta: Meta {
            title: r.get(3)?,
            form: r.get(4)?,
            election: r.get(5)?,
            year: r.get(6)?,
            county: r.get(7)?,
            constituency: r.get(8)?,
            ward: r.get(9)?,
            station: r.get(10)?,
            captured_at: r.get(11)?,
            source_name: r.get(12)?,
            source_sha256: r.get(13)?,
            pdf_sha256: r.get(14)?,
            masked,
        },
        pdf_bytes: r.get(15)?,
        pages: json(r.get(17)?),
        views: r.get(18)?,
        downloads: r.get(19)?,
        published_at: r.get(20)?,
    })
}

impl Doc {
    /// How many pages the reader shows.
    pub fn page_count(&self, shown: &str) -> usize {
        self.pages[shown].as_array().map(|a| a.len()).unwrap_or(0)
    }

    /// The size of page `n` (from 1) as the reader shows it.
    pub fn page_size(&self, shown: &str, n: usize) -> (i64, i64) {
        let p = &self.pages[shown][n - 1];
        (p[0].as_i64().unwrap_or(1000), p[1].as_i64().unwrap_or(1414))
    }

    /// The kinds of personal data masked, as a reader says them.
    pub fn masked_words(&self) -> Vec<&'static str> {
        let has = |k: &str| self.meta.masked.get(k).is_some_and(|n| *n > 0);
        let mut w = Vec::new();
        if has("signature") {
            w.push("signatures");
        }
        if has("id") {
            w.push("ID numbers");
        }
        if has("phone") {
            w.push("phone numbers");
        }
        if has("block") {
            w.push("blocks of personal details");
        }
        if has("comment") {
            w.push("comments");
        }
        if has("other") {
            w.push("other fields");
        }
        w
    }

    /// The document as the JSON API gives it.
    pub fn resource(&self, shown: &str) -> Value {
        let m = &self.meta;
        let base = format!("/library/{}", self.id);
        json!({
            "id": self.id,
            "object": "library_document",
            "title": m.title,
            "form": m.form,
            "election": m.election,
            "year": m.year,
            "county": m.county.as_ref().map(|c| json!({"code": c, "name": county_name(c)})),
            "constituency": m.constituency,
            "ward": m.ward,
            "station": m.station,
            "captured_at": m.captured_at,
            "source": {"name": m.source_name, "sha256": m.source_sha256},
            "pdf": {"sha256": m.pdf_sha256, "bytes": self.pdf_bytes},
            "masked": m.masked,
            "pages": self.page_count(shown),
            "pages_shown": shown,
            "views": self.views,
            "downloads": self.downloads,
            "published_at": crate::clock::rfc3339(self.published_at),
            "links": {
                "reader": base,
                "download": format!("{base}/download"),
                "manifest": format!("{base}/manifest.json"),
                "pages": (1..=self.page_count(shown)).map(|n| format!("{base}/pages/p{n:03}.jpg")).collect::<Vec<_>>(),
            },
        })
    }
}

/// A document, or None.
pub fn load(conn: &Connection, id: &str) -> Result<Option<Doc>> {
    Ok(conn.query_row(&format!("SELECT {COLUMNS} FROM library_docs WHERE id = ?1"), [id], from_row).optional()?)
}

/// What a search asks for.
#[derive(Clone, Debug, Default)]
pub struct Search {
    pub q: String,
    pub form: Option<String>,
    pub county: Option<String>,
    pub year: Option<String>,
    /// newest first instead of best match first
    pub by_date: bool,
    pub offset: i64,
    pub limit: i64,
}

/// A page of results, how many there are in all, and how many of them
/// each form, county and year has (for narrowing the search).
#[derive(Debug, Default)]
pub struct Found {
    pub docs: Vec<Doc>,
    pub total: i64,
    pub forms: Vec<(String, i64)>,
    pub counties: Vec<(String, i64)>,
    pub years: Vec<(String, i64)>,
}

/// The words of a query as an FTS5 expression: each word, quoted, as a
/// prefix, all of them required. None when the query has no words.
pub fn fts_query(q: &str) -> Option<String> {
    let words: Vec<String> = q.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).take(12).map(|w| format!("\"{}\"*", w.to_lowercase())).collect();
    (!words.is_empty()).then(|| words.join(" "))
}

/// Find documents.
pub fn search(conn: &Connection, s: &Search) -> Result<Found> {
    let fts = fts_query(&s.q);
    // the matching documents, with their rank when there are words to match
    let (from, rank) = match &fts {
        Some(_) => ("library_docs d JOIN (SELECT doc_id, bm25(library_search, 10.0, 1.0) AS r FROM library_search WHERE library_search MATCH ?1) m ON m.doc_id = d.id", "m.r"),
        None => ("library_docs d", "0"),
    };
    let filters = "(?1 IS NOT NULL OR 1) AND (?2 IS NULL OR d.form = ?2) AND (?3 IS NULL OR d.county = ?3) AND (?4 IS NULL OR d.year = ?4)";
    let p = params![fts, s.form, s.county, s.year];
    let total: i64 = conn.query_row(&format!("SELECT COUNT(*) FROM {from} WHERE {filters}"), p, |r| r.get(0))?;
    let order = if s.by_date || fts.is_none() { "d.published_at DESC, d.id DESC".to_string() } else { format!("{rank} ASC, d.published_at DESC") };
    let cols: String = COLUMNS.split(", ").map(|c| format!("d.{c}")).collect::<Vec<_>>().join(", ");
    let mut st = conn.prepare(&format!("SELECT {cols} FROM {from} WHERE {filters} ORDER BY {order} LIMIT ?5 OFFSET ?6"))?;
    let docs = st.query_map(params![fts, s.form, s.county, s.year, s.limit, s.offset], from_row)?.collect::<rusqlite::Result<Vec<_>>>()?;
    // counts by form, county and year within the words matched (each
    // ignoring its own filter, so the others it could take are shown)
    let facet = |col: &str| -> Result<Vec<(String, i64)>> {
        let mine = match col {
            "form" => "(?2 IS NULL OR 1)",
            _ => "(?2 IS NULL OR d.form = ?2)",
        };
        let county = if col == "county" { "(?3 IS NULL OR 1)" } else { "(?3 IS NULL OR d.county = ?3)" };
        let year = if col == "year" { "(?4 IS NULL OR 1)" } else { "(?4 IS NULL OR d.year = ?4)" };
        let mut st = conn.prepare(&format!(
            "SELECT d.{col}, COUNT(*) FROM {from} WHERE (?1 IS NOT NULL OR 1) AND {mine} AND {county} AND {year} AND d.{col} IS NOT NULL GROUP BY d.{col} ORDER BY COUNT(*) DESC, d.{col}"
        ))?;
        Ok(st.query_map(params![fts, s.form, s.county, s.year], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<Vec<_>>>()?)
    };
    let mut years = facet("year")?;
    years.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(Found { docs, total, forms: facet("form")?, counties: facet("county")?, years })
}

/// Count a reading or a download of a document.
pub fn count(conn: &Connection, id: &str, download: bool) -> Result<()> {
    let col = if download { "downloads" } else { "views" };
    conn.execute(&format!("UPDATE library_docs SET {col} = {col} + 1 WHERE id = ?1"), [id])?;
    Ok(())
}

/// Take a document down: its record, its index entry and its files; the
/// removal is recorded. Whether it was there (and, given an `owner`,
/// published by that account).
pub fn take_down(conn: &mut Connection, data_dir: &Path, now: i64, id: &str, owner: Option<&str>, actor: &str, reason: &str) -> Result<bool> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let Some(doc) = load(&tx, id)? else { return Ok(false) };
    if owner.is_some_and(|o| o != doc.account_id) {
        return Ok(false);
    }
    tx.execute("DELETE FROM library_search WHERE doc_id = ?1", [id])?;
    tx.execute("DELETE FROM library_docs WHERE id = ?1", [id])?;
    crate::audit::record(&tx, now, Some(&doc.account_id), actor, "library.taken_down", &json!({"document": id, "job": doc.job_id, "reason": reason}))?;
    tx.commit()?;
    // once it can no longer be found (its files are served only for a recorded document)
    storage::remove(&doc_dir(data_dir, id))?;
    Ok(true)
}

/// Take down every document a job published (one that did not end as it
/// was published). How many.
pub async fn unpublish_job(state: &AppState, job_id: &str, reason: &str) -> Result<usize> {
    let (data_dir, now, job, reason) = (state.cfg.data_dir.clone(), state.clock.now(), job_id.to_string(), reason.to_string());
    state
        .db
        .call(move |c| {
            let ids: Vec<String> = c.prepare("SELECT id FROM library_docs WHERE job_id = ?1")?.query_map([&job], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
            let mut n = 0;
            for id in ids {
                n += take_down(c, &data_dir, now, &id, None, "worker", &reason)? as usize;
            }
            Ok(n)
        })
        .await
}

/// Publish the forms a job released, if it asked to be published and its
/// account may: call before the job's inputs are deleted (the worker does,
/// before it records the job's end). How many forms
/// were published; a form whose pages could not be made is left out (and
/// logged).
pub async fn publish_job(state: &AppState, job: &JobRow) -> Result<usize> {
    if !requested(job) || job.status != "succeeded" || job.forms_released.unwrap_or(0) <= 0 {
        return Ok(0);
    }
    if !may_publish(&state.cfg, &job.account_id) {
        tracing::warn!(job = %job.id, "not published: the account is no longer in LIBRARY_PUBLISHERS");
        return Ok(0);
    }
    let data_dir = &state.cfg.data_dir;
    let p = JobPaths::new(data_dir, &job.account_id, &job.id);
    let stage = root(data_dir).join("tmp").join(&job.id);
    let _ = storage::remove(&stage);
    let out = tokio::process::Command::new(&state.cfg.rfpii_bin)
        .arg("pages")
        .arg("--published")
        .arg(p.public())
        .arg("--inputs")
        .arg(p.inputs())
        .arg("--out")
        .arg(&stage)
        .arg("--width")
        .arg(state.cfg.library_page_width.to_string())
        .env_clear()
        .envs(crate::rfpii::child_env())
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .with_context(|| format!("running {} pages", state.cfg.rfpii_bin.display()))?;
    let summary: Value = serde_json::from_slice(&out.stdout)
        .with_context(|| format!("rfpii pages exited with {} and wrote no summary: {}", out.status, String::from_utf8_lossy(&out.stderr).chars().take(300).collect::<String>()))?;
    let mut published = 0;
    for f in summary["forms"].as_array().into_iter().flatten() {
        let manifest_rel = f["manifest"].as_str().unwrap_or("");
        if let Some(e) = f["error"].as_str() {
            tracing::warn!(job = %job.id, form = %manifest_rel, error = %e, "a form was not published: its pages could not be made");
            continue;
        }
        match publish_form(state, job, &p, &stage, f).await {
            Ok(true) => published += 1,
            Ok(false) => {}
            Err(e) => tracing::error!(job = %job.id, form = %manifest_rel, error = %format!("{e:#}"), "publishing a form failed"),
        }
    }
    let _ = storage::remove(&stage);
    tracing::info!(job = %job.id, published, "published in the library");
    Ok(published)
}

/// Keep one form's pages, PDF and manifest, and record it.
async fn publish_form(state: &AppState, job: &JobRow, p: &JobPaths, stage: &Path, f: &Value) -> Result<bool> {
    let manifest_rel = f["manifest"].as_str().context("no manifest")?;
    let dir = f["dir"].as_str().context("no folder")?;
    // paths inside the job's public folder and the stage, as `rfpii pages` gives them
    let plain = |p: &str| !p.is_empty() && Path::new(p).components().all(|c| matches!(c, std::path::Component::Normal(_)));
    anyhow::ensure!(plain(manifest_rel) && plain(dir) && !dir.contains(['/', '.']), "a path out of its folder");
    let unit = format!("{}.pdf", manifest_rel.strip_suffix(".manifest.json").context("not a manifest")?);
    let manifest_bytes = std::fs::read(p.public().join(manifest_rel))?;
    let m: Value = serde_json::from_slice(&manifest_bytes)?;
    let meta = describe(&m);
    let pdf = std::fs::read(p.public().join(&unit))?;
    anyhow::ensure!(crate::ids::sha256_hex(&pdf) == meta.pdf_sha256, "the PDF is not the one its manifest records");
    let sizes = |k: &str| -> Value { json!(f[k].as_array().into_iter().flatten().map(|pg| json!([pg["width"], pg["height"]])).collect::<Vec<_>>()) };
    let pages = json!({"original": sizes("original"), "redacted": sizes("redacted")});
    anyhow::ensure!(pages["original"].as_array().is_some_and(|a| !a.is_empty()) && pages["redacted"].as_array().is_some_and(|a| !a.is_empty()), "no pages");
    let id = crate::ids::new_id("doc");
    let dest = doc_dir(&state.cfg.data_dir, &id);
    std::fs::rename(stage.join(dir), &dest).with_context(|| format!("moving the pages to {}", dest.display()))?;
    std::fs::write(dest.join("redacted.pdf"), &pdf)?;
    std::fs::write(dest.join("manifest.json"), &manifest_bytes)?;
    let (now, job_id, account, pdf_len) = (state.clock.now(), job.id.clone(), job.account_id.clone(), pdf.len() as i64);
    let (id2, unit2) = (id.clone(), unit.clone());
    let inserted = state
        .db
        .call(move |c| {
            let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let n = tx.execute(
                "INSERT OR IGNORE INTO library_docs (id, account_id, job_id, unit, title, form, election, year, county, constituency, ward, station, captured_at,
                     source_name, source_sha256, pdf_sha256, pdf_bytes, masked_json, pages_json, published_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
                params![
                    id2,
                    account,
                    job_id,
                    unit2,
                    meta.title,
                    meta.form,
                    meta.election,
                    meta.year,
                    meta.county,
                    meta.constituency,
                    meta.ward,
                    meta.station,
                    meta.captured_at,
                    meta.source_name,
                    meta.source_sha256,
                    meta.pdf_sha256,
                    pdf_len,
                    json!(meta.masked).to_string(),
                    pages.to_string(),
                    now
                ],
            )?;
            if n == 1 {
                tx.execute("INSERT INTO library_search (doc_id, title, body) VALUES (?1, ?2, ?3)", params![id2, meta.title, meta.search_body()])?;
                crate::audit::record(&tx, now, Some(&account), "worker", "library.published", &json!({"document": id2, "job": job_id, "form": unit2}))?;
            }
            tx.commit()?;
            Ok(n == 1)
        })
        .await?;
    if !inserted {
        // published already (the job ended twice): keep the first
        storage::remove(&dest)?;
    }
    Ok(inserted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kiems_manifest() -> Value {
        json!({
            "source": {"name": "1_34A_007032013800101_KIEMS1234_20220809_174201.jpg", "path": "a/x.jpg", "sha256": "ab12",
                       "form": "34A",
                       "kiems": {"election": "1", "election_type": "presidential", "form": "34A", "station": "007032013800101",
                                 "captured_at": "2022-08-09T17:42:01", "county": "007", "constituency": "032", "ward": "0138", "centre": "001", "stream": "01"}},
            "output": {"file": "a/x.pdf", "pdf_sha256": "cd34"},
            "pages": [{"masks": [{"zone": "agent_signatures", "mode": "signature", "signatures": 1}, {"zone": "agent_id", "mode": "partial"},
                                 {"zone": "agent_phone", "mode": "partial"}, {"zone": "ro_id", "mode": "full"}, {"zone": "comments", "mode": "blackout"}],
                       "spot_masks": [{"label": "phone", "box": [1, 2, 3, 4]}]}]
        })
    }

    #[test]
    fn a_kiems_form_is_described_by_its_county_and_station() {
        let d = describe(&kiems_manifest());
        assert_eq!(d.title, "Form 34A — Garissa County, polling station 007032013800101");
        assert_eq!((d.form.as_deref(), d.election.as_deref(), d.year.as_deref()), (Some("34A"), Some("presidential"), Some("2022")));
        assert_eq!((d.county.as_deref(), d.constituency.as_deref(), d.ward.as_deref()), (Some("007"), Some("032"), Some("0138")));
        assert_eq!((d.source_sha256.as_str(), d.pdf_sha256.as_str()), ("ab12", "cd34"));
        assert_eq!(d.masked, BTreeMap::from([("comment".into(), 1), ("id".into(), 2), ("phone".into(), 2), ("signature".into(), 1)]));
        let body = d.search_body();
        for w in ["form 34A", "garissa", "007032013800101", "presidential", "2022", "KIEMS1234"] {
            assert!(body.to_lowercase().contains(&w.to_lowercase()), "{w} in {body}");
        }
    }

    #[test]
    fn a_form_34b_page_is_described_by_its_qr_code_and_a_bare_file_by_its_name() {
        let m = json!({"source": {"name": "scan.pdf", "sha256": "1", "form": "34b",
                                   "qr_fields": {"election": "PRESIDENTIAL", "year": "2022", "county": "47", "constituency": "288", "form": "34B", "page": 2}},
                       "output": {"pdf_sha256": "2"}});
        let d = describe(&m);
        assert_eq!(d.title, "Form 34B — Nairobi County, constituency 288");
        assert_eq!((d.county.as_deref(), d.year.as_deref(), d.election.as_deref()), (Some("047"), Some("2022"), Some("presidential")));
        let bare = describe(&json!({"source": {"name": "photo_12.jpg", "sha256": "1"}, "output": {"pdf_sha256": "2"}}));
        assert_eq!((bare.title.as_str(), bare.form.as_ref()), ("photo_12.jpg", None));
        assert!(bare.masked.is_empty());
    }

    #[test]
    fn masks_are_told_apart_by_their_zones() {
        let kinds: Vec<&str> = [
            ("agent_signatures", "signature"),
            ("ro_signature", "full"),
            ("agent_id", "partial"),
            ("chair_id", "full"),
            ("agent_phone", "partial"),
            ("comments", "blackout"),
            ("presiding_officer", "blackout"),
            ("agents_table", "blackout"),
            ("stamp", "full"),
        ]
        .iter()
        .map(|(z, m)| kind_of(z, m))
        .collect();
        assert_eq!(kinds, ["signature", "signature", "id", "id", "phone", "comment", "block", "block", "other"]);
    }

    #[test]
    fn county_codes_have_names() {
        assert_eq!((county_name("001"), county_name("7"), county_name("047")), (Some("Mombasa"), Some("Garissa"), Some("Nairobi")));
        assert_eq!((county_name("000"), county_name("048"), county_name("x")), (None, None, None));
        assert_eq!(counties().count(), 47);
    }

    #[test]
    fn a_query_becomes_quoted_prefixes() {
        assert_eq!(fts_query("Garissa 34A"), Some("\"garissa\"* \"34a\"*".into()));
        assert_eq!(fts_query("  \"x\" OR (y) NEAR*  "), Some("\"x\"* \"or\"* \"y\"* \"near\"*".into()));
        assert_eq!(fts_query(" -- "), None);
    }
}
