//! `rfpii verify`: check a published form against its original.
//!
//! Meant to be run by anyone: observers, parties, courts, journalists. Given the
//! redacted PDF, its manifest and (ideally) the original transmission, it checks:
//!
//!  1. the manifest's signature (publisher's public key) and the ledger chain;
//!  2. that the redacted PDF is the one the manifest describes;
//!  3. that the original is the one the manifest describes (SHA-256);
//!  4. block by block, that every 8x8 block of the image is either *identical*
//!     to the original (JPEG: identical quantised DCT coefficients, independent
//!     of any decoder) or *solid black and listed* in the manifest;
//!  5. that no blacked block touches a protected results region, and that those
//!     regions decode to identical pixels in both files;
//!  6. that each page shows its image as the original does: same page size,
//!     placement and rotation (a JPEG's EXIF orientation included), or turned
//!     upright as the manifest records for a photo with no orientation tag;
//!  7. optionally (--rerun), that re-running the same code, templates and seed
//!     on the original reproduces the same output.
//!
//! It also writes an overlay per page: the original with every changed block
//! shaded red and the results regions outlined, for people to look at.

use anyhow::Result;
use opencv::core::{self, Mat, Point, Scalar, Vector};
use opencv::imgcodecs;
use opencv::imgproc;
use opencv::prelude::*;
use serde_json::Value;
use std::path::{Path, PathBuf};

use crate::align::{prepare, AlignSettings};
use crate::io;
use crate::manifest as mf;
use crate::masking::MaskSettings;
use crate::pdfsign;
use crate::process::{process_document, Config};
use crate::proof;
use crate::templates::load_templates;
use crate::util::{self, Grid};

#[derive(Default)]
pub struct Report {
    pub checks: Vec<(bool, String)>,
    pub notes: Vec<String>,
}

impl Report {
    pub fn add(&mut self, ok: bool, msg: impl Into<String>) -> bool {
        self.checks.push((ok, msg.into()));
        ok
    }

    pub fn ok(&self) -> bool {
        self.checks.iter().all(|(ok, _)| *ok)
    }

    pub fn text(&self) -> String {
        let mut lines: Vec<String> = self.checks.iter().map(|(ok, m)| format!("{}{}", if *ok { "PASS  " } else { "FAIL  " }, m)).collect();
        lines.extend(self.notes.iter().map(|n| format!("note  {}", n)));
        lines.push(format!(
            "RESULT: {}",
            if self.ok() { "VERIFIED - only the listed blocks were blacked out; nothing else changed" } else { "NOT VERIFIED" }
        ));
        lines.join("\n")
    }
}

fn polygon(p: &Value) -> Vec<[f64; 2]> {
    p["polygon"].as_array().map(|a| a.iter().map(|q| [q[0].as_f64().unwrap_or(0.0), q[1].as_f64().unwrap_or(0.0)]).collect()).unwrap_or_default()
}

fn overlay(img: &Mat, blocks: &Grid, protected: &[Value]) -> Result<Mat> {
    let m = proof::to_pixels(blocks, img.rows(), img.cols())?;
    let mut red = img.try_clone()?;
    red.set_to(&Scalar::new(0.0, 0.0, 255.0, 0.0), &m)?;
    let mut out = Mat::default();
    core::add_weighted_def(&red, 0.55, img, 0.45, 0.0, &mut out)?;
    for p in protected {
        // stamps magenta, results green
        let color = if p.get("kind").and_then(|v| v.as_str()) == Some("stamp") { Scalar::new(200.0, 0.0, 200.0, 0.0) } else { Scalar::new(0.0, 170.0, 0.0, 0.0) };
        let pts: Vector<Point> = polygon(p).iter().map(|q| Point::new(util::iround(q[0]), util::iround(q[1]))).collect();
        let polys: Vector<Vector<Point>> = vec![pts].into_iter().collect();
        imgproc::polylines(&mut out, &polys, true, color, 3, imgproc::LINE_8, 0)?;
    }
    Ok(out)
}

fn save(dir: &Path, redacted: &Path, n: u64, img: &Mat) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let stem = redacted.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    imgcodecs::imwrite(&dir.join(format!("{}.page{}.changes.png", stem, n)), img, &Vector::new())?;
    Ok(())
}

fn decode_gray(data: &[u8]) -> Result<Mat> {
    let buf = Vector::<u8>::from_slice(data);
    Ok(imgcodecs::imdecode(&buf, imgcodecs::IMREAD_GRAYSCALE | imgcodecs::IMREAD_IGNORE_ORIENTATION)?)
}

/// Every pixel of the listed blocks is black (at most 8). On a JPEG page
/// that is its luma, decoded as such: the edit blacks the luma blocks and
/// sets to neutral grey only the chroma blocks wholly masked (DESIGN.md,
/// "The edit is restricted to black blocks"), so a black block at a
/// mask's edge may decode to colour beside coloured ink, and its RGB is not
/// black. Other pages are checked in every channel.
pub fn listed_blocks_black(img_bytes: &[u8], declared: &Grid, is_jpeg: bool) -> Result<bool> {
    let img = if is_jpeg { decode_gray(img_bytes)? } else { io::decode_bytes(img_bytes)? };
    let mask = util::bytes(&proof::to_pixels(declared, img.rows(), img.cols())?)?;
    let px = util::bytes(&img)?;
    let ch = img.channels() as usize;
    Ok(mask.iter().enumerate().filter(|&(_, &v)| v != 0).all(|(i, _)| px[i * ch..(i + 1) * ch].iter().all(|&c| c <= 8)))
}

/// Pixels of `a` and `b` (same size) inside a polygon are identical.
/// A protected region's pixels: its polygon, less the blocks of the fields'
/// bands hidden across it (a stamp's `except_blocks`).
fn region_mask(p: &Value, rows: i32, cols: i32) -> Result<Mat> {
    let mut m = util::zeros_u8(rows, cols)?;
    util::fill_poly(&mut m, &polygon(p), 255.0)?;
    if let Some(ex) = p["except_blocks"].as_array() {
        let w = cols as usize;
        let d = m.data_bytes_mut()?;
        for r in ex {
            let v: Vec<usize> = r.as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
            if v.len() != 4 {
                continue;
            }
            for y in v[1]..(v[1] + v[3]).min(rows as usize) {
                for x in v[0]..(v[0] + v[2]).min(w) {
                    d[y * w + x] = 0;
                }
            }
        }
    }
    Ok(m)
}

/// Blacked blocks (`blocks`) inside the protected regions of a page
/// `rows` x `cols` (a manifest page's `protected`, each region less its
/// `except_blocks`): what `verify` requires to be none, and `redact`
/// checks before anything is written.
pub fn protected_hits(protected: &[Value], blocks: &Grid, rows: i32, cols: i32) -> Result<usize> {
    let mut prot = util::zeros_u8(rows, cols)?;
    for p in protected {
        let m = region_mask(p, rows, cols)?;
        core::bitwise_or_def(&prot.clone(), &m, &mut prot)?;
    }
    let pb = proof::to_blocks(&prot)?;
    Ok(if pb.rows == blocks.rows && pb.cols == blocks.cols { blocks.and(&pb).count() } else { blocks.count() })
}

fn same_inside(a: &Mat, b: &Mat, p: &Value) -> Result<bool> {
    let region = region_mask(p, a.rows(), a.cols())?;
    let (r, av, bv) = (util::bytes(&region)?, util::bytes(a)?, util::bytes(b)?);
    let ch = a.channels() as usize;
    Ok(r.iter().enumerate().all(|(i, &v)| v == 0 || av[i * ch..(i + 1) * ch] == bv[i * ch..(i + 1) * ch]))
}

pub struct VerifyArgs<'a> {
    pub redacted: &'a Path,
    pub manifest: Option<&'a Path>,
    pub original: Option<&'a Path>,
    pub pubkey: Option<&'a Path>,
    pub ledger: Option<&'a Path>,
    pub overlay_dir: Option<&'a Path>,
    pub rerun_templates: Option<&'a Path>,
    /// certificates the PDF's signer must chain to (a self-signed one: itself)
    pub trust: &'a [PathBuf],
}

/// The PDF's digital signature (what PDF readers show), if it has one.
fn pdf_signature(r: &mut Report, pdf: &[u8], m: &Value, trust: &[PathBuf]) -> Result<()> {
    let trust = pdfsign::load_certificates(trust)?;
    let named = m["output"].get("pdf_signature");
    let c = match pdfsign::check(pdf, &trust) {
        Err(e) => {
            r.add(false, format!("digital signature unreadable: {:#}", e));
            return Ok(());
        }
        Ok(None) => {
            if named.is_some() || !trust.is_empty() {
                r.add(false, "the PDF carries no digital signature");
            } else {
                r.notes.push("the PDF is not digitally signed".into());
            }
            return Ok(());
        }
        Ok(Some(c)) => c,
    };
    let who = match &c.certificate {
        Some(x) => pdfsign::describe(x)?,
        None => Value::Null,
    };
    let subject = who["subject"].as_str().unwrap_or("?");
    let fp = who["certificate_sha256"].as_str().unwrap_or("");
    if c.valid && c.whole_file {
        r.add(true, format!("digital signature valid and covering the whole file (signed by {} at {})", subject, c.signed_at));
    } else {
        r.add(false, format!("digital signature: {}", c.error.as_deref().unwrap_or("does not cover the whole file (bytes were added after signing)")));
    }
    if let Some(n) = named {
        r.add(n["certificate_sha256"].as_str() == Some(fp), "the signing certificate is the one the manifest names");
    }
    match c.trusted {
        Some(true) => {
            r.add(true, "the signing certificate is trusted (--trust)");
        }
        Some(false) => {
            r.add(false, "the signing certificate does not chain to any --trust certificate");
        }
        None => r.notes.push(format!(
            "signing certificate{} SHA-256 {}: compare it with the one the publisher announced, or pass it with --trust",
            if who["self_signed"].as_bool() == Some(true) { " (self-signed)" } else { "" },
            fp
        )),
    }
    Ok(())
}

/// The folder of one re-run, only the user's, under the temporary folder:
/// named at random, so that re-runs at once in one process (the tests'
/// threads) or a name planted there beforehand can't share it; removed
/// when dropped, whether the re-run finished or failed.
pub struct RerunDir(pub PathBuf);

impl RerunDir {
    pub fn new() -> Result<RerunDir> {
        let mut b = [0u8; 8];
        mf::getrandom_fill(&mut b)?;
        let hex: String = b.iter().map(|x| format!("{:02x}", x)).collect();
        let d = std::env::temp_dir().join(format!("rfpii-rerun-{}-{}", std::process::id(), hex));
        let mut db = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut db, 0o700);
        db.create(&d)?; // fails if anything is there already
        Ok(RerunDir(d))
    }
}

impl Drop for RerunDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn verify(a: &VerifyArgs) -> Result<Report> {
    let mut r = Report::default();
    let manifest_path: PathBuf = match a.manifest {
        Some(p) => p.to_path_buf(),
        None => a.redacted.with_extension("manifest.json"),
    };
    let m = mf::read_json(&manifest_path)?;
    let pdf = std::fs::read(a.redacted)?;
    // the notice below each page: there, and saying what the manifest says
    if let Some(n) = m["output"]["notice"].as_str() {
        let want = format!("({}) Tj", io::pdf_text(n));
        let notices = io::pdf_notices(&pdf)?;
        let ok = !notices.is_empty() && notices.iter().all(|c| c.as_deref().is_some_and(|c| c.contains(&want)));
        r.add(ok, if ok { "each page carries the redaction notice the manifest records".to_string() } else { "a page lacks the redaction notice the manifest records, or shows another".to_string() });
    }
    // who published it, and on what legal basis (covered by the signature)
    if let Some(c) = m.get("controller").filter(|c| !c.is_null()) {
        r.notes.push(format!(
            "published by {} ({}), legal basis: {}; purpose: {}; controller record sha256 {}",
            c["controller"].as_str().unwrap_or("?"),
            c["operator_role"].as_str().unwrap_or("?"),
            c["legal_basis"].as_str().unwrap_or("?"),
            c["purpose"].as_str().unwrap_or("?"),
            c["sha256"].as_str().unwrap_or("?")
        ));
    }

    // 1. signature and ledger
    let ledger = match a.ledger {
        Some(l) => Some(mf::ledger_check(l)?),
        None => None,
    };
    if let Some(pk) = a.pubkey {
        let published = mf::load_public(pk)?;
        // a key the published one handed over to in the ledger, unless revoked
        let key = match &ledger {
            Some((_, _, entries)) => mf::signing_key(&m, &published, entries),
            None => Ok((published, vec![])),
        };
        match key {
            Ok((k, chain)) => {
                let why = mf::check_signature(&m, &k);
                let ok = why.is_empty();
                r.add(ok, if ok { "manifest signature valid".to_string() } else { format!("manifest signature: {}", why) });
                r.notes.extend(chain);
            }
            Err(why) => {
                r.add(false, format!("manifest signature: {}", why));
            }
        }
    } else {
        r.notes.push("no public key given: signature not checked".into());
    }
    if let (Some((ok, why, entries)), Some(_)) = (ledger, a.ledger) {
        r.add(ok, if ok { "ledger hash chain intact".to_string() } else { why });
        // taken down since (a leak found), and what replaced it
        let own = mf::digest(&m);
        match entries.iter().find(|e| e["type"] == "withdrawal" && e["manifest_sha256"].as_str() == Some(own.as_str())) {
            Some(w) => r.add(false, format!("not withdrawn: withdrawn in ledger entry {} ({}): {}", w["seq"], w["at"].as_str().unwrap_or("?"), w["reason"].as_str().unwrap_or(""))),
            None => r.add(true, "not withdrawn"),
        };
        if let Some(s) = m.get("supersedes").filter(|s| !s.is_null()) {
            r.notes.push(format!("this form replaces {} (manifest {}), withdrawn", s["name"].as_str().unwrap_or("?"), s["manifest_sha256"].as_str().unwrap_or("?")));
        }
        let h = mf::digest(&m);
        let hit = entries.iter().find(|e| e["manifest_sha256"].as_str() == Some(h.as_str()));
        match hit {
            Some(e) => r.add(true, format!("manifest recorded in ledger (entry {})", e["seq"])),
            None => r.add(false, "manifest not in ledger"),
        };
    }

    // 2. the published file is the one described
    r.add(proof::sha256(&pdf) == m["output"]["pdf_sha256"].as_str().unwrap_or(""), "redacted PDF matches the manifest's SHA-256");
    pdf_signature(&mut r, &pdf, &m, a.trust)?;
    let images = match io::pdf_images(&pdf) {
        Ok(i) => i,
        Err(e) => {
            r.add(false, format!("redacted PDF structure: {}", e));
            return Ok(r);
        }
    };
    let mpages = m["pages"].as_array().cloned().unwrap_or_default();
    if !r.add(images.len() == mpages.len(), format!("{} page image(s), as recorded", images.len())) {
        return Ok(r);
    }

    // one page of the source published on its own: it is compared with that
    // page of the original
    let one_page = m["source"]["page"].as_u64();
    let label = |n: u64| one_page.unwrap_or(n);
    let mut src_pages = None;
    if let Some(orig) = a.original {
        let data = std::fs::read(orig)?;
        let want = m["source"]["sha256"].as_str().unwrap_or("");
        r.add(proof::sha256(&data) == want, format!("original matches the manifest's source SHA-256 {}...", &want[..want.len().min(16)]));
        let sp = match one_page {
            None => {
                let sp = io::source_pages(&orig.to_string_lossy(), Some(&data))?;
                r.add(sp.len() == mpages.len(), "original has the same number of pages");
                sp
            }
            Some(k) => {
                let (p, n) = io::source_page(&orig.to_string_lossy(), &data, k as usize)?;
                r.add(Some(n as u64) == m["source"]["pages"].as_u64() && mpages.len() == 1, format!("original has {} pages, as recorded; this is page {}", n, k));
                vec![p]
            }
        };
        // shown as transmitted: turned or mirrored the same way (EXIF
        // orientation, PDF placement and rotation), on the same page
        // ...or turned upright as recorded: a photo with no orientation tag,
        // which Clef judged to be on its side
        let out = io::source_pages("redacted.pdf", Some(&pdf))?;
        for (k, (o, p)) in sp.iter().zip(&out).enumerate() {
            let ((size_o, place_o, rot_o), (size_p, place_p, rot_p)) = (io::shown(o), io::shown(p));
            let near = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(a, b)| (a - b).abs() < 0.01);
            let turn = mpages.get(k).and_then(|pm| pm["orientation"]["turn"].as_i64()).unwrap_or(0);
            let same = (rot_o + turn).rem_euclid(360) == rot_p && near(&[size_o.0, size_o.1], &[size_p.0, size_p.1]) && near(&place_o, &place_p);
            if turn == 0 {
                r.add(same, format!("page {}: shown as the original is (page size, placement and rotation)", label(k as u64 + 1)));
            } else {
                let judged = mpages[k]["orientation"]["judged"].as_str().unwrap_or("").replace('_', " ");
                let by = mpages[k]["orientation"]["model"].as_str().unwrap_or("");
                r.add(o.untagged, format!("page {}: the original is an image with no orientation tag, so it may be turned", label(k as u64 + 1)));
                r.add(same, format!("page {}: shown as the original is (page size and placement), turned {}° clockwise as recorded ({} judged it {})", label(k as u64 + 1), turn, by, judged));
            }
        }
        src_pages = Some(sp);
    } else {
        r.notes.push(
            "no original given: changed blocks are checked to be black, but equality of all other blocks needs the original (e.g. the copy on the IEBC portal)".into(),
        );
    }

    for (pm, (img_bytes, _)) in mpages.iter().zip(&images) {
        let n = pm["index"].as_u64().unwrap_or(0);
        let shown = label(n);
        let declared = proof::unpack(&pm["blocks"])?;
        let is_jpeg = pm["proof"].as_str() == Some("jpeg-dct");
        let kind = if is_jpeg { "jpeg" } else { "pixels" };
        r.add(proof::image_digest(kind, img_bytes)? == pm["output_image_sha256"].as_str().unwrap_or(""), format!("page {}: image matches the manifest", shown));
        let red_px = io::decode_bytes(img_bytes)?;
        // blacked blocks must not touch results regions
        let protected = pm["protected"].as_array().cloned().unwrap_or_default();
        let hits = protected_hits(&protected, &declared, red_px.rows(), red_px.cols())?;
        let n_stamps = protected.iter().filter(|p| p.get("kind").and_then(|v| v.as_str()) == Some("stamp")).count();
        let what = format!("{} protected results region(s) and {} stamp(s)", protected.len() - n_stamps, n_stamps);
        r.add(
            hits == 0,
            if hits == 0 { format!("page {}: no blacked block touches the {}", shown, what) } else { format!("page {}: {} blacked blocks inside protected results regions or stamps", shown, hits) },
        );
        let Some(sps) = &src_pages else {
            let dark = listed_blocks_black(img_bytes, &declared, is_jpeg)?;
            r.add(dark, format!("page {}: all {} listed blocks are black{}", shown, declared.count(), if is_jpeg { " (luma, as the DCT edit blacks them)" } else { "" }));
            if let Some(d) = a.overlay_dir {
                save(d, a.redacted, n, &overlay(&red_px, &declared, &protected)?)?;
            }
            continue;
        };
        let Some(sp) = sps.get(n as usize - 1) else { continue };
        let (cmp, what) = if is_jpeg {
            if !r.add(sp.kind == "jpeg", format!("page {}: original page is a JPEG, as recorded", shown)) {
                continue;
            }
            (proof::compare_jpeg(sp.data.as_ref().unwrap(), img_bytes, Some(&declared))?, "DCT coefficients")
        } else {
            if pm["source_ref"].as_str().unwrap_or("").contains("rendered") {
                r.notes.push(format!("page {}: original was rendered ({}); comparison depends on the same renderer version", shown, pm["source_ref"].as_str().unwrap_or("")));
            }
            (proof::compare_pixels(&sp.pixels, &red_px, Some(&declared))?, "pixels")
        };
        r.add(
            cmp.ok,
            if cmp.ok {
                format!(
                    "page {}: {} of {} blocks identical to the original ({}); {} changed, all listed and solid black",
                    shown,
                    cmp.identical_blocks,
                    cmp.total_blocks,
                    what,
                    cmp.changed_blocks.count()
                )
            } else {
                format!("page {}: {}", shown, cmp.problems.join("; "))
            },
        );
        // Results regions: same decoded pixels in both files, inside each
        // region's polygon (luminance for JPEG: colour is upsampled across
        // block edges by decoders).
        let (ia, ib) = if is_jpeg { (decode_gray(sp.data.as_ref().unwrap())?, decode_gray(img_bytes)?) } else { (sp.pixels.try_clone()?, red_px.try_clone()?) };
        let mut same = ia.rows() == ib.rows() && ia.cols() == ib.cols() && ia.channels() == ib.channels();
        for p in &protected {
            if !same {
                break;
            }
            same = same_inside(&ia, &ib, p)?;
        }
        r.add(
            same,
            format!("page {}: results regions and stamps decode to identical pixels in original and redacted{}", shown, if is_jpeg { " (luminance)" } else { "" }),
        );
        if let Some(d) = a.overlay_dir {
            save(d, a.redacted, n, &overlay(&sp.pixels, &cmp.changed_blocks, &protected)?)?;
        }
    }

    if let (Some(tdir), Some(orig)) = (a.rerun_templates, a.original) {
        let st = &m["settings"];
        // the re-run's own output is a redacted copy of the form: it goes to
        // a folder of its own, removed afterwards, never next to the user's files
        let work = RerunDir::new()?;
        let ms = MaskSettings::from_record(st);
        let cfg = Config {
            templates: tdir.to_string_lossy().into_owned(),
            out: work.0.join("out").to_string_lossy().into_owned(),
            review: work.0.join("review").to_string_lossy().into_owned(),
            align: AlignSettings::from_json(&st["align"]),
            mask: ms,
            strict_structure: st["strict_structure"].as_bool().unwrap_or(false),
            generic: st["generic"].as_bool().unwrap_or(false),
            vlm_audit: false,
            vlm_fallback: false,
            reviewer: None,
            vlm_rescue: false,
            vlm_rounds: 0,
            pdf_signer: None,
            orient: None,
            controller: None,
            transfers: None,
            kenya_hosts: vec![],
            supersedes: vec![],
            notice: false,
            spot_masks: vec![],
            // stage B's finds are replayed from the manifest (`nn_found`), as
            // the review's are: the networks are not run again
            nn_second_opinion: None,
            local_review: None,
            // and stage D's reads (`nn_stage_d`)
            nn_stage_d: None,
            nn_stage_d_job_review: false,
            nn_stage_d_all: false,
            // and stage E's (`nn_stage_e`), with the templates' check made again
            nn_stage_e: None,
            nn_stage_e_job_review: false,
            nn_stage_e_misses: st["nn_stage_e"]["misses"].as_str().and_then(crate::held::Misses::parse).unwrap_or_default(),
        };
        if let Some(o) = m.get("ocr") {
            let now = crate::ocr::info().map(|i| i["models"].clone()).unwrap_or(Value::Null);
            r.add(now == o["models"], "OCR models are the versions recorded");
        }
        let mut templates = load_templates(tdir)?;
        for t in templates.iter_mut() {
            prepare(t, &cfg.align)?;
        }
        let fp_ok = m["templates"].as_object().map(|o| o.iter().all(|(k, v)| templates.iter().any(|t| &t.name == k && Some(t.fingerprint.as_str()) == v.as_str()))).unwrap_or(true);
        r.add(fp_ok, "templates are the versions recorded");
        let seed = u64::from_str_radix(m["seed"].as_str().unwrap_or("0"), 16)?;
        let page = m["source"]["page"].as_u64().map(|k| k as usize);
        let o = process_document(&orig.to_string_lossy(), m["source"]["path"].as_str().unwrap_or(""), page, &templates, &cfg, Some(seed), None, Some(&m));
        drop(work);
        let o = o?;
        let digests = |pages: &Value| -> Vec<String> { pages.as_array().map(|a| a.iter().map(|p| p["output_image_sha256"].as_str().unwrap_or("").to_string()).collect()).unwrap_or_default() };
        let same = o.ok && o.manifest.as_ref().map(|om| digests(&om["pages"]) == digests(&m["pages"])).unwrap_or(false);
        r.add(same, "re-running the recorded code, templates and seed reproduces the same output");
    }
    Ok(r)
}

/// `verify --reinfer DIR`: the networks a manifest records (stage D's or
/// stage E's: M1 to M4, from DIR, which must hold the very files recorded)
/// run again on the original's pages the stage read, and how close they come to the
/// outputs recorded (`held::closeness`: M1's answer, M2's boxes by IoU,
/// M4's slots, M3's tiles by hash). A check on the models, not on the
/// form: the form's proof never depends on it. One line per page, each
/// with its closeness as JSON.
pub fn reinfer(m: &Value, original: &Path, dir: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let (recorded, key, stage) = if m["settings"]["nn_stage_e"].is_null() { (&m["settings"]["nn_stage_d"], "nn_stage_d", "D") } else { (&m["settings"]["nn_stage_e"], "nn_stage_e", "E") };
    if recorded.is_null() {
        out.push("reinfer: no network read any page of this form (stages D and E were off)".into());
        return Ok(out);
    }
    let c = crate::nn::check_with(dir, &crate::nn::registry()?, "A", false, true, true)?;
    let now: Vec<Value> = c.record()["models"].as_array().cloned().unwrap_or_default();
    let want: Vec<Value> = recorded["models"].as_array().cloned().unwrap_or_default();
    let same = |v: &[Value]| -> Vec<(String, String)> {
        let mut x: Vec<(String, String)> = v.iter().map(|e| (e["model"].as_str().unwrap_or("").to_string(), e["sha256"].as_str().unwrap_or("").to_string())).collect();
        x.sort();
        x
    };
    if same(&now) != same(&want) {
        anyhow::bail!("{}: not the models this form's manifest records", dir.display());
    }
    let data = std::fs::read(original)?;
    let page = m["source"]["page"].as_u64().map(|k| k as usize);
    let src = original.to_string_lossy().into_owned();
    let pages = match page {
        None => io::source_pages(&src, Some(&data))?,
        Some(k) => vec![io::source_page(&src, &data, k)?.0],
    };
    for (i, p) in m["pages"].as_array().into_iter().flatten().enumerate() {
        let Some(rec) = p.get(key).and_then(|d| crate::held::HeldRead::from_value(&d["read"])) else { continue };
        let Some(sp) = pages.get(i) else { continue };
        let again = crate::held::read_held(&c, &sp.pixels)?.as_recorded();
        let close = crate::held::closeness(&rec, &again);
        out.push(format!("reinfer: page {}: stage {}'s networks run again {}: {}", page.unwrap_or(i + 1), stage, if close["identical"] == true { "give the outputs recorded" } else { "differ from the outputs recorded" }, close));
    }
    if out.is_empty() {
        out.push(format!("reinfer: no page of this form was read by stage {}", stage));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A colour JPEG (4:2:0) with blue ink just right of a blacked column:
    /// the luma blocks are black, but the chroma block they share with the
    /// ink keeps its colour, so their RGB is not; without the original,
    /// verify checks the luma.
    #[test]
    fn black_luma_beside_coloured_ink_is_black() {
        let mut img = Mat::new_rows_cols_with_default(64, 64, core::CV_8UC3, Scalar::all(255.0)).unwrap();
        imgproc::rectangle(&mut img, core::Rect::new(40, 0, 24, 64), Scalar::new(255.0, 0.0, 0.0, 0.0), -1, imgproc::LINE_8, 0).unwrap();
        let jpg = io::encode(&img, "jpg", 90).unwrap();
        let mut g = Grid::new(8, 8);
        for r in 0..8 {
            g.set(r, 4, true); // x 32..40: half of the 16 px chroma block x 32..48
        }
        let red = proof::redact_jpeg(&jpg, &g).unwrap();
        assert!(red.chroma_blocks.as_ref().is_some_and(|c| !c.any()), "no chroma block is wholly masked");
        let px = io::decode_bytes(&red.data).unwrap();
        let rgb = util::bytes(&px).unwrap();
        let coloured = (0..64).any(|y| (32..40).any(|x| rgb[(y * 64 + x) * 3..(y * 64 + x) * 3 + 3].iter().any(|&c| c > 8)));
        assert!(coloured, "the shared chroma block colours the black luma");
        assert!(listed_blocks_black(&red.data, &g, true).unwrap());
        // a listed block that was not blacked fails, in luma or in pixels
        let mut more = g.clone();
        more.set(0, 2, true);
        assert!(!listed_blocks_black(&red.data, &more, true).unwrap());
        assert!(!listed_blocks_black(&red.data, &g, false).unwrap());
    }
}
