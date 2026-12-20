//! rfpii's own networks (NEURAL.md §4): M1, the page classifier, M2, the
//! field detector, and R1, the local reviewer's checker, run on ONNX Runtime
//! (the `ort` crate, loaded as `ocr.rs` loads it), on the CPU, one thread per
//! page, with graph optimisations fixed at the basic level, as
//! `nn/rfpii_nn/shadow.py` runs them.
//!
//! **Only registered models run.** A model folder holds `m1.onnx`,
//! `m2.onnx` and, for the local reviewer, `r1.onnx`; each file's SHA-256 must
//! be a version of its model in `nn/registry.json` (built into the binary),
//! or the folder is refused. The sessions are made from the bytes that were
//! hashed, so a file changed after the check is never run.
//!
//! **Pre-processing is `nn/rfpii_nn/pre.py`, step for step** (§4: defined
//! once, tested twice): the page as stored (no EXIF turn), RGB; made the
//! model's size on its long side with OpenCV (`INTER_AREA` when shrinking,
//! `INTER_LINEAR` when growing, the size rounded half to even as Python
//! rounds); scaled to (v / 255 - 0.5) / 0.25 in float32; padded with 0. A
//! golden-vector test (`tests/nn_golden.rs`) compares the input tensors with
//! Python's byte for byte, and the outputs within a stated tolerance.
//!
//! **What they are used for** (NEURAL.md §7), each a setting, off by default:
//!
//! - stage B, the second opinion (`redact --nn-stage-b`): M2's field boxes
//!   where the teacher (the pipeline) left the page visible are added as
//!   masks, as the vision review's finds are: the union of both, never less
//!   (`second_opinion`);
//! - stage C, the local reviewer (`redact --local-review`, and the job's QA):
//!   find, then check, on the published, redacted page: M2 finds fields, R1
//!   checks each on a crop (`ok`, `leak_signature`, `leak_number`), and what
//!   it confirms is masked as a review's find is (`review`). No model call,
//!   no transfer abroad.
//!
//! A model whose registered stage is below the one asked is refused unless
//! the run says `--nn-unpromoted` (for measuring a version before the gate
//! promotes it), which every manifest then records.

use anyhow::{anyhow, bail, Context, Result};
use opencv::core::{self, Mat, Rect};
use opencv::imgproc;
use opencv::prelude::*;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::pipeline::Found;
use crate::pyjson::round_n;
use crate::util::{self, Grid};

/// The registry the binary was built with (`nn/registry.json`).
pub const REGISTRY: &str = include_str!("../../nn/registry.json");

pub const M1_SIDE: usize = 384;
/// M2's side when its registry entry doesn't say (round 0's)
pub const M2_SIDE: usize = 768;
pub const MULTIPLE: usize = 32;
pub const STRIDE: f64 = 4.0;
/// R1's input: a field's crop fitted into this many px (h, w)
pub const R1_H: usize = 64;
pub const R1_W: usize = 256;
/// R1 crops a box grown by this share of the page's long side all round
pub const R1_GROW: f64 = 0.006;

pub const PRINTINGS: [&str; 9] = [
    "form34a_2022",
    "form34b_2022_block",
    "form34b_2022_block_b",
    "form34b_2022_block_c",
    "form34b_2022_results",
    "form34b_2022_results_b",
    "form34b_2022_results_layout_b",
    "form34b_2022_results_layout_c",
    "none",
];
pub const TURNS: [i64; 4] = [0, 90, 180, 270];
pub const KINDS: [&str; 3] = ["form", "blank", "not_form"];
/// M2's classes; round 0's model has the first nine
pub const CLASSES: [&str; 10] = ["signature", "id_number", "phone_number", "name", "stamp", "results_region", "agents_table", "declaration", "comments", "comment_text"];
pub const FIELDS: [&str; 3] = ["signature", "id_number", "phone_number"];
pub const R1_CLASSES: [&str; 3] = ["ok", "leak_signature", "leak_number"];
pub const STAGES: [&str; 5] = ["A", "B", "C", "D", "E"];

/// §0: no more than 5% more blacked blocks on a page
pub const MARGIN: f64 = 0.05;
/// a box with this share of its blocks blacked or more is something the
/// teacher masked (`nn/rfpii_nn/disagree.py`, NOTHING)
pub const NOTHING: f64 = 0.02;

// --- the registry --------------------------------------------------------------------------------

pub fn sha256_hex(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

/// The registry built into the binary.
pub fn registry() -> Result<Value> {
    serde_json::from_str(REGISTRY).context("nn/registry.json")
}

fn stage_index(s: &str) -> Option<usize> {
    STAGES.iter().position(|x| *x == s)
}

/// A model file checked against the registry: its bytes, as hashed, and
/// its entry.
#[derive(Clone)]
pub struct ModelFile {
    pub model: String,
    pub file: String,
    pub sha256: String,
    pub bytes: Arc<Vec<u8>>,
    pub entry: Value,
}

impl ModelFile {
    pub fn version(&self) -> &str {
        self.entry["version"].as_str().unwrap_or("")
    }
    pub fn stage(&self) -> &str {
        self.entry["stage"].as_str().unwrap_or("")
    }
    pub fn record(&self) -> Value {
        json!({"model": self.model, "version": self.version(), "stage": self.stage(), "file": self.file, "sha256": self.sha256})
    }
}

/// A model folder checked against the registry, and what its models need
/// to run: M2's side and class thresholds, R1's.
#[derive(Clone)]
pub struct Checked {
    pub dir: PathBuf,
    pub m1: ModelFile,
    pub m2: ModelFile,
    pub r1: Option<ModelFile>,
    /// M3 (the ink segmenter) and M4 (the character slots): stage D's
    pub m3: Option<ModelFile>,
    pub m4: Option<ModelFile>,
    pub side: usize,
    pub thresholds: Vec<f64>,
    /// run below the stage its registry entry has reached
    pub unpromoted: bool,
}

/// The registered entry of `model` whose ONNX file has SHA-256 `sha`.
pub fn find_entry<'a>(registry: &'a Value, model: &str, sha: &str) -> Option<&'a Value> {
    registry["models"].as_array()?.iter().find(|e| e["model"].as_str() == Some(model) && e["onnx"]["sha256"].as_str() == Some(sha))
}

/// Check a model folder against `registry`: M1 and M2, and R1 when
/// `reviewer`. Each file's SHA-256 must be a registered version of its
/// model, whose stage is at least `stage` unless `unpromoted`. Any
/// mismatch is refused.
pub fn check(dir: &Path, registry: &Value, stage: &str, reviewer: bool, unpromoted: bool) -> Result<Checked> {
    check_with(dir, registry, stage, reviewer, false, unpromoted)
}

/// `check`, and with `ink` M3 and M4 as well (m3.onnx, m4.onnx: stage D).
pub fn check_with(dir: &Path, registry: &Value, stage: &str, reviewer: bool, ink: bool, unpromoted: bool) -> Result<Checked> {
    let want = stage_index(stage).ok_or_else(|| anyhow!("no stage {:?}", stage))?;
    let load = |file: &str, model: &str| -> Result<ModelFile> {
        let path = dir.join(file);
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let sha = sha256_hex(&bytes);
        let Some(entry) = find_entry(registry, model, &sha) else {
            bail!("{}: SHA-256 {} is not a version of {} in nn/registry.json: refused", path.display(), sha, model);
        };
        let at = entry["stage"].as_str().and_then(stage_index).unwrap_or(0);
        if at < want && !unpromoted {
            bail!(
                "{}: {} {} is registered at stage {}, below {}: refused (the gate of NEURAL.md §7 promotes a version; --nn-unpromoted runs it anyway, for measuring, and the manifest says so)",
                path.display(),
                model,
                entry["version"].as_str().unwrap_or("?"),
                entry["stage"].as_str().unwrap_or("?"),
                stage
            );
        }
        Ok(ModelFile { model: model.into(), file: file.into(), sha256: sha, bytes: Arc::new(bytes), entry: entry.clone() })
    };
    let m1 = load("m1.onnx", "M1")?;
    let m2 = load("m2.onnx", "M2")?;
    let r1 = if reviewer { Some(load("r1.onnx", "R1")?) } else { None };
    let (m3, m4) = if ink { (Some(load("m3.onnx", "M3")?), Some(load("m4.onnx", "M4")?)) } else { (None, None) };
    let thresholds: Vec<f64> = m2.entry["thresholds"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).collect()).unwrap_or_default();
    if thresholds.is_empty() || thresholds.len() > CLASSES.len() {
        bail!("M2 {}: the registry gives no class thresholds", m2.version());
    }
    let side = m2.entry["input"]["side"].as_u64().map(|s| s as usize).unwrap_or(M2_SIDE);
    let below = std::iter::once(&m1).chain(std::iter::once(&m2)).chain(r1.as_ref()).chain(m3.as_ref()).chain(m4.as_ref()).any(|m| stage_index(m.stage()).unwrap_or(0) < want);
    Ok(Checked { dir: dir.to_path_buf(), m1, m2, r1, m3, m4, side, thresholds, unpromoted: below })
}

impl Checked {
    /// What a manifest and the ledger record of the models.
    pub fn record(&self) -> Value {
        let mut models = vec![self.m1.record(), self.m2.record()];
        for m in [&self.r1, &self.m3, &self.m4].into_iter().flatten() {
            models.push(m.record());
        }
        json!({"models": models, "runtime": crate::ocr::runtime_name(), "unpromoted": self.unpromoted})
    }

    /// R1's settings from its registry entry: the score M2 must reach for a
    /// field to be checked on a redacted page (per class), and the share of
    /// leak R1 must give for a find to be confirmed.
    pub fn review_thresholds(&self) -> (Vec<f64>, f64) {
        let r = self.r1.as_ref().map(|r| &r.entry).cloned().unwrap_or(Value::Null);
        let find: Vec<f64> = r["find_thresholds"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).collect()).unwrap_or_else(|| self.thresholds.clone());
        let check = r["check_threshold"].as_f64().unwrap_or(0.5);
        (find, check)
    }
}

// --- sessions ------------------------------------------------------------------------------------

fn session(m: &ModelFile) -> Result<Session> {
    let env = crate::ocr::environment()?;
    let e = |e: ort::Error<ort::session::builder::SessionBuilder>| anyhow!("{e}");
    let mut b = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    b = b.with_optimization_level(GraphOptimizationLevel::Level1).map_err(e)?;
    b = b.with_intra_threads(1).map_err(e)?;
    b = b.with_inter_threads(1).map_err(e)?;
    b = b.with_parallel_execution(false).map_err(e)?;
    // pages of every size are read
    b = b.with_memory_pattern(false).map_err(e)?;
    b.commit_from_memory(&m.bytes).map_err(|err| anyhow!("loading {} {}: {err}", m.model, m.version()))
}

/// The sessions of one model folder, made once per thread.
pub struct Nets {
    sha: String,
    m1: Session,
    m2: Session,
    r1: Option<Session>,
    m3: Option<Session>,
    m4: Option<Session>,
}

thread_local! {
    /// This thread's sessions, one set per set of models (most recent
    /// last): a run reads with stage D's models and reviews with the local
    /// reviewer's, page after page, and loading a set again each time it
    /// changes costs seconds.
    static NETS: RefCell<Vec<Nets>> = const { RefCell::new(Vec::new()) };
}

/// How many sets of sessions a thread keeps.
const NETS_KEPT: usize = 3;

fn key(c: &Checked) -> String {
    let o = |m: &Option<ModelFile>| m.as_ref().map(|r| r.sha256.clone()).unwrap_or_default();
    format!("{}{}{}{}{}", c.m1.sha256, c.m2.sha256, o(&c.r1), o(&c.m3), o(&c.m4))
}

/// Run `f` with this thread's sessions of `c`'s models.
pub fn with_nets<T>(c: &Checked, f: impl FnOnce(&mut Nets) -> Result<T>) -> Result<T> {
    NETS.with(|n| {
        let mut n = n.borrow_mut();
        let k = key(c);
        match n.iter().position(|x| x.sha == k) {
            Some(i) => {
                let x = n.remove(i);
                n.push(x);
            }
            None => {
                if n.len() >= NETS_KEPT {
                    n.remove(0);
                }
                n.push(Nets {
                    sha: k,
                    m1: session(&c.m1)?,
                    m2: session(&c.m2)?,
                    r1: c.r1.as_ref().map(session).transpose()?,
                    m3: c.m3.as_ref().map(session).transpose()?,
                    m4: c.m4.as_ref().map(session).transpose()?,
                });
            }
        }
        f(n.last_mut().unwrap())
    })
}

fn tensor(shape: [usize; 4], data: Vec<f32>) -> Result<Tensor<f32>> {
    Tensor::from_array((shape, data)).map_err(|e| anyhow!("{e}"))
}

// --- pre-processing (nn/rfpii_nn/pre.py) ---------------------------------------------------------

/// A BGR (or grey) page as RGB, as `pre.decode` gives it.
pub fn rgb(img: &Mat) -> Result<Mat> {
    let mut out = Mat::default();
    let code = if img.channels() == 1 { imgproc::COLOR_GRAY2RGB } else { imgproc::COLOR_BGR2RGB };
    imgproc::cvt_color_def(img, &mut out, code)?;
    Ok(out)
}

/// `pre.fit`: the size (w, h) with the long side `side`, rounded half to
/// even as Python's `round` does.
pub fn fit(w: usize, h: usize, side: usize) -> (usize, usize) {
    let s = side as f64 / w.max(h) as f64;
    let r = |v: usize| (util::round_even(v as f64 * s) as i64).max(1) as usize;
    (r(w), r(h))
}

/// `pre.resize_long`: the image made `side` px on its long side, and the
/// scale (new px per old).
pub fn resize_long(img: &Mat, side: usize) -> Result<(Mat, f64)> {
    let (w, h) = (img.cols() as usize, img.rows() as usize);
    let (nw, nh) = fit(w, h, side);
    if (nw, nh) == (w, h) {
        return Ok((img.try_clone()?, 1.0));
    }
    let interp = if nw < w { imgproc::INTER_AREA } else { imgproc::INTER_LINEAR };
    Ok((util::resize(img, nw as i32, nh as i32, interp)?, nw as f64 / w as f64))
}

const INV255: f32 = (1.0f64 / 255.0) as f32;

/// `pre.normalise` of an RGB u8 image into a CHW float32 canvas of `ch` x
/// `cw` (zeros elsewhere), at the top left.
fn put(img: &Mat, ch: usize, cw: usize) -> Result<Vec<f32>> {
    let (h, w) = (img.rows() as usize, img.cols() as usize);
    let d = util::bytes(img)?;
    let mut out = vec![0f32; 3 * ch * cw];
    for y in 0..h.min(ch) {
        for x in 0..w.min(cw) {
            for c in 0..3 {
                let v = d[(y * w + x) * 3 + c] as f32 * INV255;
                out[c * ch * cw + y * cw + x] = (v - 0.5f32) * 4.0f32;
            }
        }
    }
    Ok(out)
}

/// `pre.m1_input`: (3, 384, 384).
pub fn m1_input(rgb: &Mat) -> Result<Vec<f32>> {
    let (small, _) = resize_long(rgb, M1_SIDE)?;
    put(&small, M1_SIDE, M1_SIDE)
}

pub fn padded(n: usize) -> usize {
    n.div_ceil(MULTIPLE) * MULTIPLE
}

/// `pre.m2_input`: (3, H, W) padded to a multiple of 32, its H and W, and
/// the scale (input px per page px).
pub fn m2_input(rgb: &Mat, side: usize) -> Result<(Vec<f32>, usize, usize, f64)> {
    let (small, s) = resize_long(rgb, side)?;
    let (h, w) = (padded(small.rows() as usize), padded(small.cols() as usize));
    Ok((put(&small, h, w)?, h, w, s))
}

/// `pre.turn_upright`: a page whose content stands turned `turn` degrees
/// clockwise, stood up (turned that much counter-clockwise).
pub fn turn_upright(img: &Mat, turn: i64) -> Result<Mat> {
    let k = (turn / 90).rem_euclid(4);
    if k == 0 {
        return Ok(img.try_clone()?);
    }
    let code = match k {
        1 => core::ROTATE_90_COUNTERCLOCKWISE,
        2 => core::ROTATE_180,
        _ => core::ROTATE_90_CLOCKWISE,
    };
    let mut out = Mat::default();
    core::rotate(img, &mut out, code)?;
    Ok(out)
}

/// `pre.boxes_upright`: boxes on a w x h page turned `turn` degrees
/// clockwise, on the page stood up.
pub fn boxes_upright(boxes: &[[f64; 4]], w: f64, h: f64, turn: i64) -> Vec<[f64; 4]> {
    let k = (turn / 90).rem_euclid(4);
    boxes
        .iter()
        .map(|b| {
            let [mut x0, mut y0, mut x1, mut y1] = *b;
            let (mut ww, mut hh) = (w, h);
            for _ in 0..k {
                (x0, y0, x1, y1) = (y0, ww - x1, y1, ww - x0);
                (ww, hh) = (hh, ww);
            }
            let _ = hh;
            [x0, y0, x1, y1]
        })
        .collect()
}

/// R1's crop of `b` (x0, y0, x1, y1) on an RGB page: the box grown by
/// `R1_GROW` of the page's long side all round (whole px, inside the page),
/// fitted into R1_H x R1_W at the top left as `resize_long` fits a page.
pub fn r1_input(rgb: &Mat, b: [f64; 4]) -> Result<Vec<f32>> {
    let (w, h) = (rgb.cols() as f64, rgb.rows() as f64);
    let g = R1_GROW * w.max(h);
    let x0 = ((b[0] - g).floor().max(0.0) as i32).min(rgb.cols() - 1);
    let y0 = ((b[1] - g).floor().max(0.0) as i32).min(rgb.rows() - 1);
    let x1 = ((b[2] + g).ceil().min(w) as i32).max(x0 + 1);
    let y1 = ((b[3] + g).ceil().min(h) as i32).max(y0 + 1);
    let crop = Mat::roi(rgb, Rect::new(x0, y0, x1 - x0, y1 - y0))?.try_clone()?;
    let (cw, ch) = ((x1 - x0) as f64, (y1 - y0) as f64);
    let s = (R1_W as f64 / cw).min(R1_H as f64 / ch);
    let nw = ((util::round_even(cw * s) as i64).max(1) as usize).min(R1_W);
    let nh = ((util::round_even(ch * s) as i64).max(1) as usize).min(R1_H);
    let small = if (nw, nh) == (cw as usize, ch as usize) {
        crop
    } else {
        let interp = if nw < cw as usize { imgproc::INTER_AREA } else { imgproc::INTER_LINEAR };
        util::resize(&crop, nw as i32, nh as i32, interp)?
    };
    put(&small, R1_H, R1_W)
}

// --- decoding (nn/rfpii_nn/models.py) ------------------------------------------------------------

/// A box of M2's, on the page as stored: its class, x0 y0 x1 y1 (page px,
/// to 0.1 px) and score (to 4 decimals), as the shadow records them.
#[derive(Clone, Debug, PartialEq)]
pub struct NnBox {
    pub class: String,
    pub rect: [f64; 4],
    pub score: f64,
}

impl NnBox {
    pub fn to_value(&self) -> Value {
        json!({"class": self.class, "box": self.rect.iter().map(|&v| round_n(v, 1)).collect::<Vec<_>>(), "score": self.score})
    }
}

fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = ix * iy;
    let area = |r: &[f64; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let u = area(a) + area(b) - inter;
    if u > 0.0 { inter / u.max(1e-9) } else { 0.0 }
}

/// `models.nms`: greedy, best first (ties in order).
fn nms(boxes: &[[f64; 4]], scores: &[f64], thr: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = Vec::new();
    while let Some(&i) = order.first() {
        keep.push(i);
        order = order[1..].iter().copied().filter(|&j| iou(&boxes[i], &boxes[j]) < thr).collect();
    }
    keep
}

fn sigmoid(z: f32) -> f64 {
    1.0 / (1.0 + (-(z as f64)).exp())
}

/// `models.decode`: boxes from M2's outputs for one page. `hm` (C, h, w)
/// logits and `ltrb` (4, h, w) in input px; a peak is a heatmap value the
/// largest in its 3x3 neighbourhood and above its class's threshold; its
/// box is its distances to the four edges; per class, non-maximum
/// suppression at IoU 0.5. Boxes divided by `scale` and clipped to `size`.
#[allow(clippy::too_many_arguments)]
pub fn decode(hm: &[f32], ltrb: &[f32], c: usize, h: usize, w: usize, thresholds: &[f64], scale: f64, size: Option<(f64, f64)>) -> Vec<NnBox> {
    const TOP_K: usize = 200;
    let p: Vec<f64> = hm.iter().map(|&z| sigmoid(z)).collect();
    let at = |k: usize, y: isize, x: isize| -> f64 {
        if y < 0 || x < 0 || y >= h as isize || x >= w as isize { -1.0 } else { p[k * h * w + y as usize * w + x as usize] }
    };
    let mut cand: Vec<(usize, usize, usize, f64)> = Vec::new();
    for k in 0..c {
        let th = thresholds.get(k).copied().unwrap_or(1.0) - 1e-12;
        for y in 0..h {
            for x in 0..w {
                let v = p[k * h * w + y * w + x];
                if v <= th {
                    continue;
                }
                let mut top = f64::NEG_INFINITY;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        top = top.max(at(k, y as isize + dy, x as isize + dx));
                    }
                }
                if v >= top {
                    cand.push((k, y, x, v));
                }
            }
        }
    }
    if cand.len() > TOP_K * c {
        cand.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));
        cand.truncate(TOP_K * c);
    }
    let boxes: Vec<[f64; 4]> = cand
        .iter()
        .map(|&(_, y, x, _)| {
            let (cx, cy) = ((x as f64 + 0.5) * STRIDE, (y as f64 + 0.5) * STRIDE);
            let g = |k: usize| ltrb[k * h * w + y * w + x] as f64;
            let mut b = [(cx - g(0)) / scale, (cy - g(1)) / scale, (cx + g(2)) / scale, (cy + g(3)) / scale];
            if let Some((sw, sh)) = size {
                b[0] = b[0].clamp(0.0, sw);
                b[2] = b[2].clamp(0.0, sw);
                b[1] = b[1].clamp(0.0, sh);
                b[3] = b[3].clamp(0.0, sh);
            }
            b
        })
        .collect();
    let mut out: Vec<NnBox> = Vec::new();
    for k in 0..c {
        let ok: Vec<usize> = (0..cand.len()).filter(|&i| cand[i].0 == k && boxes[i][2] - boxes[i][0] > 1.0 && boxes[i][3] - boxes[i][1] > 1.0).collect();
        if ok.is_empty() {
            continue;
        }
        let bs: Vec<[f64; 4]> = ok.iter().map(|&i| boxes[i]).collect();
        let ss: Vec<f64> = ok.iter().map(|&i| cand[i].3).collect();
        for j in nms(&bs, &ss, 0.5).into_iter().take(TOP_K) {
            out.push(NnBox { class: CLASSES[k].to_string(), rect: bs[j].map(|v| round_n(v, 1)), score: round_n(ss[j], 4) });
        }
    }
    sort_boxes(&mut out);
    out
}

fn sort_boxes(out: &mut [NnBox]) {
    let ci = |c: &str| CLASSES.iter().position(|x| *x == c).unwrap_or(usize::MAX);
    out.sort_by(|a, b| {
        ci(&a.class)
            .cmp(&ci(&b.class))
            .then(b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.rect.partial_cmp(&b.rect).unwrap_or(std::cmp::Ordering::Equal))
    });
}

fn softmax(z: &[f32]) -> Vec<f64> {
    let m = z.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn argmax(p: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..p.len() {
        if p[i] > p[best] {
            best = i;
        }
    }
    best
}

/// M1's answer for one page (`models.m1_answer`).
#[derive(Clone, Debug, PartialEq)]
pub struct M1Answer {
    pub printing: String,
    pub printing_p: f64,
    pub turn: i64,
    pub turn_p: f64,
    pub kind: String,
    pub kind_p: f64,
}

impl M1Answer {
    pub fn from_logits(printing: &[f32], turn: &[f32], kind: &[f32]) -> M1Answer {
        let (p, t, k) = (softmax(printing), softmax(turn), softmax(kind));
        let (ip, it, ik) = (argmax(&p), argmax(&t), argmax(&k));
        M1Answer {
            printing: PRINTINGS.get(ip).unwrap_or(&"none").to_string(),
            printing_p: round_n(p[ip], 4),
            turn: TURNS[it.min(3)],
            turn_p: round_n(t[it], 4),
            kind: KINDS.get(ik).unwrap_or(&"form").to_string(),
            kind_p: round_n(k[ik], 4),
        }
    }
    pub fn to_value(&self) -> Value {
        json!({"printing": self.printing, "printing_p": self.printing_p, "turn": self.turn, "turn_p": self.turn_p, "kind": self.kind, "kind_p": self.kind_p})
    }
}

/// What the networks read on one page: M1's answer and M2's boxes on the
/// page as stored, every box scoring at least its class's threshold (or
/// `low` where lower).
pub struct PageRead {
    pub m1: M1Answer,
    pub boxes: Vec<NnBox>,
    /// the page as M2 read it (stood up), RGB
    pub upright: Mat,
    /// M2's boxes on the upright page
    pub upright_boxes: Vec<NnBox>,
}

impl Nets {
    /// M1's logits for a page (RGB, as stored): printing, turn, kind.
    pub fn m1_logits(&mut self, rgb: &Mat) -> Result<[Vec<f32>; 3]> {
        let x = m1_input(rgb)?;
        let out = self.m1.run(ort::inputs![tensor([1, 3, M1_SIDE, M1_SIDE], x)?]).map_err(|e| anyhow!("{e}"))?;
        let get = |i: usize| -> Result<Vec<f32>> { Ok(out[i].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?.1.to_vec()) };
        Ok([get(0)?, get(1)?, get(2)?])
    }

    /// M1's answer for a page (RGB, as stored).
    pub fn m1(&mut self, rgb: &Mat) -> Result<M1Answer> {
        let [p, t, k] = self.m1_logits(rgb)?;
        Ok(M1Answer::from_logits(&p, &t, &k))
    }

    /// M2's raw outputs on an upright RGB page: heatmap logits (C, h, w),
    /// box distances (4, h, w), C, h, w and the scale.
    pub fn m2_raw(&mut self, rgb: &Mat, side: usize) -> Result<(Vec<f32>, Vec<f32>, usize, usize, usize, f64)> {
        let (x, h, w, s) = m2_input(rgb, side)?;
        let out = self.m2.run(ort::inputs![tensor([1, 3, h, w], x)?]).map_err(|e| anyhow!("{e}"))?;
        let (shape, hm) = out[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        let (c, oh, ow) = (shape[1] as usize, shape[2] as usize, shape[3] as usize);
        let hm = hm.to_vec();
        let ltrb = out[1].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?.1.to_vec();
        Ok((hm, ltrb, c, oh, ow, s))
    }

    /// M1 then M2 on a page (BGR or grey, as stored), as `shadow.read_page`.
    pub fn read(&mut self, img: &Mat, c: &Checked, thresholds: &[f64]) -> Result<PageRead> {
        let rgb = rgb(img)?;
        let m1 = self.m1(&rgb)?;
        let up = turn_upright(&rgb, m1.turn)?;
        let (hm, ltrb, nc, h, w, s) = self.m2_raw(&up, c.side)?;
        let (uw, uh) = (up.cols() as f64, up.rows() as f64);
        let upright_boxes = decode(&hm, &ltrb, nc, h, w, thresholds, s, Some((uw, uh)));
        let mut boxes = upright_boxes.clone();
        if m1.turn != 0 {
            let back = boxes_upright(&boxes.iter().map(|b| b.rect).collect::<Vec<_>>(), uw, uh, (360 - m1.turn).rem_euclid(360));
            for (b, nb) in boxes.iter_mut().zip(back) {
                b.rect = nb.map(|v| round_n(v, 1));
            }
        }
        Ok(PageRead { m1, boxes, upright: up, upright_boxes })
    }

    /// R1's probabilities (ok, leak_signature, leak_number) for boxes on an
    /// upright RGB page.
    pub fn r1(&mut self, rgb: &Mat, boxes: &[[f64; 4]]) -> Result<Vec<[f64; 3]>> {
        let Some(r1) = self.r1.as_mut() else { bail!("no R1 in this model folder") };
        let mut out = Vec::with_capacity(boxes.len());
        for chunk in boxes.chunks(32) {
            let mut data = Vec::with_capacity(chunk.len() * 3 * R1_H * R1_W);
            for b in chunk {
                data.extend(r1_input(rgb, *b)?);
            }
            let res = r1.run(ort::inputs![tensor([chunk.len(), 3, R1_H, R1_W], data)?]).map_err(|e| anyhow!("{e}"))?;
            let (_, z) = res[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
            for k in 0..chunk.len() {
                let p = softmax(&z[k * 3..k * 3 + 3]);
                out.push([p[0], p[1], p[2]]);
            }
        }
        Ok(out)
    }
}

// --- M3, the ink segmenter (nn/rfpii_nn/m3.py) ---------------------------------------------------

/// M3 reads a page in tiles of this many px, overlapping by `M3_OVERLAP`.
pub const M3_TILE: usize = 512;
pub const M3_OVERLAP: usize = 64;
/// M3's classes, as separate sigmoids, and the bits a mask gives them.
pub const M3_CLASSES: [&str; 4] = ["paper", "print", "pen", "stamp"];
pub const M3_PRINT: u8 = 1;
pub const M3_PEN: u8 = 2;
pub const M3_STAMP: u8 = 4;

/// `m3.starts`: where the tiles start along a side of `n` px.
pub fn m3_starts(n: usize) -> Vec<usize> {
    if n <= M3_TILE {
        return vec![0];
    }
    let mut out: Vec<usize> = (0..n - M3_TILE).step_by(M3_TILE - M3_OVERLAP).collect();
    if out.last() != Some(&(n - M3_TILE)) {
        out.push(n - M3_TILE);
    }
    out
}

/// `m3.owned`: the span [lo, hi) each tile owns, split at the middle of
/// each overlap.
pub fn m3_owned(st: &[usize], n: usize) -> Vec<(usize, usize)> {
    let t = M3_TILE.min(n);
    (0..st.len())
        .map(|i| {
            let lo = if i == 0 { 0 } else { (st[i - 1] + t + st[i]) / 2 };
            let hi = if i == st.len() - 1 { n } else { (st[i] + t + st[i + 1]) / 2 };
            (lo, hi)
        })
        .collect()
}

/// One tile of M3's reading: cut from the page (x0, y0, x1, y1), the
/// region it owns, and the SHA-256 of its owned mask (`m3_tile_sha`).
#[derive(Clone, Debug, PartialEq)]
pub struct M3Tile {
    pub tile: [usize; 4],
    pub owned: [usize; 4],
    pub sha256: String,
}

impl M3Tile {
    pub fn to_value(&self) -> Value {
        json!({"tile": self.tile, "owned": self.owned, "sha256": self.sha256})
    }
    pub fn from_value(v: &Value) -> Option<M3Tile> {
        let four = |k: &str| -> Option<[usize; 4]> {
            let a: Vec<usize> = v[k].as_array()?.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect();
            (a.len() == 4).then(|| [a[0], a[1], a[2], a[3]])
        };
        Some(M3Tile { tile: four("tile")?, owned: four("owned")?, sha256: v["sha256"].as_str()?.to_string() })
    }
}

/// `m3.tiles`: the tiles of a w x h page, row by row, each cut (at most
/// a tile each way) and owned.
pub fn m3_tiles(w: usize, h: usize) -> Vec<([usize; 4], [usize; 4])> {
    let (xs, ys) = (m3_starts(w), m3_starts(h));
    let (ox, oy) = (m3_owned(&xs, w), m3_owned(&ys, h));
    let mut out = Vec::new();
    for (j, &y) in ys.iter().enumerate() {
        for (i, &x) in xs.iter().enumerate() {
            out.push(([x, y, (x + M3_TILE).min(w), (y + M3_TILE).min(h)], [ox[i].0, oy[j].0, ox[i].1, oy[j].1]));
        }
    }
    out
}

/// `m3.tile_input`: (3, 512, 512) float32 0-255, the tile cut from an RGB
/// page and padded at the right and bottom by repeating its edge pixels.
pub fn m3_tile_input(rgb: &Mat, t: [usize; 4]) -> Result<Vec<f32>> {
    let [x0, y0, x1, y1] = t;
    let crop = Mat::roi(rgb, Rect::new(x0 as i32, y0 as i32, (x1 - x0) as i32, (y1 - y0) as i32))?.try_clone()?;
    let (ph, pw) = (M3_TILE - (y1 - y0), M3_TILE - (x1 - x0));
    let crop = if ph > 0 || pw > 0 {
        let mut p = Mat::default();
        core::copy_make_border(&crop, &mut p, 0, ph as i32, 0, pw as i32, core::BORDER_REPLICATE, core::Scalar::all(0.0))?;
        p
    } else {
        crop
    };
    let d = util::bytes(&crop)?;
    let n = M3_TILE * M3_TILE;
    let mut out = vec![0f32; 3 * n];
    for (i, px) in d.chunks_exact(3).enumerate() {
        for c in 0..3 {
            out[c * n + i] = px[c] as f32;
        }
    }
    Ok(out)
}

/// `m3.bits_of` for one pixel's four probabilities.
fn m3_bits(p: [f32; 4]) -> u8 {
    let mut b = 0u8;
    if p[1] > 0.5 {
        b |= M3_PRINT;
    }
    if p[2] > 0.5 {
        b |= M3_PEN;
    }
    if p[3] > 0.5 {
        b |= M3_STAMP;
    }
    b
}

/// `m3.tile_sha`: the SHA-256 of a tile's owned mask, as a manifest
/// records it: the bits row by row, then its width and height as 4-byte
/// little-endian numbers.
pub fn m3_tile_sha(bits: &[u8], w: usize, h: usize) -> String {
    let mut hh = Sha256::new();
    hh.update(bits);
    hh.update((w as u32).to_le_bytes());
    hh.update((h as u32).to_le_bytes());
    hex::encode(hh.finalize())
}

// --- M4, the character slots (nn/rfpii_nn/m4.py) ----------------------------------------------------

pub const M4_H: usize = 48;
pub const M4_MAX_W: usize = 640;
pub const M4_GROW_X: f64 = 0.3;
pub const M4_GROW_Y: f64 = 0.1;
/// The counts of characters a rule can mask a number by: the pipeline's
/// digits (8 for an ID, 10 for a phone number), give or take, as
/// `m4.PLAUSIBLE`; any other count and the number is hidden whole.
pub fn m4_plausible(class: &str, n: usize) -> bool {
    match class {
        "id_number" => (6..=9).contains(&n),
        "phone_number" => (9..=11).contains(&n),
        _ => false,
    }
}

/// `m4.strip_box`: the strip's region of a w x h page, whole px inside it.
pub fn m4_strip_box(b: &[f64; 4], w: usize, h: usize) -> [usize; 4] {
    let bh = (b[3] - b[1]).max(1.0);
    let (w, h) = (w as i64, h as i64);
    let x0 = ((b[0] - M4_GROW_X * bh).floor() as i64).max(0).min(w - 1);
    let y0 = ((b[1] - M4_GROW_Y * bh).floor() as i64).max(0).min(h - 1);
    let x1 = ((b[2] + M4_GROW_X * bh).ceil() as i64).min(w).max(x0 + 1);
    let y1 = ((b[3] + M4_GROW_Y * bh).ceil() as i64).min(h).max(y0 + 1);
    [x0 as usize, y0 as usize, x1 as usize, y1 as usize]
}

/// `m4.strip_size`: the strip's width at 48 px high.
pub fn m4_strip_w(cw: usize, ch: usize) -> usize {
    let s = M4_H as f64 / ch as f64;
    (util::round_even(cw as f64 * s) as usize).max(1).min(M4_MAX_W)
}

/// `m4.strip_input`: (48, W) float32 for a number's box on an RGB page
/// (upright), its width W, and the strip's region on the page.
pub fn m4_input(rgb: &Mat, b: &[f64; 4]) -> Result<(Vec<f32>, usize, [usize; 4])> {
    let r = m4_strip_box(b, rgb.cols() as usize, rgb.rows() as usize);
    let crop = Mat::roi(rgb, Rect::new(r[0] as i32, r[1] as i32, (r[2] - r[0]) as i32, (r[3] - r[1]) as i32))?.try_clone()?;
    let mut grey = Mat::default();
    imgproc::cvt_color_def(&crop, &mut grey, imgproc::COLOR_RGB2GRAY)?;
    let (cw, ch) = (grey.cols() as usize, grey.rows() as usize);
    let nw = m4_strip_w(cw, ch);
    let s = if (nw, M4_H) == (cw, ch) {
        grey
    } else {
        util::resize(&grey, nw as i32, M4_H as i32, if M4_H < ch { imgproc::INTER_AREA } else { imgproc::INTER_LINEAR })?
    };
    let d = util::bytes(&s)?;
    Ok((d.iter().map(|&v| (255.0f32 - v as f32) * INV255).collect(), nw, r))
}

/// `m4.decode`: the slots [start, end) in strip columns from the columns'
/// probabilities: the columns inside a character, cut at the cuts (local
/// peaks over 0.5, at least 3 columns apart) and at gaps; a slot needs 3
/// columns inside.
pub fn m4_decode(p_in: &[f32], p_cut: &[f32]) -> Vec<(usize, usize)> {
    let n = p_in.len();
    let mut cuts: Vec<usize> = Vec::new();
    for i in 0..n {
        let lo = i.saturating_sub(2);
        let hi = (i + 3).min(n);
        let peak = p_cut[lo..hi].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if p_cut[i] > 0.5 && p_cut[i] >= peak && !cuts.iter().any(|&c| c.abs_diff(i) < 3) {
            cuts.push(i);
        }
    }
    let mut slots = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    for i in 0..n {
        if p_in[i] > 0.5 && !cuts.contains(&i) {
            cur = Some(match cur {
                None => (i, i + 1),
                Some((a, _)) => (a, i + 1),
            });
        } else if let Some(c) = cur.take() {
            slots.push(c);
        }
    }
    if let Some(c) = cur {
        slots.push(c);
    }
    slots.into_iter().filter(|(a, b)| b - a >= 3).collect()
}

/// `m4.to_page`: strip columns -> page x, each slot [x0, x1].
pub fn m4_to_page(slots: &[(usize, usize)], r: [usize; 4], nw: usize) -> Vec<[f64; 2]> {
    let sx = (r[2] - r[0]) as f64 / nw as f64;
    slots.iter().map(|&(a, b)| [round_n(r[0] as f64 + a as f64 * sx, 1), round_n(r[0] as f64 + b as f64 * sx, 1)]).collect()
}

impl Nets {
    /// M3's four probabilities on one tile cut from an RGB page: (4, 512,
    /// 512), class by class.
    pub fn m3_tile(&mut self, rgb: &Mat, t: [usize; 4]) -> Result<Vec<f32>> {
        let Some(m3) = self.m3.as_mut() else { bail!("no M3 in this model folder") };
        let x = m3_tile_input(rgb, t)?;
        let out = m3.run(ort::inputs![tensor([1, 3, M3_TILE, M3_TILE], x)?]).map_err(|e| anyhow!("{e}"))?;
        Ok(out[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?.1.to_vec())
    }

    /// M3 on an RGB page (as stored), as `m3.read_page`: the mask (CV_8U,
    /// bits `M3_PRINT`, `M3_PEN`, `M3_STAMP`) and each tile read. `only`:
    /// boxes (x0, y0, x1, y1); when given, only the tiles whose owned
    /// region meets one are read, and the rest of the mask is 0.
    pub fn m3_page(&mut self, rgb: &Mat, only: Option<&[[f64; 4]]>) -> Result<(Mat, Vec<M3Tile>)> {
        let (w, h) = (rgb.cols() as usize, rgb.rows() as usize);
        let mut out = vec![0u8; w * h];
        let mut recs = Vec::new();
        for (t, o) in m3_tiles(w, h) {
            if let Some(bs) = only {
                if !bs.iter().any(|b| b[0] < o[2] as f64 && b[2] > o[0] as f64 && b[1] < o[3] as f64 && b[3] > o[1] as f64) {
                    continue;
                }
            }
            let p = self.m3_tile(rgb, t)?;
            let n = M3_TILE * M3_TILE;
            let (ow, oh) = (o[2] - o[0], o[3] - o[1]);
            let mut sub = vec![0u8; ow * oh];
            for y in 0..oh {
                for x in 0..ow {
                    let (ty, tx) = (o[1] + y - t[1], o[0] + x - t[0]);
                    let k = ty * M3_TILE + tx;
                    let b = m3_bits([p[k], p[n + k], p[2 * n + k], p[3 * n + k]]);
                    sub[y * ow + x] = b;
                    out[(o[1] + y) * w + o[0] + x] = b;
                }
            }
            recs.push(M3Tile { tile: t, owned: o, sha256: m3_tile_sha(&sub, ow, oh) });
        }
        Ok((util::from_bytes(h as i32, w as i32, &out)?, recs))
    }

    /// M4's two probabilities per column (inside, cut) for a strip.
    pub fn m4_raw(&mut self, x: Vec<f32>, w: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let Some(m4) = self.m4.as_mut() else { bail!("no M4 in this model folder") };
        let t = Tensor::from_array(([1usize, M4_H, w], x)).map_err(|e| anyhow!("{e}"))?;
        let out = m4.run(ort::inputs![t]).map_err(|e| anyhow!("{e}"))?;
        let z = out[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?.1.to_vec();
        Ok((z[..w].to_vec(), z[w..2 * w].to_vec()))
    }

    /// M4's slots for a number's box on an RGB page (upright): each
    /// character's [x0, x1] on the page.
    pub fn m4_slots(&mut self, rgb: &Mat, b: &[f64; 4]) -> Result<Vec<[f64; 2]>> {
        let (x, w, r) = m4_input(rgb, b)?;
        let (pi, pc) = self.m4_raw(x, w)?;
        Ok(m4_to_page(&m4_decode(&pi, &pc), r, w))
    }
}

// --- stage B: the second opinion -----------------------------------------------------------------

fn area(b: &[f64; 4]) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

/// Share of `b` inside `o` (of b's area).
fn inside(b: &[f64; 4], o: &[f64; 4]) -> f64 {
    let ix = (b[2].min(o[2]) - b[0].max(o[0])).max(0.0);
    let iy = (b[3].min(o[3]) - b[1].max(o[1])).max(0.0);
    ix * iy / area(b).max(1e-6)
}

fn block_span(lo: f64, hi: f64, n: usize) -> (usize, usize) {
    let a = (lo.max(0.0) / 8.0).floor() as usize;
    let b = ((hi.max(0.0) / 8.0).ceil() as usize).min(n);
    (a.min(n), b)
}

/// Share of the blocks under `b` that `g` has blacked.
pub fn blacked_share(g: &Grid, b: &[f64; 4]) -> f64 {
    let (c0, c1) = block_span(b[0], b[2], g.cols);
    let (r0, r1) = block_span(b[1], b[3], g.rows);
    if c1 <= c0 || r1 <= r0 {
        return 0.0;
    }
    let mut n = 0;
    for r in r0..r1 {
        for c in c0..c1 {
            n += g.get(r, c) as usize;
        }
    }
    n as f64 / ((r1 - r0) * (c1 - c0)) as f64
}

/// The protected results regions of a page (`PageResult::protected`, the
/// entries with a polygon that are not stamps) and its stamps' circles.
pub fn protected_parts(protected: &[Value]) -> (Vec<Vec<[f64; 2]>>, Vec<[f64; 3]>) {
    let mut regions = Vec::new();
    let mut stamps = Vec::new();
    for p in protected {
        if p["kind"].as_str() == Some("stamp") {
            if let Some(c) = p["circle"].as_array().filter(|c| c.len() == 3) {
                stamps.push([c[0].as_f64().unwrap_or(0.0), c[1].as_f64().unwrap_or(0.0), c[2].as_f64().unwrap_or(0.0)]);
            }
        } else if let Some(poly) = p["polygon"].as_array() {
            let pts: Vec<[f64; 2]> = poly.iter().filter_map(|q| Some([q[0].as_f64()?, q[1].as_f64()?])).collect();
            if pts.len() >= 3 {
                regions.push(pts);
            }
        }
    }
    (regions, stamps)
}

/// Share of `b` inside the stamps (circles), the largest over them, on a
/// 9 x 9 lattice of points (`disagree.Page.in_stamp`).
pub fn in_stamps(b: &[f64; 4], stamps: &[[f64; 3]]) -> f64 {
    let mut best: f64 = 0.0;
    for &[cx, cy, r] in stamps {
        let mut n = 0;
        for i in 0..9 {
            for j in 0..9 {
                let x = b[0] + (b[2] - b[0]) * i as f64 / 8.0;
                let y = b[1] + (b[3] - b[1]) * j as f64 / 8.0;
                n += ((x - cx).powi(2) + (y - cy).powi(2) <= r * r) as usize;
            }
        }
        best = best.max(n as f64 / 81.0);
    }
    best
}

/// The blocks a mask of `b` could black (as `pipeline::mask_found` masks a
/// find: a signature's box grown by 4 px; a number's digits searched for 8
/// px around its box, so 12 px to be safe): does any of them touch a
/// protected results region? Then the pipeline's gate would refuse the
/// page, so the find is dropped instead.
pub fn touches_regions(b: &[f64; 4], class: &str, regions: &[Vec<[f64; 2]>], rows: i32, cols: i32) -> Result<bool> {
    if regions.is_empty() {
        return Ok(false);
    }
    let mut m = util::zeros_u8(rows, cols)?;
    for r in regions {
        util::fill_poly(&mut m, r, 255.0)?;
    }
    let pb = crate::proof::to_blocks(&m)?;
    let e = if class == "signature" { 4.0 } else { 12.0 };
    let g = [b[0] - e, b[1] - e, b[2] + e, b[3] + e];
    let (c0, c1) = block_span(g[0], g[2], pb.cols);
    let (r0, r1) = block_span(g[1], g[3], pb.rows);
    for r in r0..r1 {
        for c in c0..c1 {
            if pb.get(r, c) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Form 34A's printed text height in its reference (template.yaml
/// `text_h`), for a template that doesn't say
pub const TEXT_H: f64 = 34.6;

/// Is a signature box in the comments box: at least half inside one of the
/// student's comments boxes, or inside the template's comments area
/// (`area`, x0, y0, x1, y1, placed by the alignment)?
pub fn in_comments(sig: &NnBox, boxes: &[NnBox], area: Option<&[f64; 4]>) -> bool {
    if sig.class != "signature" {
        return false;
    }
    if area.is_some_and(|a| inside(&sig.rect, a) >= 0.5) {
        return true;
    }
    boxes.iter().any(|b| b.class == "comments" && inside(&sig.rect, &b.rect) >= 0.5)
}

/// The model's reading in the comments box (`disagree.comment_writing`): a
/// signature box in the comments box, at least half covered by the
/// student's `comment_text` boxes, the best of which scores higher than the
/// signature, is the comments' writing: the model doesn't take it for a
/// signature. Comment text stays readable (the owner's decision of 19
/// December 2026); a signature there is masked when the rules take it for
/// one too (`rules_signature`).
pub fn comment_writing(sig: &NnBox, boxes: &[NnBox], area: Option<&[f64; 4]>) -> bool {
    if !in_comments(sig, boxes, area) {
        return false;
    }
    let texts: Vec<&NnBox> = boxes.iter().filter(|b| b.class == "comment_text" && inside(&sig.rect, &b.rect) > 0.0).collect();
    let covered: f64 = texts.iter().map(|t| inside(&sig.rect, &t.rect)).sum::<f64>().min(1.0);
    let best = texts.iter().map(|t| t.score).fold(0.0, f64::max);
    covered >= 0.5 && best > sig.score
}

/// Writing left visible in a box, as the leak check reads it
/// (`disagree.Page.writing`): ink pixels, and character-sized marks
/// (8-connected, at least a quarter of the box's height or 8 px tall, over
/// 30 px). `visible`: the page's dark ink, less the template's print, less
/// the blacked blocks (255 = writing).
pub fn writing(visible: &Mat, b: &[f64; 4]) -> Result<(usize, usize)> {
    let (w, h) = (visible.cols(), visible.rows());
    let x0 = (util::round_even(b[0]) as i32).clamp(0, w);
    let y0 = (util::round_even(b[1]) as i32).clamp(0, h);
    let x1 = (util::round_even(b[2]) as i32).clamp(0, w);
    let y1 = (util::round_even(b[3]) as i32).clamp(0, h);
    if x1 <= x0 || y1 <= y0 {
        return Ok((0, 0));
    }
    let sub = Mat::roi(visible, Rect::new(x0, y0, x1 - x0, y1 - y0))?.try_clone()?;
    let px = core::count_non_zero(&sub)? as usize;
    if px == 0 {
        return Ok((0, 0));
    }
    let (_, stats, _) = util::components(&sub)?;
    let tall = 8f64.max(0.25 * (y1 - y0) as f64);
    let glyphs = stats.iter().filter(|s| s[3] as f64 >= tall && s[4] > 30).count();
    Ok((px, glyphs))
}

/// Do the rules take the writing showing in `b` for a signature
/// (`disagree.rules_signature`)? The pipeline's test for a signature in the
/// comments (DESIGN.md, "Comments on a templated form"; `generic`'s
/// `free_signatures`, strict), on the box: after a 2x2 opening, its pieces
/// (8-connected, at least 20 px at a 34 px text height `h`) hold a joined
/// stroke at least 1.4 text heights wide that isn't a straight line (its
/// rotated box at most a quarter of a text height thick and at least two
/// long), and fewer than 8 letter-sized pieces (at most one text height
/// wide and 1.4 tall). OCR's reading is not repeated. Returns (signature,
/// widest stroke in text heights, letters).
pub fn rules_signature(visible: &Mat, b: &[f64; 4], h: f64) -> Result<(bool, f64, usize)> {
    let (w, hh) = (visible.cols(), visible.rows());
    let x0 = (util::round_even(b[0]) as i32).clamp(0, w);
    let y0 = (util::round_even(b[1]) as i32).clamp(0, hh);
    let x1 = (util::round_even(b[2]) as i32).clamp(0, w);
    let y1 = (util::round_even(b[3]) as i32).clamp(0, hh);
    if x1 <= x0 || y1 <= y0 {
        return Ok((false, 0.0, 0));
    }
    let sub = Mat::roi(visible, Rect::new(x0, y0, x1 - x0, y1 - y0))?.try_clone()?;
    let sub = util::morph(&sub, imgproc::MORPH_OPEN, &util::ones_kernel(2, 2)?)?;
    if core::count_non_zero(&sub)? == 0 {
        return Ok((false, 0.0, 0));
    }
    let (lab, st, _) = util::components(&sub)?;
    let labv = util::labels_vec(&lab)?;
    let sw = sub.cols() as usize;
    let min_px = 20.0 * (h / 34.0).powi(2);
    let (mut stroke, mut letters) = (0i32, 0usize);
    for (j, s) in st.iter().enumerate().skip(1) {
        let [x, y, cw, ch, a] = *s;
        if (a as f64) < min_px {
            continue;
        }
        if cw as f64 <= 1.0 * h && ch as f64 <= 1.4 * h {
            letters += 1;
        }
        if cw <= stroke {
            continue;
        }
        let mut pts: opencv::core::Vector<core::Point2f> = opencv::core::Vector::new();
        for yy in y..y + ch {
            for xx in x..x + cw {
                if labv[yy as usize * sw + xx as usize] == j as i32 {
                    pts.push(core::Point2f::new(xx as f32, yy as f32));
                }
            }
        }
        if pts.len() >= 10 {
            let r = opencv::geometry::min_area_rect(&pts)?;
            let (ra, rb) = (r.size.width as f64, r.size.height as f64);
            if ra.min(rb) <= 0.25 * h && ra.max(rb) >= 2.0 * h {
                continue;
            }
        }
        stroke = cw;
    }
    Ok((stroke as f64 >= 1.4 * h && letters < 8, round_n(stroke as f64 / h, 2), letters))
}

/// The comments' text height on a page (px) and the template's comments
/// area there (x0, y0, x1, y1), as the alignment `hm` (template -> page)
/// places them; Form 34A's text height at 1:1 without a template.
pub fn comments_geometry(t: Option<&crate::templates::Template>, hm: Option<&[[f64; 3]; 3]>) -> (f64, Option<[f64; 4]>) {
    let th = t.and_then(|t| t.text_h).unwrap_or(TEXT_H);
    let Some(m) = hm else { return (th, None) };
    let det = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / (m[2][2] * m[2][2]);
    let scale = det.abs().sqrt();
    let area = t.and_then(|t| t.free_text.iter().find(|(n, _)| n == "comments")).map(|(_, r)| {
        let pts = [[r[0], r[1]], [r[0] + r[2], r[1]], [r[0], r[1] + r[3]], [r[0] + r[2], r[1] + r[3]]];
        let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for [x, y] in pts {
            let z = m[2][0] * x + m[2][1] * y + m[2][2];
            let (px, py) = ((m[0][0] * x + m[0][1] * y + m[0][2]) / z, (m[1][0] * x + m[1][1] * y + m[1][2]) / z);
            b = [b[0].min(px), b[1].min(py), b[2].max(px), b[3].max(py)];
        }
        b
    });
    (th * if scale > 0.0 { scale } else { 1.0 }, area)
}

/// The comments box's two readings of a signature box with writing
/// showing: the model's (not the comments' writing) and the rules'.
pub fn comments_readings(b: &NnBox, boxes: &[NnBox], area: Option<&[f64; 4]>, visible: &Mat, text_h: f64) -> Result<(bool, bool)> {
    let model = !comment_writing(b, boxes, area);
    let rules = rules_signature(visible, &b.rect, text_h)?.0;
    Ok((model, rules))
}

/// Is what shows in `b` a possible leak by the leak check's reading: a
/// signature with more than a stray mark of ink, a number with 5 written
/// characters in a row (8 for a phone number)?
pub fn shows(class: &str, px: usize, glyphs: usize, b: &[f64; 4]) -> bool {
    match class {
        "signature" => px as f64 >= 60f64.max(0.01 * area(b)),
        "phone_number" => glyphs >= 8,
        _ => glyphs >= 5,
    }
}

/// The page's writing left visible by the teacher: dark ink (the
/// pipeline's rule) less the template's print where the alignment puts it
/// (its reference's dark ink, grown by 3 px) and less the blacked blocks.
pub fn visible_writing(img: &Mat, reference: Option<&Mat>, h: Option<&[[f64; 3]; 3]>, blocks: &Grid) -> Result<Mat> {
    let gray = util::gray(img)?;
    let dark = crate::stamps::dark_ink(&gray)?;
    let mut out = dark;
    if let (Some(r), Some(h)) = (reference, h) {
        let rd = crate::stamps::dark_ink(r)?;
        let mut warped = Mat::default();
        imgproc::warp_perspective(&rd, &mut warped, &util::mat3(h)?, core::Size::new(img.cols(), img.rows()), imgproc::INTER_NEAREST, core::BORDER_CONSTANT, core::Scalar::all(0.0), core::AlgorithmHint::ALGO_HINT_DEFAULT)?;
        let printed = util::dilate(&warped, &util::ones_kernel(7, 7)?)?;
        out = util::subtract(&out, &printed)?;
    }
    let black = crate::proof::to_pixels(blocks, img.rows(), img.cols())?;
    util::subtract(&out, &black)
}

/// Why each of a page's student field boxes is or isn't added as a mask
/// at stage B.
#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    /// the teacher masked something under it already (2% of its blocks)
    Masked,
    /// a mask of it would touch a protected results region: the gate
    /// refuses it, so it is dropped (and reported as collateral)
    ResultsRegion,
    /// at least half inside a stamp: the stamp rule decides what is hidden there
    Stamp,
    /// in the comments box, neither the model nor the rules take it for a
    /// signature: the comments' writing, which stays readable
    CommentWriting,
    /// in the comments box, the model and the rules both take it for a
    /// signature: added, as a signature anywhere else is
    CommentsSignature,
    /// in the comments box, only one of them takes it for a signature: not
    /// added (comment text stays readable); flagged in the round's report
    CommentsOneReading,
    /// the leak check reads nothing the rules would hide in it
    NoWriting,
    /// added: the student finds a field the teacher left visible
    Added,
}

impl Decision {
    pub fn name(&self) -> &'static str {
        match self {
            Decision::Masked => "masked by the teacher",
            Decision::ResultsRegion => "results region",
            Decision::Stamp => "stamp",
            Decision::CommentWriting => "comments' writing",
            Decision::CommentsSignature => "added: a signature in the comments (model and rules)",
            Decision::CommentsOneReading => "comments: one reading only",
            Decision::NoWriting => "no writing by the leak check",
            Decision::Added => "added",
        }
    }
}

/// Stage B on one page the teacher would publish: which of the student's
/// field boxes (`boxes`: every class, at its threshold, on the page as
/// stored) are added as masks, each with why the others aren't. `blocks`,
/// `protected`: the teacher's; `visible`: computed on first need;
/// `comments`: the template's comments area on the page and the comments'
/// text height (`comments_geometry`).
pub fn second_opinion(
    boxes: &[NnBox],
    blocks: &Grid,
    protected: &[Value],
    rows: i32,
    cols: i32,
    comments: (f64, Option<[f64; 4]>),
    visible: impl FnMut() -> Result<Mat>,
) -> Result<Vec<(NnBox, Decision)>> {
    Ok(second_opinion_with(boxes, blocks, protected, rows, cols, comments, visible)?.0)
}

/// `second_opinion`, also giving back the visible writing when it was
/// computed (a page with a box the leak check was asked of).
pub fn second_opinion_with(
    boxes: &[NnBox],
    blocks: &Grid,
    protected: &[Value],
    rows: i32,
    cols: i32,
    comments: (f64, Option<[f64; 4]>),
    mut visible: impl FnMut() -> Result<Mat>,
) -> Result<(Vec<(NnBox, Decision)>, Option<Mat>)> {
    let (text_h, area) = comments;
    let (regions, stamps) = protected_parts(protected);
    let mut out = Vec::new();
    let mut vis: Option<Mat> = None;
    for b in boxes.iter().filter(|b| FIELDS.contains(&b.class.as_str())) {
        let d = if blacked_share(blocks, &b.rect) >= NOTHING {
            Decision::Masked
        } else if touches_regions(&b.rect, &b.class, &regions, rows, cols)? {
            Decision::ResultsRegion
        } else if in_stamps(&b.rect, &stamps) >= 0.5 {
            Decision::Stamp
        } else {
            if vis.is_none() {
                vis = Some(visible()?);
            }
            let v = vis.as_ref().unwrap();
            let (px, glyphs) = writing(v, &b.rect)?;
            if !shows(&b.class, px, glyphs, &b.rect) {
                Decision::NoWriting
            } else if in_comments(b, boxes, area.as_ref()) {
                // the comments box: a signature is masked when the model and
                // the rules both take it for one; comment text stays readable
                match comments_readings(b, boxes, area.as_ref(), v, text_h)? {
                    (true, true) => Decision::CommentsSignature,
                    (false, false) => Decision::CommentWriting,
                    _ => Decision::CommentsOneReading,
                }
            } else {
                Decision::Added
            }
        };
        out.push((b.clone(), d));
    }
    Ok((out, vis))
}

/// The stage-B finds that don't count toward §0's margin (the owner's
/// decision of 19 December 2026): whole signatures the model and the rules
/// (DESIGN.md's shape test, `rules_signature`) both take for one, in the
/// comments box (`CommentsSignature`, both readings already asked) and
/// anywhere else (an added signature box whose visible writing the rules
/// take for one). Every other addition counts.
pub fn agreed_signatures(decided: &[(NnBox, Decision)], visible: Option<&Mat>, text_h: f64) -> Result<Vec<[f64; 4]>> {
    let mut out = Vec::new();
    for (b, d) in decided {
        let agreed = match d {
            Decision::CommentsSignature => true,
            Decision::Added if b.class == "signature" => match visible {
                Some(v) => rules_signature(v, &b.rect, text_h)?.0,
                None => false,
            },
            _ => false,
        };
        if agreed {
            out.push(b.rect);
        }
    }
    Ok(out)
}

/// The blocks a page's masks of `rects` touch (each filled with the
/// pipeline's 4 px margin), on a grid of `rows` x `cols` blocks.
pub fn blocks_of(rects: &[[f64; 4]], rows: usize, cols: usize) -> Grid {
    let mut g = Grid::new(rows, cols);
    for r in rects {
        let (c0, c1) = block_span(r[0] - 4.0, r[2] + 4.0, cols);
        let (r0, r1) = block_span(r[1] - 4.0, r[3] + 4.0, rows);
        for y in r0..r1 {
            for x in c0..c1 {
                g.set(y, x, true);
            }
        }
    }
    g
}

/// The stage-B finds of a page as the pipeline masks them, and their record.
pub fn finds(decided: &[(NnBox, Decision)]) -> (Vec<Found>, Vec<Value>) {
    let mut found = Vec::new();
    let mut rec = Vec::new();
    for (b, d) in decided {
        if *d == Decision::Added || *d == Decision::CommentsSignature {
            found.push(Found { label: b.class.clone(), rect: b.rect });
            rec.push(json!({"label": b.class, "box": b.rect.iter().map(|&v| round_n(v, 1)).collect::<Vec<_>>(), "score": b.score}));
        }
    }
    (found, rec)
}

/// Counts of a page's stage-B decisions, by why.
pub fn decision_counts(decided: &[(NnBox, Decision)]) -> Value {
    let mut m = serde_json::Map::new();
    for (_, d) in decided {
        let e = m.entry(d.name().to_string()).or_insert(json!(0));
        *e = json!(e.as_u64().unwrap_or(0) + 1);
    }
    Value::Object(m)
}

/// §0's margin on one page: the blocks stage B blacks beyond the
/// teacher's, whether every teacher block is still blacked (the union,
/// never less), and whether the extra is within 5% of the teacher's.
/// Blocks in `exempt` (`blocks_of` the page's agreed signatures) are not
/// counted as extra.
pub fn margin(teacher: &Grid, with_b: &Grid, exempt: &Grid) -> (usize, bool, bool) {
    let rows = teacher.rows.max(with_b.rows);
    let cols = teacher.cols.max(with_b.cols);
    let (t, b) = (teacher.resized(rows, cols), with_b.resized(rows, cols));
    let extra = b.and_not(&t).and_not(&exempt.resized(rows, cols)).count();
    let kept = !t.and_not(&b).any();
    let within = extra as f64 <= MARGIN * t.count().max(1) as f64;
    (extra, kept, within)
}

/// Stage B on one page the pipeline publishes (`p`, read from `img`, the
/// page as stored): what the networks read, and the boxes added as masks.
/// Also gives the boxes of the finds that §0's margin doesn't count
/// (`agreed_signatures`).
pub fn second_opinion_page(c: &Checked, img: &Mat, p: &crate::pipeline::PageResult, templates: &[crate::templates::Template]) -> Result<(Value, Vec<Found>, Vec<[f64; 4]>)> {
    let Some(blocks) = p.blocks.as_ref() else { return Ok((json!({"skipped": "no blocks"}), vec![], vec![])) };
    let read = with_nets(c, |n| n.read(img, c, &c.thresholds))?;
    let t = templates.iter().find(|t| t.name == p.template);
    let reference = t.map(|t| &t.image);
    let comments = comments_geometry(t, p.h.as_ref());
    let (decided, vis) = second_opinion_with(&read.boxes, blocks, &p.protected, img.rows(), img.cols(), comments, || visible_writing(img, reference, p.h.as_ref(), blocks))?;
    let (found, added) = finds(&decided);
    let agreed = agreed_signatures(&decided, vis.as_ref(), comments.0)?;
    let rec = json!({"m1": read.m1.to_value(), "field_boxes": decided.len(), "decisions": decision_counts(&decided), "added": added,
                     "agreed_signatures": agreed.len()});
    Ok((rec, found, agreed))
}

/// Is the centre of `r` (x0, y0, x1, y1) inside `area` (x, y, w, h)?
pub fn centre_in(r: &[f64; 4], area: [i32; 4]) -> bool {
    let (cx, cy) = ((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0);
    let [x, y, w, h] = area.map(|v| v as f64);
    cx >= x && cx <= x + w && cy >= y && cy <= y + h
}

/// What a ledger entry records of the networks a manifest's run used:
/// stage B's and the local reviewer's models (version, stage, SHA-256),
/// or None when neither was on.
pub fn ledger_record(m: &Value) -> Option<Value> {
    let b = m["settings"].get("nn_stage_b").filter(|v| !v.is_null());
    let c = m["review_settings"].get("local_review").filter(|v| !v.is_null());
    let d = m["settings"].get("nn_stage_d").filter(|v| !v.is_null());
    let e = m["settings"].get("nn_stage_e").filter(|v| !v.is_null());
    if b.is_none() && c.is_none() && d.is_none() && e.is_none() {
        return None;
    }
    let models = |v: Option<&Value>| v.map(|v| v["models"].clone());
    let mut r = json!({"stage_b": models(b), "local_review": models(c)});
    // stage D: the models, and the pages they read (a held page published)
    if let Some(d) = d {
        let pages: Vec<Value> = m["pages"].as_array().into_iter().flatten().filter(|p| p.get("nn_stage_d").is_some()).map(|p| p["index"].clone()).collect();
        r["stage_d"] = json!({"models": d["models"], "pages": pages});
    }
    // stage E: the models, the pages they read (every page), and those the
    // templates could not read, which the networks alone decided
    if let Some(e) = e {
        let read = |p: &&Value| p.get("nn_stage_e").is_some();
        let pages: Vec<Value> = m["pages"].as_array().into_iter().flatten().filter(read).map(|p| p["index"].clone()).collect();
        let alone: Vec<Value> = m["pages"].as_array().into_iter().flatten().filter(read).filter(|p| p["nn_stage_e"]["check"]["templates"]["ok"] != true).map(|p| p["index"].clone()).collect();
        r["stage_e"] = json!({"models": e["models"], "misses": e["misses"], "pages": pages, "networks_alone": alone});
    }
    Some(r)
}

// --- stage C: the local reviewer -----------------------------------------------------------------

/// What the local review knows of a page beyond its pixels, for the
/// comments box's policy: the writing showing (`visible_writing` on the
/// original with the blocks now blacked), the template's comments area and
/// the comments' text height (`comments_geometry`).
pub struct ReviewPage {
    pub visible: Mat,
    pub comments: (f64, Option<[f64; 4]>),
}

impl ReviewPage {
    /// From the page as stored (`original`), the blocks blacked on it now,
    /// its template and alignment (`templates`, `hm`: template -> page).
    pub fn new(original: &Mat, blocks: &Grid, template: &str, hm: Option<&[[f64; 3]; 3]>, templates: &[crate::templates::Template]) -> Result<ReviewPage> {
        let t = templates.iter().find(|t| t.name == template);
        let visible = visible_writing(original, t.map(|t| &t.image), hm, blocks)?;
        Ok(ReviewPage { visible, comments: comments_geometry(t, hm) })
    }

    /// From a published page and its manifest record (a job's review, where
    /// the original isn't at hand): its writing is the published page's
    /// dark ink less the template's print and less the blocks the manifest
    /// says are blacked.
    pub fn from_manifest(published: &Mat, mp: &Value, templates: &[crate::templates::Template]) -> Result<ReviewPage> {
        let blocks = crate::proof::unpack(&mp["blocks"])?;
        let hm: Option<[[f64; 3]; 3]> = serde_json::from_value(mp["alignment"]["H"].clone()).ok();
        ReviewPage::new(published, &blocks, mp["template"].as_str().unwrap_or(""), hm.as_ref(), templates)
    }
}

/// The local review of a *redacted* page (BGR or grey): M2 finds fields on
/// the page as published (M1 stands it up), at R1's find thresholds; R1
/// checks each on a crop; a field whose share of leak (signature and
/// number together) reaches the check threshold is a find, masked as a
/// review's find is (a signature whole, a number by its rule). In the
/// comments box (with `page`), a find is kept only when the model (R1, on a
/// signature box the comments rule doesn't read as the comments' writing)
/// and the rules (`rules_signature`) both take it for a signature; comment
/// text stays readable. Boxes on the page as stored. Nothing leaves the
/// machine.
pub fn review(c: &Checked, redacted: &Mat, page: Option<&ReviewPage>) -> Result<crate::vlm::FindResult> {
    let (find_th, check_th) = c.review_thresholds();
    with_nets(c, |n| {
        let read = n.read(redacted, c, &find_th)?;
        let fields: Vec<(usize, &NnBox)> = read.upright_boxes.iter().enumerate().filter(|(_, b)| FIELDS.contains(&b.class.as_str())).collect();
        let rects: Vec<[f64; 4]> = fields.iter().map(|(_, b)| b.rect).collect();
        let probs = if rects.is_empty() { vec![] } else { n.r1(&read.upright, &rects)? };
        let mut found = Vec::new();
        let mut spots = Vec::new();
        for ((i, b), p) in fields.iter().zip(&probs) {
            let leak = p[1] + p[2];
            let mut kept = leak >= check_th;
            // the label masked: a number class's own; a signature R1 reads
            // as a number is masked as both (whole)
            let label = if b.class == "signature" { "signature".to_string() } else { b.class.clone() };
            let page_box = read.boxes[*i].rect;
            let mut spot = json!({"label": label, "box": page_box.iter().map(|&v| round_n(v, 1)).collect::<Vec<_>>(), "find_score": b.score,
                                  "p": [round_n(p[0], 4), round_n(p[1], 4), round_n(p[2], 4)], "kept": kept});
            if let (true, Some(pg)) = (kept, page) {
                let (text_h, area) = pg.comments;
                let sb = &read.boxes[*i];
                if in_comments(sb, &read.boxes, area.as_ref()) {
                    let (model, rules) = comments_readings(sb, &read.boxes, area.as_ref(), &pg.visible, text_h)?;
                    kept = model && rules;
                    spot["kept"] = json!(kept);
                    spot["comments"] = json!(match (model, rules) {
                        (true, true) => "both",
                        (false, false) => "neither",
                        (true, false) => "model only",
                        (false, true) => "rules only",
                    });
                }
            }
            spots.push(spot);
            if kept {
                found.push(Found { label, rect: page_box.map(|v| v.round()) });
            }
        }
        let record = json!({"reviewer": "local", "host": "local", "models": c.record()["models"].clone(), "m1": read.m1.to_value(),
                            "find_thresholds": find_th, "check_threshold": check_th, "spots": spots});
        Ok(crate::vlm::FindResult { found, record })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_rounds_half_to_even_as_python() {
        // 1654 x 2340 at 384: s = 384/2340; 1654 * s = 271.4... -> 271
        assert_eq!(fit(1654, 2340, 384), (271, 384));
        // a half: 5 * (3/6) = 2.5 -> 2 in Python, 3 rounding away
        assert_eq!(fit(5, 6, 3), (2, 3));
        assert_eq!(fit(7, 6, 3), (3, 3)); // 6 * 3/7 = 2.57 -> 3
        assert_eq!(fit(1, 1000, 10), (1, 10)); // never 0
        assert_eq!(padded(271), 288);
        assert_eq!(padded(32), 32);
    }

    #[test]
    fn boxes_upright_matches_python() {
        // pre.boxes_upright([[10, 20, 30, 60]], 100, 200, 90) == [[20, 70, 60, 90]]
        assert_eq!(boxes_upright(&[[10.0, 20.0, 30.0, 60.0]], 100.0, 200.0, 90), vec![[20.0, 70.0, 60.0, 90.0]]);
        // a half turn twice is the page as it was
        let b = boxes_upright(&[[10.0, 20.0, 30.0, 60.0]], 100.0, 200.0, 180);
        assert_eq!(b, vec![[70.0, 140.0, 90.0, 180.0]]);
        assert_eq!(boxes_upright(&b, 100.0, 200.0, 180), vec![[10.0, 20.0, 30.0, 60.0]]);
        // turned 90 then 270: back again (the page is 200 x 100 after one turn)
        let t = boxes_upright(&[[10.0, 20.0, 30.0, 60.0]], 100.0, 200.0, 90);
        assert_eq!(boxes_upright(&t, 200.0, 100.0, 270), vec![[10.0, 20.0, 30.0, 60.0]]);
    }

    #[test]
    fn decode_finds_peaks_suppresses_and_sorts() {
        // two classes on a 4 x 6 grid: class 0 peaks at (1, 1) and (1, 4),
        // class 1 at (2, 2) below its threshold
        let (c, h, w) = (2usize, 4usize, 6usize);
        let mut hm = vec![-9f32; c * h * w];
        hm[w + 1] = 2.0;
        hm[w + 4] = 1.0;
        hm[h * w + 2 * w + 2] = -0.5;
        let mut ltrb = vec![0f32; 4 * h * w];
        for k in 0..4 {
            for i in 0..h * w {
                ltrb[k * h * w + i] = 3.0;
            }
        }
        let out = decode(&hm, &ltrb, c, h, w, &[0.5, 0.5], 1.0, Some((24.0, 16.0)));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].class, "signature");
        assert!(out[0].score > out[1].score);
        assert_eq!(out[0].rect, [3.0, 3.0, 9.0, 9.0]);
        assert_eq!(out[1].rect, [15.0, 3.0, 21.0, 9.0]);
        assert_eq!(out[0].score, round_n(1.0 / (1.0 + (-2.0f64).exp()), 4));
        // the weaker peak's box made the stronger's: it is suppressed
        // (centre (18, 6): 15 left, 3 up, -9 right, 3 down = [3, 3, 9, 9])
        for (k, v) in [15.0, 3.0, -9.0, 3.0].into_iter().enumerate() {
            ltrb[k * h * w + w + 4] = v;
        }
        let out = decode(&hm, &ltrb, c, h, w, &[0.5, 0.5], 1.0, None);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].score, round_n(1.0 / (1.0 + (-2.0f64).exp()), 4));
    }

    #[test]
    fn m1_answer_is_the_argmax_of_each_head() {
        let mut p = vec![0f32; 9];
        p[2] = 5.0;
        let a = M1Answer::from_logits(&p, &[0.0, 0.0, 3.0, 0.0], &[4.0, 0.0, 0.0]);
        assert_eq!((a.printing.as_str(), a.turn, a.kind.as_str()), ("form34b_2022_block_b", 180, "form"));
        assert!(a.printing_p > 0.9);
    }

    fn registry_with(model: &str, sha: &str, stage: &str) -> Value {
        json!({"models": [{"model": model, "version": "S_9", "stage": stage, "onnx": {"sha256": sha}, "thresholds": [0.3, 0.3, 0.3]}]})
    }

    #[test]
    fn a_model_folder_must_match_the_registry() {
        let d = std::env::temp_dir().join(format!("rfpii-nn-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("m1.onnx"), b"one").unwrap();
        std::fs::write(d.join("m2.onnx"), b"two").unwrap();
        let (s1, s2) = (sha256_hex(b"one"), sha256_hex(b"two"));
        let mut reg = registry_with("M1", &s1, "B");
        reg["models"].as_array_mut().unwrap().push(registry_with("M2", &s2, "B")["models"][0].clone());
        let c = check(&d, &reg, "B", false, false).unwrap();
        assert_eq!((c.side, c.thresholds.len(), c.unpromoted), (M2_SIDE, 3, false));
        // a file that is not the registered one is refused
        std::fs::write(d.join("m2.onnx"), b"changed").unwrap();
        let e = check(&d, &reg, "B", false, false).err().unwrap().to_string();
        assert!(e.contains("is not a version of M2"), "{e}");
        std::fs::write(d.join("m2.onnx"), b"two").unwrap();
        // a stage below the one asked is refused, unless unpromoted
        let e = check(&d, &reg, "C", false, false).err().unwrap().to_string();
        assert!(e.contains("below C"), "{e}");
        let c = check(&d, &reg, "C", false, true).unwrap();
        assert!(c.unpromoted);
        // the reviewer needs its own registered file
        assert!(check(&d, &reg, "B", true, false).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_built_in_registry_reads() {
        let r = registry().unwrap();
        assert!(r["models"].as_array().is_some_and(|a| a.iter().any(|e| e["model"] == "M2")));
    }

    fn nb(class: &str, r: [f64; 4], score: f64) -> NnBox {
        NnBox { class: class.into(), rect: r, score }
    }

    #[test]
    fn the_comments_rule_reads_writing_only_where_the_student_does() {
        let comments = nb("comments", [0.0, 100.0, 400.0, 200.0], 0.9);
        let sig = nb("signature", [10.0, 120.0, 90.0, 150.0], 0.35);
        let text = nb("comment_text", [5.0, 118.0, 200.0, 152.0], 0.6);
        assert!(comment_writing(&sig, &[comments.clone(), sig.clone(), text.clone()], None));
        // the student reads it as a signature more than as writing: a signature
        let strong = nb("signature", [10.0, 120.0, 90.0, 150.0], 0.8);
        assert!(!comment_writing(&strong, &[comments.clone(), strong.clone(), text.clone()], None));
        // outside the comments box the rule doesn't apply
        assert!(!comment_writing(&sig, &[sig.clone(), text.clone()], None));
        // the template's comments area is the comments box too
        assert!(comment_writing(&sig, &[sig.clone(), text.clone()], Some(&[0.0, 100.0, 400.0, 200.0])));
        // writing beside it, not over it
        let beside = nb("comment_text", [150.0, 118.0, 300.0, 152.0], 0.9);
        assert!(!comment_writing(&sig, &[comments, sig.clone(), beside], None));
    }

    #[test]
    fn the_rules_take_a_joined_stroke_for_a_signature_not_capitals_or_a_line() {
        let h = 34.6;
        // a loop and a tail, joined: wider than 1.4 text heights
        let mut sig = util::zeros_u8(60, 220).unwrap();
        imgproc::ellipse(&mut sig, core::Point::new(70, 30), core::Size::new(45, 12), 0.0, 0.0, 300.0, core::Scalar::all(255.0), 2, imgproc::LINE_8, 0).unwrap();
        imgproc::line(&mut sig, core::Point::new(110, 30), core::Point::new(170, 22), core::Scalar::all(255.0), 2, imgproc::LINE_8, 0).unwrap();
        let (ok, stroke, letters) = rules_signature(&sig, &[0.0, 0.0, 220.0, 60.0], h).unwrap();
        assert!(ok && stroke >= 1.4 && letters == 0, "{ok} {stroke} {letters}");
        // block capitals, letter by letter
        let mut caps = util::zeros_u8(60, 320).unwrap();
        for (i, ch) in "NODISPU".chars().enumerate() {
            imgproc::put_text(&mut caps, &ch.to_string(), core::Point::new(8 + 42 * i as i32, 45), imgproc::FONT_HERSHEY_SIMPLEX, 1.2, core::Scalar::all(255.0), 2, imgproc::LINE_8, false).unwrap();
        }
        assert!(!rules_signature(&caps, &[0.0, 0.0, 320.0, 60.0], h).unwrap().0);
        // a straight line struck across
        let mut line = util::zeros_u8(60, 300).unwrap();
        imgproc::line(&mut line, core::Point::new(5, 30), core::Point::new(290, 33), core::Scalar::all(255.0), 3, imgproc::LINE_8, 0).unwrap();
        assert!(!rules_signature(&line, &[0.0, 0.0, 300.0, 60.0], h).unwrap().0);
        assert_eq!(rules_signature(&line, &[0.0, 0.0, 0.0, 0.0], h).unwrap(), (false, 0.0, 0));
    }

    #[test]
    fn in_the_comments_box_stage_b_masks_a_signature_both_readings_take() {
        let g = Grid::new(50, 50);
        let mut vis = util::zeros_u8(400, 400).unwrap();
        // a signature's joined stroke at (20..170, 210..235); block capitals at (220..380, 260..300)
        imgproc::ellipse(&mut vis, core::Point::new(70, 222), core::Size::new(45, 10), 0.0, 0.0, 300.0, core::Scalar::all(255.0), 2, imgproc::LINE_8, 0).unwrap();
        imgproc::line(&mut vis, core::Point::new(110, 222), core::Point::new(165, 215), core::Scalar::all(255.0), 2, imgproc::LINE_8, 0).unwrap();
        for (i, ch) in "NOTE".chars().enumerate() {
            imgproc::put_text(&mut vis, &ch.to_string(), core::Point::new(225 + 38 * i as i32, 292), imgproc::FONT_HERSHEY_SIMPLEX, 1.1, core::Scalar::all(255.0), 2, imgproc::LINE_8, false).unwrap();
        }
        let area = Some([0.0, 180.0, 400.0, 320.0]);
        let sig = nb("signature", [15.0, 200.0, 175.0, 240.0], 0.8);
        let caps = nb("signature", [215.0, 255.0, 385.0, 305.0], 0.8);
        // the model reads the capitals as the comments' writing; the signature as a signature
        let text = nb("comment_text", [210.0, 250.0, 390.0, 310.0], 0.9);
        let d = second_opinion(&[sig.clone(), caps.clone(), text.clone()], &g, &[], 400, 400, (34.6, area), || Ok(vis.clone())).unwrap();
        let why: Vec<Decision> = d.iter().map(|(_, x)| x.clone()).collect();
        assert_eq!(why, vec![Decision::CommentsSignature, Decision::CommentWriting]);
        assert_eq!(finds(&d).0.len(), 1);
        // one reading only: the model takes the capitals for a signature, the rules don't
        let d = second_opinion(&[caps.clone()], &g, &[], 400, 400, (34.6, area), || Ok(vis.clone())).unwrap();
        assert_eq!(d[0].1, Decision::CommentsOneReading);
        assert!(finds(&d).0.is_empty());
        // the rules take it for one, the model reads it as writing
        let over = nb("comment_text", [10.0, 195.0, 180.0, 245.0], 0.95);
        let d = second_opinion(&[sig.clone(), over], &g, &[], 400, 400, (34.6, area), || Ok(vis.clone())).unwrap();
        assert_eq!(d[0].1, Decision::CommentsOneReading);
        // outside the comments box: added as before
        let d = second_opinion(&[sig], &g, &[], 400, 400, (34.6, None), || Ok(vis.clone())).unwrap();
        assert_eq!(d[0].1, Decision::Added);
    }

    #[test]
    fn the_comments_geometry_follows_the_alignment() {
        let hm = [[2.0, 0.0, 10.0], [0.0, 2.0, 20.0], [0.0, 0.0, 1.0]];
        assert_eq!(comments_geometry(None, Some(&hm)), (2.0 * TEXT_H, None));
        assert_eq!(comments_geometry(None, None), (TEXT_H, None));
    }

    #[test]
    fn stage_b_adds_only_where_the_teacher_left_writing_visible() {
        // a 400 x 400 page; the teacher blacked a band at rows 10..12 (blocks), cols 10..20
        let mut g = Grid::new(50, 50);
        for r in 10..12 {
            for c in 10..20 {
                g.set(r, c, true);
            }
        }
        let protected = vec![
            json!({"name": "results", "polygon": [[0.0, 300.0], [400.0, 300.0], [400.0, 400.0], [0.0, 400.0]]}),
            json!({"kind": "stamp", "circle": [300.0, 100.0, 40.0]}),
        ];
        // visible writing: a scribble at (20..70, 200..230), nothing else
        let mut vis = util::zeros_u8(400, 400).unwrap();
        imgproc::rectangle(&mut vis, Rect::new(20, 200, 50, 30), core::Scalar::all(255.0), -1, imgproc::LINE_8, 0).unwrap();
        let boxes = vec![
            nb("signature", [80.0, 80.0, 160.0, 96.0], 0.9),   // over the teacher's band
            nb("signature", [10.0, 296.0, 80.0, 320.0], 0.9),  // touches the results region
            nb("signature", [280.0, 80.0, 320.0, 120.0], 0.9), // inside the stamp
            nb("signature", [15.0, 195.0, 75.0, 235.0], 0.9),  // over the scribble
            nb("signature", [200.0, 200.0, 260.0, 230.0], 0.9), // over nothing
            nb("name", [15.0, 195.0, 75.0, 235.0], 0.9),       // not a field
        ];
        let d = second_opinion(&boxes, &g, &protected, 400, 400, (TEXT_H, None), || Ok(vis.clone())).unwrap();
        let why: Vec<Decision> = d.iter().map(|(_, x)| x.clone()).collect();
        assert_eq!(why, vec![Decision::Masked, Decision::ResultsRegion, Decision::Stamp, Decision::Added, Decision::NoWriting]);
        let (found, rec) = finds(&d);
        assert_eq!(found.len(), 1);
        assert_eq!(rec[0]["label"], "signature");
        assert_eq!(decision_counts(&d)["added"], 1);
    }

    #[test]
    fn the_margin_is_five_percent_more_blocks_and_never_less() {
        let mut t = Grid::new(10, 10);
        for c in 0..10 {
            for r in 0..4 {
                t.set(r, c, true); // 40 blocks
            }
        }
        let mut b = Grid::new(10, 10);
        b.data = t.data.clone();
        b.set(9, 9, true);
        b.set(9, 8, true); // 2 more: 5% of 40
        let none = Grid::new(10, 10);
        assert_eq!(margin(&t, &b, &none), (2, true, true));
        b.set(9, 7, true);
        assert_eq!(margin(&t, &b, &none), (3, true, false));
        b.set(0, 0, false);
        assert!(!margin(&t, &b, &none).1);
    }

    #[test]
    fn agreed_signatures_are_not_counted_toward_the_margin() {
        let mut t = Grid::new(20, 20);
        for c in 0..20 {
            t.set(0, c, true); // 20 blocks: 5% is one block
        }
        let mut b = Grid::new(20, 20);
        b.data = t.data.clone();
        // a signature box of 40 x 16 px at (80, 80): blacked with its 4 px
        let sig = [80.0, 80.0, 120.0, 96.0];
        let g = blocks_of(&[sig], 20, 20);
        assert_eq!(g.count(), 7 * 4); // x 76..124 -> blocks 9..16, y 76..100 -> 9..13
        for r in 0..20 {
            for c in 0..20 {
                if g.get(r, c) {
                    b.set(r, c, true);
                }
            }
        }
        assert_eq!(margin(&t, &b, &Grid::new(20, 20)), (28, true, false));
        assert_eq!(margin(&t, &b, &g), (0, true, true));
        // anything else added still counts
        b.set(19, 19, true);
        b.set(19, 18, true);
        assert_eq!(margin(&t, &b, &g), (2, true, false));
        // and the pipeline's blocks must all stay black
        b.set(0, 0, false);
        assert!(!margin(&t, &b, &g).1);
    }

    #[test]
    fn only_signatures_both_readings_take_for_one_are_agreed() {
        let bx = |class: &str, rect: [f64; 4]| NnBox { class: class.to_string(), rect, score: 0.9 };
        // a visible page with one long joined stroke at (100..300, 100..120)
        let mut v = crate::util::zeros_u8(400, 400).unwrap();
        imgproc::line(&mut v, core::Point::new(100, 110), core::Point::new(300, 118), core::Scalar::all(255.0), 3, imgproc::LINE_8, 0).unwrap();
        imgproc::line(&mut v, core::Point::new(100, 118), core::Point::new(300, 104), core::Scalar::all(255.0), 3, imgproc::LINE_8, 0).unwrap();
        let decided = vec![
            (bx("signature", [90.0, 95.0, 310.0, 125.0]), Decision::Added),
            (bx("signature", [10.0, 300.0, 80.0, 330.0]), Decision::Added), // nothing there: the rules don't agree
            (bx("id_number", [90.0, 95.0, 310.0, 125.0]), Decision::Added),
            (bx("signature", [200.0, 200.0, 260.0, 230.0]), Decision::CommentsSignature),
            (bx("signature", [200.0, 250.0, 260.0, 280.0]), Decision::CommentsOneReading),
        ];
        let a = agreed_signatures(&decided, Some(&v), TEXT_H).unwrap();
        assert_eq!(a, vec![[90.0, 95.0, 310.0, 125.0], [200.0, 200.0, 260.0, 230.0]]);
        // with no visible writing computed, only the comments' agreed ones
        let a = agreed_signatures(&decided, None, TEXT_H).unwrap();
        assert_eq!(a, vec![[200.0, 200.0, 260.0, 230.0]]);
    }

    #[test]
    fn m3_tiles_own_every_pixel_once_as_python() {
        // m3.starts(1000), m3.owned(...)
        assert_eq!(m3_starts(1000), vec![0, 448, 488]);
        assert_eq!(m3_owned(&m3_starts(1000), 1000), vec![(0, 480), (480, 724), (724, 1000)]);
        assert_eq!(m3_starts(300), vec![0]);
        for (w, h) in [(300usize, 200usize), (513, 1000), (1654, 2339)] {
            let mut own = vec![0u8; w * h];
            for (t, o) in m3_tiles(w, h) {
                assert!(t[0] <= o[0] && o[2] <= t[2] && t[1] <= o[1] && o[3] <= t[3]);
                for y in o[1]..o[3] {
                    for x in o[0]..o[2] {
                        own[y * w + x] += 1;
                    }
                }
            }
            assert!(own.iter().all(|&v| v == 1), "{w} x {h}");
        }
        // a tile's hash: its bits, then w and h little-endian
        let bits = [1u8, 2, 0, 0, 0, 6];
        let mut h = Sha256::new();
        h.update(bits);
        h.update(3u32.to_le_bytes());
        h.update(2u32.to_le_bytes());
        assert_eq!(m3_tile_sha(&bits, 3, 2), hex::encode(h.finalize()));
    }

    #[test]
    fn m4_strip_and_decode_as_python() {
        // m4.strip_box([100, 50, 300, 90], 1000, 1000) == (88, 46, 312, 94)
        assert_eq!(m4_strip_box(&[100.0, 50.0, 300.0, 90.0], 1000, 1000), [88, 46, 312, 94]);
        assert_eq!(m4_strip_box(&[0.0, 0.0, 50.0, 20.0], 40, 30), [0, 0, 40, 22]);
        assert_eq!((m4_strip_w(224, 48), m4_strip_w(2000, 48), m4_strip_w(10, 96)), (224, M4_MAX_W, 5));
        // two characters touching, cut at 11 (12 is within 2 of it), a
        // third, and a speck of 2 columns dropped
        let mut pi = vec![0f32; 40];
        let mut pc = vec![0f32; 40];
        pi[2..20].iter_mut().for_each(|v| *v = 0.9);
        pc[11] = 0.8;
        pc[12] = 0.7;
        pi[24..30].iter_mut().for_each(|v| *v = 0.9);
        pi[34..36].iter_mut().for_each(|v| *v = 0.9);
        let slots = m4_decode(&pi, &pc);
        assert_eq!(slots, vec![(2, 11), (12, 20), (24, 30)]);
        assert_eq!(m4_to_page(&slots[..1], [100, 0, 180, 48], 40), vec![[104.0, 122.0]]);
        assert!(m4_plausible("id_number", 8) && !m4_plausible("id_number", 10) && m4_plausible("phone_number", 10) && !m4_plausible("signature", 8));
    }
}
