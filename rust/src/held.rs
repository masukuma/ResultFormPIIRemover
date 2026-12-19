//! Stage D (NEURAL.md §7): pages the pipeline holds, read locally by
//! rfpii's own networks. M1 says what the page is (form, printing, turn),
//! M2 places its fields, results regions and stamps on the page stood up,
//! M3 gives the ink (a signature's mask reaches over the pen ink joined to
//! it), and M4 splits each number into its characters, so that the
//! manifest's rules (`hide`, `phone_tail`, `full_ids`, `full_phones`) hide
//! the same characters they would on a page the templates read. A number
//! M4 can't split into a count the rules know is hidden whole.
//!
//! The page then goes through every gate a page the templates read goes
//! through: the stamp rule (`pipeline::protect_stamps`, with the stamps M2
//! finds and those the pipeline's own rules find), the protected-region
//! gate (no mask may touch a results region M2 places; a page of a
//! printing with results regions on which M2 places none stays held), the
//! leak check (the pipeline's, on each number as masked, read on the page
//! stood up; and no signature's pen ink left showing), then the document's
//! rules and the release gate as any page. A page stage D publishes is
//! always reviewed (`process.rs`). Whatever any gate refuses stays held.
//!
//! Stage E (NEURAL.md §7, `mask_primary`) reads every page so, the
//! networks as the primary reader, and takes the templates' result on the
//! same page as a check: a block the templates black and the networks
//! don't is a flagged miss, masked too or the page held, so that no page
//! publishes with a block the templates hide left visible.
//!
//! What the networks read is recorded in the manifest (`HeldRead::to_value`)
//! and replayed by `verify --rerun`: the proof of a published form never
//! depends on running a network again. `verify --reinfer` runs them again
//! and says how close they come.

use anyhow::Result;
use opencv::core::{Mat, Rect};
use opencv::prelude::*;
use serde_json::{json, Value};
use std::time::Instant;

use crate::masking::{self, MaskSettings, Reach};
use crate::nn::{self, Checked, M1Answer, M3Tile, M3_PEN};
use crate::pipeline::{self, Found, PageResult};
use crate::pyjson::{np_round, round_n};
use crate::pyrand::PyRandom;
use crate::stamps::{self, Stamp};
use crate::templates::{Template, Zone};
use crate::util;

/// A field M2 placed on a held page.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldField {
    pub class: String,
    pub score: f64,
    /// on the page as stored (x0, y0, x1, y1)
    pub rect: [f64; 4],
    /// on the page stood up, where M2 read it and M4's strip is cut
    pub upright: [f64; 4],
    /// a number: M4's slots, each character's [x0, x1] on the page stood up
    pub slots: Option<Vec<[f64; 2]>>,
    /// a signature: its box grown over the pen ink M3 finds joined to it
    /// (on the page as stored)
    pub extent: Option<[f64; 4]>,
}

/// What stage D's networks read on a held page.
#[derive(Clone, Debug)]
pub struct HeldRead {
    pub m1: M1Answer,
    /// the page as stored, w x h; stood up, w x h
    pub size: [usize; 2],
    pub upright: [usize; 2],
    pub fields: Vec<HeldField>,
    /// M2's results regions and stamps (boxes, on the page as stored)
    pub regions: Vec<[f64; 4]>,
    pub stamps: Vec<[f64; 4]>,
    /// the tiles M3 read, each with the SHA-256 of its owned mask
    pub tiles: Vec<M3Tile>,
    /// M3's mask (bits `nn::M3_PRINT`, `M3_PEN`, `M3_STAMP`) where it read:
    /// kept beside the manifest, never in it; None when replayed
    pub mask: Option<Mat>,
    /// time to read, ms
    pub ms: f64,
}

fn r1(v: f64) -> Value {
    json!(round_n(v, 1))
}

fn rect_value(r: &[f64; 4]) -> Value {
    json!(r.iter().map(|&v| round_n(v, 1)).collect::<Vec<_>>())
}

fn rect_of(v: &Value) -> Option<[f64; 4]> {
    let a: Vec<f64> = v.as_array()?.iter().filter_map(|x| x.as_f64()).collect();
    (a.len() == 4).then(|| [a[0], a[1], a[2], a[3]])
}

impl HeldField {
    pub fn to_value(&self) -> Value {
        let mut v = json!({"class": self.class, "score": self.score, "box": rect_value(&self.rect), "upright_box": rect_value(&self.upright)});
        if let Some(s) = &self.slots {
            v["slots"] = json!(s.iter().map(|p| json!([r1(p[0]), r1(p[1])])).collect::<Vec<_>>());
        }
        if let Some(e) = &self.extent {
            v["extent"] = rect_value(e);
        }
        v
    }
    pub fn from_value(v: &Value) -> Option<HeldField> {
        let slots = v.get("slots").and_then(|s| s.as_array()).map(|a| a.iter().filter_map(|p| Some([p[0].as_f64()?, p[1].as_f64()?])).collect());
        Some(HeldField {
            class: v["class"].as_str()?.to_string(),
            score: v["score"].as_f64().unwrap_or(0.0),
            rect: rect_of(&v["box"])?,
            upright: rect_of(&v["upright_box"])?,
            slots,
            extent: v.get("extent").and_then(rect_of),
        })
    }
}

impl HeldRead {
    /// What a manifest records of the read (M3's mask by its tiles' hashes).
    pub fn to_value(&self) -> Value {
        json!({
            "m1": self.m1.to_value(),
            "size": self.size, "upright_size": self.upright,
            "fields": self.fields.iter().map(HeldField::to_value).collect::<Vec<_>>(),
            "results_regions": self.regions.iter().map(rect_value).collect::<Vec<_>>(),
            "stamps": self.stamps.iter().map(rect_value).collect::<Vec<_>>(),
            "m3_tiles": self.tiles.iter().map(M3Tile::to_value).collect::<Vec<_>>(),
            "ms": round_n(self.ms, 1),
        })
    }

    /// A read as a manifest recorded it (`to_value`), to replay.
    pub fn from_value(v: &Value) -> Option<HeldRead> {
        let m = &v["m1"];
        let m1 = M1Answer {
            printing: m["printing"].as_str()?.to_string(),
            printing_p: m["printing_p"].as_f64().unwrap_or(0.0),
            turn: m["turn"].as_i64().unwrap_or(0),
            turn_p: m["turn_p"].as_f64().unwrap_or(0.0),
            kind: m["kind"].as_str()?.to_string(),
            kind_p: m["kind_p"].as_f64().unwrap_or(0.0),
        };
        let two = |k: &str| -> Option<[usize; 2]> { Some([v[k][0].as_u64()? as usize, v[k][1].as_u64()? as usize]) };
        let rects = |k: &str| -> Vec<[f64; 4]> { v[k].as_array().into_iter().flatten().filter_map(rect_of).collect() };
        Some(HeldRead {
            m1,
            size: two("size")?,
            upright: two("upright_size")?,
            fields: v["fields"].as_array()?.iter().filter_map(HeldField::from_value).collect(),
            regions: rects("results_regions"),
            stamps: rects("stamps"),
            tiles: v["m3_tiles"].as_array().into_iter().flatten().filter_map(M3Tile::from_value).collect(),
            mask: None,
            ms: v["ms"].as_f64().unwrap_or(0.0),
        })
    }

    /// The read as a manifest records it (rounded as `to_value` rounds it),
    /// M3's mask kept: what a run masks from, so that replaying the record
    /// gives the same output.
    pub fn as_recorded(self) -> HeldRead {
        let mut r = HeldRead::from_value(&self.to_value()).expect("a read's record reads back");
        r.mask = self.mask;
        r
    }
}

/// How far around a field M3 reads, and a signature's ink may reach: the
/// box grown by its height left and right (a signature runs on past the
/// box M2 draws) and by half its height above and below, at least 8 px.
fn around(b: &[f64; 4]) -> [f64; 4] {
    let h = b[3] - b[1];
    let (gx, gy) = (h.max(8.0), (0.5 * h).max(8.0));
    [b[0] - gx, b[1] - gy, b[2] + gx, b[3] + gy]
}

fn clip(b: &[f64; 4], w: usize, h: usize) -> [i32; 4] {
    let x0 = (b[0].floor() as i32).clamp(0, w as i32);
    let y0 = (b[1].floor() as i32).clamp(0, h as i32);
    let x1 = (b[2].ceil() as i32).clamp(0, w as i32);
    let y1 = (b[3].ceil() as i32).clamp(0, h as i32);
    [x0, y0, x1, y1]
}

/// The pen ink M3 finds joined to a signature's box: the box grown over
/// every piece of pen ink (8-connected, inside `around` the box) that
/// touches it.
pub fn signature_extent(mask: &Mat, b: &[f64; 4]) -> Result<[f64; 4]> {
    let (w, h) = (mask.cols() as usize, mask.rows() as usize);
    let [x0, y0, x1, y1] = clip(&around(b), w, h);
    if x1 <= x0 || y1 <= y0 {
        return Ok(*b);
    }
    let sub = Mat::roi(mask, Rect::new(x0, y0, x1 - x0, y1 - y0))?.try_clone()?;
    let pen: Vec<u8> = util::bytes(&sub)?.iter().map(|&v| if v & M3_PEN != 0 { 255 } else { 0 }).collect();
    let pen = util::from_bytes(y1 - y0, x1 - x0, &pen)?;
    let (_, st, _) = util::components(&pen)?;
    let mut e = *b;
    for s in st.iter().skip(1) {
        let [cx, cy, cw, ch, _] = *s;
        let r = [(x0 + cx) as f64, (y0 + cy) as f64, (x0 + cx + cw) as f64, (y0 + cy + ch) as f64];
        // touching the box, or within a tenth of its height (a stroke
        // the pen lifted from)
        let t = (0.1 * (b[3] - b[1])).max(2.0);
        let touches = r[0] <= b[2] + t && r[2] >= b[0] - t && r[1] <= b[3] + t && r[3] >= b[1] - t;
        if touches {
            e = [e[0].min(r[0]), e[1].min(r[1]), e[2].max(r[2]), e[3].max(r[3])];
        }
    }
    Ok(e)
}

/// Stage D's networks on a held page (BGR or grey, as stored): M1 and M2
/// on the whole page, M4 on each number, M3 on the tiles around the fields.
pub fn read_held(c: &Checked, img: &Mat) -> Result<HeldRead> {
    let t0 = Instant::now();
    let (w, h) = (img.cols() as usize, img.rows() as usize);
    nn::with_nets(c, |n| {
        let r = n.read(img, c, &c.thresholds)?;
        let mut fields = Vec::new();
        let (mut regions, mut stamps) = (Vec::new(), Vec::new());
        for (b, ub) in r.boxes.iter().zip(&r.upright_boxes) {
            match b.class.as_str() {
                "signature" | "id_number" | "phone_number" => fields.push(HeldField { class: b.class.clone(), score: b.score, rect: b.rect, upright: ub.rect, slots: None, extent: None }),
                "results_region" => regions.push(b.rect),
                "stamp" => stamps.push(b.rect),
                _ => {}
            }
        }
        for f in fields.iter_mut().filter(|f| f.class != "signature") {
            f.slots = Some(n.m4_slots(&r.upright, &f.upright)?);
        }
        let only: Vec<[f64; 4]> = fields.iter().map(|f| around(&f.rect)).collect();
        let (mask, tiles) = if only.is_empty() { (util::zeros_u8(h as i32, w as i32)?, vec![]) } else { n.m3_page(&nn::rgb(img)?, Some(&only))? };
        for f in fields.iter_mut().filter(|f| f.class == "signature") {
            f.extent = Some(signature_extent(&mask, &f.rect)?);
        }
        Ok(HeldRead {
            m1: r.m1,
            size: [w, h],
            upright: [r.upright.cols() as usize, r.upright.rows() as usize],
            fields,
            regions,
            stamps,
            tiles,
            mask: Some(mask),
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    })
}

/// A rect on the page stood up, on the page as stored.
fn stored(read: &HeldRead, r: [f64; 4]) -> [f64; 4] {
    if read.m1.turn == 0 {
        return r;
    }
    let back = (360 - read.m1.turn).rem_euclid(360);
    nn::boxes_upright(&[r], read.upright[0] as f64, read.upright[1] as f64, back)[0]
}

fn quad(r: &[f64; 4], pad: f64) -> [[f64; 2]; 4] {
    [[r[0] - pad, r[1] - pad], [r[2] + pad, r[1] - pad], [r[2] + pad, r[3] + pad], [r[0] - pad, r[3] + pad]]
}

/// The rects (on the page stood up) of a number's hidden characters, as
/// `masking::partial_column` cuts them: each slot to the middle of the gap
/// next to it, half a character's pitch past the ends, the box's height
/// and a little more.
pub fn slot_rects(slots: &[[f64; 2]], hidden: &[usize], b: &[f64; 4]) -> Vec<[f64; 4]> {
    let n = slots.len();
    if n == 0 {
        return vec![];
    }
    let pitch = (slots[n - 1][1] - slots[0][0]) / n as f64;
    let mut lo = vec![slots[0][0] - pitch / 2.0];
    let mut hi = Vec::new();
    for p in slots.windows(2) {
        let m = (p[0][1] + p[1][0]) / 2.0;
        lo.push(m);
        hi.push(m);
    }
    hi.push(slots[n - 1][1] + pitch / 2.0);
    let h = b[3] - b[1];
    hidden.iter().map(|&j| [lo[j], b[1] - 0.15 * h - 2.0, hi[j], b[3] + 0.1 * h + 2.0]).collect()
}

/// A number field as a zone for the leak check and the stamps' bands.
fn number_zone(name: &str, r: &[f64; 4], class: &str) -> Zone {
    let phone = class == "phone_number";
    let mut z = Zone::new(name, [r[0], r[1], r[2] - r[0], r[3] - r[1]], "partial");
    z.digits = if phone { 10 } else { 8 };
    z.rule = if phone { "phone".into() } else { "id".into() };
    z.search = Some([8.0, 8.0]);
    z
}

/// The stamp radii stages D and E look for on a page `rows` x `cols` px:
/// the pipeline's 60 to 135 px at 2,340 px on the long side.
pub fn stamp_range(rows: i32, cols: i32) -> (f64, f64) {
    let k = cols.max(rows) as f64 / 2340.0;
    (60.0 * k, 135.0 * k)
}

/// The stamps the pipeline's own stamp finder places on a page as stages
/// D and E run it before any mask (`stamps::find`, no text lines): the
/// rings. Stamps it finds round the masks (`stamps::near`) depend on the
/// masks, so are not among them. `rfpii dataset stamps` runs it over a
/// dataset's pages, for the owner's stamp rule (NEURAL.md §6.3: a stamp
/// M2 misses counts against D and E only where this misses it too).
pub fn stage_stamps(img: &Mat) -> Result<Vec<Stamp>> {
    stamps::find(img, stamp_range(img.rows(), img.cols()), &[], None)
}

/// What stage E does with a block the templates black and the networks
/// don't (NEURAL.md §7, §6.3 kinds 2 and 4: a flagged miss): `Union` masks
/// it too (the page publishes with at least what the templates hide, and
/// the miss is recorded and flagged), `Hold` holds the page. Either way no
/// page publishes with a block the templates black left visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Misses {
    #[default]
    Union,
    Hold,
}

impl Misses {
    pub fn name(&self) -> &'static str {
        match self {
            Misses::Union => "union",
            Misses::Hold => "hold",
        }
    }
    pub fn parse(s: &str) -> Option<Misses> {
        match s {
            "union" => Some(Misses::Union),
            "hold" => Some(Misses::Hold),
            _ => None,
        }
    }
}

/// The templates' reading of a page stage E reads (`pipeline::redact_page_at`
/// with no review finds): a check against the networks', never what the
/// page is masked from alone.
pub struct TemplateCheck<'a> {
    pub page: &'a PageResult,
    pub misses: Misses,
}

/// Blocks of `missed` in 8-connected regions, split by whether a region
/// touches a block of `own` (8-neighbours): (regions, blocks) touching
/// (a mask cut short: kind 4) and away (a field missed: kind 2).
pub fn miss_regions(missed: &crate::util::Grid, own: &crate::util::Grid) -> Result<((usize, usize), (usize, usize))> {
    if !missed.any() {
        return Ok(((0, 0), (0, 0)));
    }
    let (rows, cols) = (missed.rows, missed.cols);
    let bin: Vec<u8> = missed.data.iter().map(|&b| if b { 255 } else { 0 }).collect();
    let (lab, st, _) = util::components(&util::from_bytes(rows as i32, cols as i32, &bin)?)?;
    let lv: Vec<i32> = lab.data_typed::<i32>()?.to_vec();
    let n = st.len();
    let mut touches = vec![false; n];
    for r in 0..rows {
        for c in 0..cols {
            let l = lv[r * cols + c] as usize;
            if l == 0 || touches[l] {
                continue;
            }
            'nb: for dr in -1i64..=1 {
                for dc in -1i64..=1 {
                    let (rr, cc) = (r as i64 + dr, c as i64 + dc);
                    if rr >= 0 && cc >= 0 && (rr as usize) < rows && (cc as usize) < cols && own.get(rr as usize, cc as usize) {
                        touches[l] = true;
                        break 'nb;
                    }
                }
            }
        }
    }
    let (mut k4, mut k2) = ((0, 0), (0, 0));
    for (l, s) in st.iter().enumerate().skip(1) {
        let b = s[4] as usize;
        if touches[l] {
            k4 = (k4.0 + 1, k4.1 + b);
        } else {
            k2 = (k2.0 + 1, k2.1 + b);
        }
    }
    Ok((k2, k4))
}

/// The share of `px` (255 = blacked) inside the rect (page px, clipped).
fn black_share(px: &[u8], cols: usize, rows: usize, r: &[f64; 4]) -> f64 {
    let [x0, y0, x1, y1] = clip(r, cols, rows);
    let n = ((x1 - x0).max(0) * (y1 - y0).max(0)) as usize;
    if n == 0 {
        return 0.0;
    }
    let mut k = 0usize;
    for y in y0..y1 {
        let row = &px[y as usize * cols..(y as usize + 1) * cols];
        k += row[x0 as usize..x1 as usize].iter().filter(|&&v| v != 0).count();
    }
    k as f64 / n as f64
}

/// The page stage D masks from its read (`read_held`, or a manifest's to
/// replay), with `extra` (the review's finds and spot masks) masked as on
/// any page; `template`: the template of the printing M1 names. Every gate
/// of a page the templates read; a page any refuses fails, with why.
pub fn mask_held(img: &Mat, read: &HeldRead, extra: &[Found], template: Option<&Template>, ms: &MaskSettings, rng: &mut PyRandom, verify: bool) -> Result<PageResult> {
    Ok(mask_read(img, read, extra, template, ms, rng, verify, None)?.0)
}

/// Stage E (NEURAL.md §7): the page masked from the networks' read as
/// stage D masks it, with the templates as a check where they read the
/// page (`check`, their result on it): a number the templates split
/// hides the characters they hide (and at least as many as the rules ask);
/// the results regions the templates protect are protected too; and every
/// block the templates black and the networks don't is a flagged miss
/// (kind 2 where no mask of the networks' is next to it, kind 4 where one
/// is: a mask cut short), masked too or the page held (`Misses`). After
/// the stamp rule every block the templates black must be black, or the
/// page is held. Returns the page and what the check found (the
/// manifest's `nn_stage_e.check`).
#[allow(clippy::too_many_arguments)]
pub fn mask_primary(img: &Mat, read: &HeldRead, extra: &[Found], template: Option<&Template>, ms: &MaskSettings, rng: &mut PyRandom, verify: bool, check: &TemplateCheck) -> Result<(PageResult, Value)> {
    mask_read(img, read, extra, template, ms, rng, verify, Some(check))
}

#[allow(clippy::too_many_arguments)]
fn mask_read(img: &Mat, read: &HeldRead, extra: &[Found], template: Option<&Template>, ms: &MaskSettings, rng: &mut PyRandom, verify: bool, check: Option<&TemplateCheck>) -> Result<(PageResult, Value)> {
    let t0 = Instant::now();
    // the templates' blocks, where they read the page
    let tpage = check.map(|c| c.page).filter(|p| p.ok && p.blocks.is_some());
    let mut rec = match check {
        None => Value::Null,
        Some(c) => {
            let mut t = json!({"ok": c.page.ok, "template": c.page.template, "ms": round_n(c.page.ms, 1)});
            if c.page.ok {
                t["blocks"] = json!(c.page.blocks.as_ref().map(|b| b.count()).unwrap_or(0));
            } else {
                t["reason"] = json!(c.page.reason);
            }
            json!({"templates": t, "policy": c.misses.name(), "m1_printing_agrees": c.page.ok && c.page.template == read.m1.printing})
        }
    };
    let out = mask_read_inner(img, read, extra, template, ms, rng, verify, check, tpage, &mut rec)?;
    let mut out = out;
    out.ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((out, rec))
}

#[allow(clippy::too_many_arguments)]
fn mask_read_inner(img: &Mat, read: &HeldRead, extra: &[Found], template: Option<&Template>, ms: &MaskSettings, rng: &mut PyRandom, verify: bool, check: Option<&TemplateCheck>, tpage: Option<&PageResult>, rec: &mut Value) -> Result<PageResult> {
    let t0 = Instant::now();
    let stage = if check.is_some() { "stage E" } else { "stage D" };
    let gray = util::gray(img)?;
    let (rows, cols) = (gray.rows(), gray.cols());
    let fail = |reason: String, masks: Vec<Value>, notes: Vec<String>| PageResult {
        ok: false,
        image: None,
        template: read.m1.printing.clone(),
        inliers: 0,
        score: read.m1.printing_p,
        reason: format!("{}: {}", stage, reason),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        masks,
        notes,
        blocks: None,
        protected: vec![],
        h: None,
        layout: None,
        unsure: vec![],
    };
    if [rows as usize, cols as usize] != [read.size[1], read.size[0]] {
        return Ok(fail("the page is not the size the networks read".into(), vec![], vec![]));
    }
    if read.m1.kind != "form" {
        return Ok(fail(format!("M1 reads the page as {} ({:.2})", read.m1.kind.replace('_', " "), read.m1.kind_p), vec![], vec![]));
    }
    let Some(t) = template else {
        return Ok(fail(format!("M1 names no printing a template knows ({})", read.m1.printing), vec![], vec![]));
    };
    if !t.protect.is_empty() && read.regions.is_empty() {
        return Ok(fail(format!("M2 places no results region on a page of {}", t.name), vec![], vec![]));
    }
    if !t.zones.is_empty() && read.fields.is_empty() {
        return Ok(fail(format!("M2 places no field on a page of {}, whose printing has fields", t.name), vec![], vec![]));
    }

    // stamps: M2's, and the pipeline's own rules' (as on any page)
    let r_range = stamp_range(rows, cols);
    let maps = stamps::ink_maps(img)?;
    let mut on_page = stamps::find(img, r_range, &[], Some(&maps))?;
    for b in &read.stamps {
        let (cx, cy) = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
        if !on_page.iter().any(|s| (s.cx - cx).hypot(s.cy - cy) < s.r) {
            on_page.push(Stamp::new(cx, cy, (b[2] - b[0]).min(b[3] - b[1]) / 2.0, 1.0, "nn"));
        }
    }
    let stamp_ink = if on_page.is_empty() { None } else { Some(stamps::protect_mask(rows, cols, &on_page, pipeline::STAMP_MARGIN)?) };

    // stage E: the templates' blacked blocks as pixels (255), where they read
    let tblocks = tpage.and_then(|p| p.blocks.clone()).filter(|b| b.rows == (rows as usize).div_ceil(crate::proof::BLOCK) && b.cols == (cols as usize).div_ceil(crate::proof::BLOCK));
    let tpx: Option<Vec<u8>> = match &tblocks {
        Some(b) => Some(util::bytes(&crate::proof::to_pixels(b, rows, cols)?)?),
        None => None,
    };
    let mut adopted = 0usize;
    let ident = masking::homography(util::IDENTITY);
    let mut canvas = util::full_u8(rows, cols, 255)?;
    let mut report: Vec<Value> = Vec::new();
    let mut zones: Vec<Zone> = Vec::new(); // on the page as stored, for the bands
    let mut numbers: Vec<Zone> = Vec::new(); // on the page stood up, for the leak check
    for f in &read.fields {
        let name = format!("nn:{}@{:.0},{:.0}", f.class, f.rect[0], f.rect[1]);
        if f.class == "signature" {
            let e = f.extent.unwrap_or(f.rect);
            masking::fill(&mut canvas, &ident, &quad(&e, 4.0))?;
            report.push(json!({"zone": name, "mode": "signature", "signatures": 1}));
            zones.push(Zone::new(&name, [e[0], e[1], e[2] - e[0], e[3] - e[1]], "signature"));
            continue;
        }
        let rule = if f.class == "phone_number" { "phone" } else { "id" };
        let slots = f.slots.clone().unwrap_or_default();
        if nn::m4_plausible(&f.class, slots.len()) {
            let mut hidden = masking::choose_hidden(slots.len(), rule, rng, ms);
            let mut from = "rules";
            // stage E: where the templates hid characters of this number,
            // the same ones (and as many as the rules ask at least)
            if let Some(tp) = &tpx {
                let all = slot_rects(&slots, &(0..slots.len()).collect::<Vec<_>>(), &f.upright);
                let theirs: Vec<usize> = all.iter().enumerate().filter(|(_, r)| black_share(tp, cols as usize, rows as usize, &stored(read, **r)) >= 0.5).map(|(j, _)| j).collect();
                if !theirs.is_empty() {
                    let tail = if rule == "phone" { slots.len().saturating_sub(ms.phone_tail) } else { 0 };
                    let enough = theirs.iter().filter(|&&j| j >= tail).count() >= hidden.len();
                    if enough {
                        hidden = theirs;
                        from = "templates";
                    } else {
                        let mut u: Vec<usize> = theirs.into_iter().chain(hidden).collect();
                        u.sort_unstable();
                        u.dedup();
                        hidden = u;
                        from = "templates and rules";
                    }
                    adopted += 1;
                }
            }
            for r in slot_rects(&slots, &hidden, &f.upright) {
                masking::fill(&mut canvas, &ident, &quad(&stored(read, r), 0.0))?;
            }
            let mut r = json!({"zone": name, "rule": rule, "mode": "partial", "lines": [{"slots": slots.len(), "hidden": hidden}], "slots_from": "M4"});
            if tpx.is_some() {
                r["hidden_from"] = json!(from);
            }
            report.push(r);
        } else {
            // a count the rules don't know: hidden whole, as the pipeline
            // hides a number it can't split
            let h = f.upright[3] - f.upright[1];
            let whole = [f.upright[0] - 0.25 * h, f.upright[1] - 0.15 * h - 2.0, f.upright[2] + 0.25 * h, f.upright[3] + 0.1 * h + 2.0];
            masking::fill(&mut canvas, &ident, &quad(&stored(read, whole), 0.0))?;
            report.push(json!({"zone": name, "rule": rule, "mode": "full", "slots": slots.len(), "slots_from": "M4"}));
        }
        zones.push(number_zone(&name, &f.rect, &f.class));
        numbers.push(number_zone(&name, &f.upright, &f.class));
    }
    let found_zones = pipeline::mask_found(&mut canvas, &gray, extra, ms, rng, stamp_ink.as_ref(), &mut report)?;
    masking::tag_roles(&mut report, 0, Some("unknown"));
    let mut notes: Vec<String> = vec![format!(
        "read by {}: M1 {} ({:.2}), turn {}; M2 placed {} field(s), {} results region(s), {} stamp(s)",
        stage,
        read.m1.printing,
        read.m1.printing_p,
        read.m1.turn,
        read.fields.len(),
        read.regions.len(),
        read.stamps.len()
    )];
    // stage E: the templates' blocks against the networks' own masks
    // (before the stamp rule): a block they black and the networks don't is
    // a flagged miss, kind 2 away from the networks' masks, kind 4 next to one
    if let (Some(tb), Some(tp)) = (&tblocks, &tpx) {
        let hide: Vec<u8> = util::bytes(&canvas)?.iter().map(|&v| (v == 0) as u8).collect();
        let own = crate::proof::to_blocks(&util::from_bytes(rows, cols, &hide)?)?;
        let missed = tb.and_not(&own);
        let ((r2, b2), (r4, b4)) = miss_regions(&missed, &own)?;
        let missed_n = missed.count();
        rec["networks_blocks"] = json!(own.count());
        // the networks' own blocks, for measuring them alone (the gate)
        rec["networks_grid"] = crate::proof::pack(&own);
        rec["numbers_hidden_as_the_templates_hid"] = json!(adopted);
        rec["missed_blocks"] = json!(missed_n);
        rec["kind2"] = json!({"regions": r2, "blocks": b2});
        rec["kind4"] = json!({"regions": r4, "blocks": b4});
        if missed_n > 0 {
            match check.map(|c| c.misses).unwrap_or_default() {
                Misses::Hold => {
                    return Ok(fail(
                        format!("the templates black {} block(s) the networks don't (flagged misses: kind 2 {} region(s), kind 4 {}): held", missed_n, r2, r4),
                        report,
                        notes,
                    ));
                }
                Misses::Union => {
                    // masked too: the page hides at least what the templates hide
                    let c = canvas.data_bytes_mut()?;
                    for (i, &v) in tp.iter().enumerate() {
                        if v != 0 {
                            c[i] = 0;
                        }
                    }
                    notes.push(format!("stage E: {} block(s) the templates black and the networks don't, masked too (flagged misses: kind 2 {}, kind 4 {})", missed_n, r2, r4));
                }
            }
        }
    }
    let bands = if ms.masks_stamps() {
        let mut bands = util::full_u8(rows, cols, 255)?;
        for z in zones.iter().chain(&found_zones).chain(&pipeline::found_signatures(extra, ms)) {
            masking::fill(&mut bands, &ident, &masking::stamp_band(z, ms.stamps))?;
        }
        // stage E: what the templates black across a stamp stays black, as
        // their bands do
        if let Some(tp) = &tpx {
            let b = bands.data_bytes_mut()?;
            for (i, &v) in tp.iter().enumerate() {
                if v != 0 {
                    b[i] = 0;
                }
            }
        }
        Some(bands)
    } else {
        None
    };
    if let (masking::StampRule::Masked, Some(b)) = (ms.stamps, &bands) {
        let n = pipeline::hide_under_stamps(&mut canvas, b, &on_page)?;
        if n > 0 {
            notes.push(format!("fields' bands across stamps hidden whole: {} px", n));
        }
    }
    let (_, keep, stamp_notes, stamp_records) = pipeline::protect_stamps(img, &mut canvas, &on_page, r_range, Some(&maps), ms, bands.as_ref())?;
    notes.extend(stamp_notes);
    let (blocks, out) = pipeline::apply(img, &canvas, Some(&keep))?;

    // results regions must not lose a single block
    let mut protected: Vec<Value> = stamp_records;
    let mut prot_mask = util::zeros_u8(rows, cols)?;
    for (i, r) in read.regions.iter().enumerate() {
        let poly = vec![[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]];
        util::fill_poly(&mut prot_mask, &poly, 255.0)?;
        protected.push(json!({"name": format!("nn:results_region_{}", i + 1), "polygon": poly.iter().map(|p| json!([np_round(p[0], 1), np_round(p[1], 1)])).collect::<Vec<_>>()}));
    }
    // stage E: the results regions the templates protect are protected too
    for p in tpage.map(|p| p.protected.as_slice()).unwrap_or(&[]) {
        if p.get("circle").is_some() || p.get("kind").and_then(|k| k.as_str()) == Some("stamp") {
            continue;
        }
        let poly: Vec<[f64; 2]> = p["polygon"].as_array().into_iter().flatten().filter_map(|q| Some([q[0].as_f64()?, q[1].as_f64()?])).collect();
        if poly.len() >= 3 {
            util::fill_poly(&mut prot_mask, &poly, 255.0)?;
            let mut q = p.clone();
            q["name"] = json!(format!("templates:{}", p["name"].as_str().unwrap_or("region")));
            protected.push(q);
        }
    }
    if blocks.and(&crate::proof::to_blocks(&prot_mask)?).any() {
        return Ok(fail("a mask would touch a protected results region".into(), report, notes));
    }
    // stage E: after the stamp rule, every block the templates black is black
    if let Some(tb) = &tblocks {
        let lifted = tb.and_not(&blocks).count();
        rec["templates_blocks_left_visible"] = json!(lifted);
        if lifted > 0 {
            return Ok(fail(format!("{} block(s) the templates black would be left visible (the networks' stamp rule lifts them)", lifted), report, notes));
        }
    }

    // the leak check: each number as masked, read on the page stood up; no
    // signature's pen ink left showing
    let mut leaks = Vec::new();
    if verify {
        let up = |m: &Mat| nn::turn_upright(m, read.m1.turn);
        let (out_up, keep_up) = (up(&out)?, up(&keep)?);
        let ink_up = stamp_ink.as_ref().map(up).transpose()?;
        for z in &numbers {
            let r = masking::verify_column(&out_up, &ident, std::slice::from_ref(z), None, ms, Reach::default(), None, ink_up.as_ref(), Some(&keep_up))?;
            if !r.is_empty() {
                leaks.push(r);
            }
        }
        if let Some(mask) = &read.mask {
            let black = crate::proof::to_pixels(&blocks, rows, cols)?;
            for f in read.fields.iter().filter(|f| f.class == "signature") {
                let e = f.extent.unwrap_or(f.rect);
                let [x0, y0, x1, y1] = clip(&e, cols as usize, rows as usize);
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                let roi = Rect::new(x0, y0, x1 - x0, y1 - y0);
                let (m, b) = (util::bytes(&Mat::roi(mask, roi)?.try_clone()?)?, util::bytes(&Mat::roi(&black, roi)?.try_clone()?)?);
                // on a stamp kept clear the stamp rule decides, as the
                // pipeline's signature check leaves kept ink out
                let kp = util::bytes(&Mat::roi(&keep, roi)?.try_clone()?)?;
                let showing = m.iter().zip(&b).zip(&kp).filter(|&((&v, &k), &s)| v & M3_PEN != 0 && k == 0 && s == 0).count();
                if showing as f64 >= 60f64.max(0.01 * ((x1 - x0) * (y1 - y0)) as f64) {
                    leaks.push(format!("nn:signature@{:.0},{:.0}: {} px of its ink still showing", f.rect[0], f.rect[1], showing));
                }
            }
        }
        leaks.extend(pipeline::verify_found(&out, &found_zones, ms, stamp_ink.as_ref(), Some(&keep))?);
    }
    if !leaks.is_empty() {
        return Ok(fail(format!("leak check: {}", leaks.join("; ")), report, notes));
    }
    Ok(PageResult {
        ok: true,
        image: Some(out),
        template: t.name.clone(),
        inliers: 0,
        score: read.m1.printing_p,
        reason: String::new(),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        masks: report,
        notes,
        blocks: Some(blocks),
        protected,
        h: None,
        layout: None,
        unsure: vec![],
    })
}

/// How close two reads of one page come (`verify --reinfer`): M1's answer,
/// M2's boxes (matched by class at IoU 0.5: how many, their mean IoU), M4's
/// slots (numbers with the same count, the largest boundary difference)
/// and M3's tiles (how many have the same hash).
pub fn closeness(a: &HeldRead, b: &HeldRead) -> Value {
    let iou = |p: &[f64; 4], q: &[f64; 4]| {
        let ix = (p[2].min(q[2]) - p[0].max(q[0])).max(0.0);
        let iy = (p[3].min(q[3]) - p[1].max(q[1])).max(0.0);
        let u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix * iy;
        if u > 0.0 { ix * iy / u } else { 0.0 }
    };
    let all = |r: &HeldRead| -> Vec<(String, [f64; 4])> {
        r.fields.iter().map(|f| (f.class.clone(), f.rect)).chain(r.regions.iter().map(|x| ("results_region".to_string(), *x))).chain(r.stamps.iter().map(|x| ("stamp".to_string(), *x))).collect()
    };
    let (ba, bb) = (all(a), all(b));
    let mut used = vec![false; bb.len()];
    let mut ious = Vec::new();
    for (c, r) in &ba {
        let best = bb.iter().enumerate().filter(|(j, (cb, _))| !used[*j] && cb == c).map(|(j, (_, q))| (j, iou(r, q))).fold(None, |m: Option<(usize, f64)>, x| if m.is_none_or(|m| x.1 > m.1) { Some(x) } else { m });
        if let Some((j, v)) = best.filter(|x| x.1 >= 0.5) {
            used[j] = true;
            ious.push(v);
        }
    }
    let (mut same_count, mut numbers, mut worst) = (0usize, 0usize, 0f64);
    for f in a.fields.iter().filter(|f| f.slots.is_some()) {
        numbers += 1;
        let g = b.fields.iter().filter(|g| g.class == f.class && g.slots.is_some()).max_by(|x, y| iou(&f.rect, &x.rect).total_cmp(&iou(&f.rect, &y.rect)));
        if let Some(g) = g.filter(|g| iou(&f.rect, &g.rect) >= 0.5) {
            let (sa, sb) = (f.slots.as_ref().unwrap(), g.slots.as_ref().unwrap());
            if sa.len() == sb.len() {
                same_count += 1;
                for (p, q) in sa.iter().zip(sb) {
                    worst = worst.max((p[0] - q[0]).abs()).max((p[1] - q[1]).abs());
                }
            }
        }
    }
    let same_tiles = a.tiles.iter().filter(|t| b.tiles.iter().any(|u| u.tile == t.tile && u.sha256 == t.sha256)).count();
    let identical = a.m1 == b.m1 && ba.len() == bb.len() && ious.len() == ba.len() && ious.iter().all(|&v| v == 1.0) && same_count == numbers && worst == 0.0 && same_tiles == a.tiles.len() && a.tiles.len() == b.tiles.len();
    json!({
        "identical": identical,
        "m1_same": a.m1 == b.m1,
        "boxes": {"recorded": ba.len(), "now": bb.len(), "matched": ious.len(), "mean_iou": if ious.is_empty() { Value::Null } else { json!(round_n(ious.iter().sum::<f64>() / ious.len() as f64, 4)) }},
        "numbers": {"recorded": numbers, "same_count": same_count, "max_boundary_px": round_n(worst, 1)},
        "m3_tiles": {"recorded": a.tiles.len(), "now": b.tiles.len(), "same_hash": same_tiles},
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_slots_reach_the_middle_of_each_gap() {
        let slots = [[10.0, 20.0], [24.0, 34.0], [38.0, 48.0]];
        let r = slot_rects(&slots, &[0, 2], &[8.0, 100.0, 50.0, 120.0]);
        // pitch (48 - 10) / 3; the first from half a pitch before to the gap's middle
        assert_eq!(r.len(), 2);
        assert!((r[0][0] - (10.0 - 38.0 / 6.0)).abs() < 1e-9 && r[0][2] == 22.0);
        assert!(r[1][0] == 36.0 && (r[1][2] - (48.0 + 38.0 / 6.0)).abs() < 1e-9);
        assert!(r[0][1] == 100.0 - 3.0 - 2.0 && r[0][3] == 120.0 + 2.0 + 2.0);
    }

    #[test]
    fn misses_split_into_a_field_missed_and_a_mask_cut_short() {
        let mut own = util::Grid::new(10, 10);
        let mut missed = util::Grid::new(10, 10);
        assert_eq!(miss_regions(&missed, &own).unwrap(), ((0, 0), (0, 0)));
        // the networks' mask in rows 2..4, cols 2..4; the templates' block
        // running on to col 5 touches it (kind 4), one far off does not (kind 2)
        for r in 2..4 {
            for c in 2..4 {
                own.data[r * 10 + c] = true;
            }
            missed.data[r * 10 + 4] = true;
            missed.data[r * 10 + 5] = true;
        }
        missed.data[8 * 10 + 8] = true;
        missed.data[8 * 10 + 9] = true;
        missed.data[9 * 10 + 9] = true;
        // a diagonal neighbour counts as touching
        missed.data[4 * 10 + 1] = true;
        assert_eq!(miss_regions(&missed, &own).unwrap(), ((1, 3), (2, 5)));
        assert_eq!(Misses::default(), Misses::Union);
        assert_eq!(Misses::parse("hold").map(|m| m.name()), Some("hold"));
        assert!(Misses::parse("sometimes").is_none());
    }

    #[test]
    fn a_read_round_trips_through_its_record() {
        let f = |class: &str, slots: Option<Vec<[f64; 2]>>, extent: Option<[f64; 4]>| HeldField { class: class.into(), score: 0.81, rect: [10.0, 20.0, 110.0, 40.0], upright: [20.0, 10.0, 40.0, 110.0], slots, extent };
        let r = HeldRead {
            m1: M1Answer { printing: "form34a_2022".into(), printing_p: 0.97, turn: 90, turn_p: 0.99, kind: "form".into(), kind_p: 1.0 },
            size: [1654, 2340],
            upright: [2340, 1654],
            fields: vec![f("id_number", Some(vec![[20.0, 24.5], [26.0, 30.0]]), None), f("signature", None, Some([5.0, 15.0, 120.0, 44.0]))],
            regions: vec![[0.0, 0.0, 100.0, 100.0]],
            stamps: vec![],
            tiles: vec![M3Tile { tile: [0, 0, 512, 512], owned: [0, 0, 480, 480], sha256: "ab".into() }],
            mask: None,
            ms: 12.0,
        };
        let back = HeldRead::from_value(&r.to_value()).unwrap();
        assert_eq!(back.fields, r.fields);
        assert_eq!(back.m1, r.m1);
        assert_eq!((back.size, back.upright, back.regions.clone(), back.tiles.clone()), (r.size, r.upright, r.regions.clone(), r.tiles.clone()));
        assert_eq!(closeness(&r, &back)["identical"], true);
        let mut moved = back.clone();
        moved.fields[0].slots = Some(vec![[20.0, 25.0], [26.0, 30.0]]);
        let c = closeness(&r, &moved);
        assert_eq!(c["identical"], false);
        assert_eq!(c["numbers"]["max_boundary_px"], 0.5);
    }

    #[test]
    fn a_signatures_mask_reaches_over_its_joined_pen_ink() {
        let mut m = util::zeros_u8(200, 300).unwrap();
        // pen ink running out of the box to the right, and a separate mark
        imgproc_line(&mut m, (100, 100), (155, 104));
        imgproc_line(&mut m, (240, 60), (250, 60));
        let e = signature_extent(&m, &[90.0, 90.0, 150.0, 110.0]).unwrap();
        assert!(e[2] >= 155.0 && e[2] < 159.0, "{:?}", e);
        assert_eq!((e[0], e[1], e[3]), (90.0, 90.0, 110.0));
        // ink that runs on is followed as far as `around` reads: the box's
        // height past it (20 px here)
        imgproc_line(&mut m, (100, 100), (190, 100));
        assert_eq!(signature_extent(&m, &[90.0, 90.0, 150.0, 110.0]).unwrap()[2], 170.0);
        // a stroke lifted 2 px off the box is joined to it
        let mut m = util::zeros_u8(200, 300).unwrap();
        imgproc_line(&mut m, (153, 100), (165, 100));
        let e = signature_extent(&m, &[90.0, 90.0, 150.0, 110.0]).unwrap()[2];
        assert!((165.0..168.0).contains(&e), "{e}");
        // and one lifted 6 px off it is not
        let mut m = util::zeros_u8(200, 300).unwrap();
        imgproc_line(&mut m, (157, 100), (165, 100));
        assert_eq!(signature_extent(&m, &[90.0, 90.0, 150.0, 110.0]).unwrap()[2], 150.0);
    }

    fn imgproc_line(m: &mut Mat, a: (i32, i32), b: (i32, i32)) {
        opencv::imgproc::line(m, opencv::core::Point::new(a.0, a.1), opencv::core::Point::new(b.0, b.1), opencv::core::Scalar::all(M3_PEN as f64), 2, opencv::imgproc::LINE_8, 0).unwrap();
    }
}
