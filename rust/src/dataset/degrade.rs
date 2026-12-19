//! Degraded copies of pages the teacher published (stage D's gate,
//! NEURAL.md §7; the owner's decision of 19 December 2026): each page is
//! turned, photographed in perspective, folded, blurred or made faint, as
//! `look.rs` photographs a synthetic page, and the teacher's masks (the
//! mask's blacked bit) and labels (its boxes, results regions and stamps)
//! go through the very same transform, so that a copy read by stage D as
//! a held page can be scored block by block against the teacher.
//!
//! `rfpii dataset degrade --from DATASET --ids LIST --out DIR --seed S
//! [--manifests DIR...]` writes `pages/<id>.jpg`, `masks/<id>.png` (bit 8:
//! the teacher's blacked blocks, moved; with `--manifests`, the blocks each
//! page's manifest records, since a teacher dataset's own masks hold only
//! the rules' ink), `labels/<id>.json` (the boxes moved, the transform and
//! the look) and `index.jsonl`. The copies hold the original's personal
//! data, as the dataset it is made from does.

use anyhow::{bail, Context, Result};
use opencv::core::Scalar;
use opencv::prelude::*;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::look::{self, Look};
use super::synth::{map_box, map_poly, Gen};
use crate::util;

pub struct DegradeOptions {
    pub from: PathBuf,
    pub ids: Vec<String>,
    pub out: PathBuf,
    pub seed: u64,
    /// the teacher's manifests: the blacked blocks of each page
    pub manifests: Vec<PathBuf>,
    pub workers: usize,
}

/// A page's blacked blocks as its manifest records them: the stored
/// image's SHA-256 and the block grid (packed), by the source's SHA-256 and
/// page number.
type Blacked = HashMap<(String, u64), (String, Value)>;

fn blacked_by_page(paths: &[PathBuf]) -> Result<Blacked> {
    let mut out = Blacked::new();
    for mpath in super::teacher::manifest_files(paths) {
        let m: Value = serde_json::from_slice(&std::fs::read(&mpath).with_context(|| format!("reading {}", mpath.display()))?)?;
        if m["schema"] != crate::process::SCHEMA {
            continue;
        }
        let sha = m["source"]["sha256"].as_str().unwrap_or("").to_string();
        for (i, mp) in m["pages"].as_array().into_iter().flatten().enumerate() {
            let k = m["source"]["page"].as_u64().unwrap_or(i as u64 + 1);
            out.insert((sha.clone(), k), (mp["source_image_sha256"].as_str().unwrap_or("").to_string(), mp["blocks"].clone()));
        }
    }
    Ok(out)
}

/// The dataset's mask with bit 8 set from the blocks the teacher's
/// manifest records for the page (and cleared elsewhere).
fn with_blacked(mask: &opencv::core::Mat, lab: &Value, blacked: &Blacked) -> Result<opencv::core::Mat> {
    let src = &lab["page"]["source"];
    let key = (src["sha256"].as_str().unwrap_or("").to_string(), src["page"].as_u64().unwrap_or(1));
    let Some((image_sha, blocks)) = blacked.get(&key) else {
        bail!("no manifest records this page");
    };
    if src["image_sha256"].as_str() != Some(image_sha.as_str()) {
        bail!("the manifest's page is not this image");
    }
    let grid = crate::proof::unpack(blocks)?;
    let px = crate::proof::to_pixels(&grid, mask.rows(), mask.cols())?;
    let b: Vec<u8> = util::bytes(mask)?.iter().zip(util::bytes(&px)?.iter()).map(|(&m, &p)| (m & !8) | if p != 0 { 8 } else { 0 }).collect();
    util::from_bytes(mask.rows(), mask.cols(), &b)
}

/// A look for a degraded copy: at least one of a turn, a photo's
/// perspective, a fold, blur and faintness, most often two or three.
pub fn choose(g: &mut Gen) -> (Look, f64) {
    let photo = g.p(0.6);
    let quarter_turns = if g.p(0.35) { g.int(1, 3) as i32 } else { 0 };
    let fold = g.p(0.5).then(|| {
        let horizontal = g.p(0.7);
        let ang = if horizontal { g.u(-0.08, 0.08) } else { std::f64::consts::FRAC_PI_2 + g.u(-0.08, 0.08) };
        [g.u(0.3, 0.7), g.u(0.3, 0.7), ang, g.u(0.04, 0.15), g.u(0.01, 0.05)]
    });
    let blur = if g.p(0.5) { g.u(0.6, 1.8) } else { 0.0 };
    let faint = if g.p(0.4) { g.u(0.45, 0.75) } else { 1.0 };
    // nothing chosen: a photo
    let photo = photo || (quarter_turns == 0 && fold.is_none() && blur == 0.0 && faint == 1.0);
    let bg = if photo { [g.int(30, 120) as u8, g.int(40, 110) as u8, g.int(50, 130) as u8] } else { [235, 235, 235] };
    let look = Look {
        photo,
        angle: if photo { g.u(-4.0, 4.0) } else { g.u(-1.5, 1.5) },
        persp: if photo { g.u(0.005, 0.05) } else { g.u(0.0, 0.008) },
        scale: g.u(0.8, 1.0),
        margin: if photo { g.u(0.02, 0.06) } else { g.u(0.0, 0.01) },
        quarter_turns,
        blur,
        noise: g.u(1.5, 5.0),
        quality: g.int(65, 92) as i32,
        fold,
        light: if photo { [g.u(0.0, std::f64::consts::TAU), g.u(0.75, 0.92), g.u(0.95, 1.05)] } else { [g.u(0.0, std::f64::consts::TAU), g.u(0.92, 0.99), g.u(0.99, 1.02)] },
        background: bg,
        tint: [1.0, 1.0, 1.0],
        pen_opacity: 1.0,
    };
    (look, faint)
}

/// Faintness: every pixel's darkness (255 - v) times `f`.
fn make_faint(img: &mut Mat, f: f64) -> Result<()> {
    if f >= 1.0 {
        return Ok(());
    }
    for v in img.data_bytes_mut()?.iter_mut() {
        *v = (255.0 - (255.0 - *v as f64) * f).round().clamp(0.0, 255.0) as u8;
    }
    Ok(())
}

/// One copy: the page, its mask and its labels, moved.
fn one(from: &Path, id: &str, out: &Path, seed: u64, blacked: Option<&Blacked>) -> Result<Value> {
    let lab: Value = serde_json::from_str(&std::fs::read_to_string(from.join("labels").join(format!("{id}.json")))?)?;
    // a JPEG page is copied byte for byte into the dataset; any other is a PNG
    let jpg = from.join("pages").join(format!("{id}.jpg"));
    let path = if jpg.exists() { jpg } else { from.join("pages").join(format!("{id}.png")) };
    let img = crate::io::decode_bytes(&std::fs::read(&path)?)?;
    let mask = opencv::imgcodecs::imdecode(&opencv::core::Vector::<u8>::from_slice(&std::fs::read(from.join("masks").join(format!("{id}.png")))?), opencv::imgcodecs::IMREAD_UNCHANGED)?;
    if mask.rows() != img.rows() || mask.cols() != img.cols() {
        bail!("{id}: mask and page differ in size");
    }
    let mask = match blacked {
        Some(b) => with_blacked(&mask, &lab, b)?,
        None => mask,
    };
    let teacher_blocks = crate::proof::to_blocks(&util::from_bytes(mask.rows(), mask.cols(), &util::bytes(&mask)?.iter().map(|&v| v & 8).collect::<Vec<_>>())?)?.count();
    let mut g = Gen::new(seed);
    let (lk, faint) = choose(&mut g);
    let jitter: [f64; 8] = std::array::from_fn(|_| g.u(-1.0, 1.0));
    let (hm, ow, oh) = look::geometry(img.cols() as f64, img.rows() as f64, &lk, &jitter)?;
    let bgc = Scalar::new(lk.background[0] as f64, lk.background[1] as f64, lk.background[2] as f64, 0.0);
    let mut page = look::warp(&img, &hm, ow, oh, false, bgc)?;
    let mut bits = look::warp(&mask, &hm, ow, oh, true, Scalar::all(0.0))?;
    make_faint(&mut page, faint)?;
    look::photometric(&mut page, &lk, seed ^ 0x9e37_79b9_7f4a_7c15)?;
    let (t, w, h) = look::turn_matrix(lk.quarter_turns, ow, oh);
    if lk.quarter_turns != 0 {
        page = look::turn(&page, lk.quarter_turns)?;
        bits = look::turn(&bits, lk.quarter_turns)?;
    }
    let hh = look::mul(&t, &hm);
    // the teacher's blacked blocks only (bit 8)
    let black: Vec<u8> = util::bytes(&bits)?.iter().map(|&v| v & 8).collect();
    let bits = util::from_bytes(h, w, &black)?;
    let mut boxes = Vec::new();
    for b in lab["boxes"].as_array().into_iter().flatten() {
        let r: Vec<f64> = b["box"].as_array().into_iter().flatten().filter_map(|v| v.as_f64()).collect();
        if r.len() != 4 {
            continue;
        }
        let Some(nb) = map_box(&hh, [r[0], r[1], r[2], r[3]], w as f64, h as f64) else { continue };
        let mut o = json!({"class": b["class"], "box": nb.iter().map(|v| crate::pyjson::round_n(*v, 1)).collect::<Vec<_>>()});
        for k in ["zone", "mode", "rule", "empty", "source", "role"] {
            if let Some(v) = b.get(k) {
                o[k] = v.clone();
            }
        }
        if let Some(p) = b["polygon"].as_array() {
            let pts: Vec<[f64; 2]> = p.iter().filter_map(|q| Some([q[0].as_f64()?, q[1].as_f64()?])).collect();
            o["polygon"] = json!(map_poly(&hh, &pts).iter().map(|q| [crate::pyjson::round_n(q[0], 1), crate::pyjson::round_n(q[1], 1)]).collect::<Vec<_>>());
        }
        boxes.push(o);
    }
    let name = format!("d-{id}");
    std::fs::write(out.join("pages").join(format!("{name}.jpg")), crate::io::encode(&page, "jpg", lk.quality)?)?;
    std::fs::write(out.join("masks").join(format!("{name}.png")), crate::io::encode(&bits, "png", 0)?)?;
    let mut look_rec = lk.to_json();
    look_rec["faint"] = json!(crate::pyjson::round_n(faint, 3));
    let rec = json!({
        "schema": "rfpii/nn-degraded/1", "id": name, "from": id,
        "page": {"width": w, "height": h, "template": lab["page"]["template"], "form": lab["page"]["form"], "source_split": lab["page"].get("split")},
        "look": look_rec, "seed": seed, "teacher_blocks": teacher_blocks,
        "h": hh.iter().map(|r| r.iter().map(|&v| crate::pyjson::np_round(v, 8)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "boxes": boxes,
    });
    std::fs::write(out.join("labels").join(format!("{name}.json")), serde_json::to_string(&rec)?)?;
    Ok(json!({"id": name, "from": id, "image": format!("pages/{name}.jpg"), "mask": format!("masks/{name}.png"), "labels": format!("labels/{name}.json"),
              "turn": 90 * lk.quarter_turns, "photo": lk.photo, "fold": lk.fold.is_some(), "blur": lk.blur > 0.0, "faint": faint < 1.0}))
}

/// Write the degraded copies of `o.ids` (pages of the dataset `o.from`).
pub fn run(o: &DegradeOptions) -> Result<Value> {
    if o.out.exists() && std::fs::read_dir(&o.out)?.next().is_some() {
        bail!("{}: not empty", o.out.display());
    }
    for d in ["pages", "masks", "labels"] {
        std::fs::create_dir_all(o.out.join(d))?;
    }
    let blacked = if o.manifests.is_empty() { None } else { Some(blacked_by_page(&o.manifests)?) };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(o.workers.max(1)).build()?;
    let res: Vec<Result<Value>> = pool.install(|| o.ids.par_iter().enumerate().map(|(i, id)| one(&o.from, id, &o.out, o.seed + i as u64, blacked.as_ref()).with_context(|| id.clone())).collect());
    let mut lines = String::new();
    let (mut ok, mut failed) = (0usize, 0usize);
    for r in res {
        match r {
            Ok(v) => {
                ok += 1;
                lines.push_str(&serde_json::to_string(&v)?);
                lines.push('\n');
            }
            Err(e) => {
                failed += 1;
                eprintln!("FAILED  {:#}", e);
            }
        }
    }
    std::fs::write(o.out.join("index.jsonl"), lines)?;
    let meta = json!({"schema": "rfpii/nn-degraded-set/1", "from": o.from, "seed": o.seed, "pages": ok, "failed": failed, "created": super::created_now(),
                      "teacher_blocks_from": if o.manifests.is_empty() { "the dataset's masks (bit 8)" } else { "the teacher's manifests" },
                      "personal_data": true});
    std::fs::write(o.out.join("dataset.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_copy_is_degraded_some_way() {
        let mut turns = 0;
        for seed in 0..300u64 {
            let mut g = Gen::new(seed);
            let (lk, faint) = choose(&mut g);
            assert!(lk.photo || lk.quarter_turns != 0 || lk.fold.is_some() || lk.blur > 0.0 || faint < 1.0);
            assert!((0..=3).contains(&lk.quarter_turns));
            assert!((0.45..=1.0).contains(&faint));
            turns += (lk.quarter_turns != 0) as usize;
        }
        // about a third turned
        assert!((60..=150).contains(&turns), "{turns}");
    }

    #[test]
    fn the_manifests_blocks_become_bit_8() {
        // a 24 x 16 page: its rules' ink (bit 1) everywhere, and a stale bit 8
        let mask = crate::util::from_bytes(16, 24, &[1 | 8; 16 * 24]).unwrap();
        let mut g = crate::util::Grid::new(2, 3);
        g.set(1, 2, true);
        let lab = json!({"page": {"source": {"sha256": "abc", "page": 2, "image_sha256": "img"}}});
        let mut blacked = Blacked::new();
        blacked.insert(("abc".into(), 2), ("img".into(), crate::proof::pack(&g)));
        let m = with_blacked(&mask, &lab, &blacked).unwrap();
        let b = crate::util::bytes(&m).unwrap();
        for y in 0..16 {
            for x in 0..24 {
                let want = if y >= 8 && x >= 16 { 9 } else { 1 };
                assert_eq!(b[y * 24 + x], want, "{x},{y}");
            }
        }
        // another page, or another image, is refused
        let other = json!({"page": {"source": {"sha256": "abc", "page": 1, "image_sha256": "img"}}});
        assert!(with_blacked(&mask, &other, &blacked).is_err());
        let changed = json!({"page": {"source": {"sha256": "abc", "page": 2, "image_sha256": "new"}}});
        assert!(with_blacked(&mask, &changed, &blacked).is_err());
    }

    #[test]
    fn faintness_pulls_ink_towards_the_paper() {
        let mut m = crate::util::from_bytes(1, 3, &[0, 128, 255]).unwrap();
        make_faint(&mut m, 0.5).unwrap();
        assert_eq!(crate::util::bytes(&m).unwrap(), vec![128, 192, 255]);
    }
}
