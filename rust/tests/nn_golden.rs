//! Golden vectors (NEURAL.md §4; `nn/rfpii_nn/golden.py`): `nn.rs` must
//! pre-process the fixed pages exactly as `rfpii_nn.pre` does, byte for
//! byte, and, given the weights the vectors were made with, give Python's
//! outputs within the stated tolerance.
//!
//! The pages are synthetic (`nn/tests/fixtures/nn/`). The weights are not in
//! git: the output checks run when `RFPII_NN_MODELS` names a folder holding
//! the recorded files (m1.onnx, m2.onnx and, for R1, r1.onnx), and say they
//! were skipped otherwise. M3's and M4's outputs (milestone 5) are checked
//! when that folder also holds the m3.onnx and m4.onnx the vectors name.

use opencv::prelude::MatTraitConst;
use rfpii::nn;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../nn/tests/fixtures/nn")
}

fn golden() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join("golden.json")).unwrap()).unwrap()
}

fn sha_f32(x: &[f32]) -> String {
    let mut h = Sha256::new();
    for v in x {
        h.update(v.to_le_bytes());
    }
    hex::encode(h.finalize())
}

fn boxes(p: &Value) -> Vec<[f64; 4]> {
    p["boxes"].as_array().unwrap().iter().map(|b| [0, 1, 2, 3].map(|i| b[i].as_f64().unwrap())).collect()
}

fn page(p: &Value) -> opencv::core::Mat {
    let data = std::fs::read(fixtures().join(p["file"].as_str().unwrap())).unwrap();
    assert_eq!(hex::encode(Sha256::digest(&data)), p["sha256"].as_str().unwrap(), "the fixture page changed");
    nn::rgb(&rfpii::io::decode_bytes(&data).unwrap()).unwrap()
}

#[test]
fn the_input_tensors_are_pythons_byte_for_byte() {
    let g = golden();
    for p in g["pages"].as_array().unwrap() {
        let rgb = page(p);
        let t = &p["tensors"];
        let name = p["file"].as_str().unwrap();
        assert_eq!(sha_f32(&nn::m1_input(&rgb).unwrap()), t["m1"].as_str().unwrap(), "{name}: M1's input");
        let up = nn::turn_upright(&rgb, p["turn"].as_i64().unwrap()).unwrap();
        assert_eq!(hex::encode(Sha256::digest(rfpii::util::bytes(&up).unwrap())), t["upright_sha256"].as_str().unwrap(), "{name}: the page stood up");
        for side in g["sides"].as_array().unwrap() {
            let s = side.as_u64().unwrap() as usize;
            let (x, h, w, scale) = nn::m2_input(&up, s).unwrap();
            let want = &t["m2"][s.to_string()];
            assert_eq!(vec![1, 3, h as u64, w as u64], want["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect::<Vec<_>>(), "{name}: M2's shape at {s}");
            // the same division in both; serde_json reads a decimal to within an ulp
            let ws = want["scale"].as_f64().unwrap();
            assert!((scale - ws).abs() <= 4.0 * f64::EPSILON * ws, "{name}: M2's scale at {s}: {scale} against {ws}");
            assert_eq!(sha_f32(&x), want["sha256"].as_str().unwrap(), "{name}: M2's input at {s}");
        }
        let mut r1 = Vec::new();
        for b in boxes(p) {
            r1.extend(nn::r1_input(&up, b).unwrap());
        }
        assert_eq!(sha_f32(&r1), t["r1"].as_str().unwrap(), "{name}: R1's input");
        // M3's tiles and M4's strips (milestone 5)
        if let Some(tiles) = t["m3_tiles"].as_array() {
            let got = nn::m3_tiles(rgb.cols() as usize, rgb.rows() as usize);
            assert_eq!(got.len(), tiles.len(), "{name}: M3's tiles");
            for ((tile, owned), want) in got.iter().zip(tiles) {
                let four = |k: &str| -> Vec<usize> { want[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect() };
                assert_eq!(tile.to_vec(), four("tile"), "{name}: M3's tile");
                assert_eq!(owned.to_vec(), four("owned"), "{name}: M3's tile's owned region");
                assert_eq!(sha_f32(&nn::m3_tile_input(&rgb, *tile).unwrap()), want["sha256"].as_str().unwrap(), "{name}: M3's input for tile {:?}", tile);
            }
        }
        if let Some(strips) = t["m4_strips"].as_array() {
            for want in strips {
                let b: Vec<f64> = want["box"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                let (x, w, r) = nn::m4_input(&up, &[b[0], b[1], b[2], b[3]]).unwrap();
                assert_eq!(w as u64, want["width"].as_u64().unwrap(), "{name}: M4's strip width for {:?}", b);
                assert_eq!(r.to_vec(), want["region"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect::<Vec<_>>(), "{name}: M4's strip region");
                assert_eq!(sha_f32(&x), want["sha256"].as_str().unwrap(), "{name}: M4's input for {:?}", b);
            }
        }
    }
}

/// The folder of M3 and M4 the vectors were made with (beside M1 and M2,
/// as stage D loads them), or why their output checks are skipped.
fn ink_models(g: &Value) -> Result<nn::Checked, String> {
    let Some(dir) = std::env::var_os("RFPII_NN_MODELS").map(PathBuf::from) else {
        return Err("RFPII_NN_MODELS is not set (the weights are not in git)".into());
    };
    let want = &g["ink_models"];
    if want.is_null() {
        return Err("golden.json was made without M3 and M4".into());
    }
    for k in ["m3", "m4"] {
        let have = std::fs::read(dir.join(format!("{k}.onnx"))).map(|d| hex::encode(Sha256::digest(&d))).unwrap_or_default();
        if Some(have.as_str()) != want[k].as_str() {
            return Err(format!("{}/{k}.onnx is not the file the vectors were made with", dir.display()));
        }
    }
    let reg = nn::registry().unwrap();
    nn::check_with(&dir, &reg, "A", false, true, false).map_err(|e| format!("{e:#}"))
}

#[test]
fn m3_and_m4_give_pythons_outputs_within_the_tolerance() {
    let g = golden();
    let c = match ink_models(&g) {
        Ok(c) => c,
        Err(why) => {
            eprintln!("skipped: M3's and M4's outputs not checked: {why}");
            return;
        }
    };
    let tol = &g["tolerance"];
    let (pt, share) = (tol["probability_abs"].as_f64().unwrap(), tol["mask_marked_share"].as_f64().unwrap());
    for p in g["pages"].as_array().unwrap() {
        let name = p["file"].as_str().unwrap();
        let o = &p["ink_outputs"];
        let rgb = page(p);
        nn::with_nets(&c, |n| {
            let tiles = nn::m3_tiles(rgb.cols() as usize, rgb.rows() as usize);
            let probs = n.m3_tile(&rgb, tiles[0].0)?;
            let k = nn::M3_TILE * nn::M3_TILE;
            for s in o["m3_samples"].as_array().unwrap() {
                let (y, x) = (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize);
                for ch in 0..4 {
                    let a = probs[ch * k + y * nn::M3_TILE + x] as f64;
                    assert!((a - s[2][ch].as_f64().unwrap()).abs() <= pt, "{name}: M3 at {y},{x} class {ch}: {a} vs {}", s[2][ch]);
                }
            }
            let (mask, recs) = n.m3_page(&rgb, None)?;
            let d = rfpii::util::bytes(&mask)?;
            let w = rgb.cols() as usize;
            let want = o["m3_tiles"].as_array().unwrap();
            assert_eq!(recs.len(), want.len(), "{name}: M3's tiles read");
            for (r, wt) in recs.iter().zip(want) {
                let [x0, y0, x1, y1] = r.owned;
                let marked = (y0..y1).map(|y| (x0..x1).filter(|&x| d[y * w + x] > 0).count()).sum::<usize>() as f64;
                let area = ((x1 - x0) * (y1 - y0)) as f64;
                assert!((marked - wt["marked"].as_f64().unwrap()).abs() <= share * area, "{name}: M3's mask on {:?}: {} px marked vs {}", r.tile, marked, wt["marked"]);
            }
            let up = nn::turn_upright(&rgb, p["turn"].as_i64().unwrap())?;
            for (b, want) in boxes(p).iter().zip(o["m4"].as_array().unwrap()) {
                let (x, w, r) = nn::m4_input(&up, b)?;
                let (pi, pc) = n.m4_raw(x, w)?;
                for s in want["samples"].as_array().unwrap() {
                    let col = s[0].as_u64().unwrap() as usize;
                    assert!((pi[col] as f64 - s[1].as_f64().unwrap()).abs() <= pt && (pc[col] as f64 - s[2].as_f64().unwrap()).abs() <= pt, "{name}: M4 at column {col}");
                }
                let slots = nn::m4_to_page(&nn::m4_decode(&pi, &pc), r, w);
                let ws: Vec<[f64; 2]> = want["slots"].as_array().unwrap().iter().map(|s| [s[0].as_f64().unwrap(), s[1].as_f64().unwrap()]).collect();
                assert_eq!(slots, ws, "{name}: M4's slots for {:?}", b);
            }
            Ok(())
        })
        .unwrap();
    }
}

/// The folder of the recorded weights, or why the output checks are skipped.
fn models(g: &Value) -> Result<(nn::Checked, bool), String> {
    let Some(dir) = std::env::var_os("RFPII_NN_MODELS").map(PathBuf::from) else {
        return Err("RFPII_NN_MODELS is not set (the weights are not in git)".into());
    };
    let want = &g["models"];
    if want.is_null() {
        return Err("golden.json was made without models".into());
    }
    for k in ["m1", "m2", "r1"] {
        if let Some(sha) = want[k].as_str() {
            let have = std::fs::read(dir.join(format!("{k}.onnx"))).map(|d| hex::encode(Sha256::digest(&d))).unwrap_or_default();
            if have != sha {
                return Err(format!("{}/{k}.onnx is not the file the vectors were made with", dir.display()));
            }
        }
    }
    let reviewer = want["r1"].is_string();
    let reg = nn::registry().unwrap();
    nn::check(&dir, &reg, "A", reviewer, false).map(|c| (c, reviewer)).map_err(|e| format!("{e:#}"))
}

#[test]
fn the_outputs_are_pythons_within_the_tolerance() {
    let g = golden();
    let (c, reviewer) = match models(&g) {
        Ok(m) => m,
        Err(why) => {
            eprintln!("skipped: the models' outputs not checked: {why}");
            return;
        }
    };
    let tol = &g["tolerance"];
    let (lt, bt, st, pt) = (tol["logits_abs"].as_f64().unwrap(), tol["box_px"].as_f64().unwrap(), tol["score_abs"].as_f64().unwrap(), tol["probability_abs"].as_f64().unwrap());
    for p in g["pages"].as_array().unwrap() {
        let name = p["file"].as_str().unwrap();
        let o = &p["outputs"];
        let rgb = page(p);
        nn::with_nets(&c, |n| {
            let logits = n.m1_logits(&rgb)?;
            for (head, want) in logits.iter().zip(o["m1_logits"].as_array().unwrap()) {
                for (a, b) in head.iter().zip(want.as_array().unwrap()) {
                    assert!((*a as f64 - b.as_f64().unwrap()).abs() <= lt, "{name}: M1 logit {a} vs {b}");
                }
            }
            let m1 = n.m1(&rgb)?;
            assert_eq!(m1.to_value(), o["m1"], "{name}: M1's answer");
            let up = nn::turn_upright(&rgb, p["turn"].as_i64().unwrap())?;
            let (hm, ltrb, nc, h, w, scale) = n.m2_raw(&up, c.side)?;
            for s in o["m2_samples"].as_array().unwrap() {
                let (k, y, x) = (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize, s[2].as_u64().unwrap() as usize);
                assert!((hm[k * h * w + y * w + x] as f64 - s[3].as_f64().unwrap()).abs() <= lt, "{name}: M2's heatmap at {k},{y},{x}");
                for j in 0..4 {
                    assert!((ltrb[j * h * w + y * w + x] as f64 - s[4][j].as_f64().unwrap()).abs() <= lt * 10.0, "{name}: M2's box distances at {y},{x}");
                }
            }
            let got = nn::decode(&hm, &ltrb, nc, h, w, &c.thresholds, scale, Some((up.cols() as f64, up.rows() as f64)));
            let want = o["m2_boxes"].as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{name}: M2's boxes");
            for (a, b) in got.iter().zip(want) {
                assert_eq!(a.class, b["class"].as_str().unwrap(), "{name}");
                assert!((a.score - b["score"].as_f64().unwrap()).abs() <= st, "{name}: score {} vs {}", a.score, b["score"]);
                for i in 0..4 {
                    assert!((a.rect[i] - b["box"][i].as_f64().unwrap()).abs() <= bt, "{name}: box {:?} vs {}", a.rect, b["box"]);
                }
            }
            if reviewer {
                let probs = n.r1(&up, &boxes(p))?;
                for (a, b) in probs.iter().zip(o["r1_p"].as_array().unwrap()) {
                    for i in 0..3 {
                        assert!((a[i] - b[i].as_f64().unwrap()).abs() <= pt, "{name}: R1 {:?} vs {}", a, b);
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    }
}
