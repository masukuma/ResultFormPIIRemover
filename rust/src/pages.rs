//! Page images for reading (`rfpii pages`, which the API's library reader
//! is built on): a document's pages as a viewer shows them, at a set width,
//! with thumbnails. For a job's published forms, the pages of each redacted
//! PDF and of the original it was made from; the original is found among
//! the job's inputs by its manifest's source path and must be the file whose
//! SHA-256 the manifest records, and the PDF the one it records.

use anyhow::{bail, Context, Result};
use opencv::core::{Mat, Size};
use opencv::imgproc;
use opencv::prelude::*;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

use crate::io;

/// How big page images are made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sizes {
    /// width of a page image, px (an image narrower than this isn't enlarged)
    pub width: u32,
    /// width of a thumbnail, px
    pub thumb: u32,
    /// JPEG quality
    pub quality: i32,
}

impl Default for Sizes {
    fn default() -> Sizes {
        Sizes { width: 1400, thumb: 200, quality: 82 }
    }
}

/// Whether a document is a PDF: by its name, or its header in the first
/// 1024 bytes.
fn is_pdf(name: &str, data: &[u8]) -> bool {
    name.to_lowercase().ends_with(".pdf") || data[..data.len().min(1024)].windows(5).any(|w| w == b"%PDF-")
}

/// The pages of a document as a viewer shows them: a PDF rendered `width`
/// pixels wide, its /Rotate applied; an image with its EXIF orientation
/// applied, no wider than `width`; every page of a TIFF. With `only`, that
/// page alone (from 1).
pub fn shown_pages(name: &str, data: &[u8], only: Option<usize>, width: u32) -> Result<Vec<Mat>> {
    if is_pdf(name, data) {
        return Ok(io::render_pdf_pages(data, only, width)?.0);
    }
    let pages: Vec<Mat> = if data.starts_with(&[0xff, 0xd8]) {
        vec![io::decode_upright(data)?]
    } else {
        io::source_pages(name, Some(data))?.into_iter().map(|p| p.pixels).collect()
    };
    let n = pages.len();
    let picked: Vec<Mat> = match only {
        Some(k) if k >= 1 && k <= n => pages.into_iter().skip(k - 1).take(1).collect(),
        Some(k) => bail!("page {} of {}: no such page", k, n),
        None => pages,
    };
    picked.iter().map(|m| narrower(m, width)).collect()
}

/// `img` no wider than `width` (never enlarged).
pub fn narrower(img: &Mat, width: u32) -> Result<Mat> {
    let (w, h) = (img.cols(), img.rows());
    if w <= width as i32 || w == 0 {
        return Ok(img.clone());
    }
    let nh = ((h as f64) * width as f64 / w as f64).round().max(1.0) as i32;
    let mut out = Mat::default();
    imgproc::resize(img, &mut out, Size::new(width as i32, nh), 0.0, 0.0, imgproc::INTER_AREA)?;
    Ok(out)
}

/// Write each page to `dir` as `p001.jpg`, and its thumbnail as
/// `t001.jpg`; each page's size and its thumbnail's.
pub fn write_pages(pages: &[Mat], dir: &Path, s: Sizes) -> Result<Vec<Value>> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut out = Vec::with_capacity(pages.len());
    for (i, p) in pages.iter().enumerate() {
        let n = i + 1;
        std::fs::write(dir.join(format!("p{:03}.jpg", n)), io::encode(p, "jpg", s.quality)?)?;
        let t = narrower(p, s.thumb)?;
        std::fs::write(dir.join(format!("t{:03}.jpg", n)), io::encode(&t, "jpg", s.quality)?)?;
        out.push(json!({"page": n, "width": p.cols(), "height": p.rows(), "thumb_width": t.cols(), "thumb_height": t.rows()}));
    }
    Ok(out)
}

/// Every form published in `published` (each `.manifest.json` beside its
/// `.pdf`, in the manifests' order): the pages of its redacted PDF under
/// `out/NNNNN/redacted/` and of its original, found among `inputs` (the
/// folder the job read), under `out/NNNNN/original/`. One record a form; a
/// form whose pages can't be made has an `error` and no folder.
pub fn published_pages(published: &Path, inputs: &Path, out: &Path, s: Sizes) -> Result<Vec<Value>> {
    let manifests = crate::annex::files_under(published, ".manifest.json");
    let originals = io::sources(&[inputs.to_string_lossy().into_owned()], None)?;
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    Ok(manifests
        .par_iter()
        .enumerate()
        .map(|(i, m)| {
            let dir = format!("{:05}", i + 1);
            let rel = m.strip_prefix(published).unwrap_or(m).to_string_lossy().into_owned();
            let mut rec = json!({"manifest": rel, "dir": dir});
            match one_form(m, &originals, &out.join(&dir), s) {
                Ok(v) => {
                    for (k, x) in v.as_object().into_iter().flatten() {
                        rec[k] = x.clone();
                    }
                }
                Err(e) => {
                    rec["error"] = json!(format!("{:#}", e));
                    let _ = std::fs::remove_dir_all(out.join(&dir));
                }
            }
            rec
        })
        .collect())
}

/// The pages of one published form and of its original.
fn one_form(manifest: &Path, originals: &[(String, String)], dir: &Path, s: Sizes) -> Result<Value> {
    let m: Value = serde_json::from_slice(&std::fs::read(manifest)?).context("reading the manifest")?;
    let stem = manifest.to_string_lossy();
    let pdf = PathBuf::from(format!("{}.pdf", stem.strip_suffix(".manifest.json").unwrap_or(&stem)));
    let pdf_bytes = std::fs::read(&pdf).with_context(|| format!("reading {}", pdf.display()))?;
    if crate::proof::sha256(&pdf_bytes) != m["output"]["pdf_sha256"].as_str().unwrap_or("") {
        bail!("{} is not the PDF its manifest records", pdf.display());
    }
    let path = m["source"]["path"].as_str().unwrap_or("");
    let page = m["source"]["page"].as_u64().map(|k| k as usize);
    let Some((src, _)) = originals.iter().find(|(_, rel)| rel == path) else { bail!("the original {} is not among the inputs", path) };
    let data = io::read_bytes(src)?;
    if crate::proof::sha256(&data) != m["source"]["sha256"].as_str().unwrap_or("") {
        bail!("the original {} is not the file its manifest records", path);
    }
    let redacted = write_pages(&shown_pages(&pdf.to_string_lossy(), &pdf_bytes, None, s.width)?, &dir.join("redacted"), s)?;
    let original = write_pages(&shown_pages(src, &data, page, s.width)?, &dir.join("original"), s)?;
    Ok(json!({"source": path, "source_page": page, "redacted": redacted, "original": original}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::{Scalar, CV_8UC3};

    fn image(w: i32, h: i32) -> Mat {
        Mat::new_rows_cols_with_default(h, w, CV_8UC3, Scalar::all(200.0)).unwrap()
    }

    #[test]
    fn a_wide_image_is_narrowed_and_a_narrow_one_kept() {
        let n = narrower(&image(2800, 2000), 1400).unwrap();
        assert_eq!((n.cols(), n.rows()), (1400, 1000));
        let k = narrower(&image(800, 600), 1400).unwrap();
        assert_eq!((k.cols(), k.rows()), (800, 600));
    }

    #[test]
    fn a_jpeg_is_shown_upright_and_a_page_picked() {
        let jpg = io::encode(&image(3000, 1000), "jpg", 90).unwrap();
        let p = shown_pages("scan.jpg", &jpg, None, 1500).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].cols(), p[0].rows()), (1500, 500));
        assert!(shown_pages("scan.jpg", &jpg, Some(2), 1500).is_err());
        assert_eq!(shown_pages("scan.jpg", &jpg, Some(1), 1500).unwrap().len(), 1);
    }

    #[test]
    fn a_pdf_page_is_rendered_at_the_width_asked() {
        let jpg = io::encode(&image(1240, 1754), "jpg", 90).unwrap();
        let pdf = io::build_pdf(&[(io::PageImage::Jpeg(&jpg), Some((595.0, 842.0)), None, 0), (io::PageImage::Jpeg(&jpg), Some((595.0, 842.0)), None, 90)]).unwrap();
        let (pages, n) = io::render_pdf_pages(&pdf, None, 700).unwrap();
        assert_eq!(n, 2);
        assert_eq!(pages[0].cols(), 700);
        assert!((pages[0].rows() - 991).abs() <= 1, "{}", pages[0].rows());
        // the second page is turned: it shows 842 points wide
        assert_eq!(pages[1].cols(), 700);
        assert!((pages[1].rows() - 495).abs() <= 1, "{}", pages[1].rows());
        let one = shown_pages("form.pdf", &pdf, Some(2), 700).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].cols(), 700);
    }

    #[test]
    fn pages_and_thumbnails_are_written() {
        let dir = std::env::temp_dir().join(format!("rfpii-pages-{}", std::process::id()));
        let out = write_pages(&[image(1400, 2000), image(1000, 700)], &dir, Sizes::default()).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!((out[0]["width"].as_i64(), out[0]["thumb_width"].as_i64(), out[0]["thumb_height"].as_i64()), (Some(1400), Some(200), Some(286)));
        for f in ["p001.jpg", "t001.jpg", "p002.jpg", "t002.jpg"] {
            assert!(std::fs::read(dir.join(f)).unwrap().starts_with(&[0xff, 0xd8]), "{f}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
