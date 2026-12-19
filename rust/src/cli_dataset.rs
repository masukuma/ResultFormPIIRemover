//! `rfpii dataset`: training data for the local networks (NEURAL.md,
//! nn/README.md).

use anyhow::Result;
use clap::{Args, Subcommand};
use std::path::PathBuf;

use rfpii::dataset::{check, compare, degrade, ink, synth, teacher};

#[derive(Args)]
pub struct DatasetArgs {
    #[command(subcommand)]
    pub cmd: DatasetCmd,
}

#[derive(Subcommand)]
pub enum DatasetCmd {
    /// Synthetic forms with exact labels, drawn on the templates' references
    Synth(SynthArgs),
    /// The teacher's labels, from published manifests and their originals
    Build(BuildArgs),
    /// The pipeline's own ink masks (dark ink, rules, stamp ink) of any
    /// pages, for scoring a network against the rules (M3's rule stem)
    Ink(InkArgs),
    /// Degraded copies of a teacher dataset's pages (turned, photographed,
    /// folded, blurred, faint), the teacher's masks and boxes moved with
    /// them: stage D's gate (NEURAL.md §7)
    Degrade(DegradeArgs),
    /// The stamps the pipeline's own stamp finder places on each page of a
    /// dataset as stages D and E run it (rings; NEURAL.md §6.3, the owner's
    /// stamp rule): one JSON line a page
    Stamps {
        dataset: PathBuf,
        /// JSON lines to write (mode 0600): id, size, stamps [cx, cy, r]
        #[arg(long)]
        out: PathBuf,
        /// Only these page ids (one a line)
        #[arg(long)]
        ids: Option<PathBuf>,
        #[arg(long, default_value_t = workers())]
        workers: usize,
    },
    /// Check a dataset: hashes, schemas, boxes inside images, masks' sizes
    Check {
        dataset: PathBuf,
    },
    /// Count a dataset's pages, boxes, empty cells and held pages
    Stats {
        dataset: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// How close a dataset's boxes come to another's on the same pages (the
    /// teacher against synthetic truth)
    Compare {
        truth: PathBuf,
        other: PathBuf,
        /// IoU at or above which two boxes match
        #[arg(long, default_value_t = 0.5)]
        iou: f64,
        #[arg(long)]
        json: bool,
    },
}

fn workers() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

#[derive(Args)]
pub struct SynthArgs {
    /// Template directory (each template's reference.png is drawn on)
    #[arg(long, default_value = "templates")]
    templates: PathBuf,
    /// Dataset folder to write (new, or with --append an existing one)
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 100)]
    count: usize,
    /// First sample's seed; sample i has seed SEED + i
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Only these templates (comma-separated names)
    #[arg(long, value_delimiter = ',')]
    templates_only: Vec<String>,
    /// Pages made at most this many pixels on their long side (labels and
    /// masks scaled with them)
    #[arg(long)]
    max_side: Option<u32>,
    /// mixed (photos and scans, some turned), clean (light scans), photo,
    /// held (like the pages the pipeline holds: photos, half turned, most
    /// folded or blurred, the pen often faint)
    #[arg(long, default_value = "mixed")]
    profile: String,
    /// Share of samples that are negatives: results pages, unfilled forms,
    /// blank pages, pages that are not forms
    #[arg(long, default_value_t = 0.12)]
    negatives: f64,
    /// Also redact each page with the pipeline, cut some masks back on
    /// purpose, and label what each field still shows (for the local
    /// reviewer); pages the pipeline holds are left out
    #[arg(long)]
    redacted: bool,
    /// Add to an existing synthetic dataset
    #[arg(long)]
    append: bool,
    #[arg(long, default_value_t = workers())]
    workers: usize,
}

#[derive(Args)]
pub struct BuildArgs {
    /// Published manifests, or folders holding them (a run's --out)
    #[arg(required = true)]
    manifests: Vec<PathBuf>,
    /// Where the originals are (files, folders, zips): found by SHA-256
    #[arg(long)]
    originals: PathBuf,
    /// The templates the run used (their zones place the fields)
    #[arg(long, default_value = "templates")]
    templates: PathBuf,
    /// The run's review folder: the documents it held are added, unlabelled
    #[arg(long)]
    review: Option<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    /// Don't write the rules' ink masks
    #[arg(long)]
    no_masks: bool,
    #[arg(long)]
    append: bool,
    #[arg(long, default_value_t = workers())]
    workers: usize,
}

#[derive(Args)]
pub struct DegradeArgs {
    /// A teacher dataset (`dataset build`)
    #[arg(long)]
    from: PathBuf,
    /// The pages to copy: one page id a line
    #[arg(long)]
    ids: PathBuf,
    /// Folder to write (new or empty)
    #[arg(long)]
    out: PathBuf,
    /// Page i's look has seed SEED + i
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// The teacher's manifests (files, or folders searched): the blocks each
    /// page's manifest says were blacked become the copy's mask bit 8. A
    /// teacher dataset's masks are the rules' ink only, so a copy of one
    /// needs them; without, bit 8 is taken from the dataset's masks (a
    /// synthetic redacted set)
    #[arg(long)]
    manifests: Vec<PathBuf>,
    #[arg(long, default_value_t = workers())]
    workers: usize,
}

#[derive(Args)]
pub struct InkArgs {
    /// Ink set folder to write (new, or with --append an existing one)
    #[arg(long)]
    out: PathBuf,
    /// Pages are made at most this many px on the long side
    #[arg(long, default_value_t = 1280)]
    max_side: i32,
    /// JSON lines, one page each: {"source", "page", "key", "group"}
    #[arg(long)]
    list: Option<PathBuf>,
    /// Files, folders or zips: every page of each (or the first --pages)
    sources: Vec<String>,
    #[arg(long)]
    pages: Option<usize>,
    /// Group recorded for the pages of `sources`
    #[arg(long, default_value = "")]
    group: String,
    /// The pages hold personal data (real forms): recorded in inkset.json
    #[arg(long)]
    personal_data: bool,
    #[arg(long)]
    append: bool,
    #[arg(long, default_value_t = workers())]
    workers: usize,
}

pub fn run(a: DatasetArgs) -> Result<i32> {
    match a.cmd {
        DatasetCmd::Synth(s) => {
            let opts = synth::Options {
                seed: s.seed,
                count: s.count,
                only: s.templates_only,
                max_side: s.max_side,
                profile: synth::Profile::parse(&s.profile)?,
                negatives: s.negatives.clamp(0.0, 1.0),
                redacted: s.redacted,
                workers: s.workers,
            };
            if opts.redacted && !rfpii::ocr::available() {
                eprintln!("warning: OCR is not available: pages of templates with free-text areas (Form 34A) will be held by the pipeline and left out");
            }
            let meta = synth::run(&s.templates, &s.out, opts, s.append)?;
            let r = &meta["this_run"];
            println!("{}: {} pages written ({} held by the pipeline), {} in the dataset; {}s, {} pages/s", s.out.display(), r["pages"], r["held"], meta["pages"], r["seconds"], r["pages_per_second"]);
            Ok(0)
        }
        DatasetCmd::Build(b) => {
            let meta = teacher::run(&teacher::BuildOptions {
                manifests: b.manifests,
                originals: b.originals,
                templates: Some(b.templates),
                review: b.review,
                out: b.out.clone(),
                append: b.append,
                workers: b.workers,
                masks: !b.no_masks,
            })?;
            let r = &meta["this_run"];
            println!("{}: {} pages written, {} failed, {} in the dataset; {}s, {} pages/s", b.out.display(), r["pages"], r["failed"], meta["pages"], r["seconds"], r["pages_per_second"]);
            for f in meta["parameters"]["failed"].as_array().into_iter().flatten() {
                eprintln!("FAILED  {}", f.as_str().unwrap_or(""));
            }
            if meta["parameters"]["sources_missing"].as_u64().unwrap_or(0) > 0 {
                eprintln!("warning: {} source(s) not found under --originals", meta["parameters"]["sources_missing"]);
            }
            Ok(if r["failed"].as_u64().unwrap_or(0) > 0 { 2 } else { 0 })
        }
        DatasetCmd::Degrade(d) => {
            let ids: Vec<String> = std::fs::read_to_string(&d.ids)?.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
            let meta = degrade::run(&degrade::DegradeOptions { from: d.from, ids, out: d.out.clone(), seed: d.seed, manifests: d.manifests, workers: d.workers })?;
            println!("{}: {} pages written, {} failed", d.out.display(), meta["pages"], meta["failed"]);
            Ok(if meta["failed"].as_u64().unwrap_or(0) > 0 { 2 } else { 0 })
        }
        DatasetCmd::Ink(i) => {
            let mut jobs = match &i.list {
                Some(l) => ink::read_list(l)?,
                None => Vec::new(),
            };
            jobs.extend(ink::jobs_for(&i.sources, i.pages, &i.group)?);
            if jobs.is_empty() {
                anyhow::bail!("no pages: give sources or --list");
            }
            let o = ink::InkOptions {
                out: i.out.clone(),
                max_side: i.max_side,
                append: i.append,
                personal_data: i.personal_data,
                workers: i.workers,
            };
            let (meta, failed) = ink::run(&jobs, &o)?;
            println!("{}: {} pages written, {} failed, {} in the set; {}s", i.out.display(), meta["this_run"]["pages"], failed.len(), meta["pages"], meta["this_run"]["seconds"]);
            for f in &failed {
                eprintln!("FAILED  {}", f);
            }
            Ok(if failed.is_empty() { 0 } else { 2 })
        }
        DatasetCmd::Stamps { dataset, out, ids, workers } => {
            let n = stamps_of(&dataset, &out, ids.as_deref(), workers)?;
            println!("{}: the stamp finder's rings on {} page(s)", out.display(), n);
            Ok(0)
        }
        DatasetCmd::Check { dataset } => {
            let (problems, n) = check::check(&dataset)?;
            for p in &problems {
                println!("FAIL  {}", p);
            }
            if problems.is_empty() {
                println!("OK  {}: {} pages, every file, schema, box, slot and mask checked", dataset.display(), n);
                Ok(0)
            } else {
                println!("{} problem(s) in {}", problems.len(), dataset.display());
                Ok(1)
            }
        }
        DatasetCmd::Stats { dataset, json } => {
            let s = check::stats(&dataset)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&s)?);
            } else {
                print!("{}", check::summary(&s));
            }
            Ok(0)
        }
        DatasetCmd::Compare { truth, other, iou, json } => {
            let r = compare::compare(&truth, &other, iou)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                print!("{}", compare::summary(&r));
            }
            Ok(0)
        }
    }
}

/// `dataset stamps`: the stage's stamp finder (`held::stage_stamps`) on each
/// page of a dataset, a JSON line a page, in index order.
fn stamps_of(dataset: &std::path::Path, out: &std::path::Path, ids: Option<&std::path::Path>, workers: usize) -> anyhow::Result<usize> {
    use opencv::prelude::*;
    use rayon::prelude::*;
    use std::io::Write;
    let only: Option<std::collections::HashSet<String>> = match ids {
        Some(p) => Some(std::fs::read_to_string(p)?.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()),
        None => None,
    };
    let index: Vec<serde_json::Value> = rfpii::dataset::read_index(dataset)?
        .into_iter()
        .filter(|e| only.as_ref().is_none_or(|o| e["id"].as_str().is_some_and(|id| o.contains(id))))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers.max(1)).build()?;
    let lines: Vec<anyhow::Result<String>> = pool.install(|| {
        index
            .par_iter()
            .map(|e| {
                let id = e["id"].as_str().unwrap_or("");
                let rel = e["image"].as_str().ok_or_else(|| anyhow::anyhow!("{id}: no image"))?;
                let img = rfpii::io::decode_bytes(&std::fs::read(dataset.join(rel))?)?;
                let st = rfpii::held::stage_stamps(&img)?;
                let v: Vec<[f64; 3]> = st.iter().map(|s| [rfpii::pyjson::round_n(s.cx, 1), rfpii::pyjson::round_n(s.cy, 1), rfpii::pyjson::round_n(s.r, 1)]).collect();
                Ok(serde_json::json!({"id": id, "size": [img.cols(), img.rows()], "stamps": v}).to_string())
            })
            .collect()
    });
    let mut f = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(out)?
    };
    let mut n = 0;
    for l in lines {
        writeln!(f, "{}", l?)?;
        n += 1;
    }
    Ok(n)
}
