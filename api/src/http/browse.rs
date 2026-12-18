//! The library browsed as a commission's result-forms portal is: choose an
//! election, then Kenya, a county, a constituency, a county assembly ward
//! and a polling centre, where each station's form of each position has a
//! row (Reported, with View and Download, or Pending). Every level says
//! "Reported X of Y" (with the election's register; else how many forms it
//! has), can be narrowed by position, form series and election date, and
//! downloads as one zip of the redacted PDFs. The same as JSON at
//! `/v1/library/areas`; the operator loads elections and registers through
//! `/v1/admin/library/elections`.
//!
//! The pages are cached by the server until the library changes (a number
//! the database keeps: areas::generation), and sent with an ETag.

use axum::body::{Body, Bytes};
use axum::extract::rejection::QueryRejection;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Redirect, Response};
use rusqlite::Connection;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use super::library::{ASSETS, SEARCH, esc, html, layout, plural, secure, size, thousands, top_bar, when};
use super::{ApiQuery, HtmlPage, db};
use crate::areas::{self, AreaView, Count, Election, Filter, FormRow};
use crate::problem::{ApiError, ApiResult};
use crate::server::AppState;

/// Rows of a table on one page.
const PER_PAGE: usize = 50;
/// The last page a table goes to.
const MAX_PAGE: i64 = 2000;
/// "Download all" zips made at once (each streams from its own thread).
const ZIP_STREAMS: usize = 4;
static ZIPS: LazyLock<Arc<tokio::sync::Semaphore>> = LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(ZIP_STREAMS)));
/// The largest body of an election or a register.
pub const LOAD_LIMIT: usize = 64 * 1024 * 1024;

// ---------------------------------------------------------------- paths and filters

/// The page of an election's area ("/library/elections/ge-2022/001/001").
pub fn area_path(election: &str, code: &str) -> String {
    let mut p = format!("/library/elections/{election}");
    for s in areas::segments(code) {
        p.push('/');
        p.push_str(s);
    }
    p
}

/// What a browse page was asked for.
#[derive(Clone, Debug, PartialEq)]
struct View {
    filter: Filter,
    page: i64,
}

impl Default for View {
    fn default() -> Self {
        View { filter: Filter::default(), page: 1 }
    }
}

impl View {
    /// Read leniently: a value that can't be what it names, or that the
    /// election doesn't have, is ignored.
    fn parse(pairs: &[(String, String)], e: &Election) -> View {
        let get = |k: &str| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.trim().to_string()).filter(|v| !v.is_empty());
        let position = get("position").and_then(|p| areas::position(&p)).filter(|p| !e.listed() || e.positions().contains(p)).map(|p| p.code);
        let series = get("series").and_then(|s| areas::series(&s)).unwrap_or('A');
        let date = get("date").filter(|d| e.dates().contains(d));
        let page = get("page").and_then(|p| p.parse::<i64>().ok()).unwrap_or(1).clamp(1, MAX_PAGE);
        View { filter: Filter { position, series, date }, page }
    }

    /// The query string of this view with `change` made, for an `href`
    /// ("" when it is the default).
    fn query(&self, change: impl FnOnce(&mut View)) -> String {
        let mut v = self.clone();
        v.page = 1;
        change(&mut v);
        let mut parts = Vec::new();
        if let Some(p) = v.filter.position {
            parts.push(format!("position={}", p.to_lowercase()));
        }
        if v.filter.series != 'A' {
            parts.push(format!("series={}", v.filter.series));
        }
        if let Some(d) = &v.filter.date {
            parts.push(format!("date={d}"));
        }
        if v.page > 1 {
            parts.push(format!("page={}", v.page));
        }
        if parts.is_empty() { String::new() } else { format!("?{}", parts.join("&amp;")) }
    }
}

/// "9 Aug 2022".
fn date_words(d: &str) -> String {
    when(d).unwrap_or_else(|| d.to_string())
}

/// A position's short name ("MNA").
fn short(code: &str) -> &'static str {
    areas::position(code).map(|p| p.short).unwrap_or("Form")
}

/// The name of the areas of a level, in the plural ("Constituencies").
fn level_plural(len: usize) -> &'static str {
    match len {
        3 => "Counties",
        6 => "Constituencies",
        10 => "County Assembly Wards",
        13 => "Polling Centres",
        _ => "Polling Stations",
    }
}

/// "906 of 912 (99.34%)", or "12 forms" without a register.
fn count_words(c: &Count) -> String {
    match (c.expected, c.basis_points()) {
        (Some(e), Some(bp)) => format!("{} of {} ({})", thousands(c.reported), thousands(e), percent(bp)),
        (Some(e), None) => format!("{} of {}", thousands(c.reported), thousands(e)),
        (None, _) => plural(c.reported, "form", "forms"),
    }
}

/// 8514 basis points as "85.14%" (and 10000 as "100%").
fn percent(bp: i64) -> String {
    if bp % 100 == 0 { format!("{}%", bp / 100) } else { format!("{}.{:02}%", bp / 100, bp % 100) }
}

/// A count's bar.
fn bar(c: &Count) -> String {
    match c.expected.filter(|e| *e > 0) {
        Some(e) => format!("<progress max=\"{e}\" value=\"{}\">{}</progress>", c.reported.min(e), c.basis_points().map(percent).unwrap_or_default()),
        None => String::new(),
    }
}

// ---------------------------------------------------------------- the cache

/// A page as built, kept until the library changes.
struct Page {
    status: StatusCode,
    body: String,
    json: bool,
    etag: String,
    /// the generation it was built at, and the withdrawals
    generation: i64,
    withdrawn: i64,
    /// when it was built, and whether it counts so many forms that it may
    /// be shown for a while after forms are added (MAX_STALE)
    built: Instant,
    heavy: bool,
}

impl Page {
    /// Whether the page may still be shown: nothing changed, or only forms
    /// were added, a short while ago, to a page that counts many.
    fn shown_at(&self, generation: i64, withdrawn: i64) -> bool {
        self.withdrawn == withdrawn && (self.generation == generation || (self.heavy && self.built.elapsed() < MAX_STALE))
    }
}

/// What a page's builder made: its status, body, whether it is JSON, and
/// whether it counts more than HEAVY forms.
struct Built {
    status: StatusCode,
    body: String,
    json: bool,
    heavy: bool,
}

impl Built {
    fn html(status: StatusCode, body: String) -> Built {
        Built { status, body, json: false, heavy: false }
    }
}

/// Pages by server and URL.
static CACHE: LazyLock<Mutex<HashMap<String, Arc<Page>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
/// Pages kept at most (the cache is emptied when it is full).
const CACHE_PAGES: usize = 2000;
/// A page that counts more forms than this (Kenya's, a large county's in a
/// general election) is shown for up to MAX_STALE after forms are added,
/// rather than counted again for each request while results come in.
const HEAVY: i64 = 20_000;
const MAX_STALE: Duration = Duration::from_secs(10);

/// What a page depends on besides the library: the build and the operator's settings.
fn branding(s: &AppState) -> String {
    let c = &s.cfg;
    format!("{}|{}|{}|{:?}|{:?}|{:?}|{}", *ASSETS, c.library_title, c.library_org_name, c.library_links, c.library_accent, c.library_logo, c.library_pages)
}

/// Serve a page `build` makes from the database, from the cache while the
/// library hasn't changed, with an ETag (and 304 to a client that has it).
async fn serve<F>(s: &AppState, headers: &HeaderMap, key: String, build: F) -> ApiResult<Response>
where
    F: FnOnce(&AppState, &Connection) -> anyhow::Result<Built> + Send + 'static,
{
    let st = s.clone();
    let key = format!("{}|{key}", s.cfg.data_dir.display());
    let page: Arc<Page> = db(s, move |c| {
        let (generation, withdrawn) = (areas::generation(c)?, areas::withdrawn(c)?);
        if let Some(p) = CACHE.lock().ok().and_then(|m| m.get(&key).cloned())
            && p.shown_at(generation, withdrawn)
        {
            return Ok(p);
        }
        let b = build(&st, c)?;
        let etag = format!("W/\"{}-{}\"", generation, &crate::ids::sha256_hex(format!("{key}|{}", branding(&st)).as_bytes())[..16]);
        let page = Arc::new(Page { status: b.status, body: b.body, json: b.json, etag, generation, withdrawn, built: Instant::now(), heavy: b.heavy });
        if page.status == StatusCode::OK
            && let Ok(mut m) = CACHE.lock()
        {
            if m.len() >= CACHE_PAGES {
                m.clear();
            }
            m.insert(key, page.clone());
        }
        Ok(page)
    })
    .await?;
    Ok(respond(&page, headers))
}

fn respond(p: &Page, headers: &HeaderMap) -> Response {
    let ok = p.status == StatusCode::OK;
    let fresh = ok && headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()).is_some_and(|v| v.split(',').any(|t| t.trim() == p.etag));
    let mut r = if fresh {
        let mut r = StatusCode::NOT_MODIFIED.into_response();
        secure(r.headers_mut());
        r
    } else if p.json {
        let mut r = (p.status, p.body.clone()).into_response();
        r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        r
    } else {
        html(p.status, p.body.clone())
    };
    if ok {
        let h = r.headers_mut();
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("public, max-age=60"));
        if let Ok(v) = HeaderValue::from_str(&p.etag) {
            h.insert(header::ETAG, v);
        }
    }
    r
}

// ---------------------------------------------------------------- the pages' parts

/// The election picker: every election, the one shown marked.
fn picker(all: &[Election], e: &Election) -> String {
    let mut o = format!("<details class=\"picker\"><summary><span class=\"picker-label\">Election</span><b>{}</b></summary><ul>", esc(&e.name));
    for x in all {
        let what = match x.kind.as_str() {
            "general" => "General election",
            "by-election" => "By-elections",
            _ => "Forms no election claims",
        };
        let dates = x.dates().iter().map(|d| date_words(d)).collect::<Vec<_>>().join(", ");
        let _ = write!(
            o,
            "<li><a href=\"/library/elections/{id}\"{cur}>{name}<small>{what}{sep}{dates}</small></a></li>",
            id = esc(&x.id),
            cur = if x.id == e.id { " aria-current=\"true\"" } else { "" },
            name = esc(&x.name),
            sep = if dates.is_empty() { "" } else { " · " },
            dates = esc(&dates),
        );
    }
    o.push_str("<li class=\"all\"><a href=\"/library/elections\">All elections</a></li></ul></details>");
    o
}

/// The breadcrumb: Kenya, then each area above, then this one.
fn crumbs(e: &Election, v: &AreaView, view: &View) -> String {
    let q = view.query(|_| {});
    let mut o = String::from("<nav aria-label=\"Areas\"><ol class=\"crumbs\">");
    let last = v.crumbs.len().saturating_sub(1);
    for (i, (code, name)) in v.crumbs.iter().enumerate() {
        let label = if code.is_empty() { "Kenya" } else { name.as_str() };
        if i == last {
            let _ = write!(o, "<li aria-current=\"page\">{}</li>", esc(label));
        } else {
            let _ = write!(o, "<li><a href=\"{}{q}\">{}</a></li>", esc(&area_path(&e.id, code)), esc(label));
        }
    }
    o.push_str("</ol></nav>");
    o
}

/// The filters: position, form series, election date.
fn filters(e: &Election, v: &AreaView, view: &View) -> String {
    let action = area_path(&e.id, &v.code);
    let f = &view.filter;
    let opt = |value: &str, label: &str, on: bool| format!("<option value=\"{}\"{}>{}</option>", esc(value), if on { " selected" } else { "" }, esc(label));
    let positions: Vec<&areas::Position> = if e.listed() { e.positions() } else { areas::POSITIONS.iter().collect() };
    let mut o = format!("<form class=\"filters\" method=\"get\" action=\"{}\" aria-label=\"Narrow the forms\">", esc(&action));
    o.push_str("<label><span>Position</span><select name=\"position\" data-default=\"\">");
    o.push_str(&opt("", "All positions", f.position.is_none()));
    for p in positions {
        o.push_str(&opt(&p.code.to_lowercase(), p.short, f.position == Some(p.code)));
    }
    o.push_str("</select></label><label class=\"wide\"><span>Form</span><select name=\"series\" data-default=\"A\">");
    for (s, what) in areas::SERIES {
        o.push_str(&opt(&s.to_string(), &format!("Form {s} — {}", what.to_lowercase()), f.series == s));
    }
    o.push_str("</select></label>");
    let dates = e.dates();
    if dates.len() > 1 {
        o.push_str("<label><span>Election date</span><select name=\"date\" data-default=\"\">");
        o.push_str(&opt("", "All dates", f.date.is_none()));
        for d in dates.iter().rev() {
            o.push_str(&opt(d, &date_words(d), f.date.as_deref() == Some(d)));
        }
        o.push_str("</select></label>");
    }
    o.push_str("<button type=\"submit\">Apply</button>");
    if *f != Filter::default() {
        let _ = write!(o, "<a class=\"reset\" href=\"{}\">Clear</a>", esc(&action));
    }
    o.push_str("</form>");
    o
}

/// "Showing 1–50 of 84" and the page links.
fn pager(path: &str, view: &View, total: usize) -> (String, String) {
    let pages = total.div_ceil(PER_PAGE).max(1) as i64;
    let page = view.page.min(pages);
    let from = ((page - 1) as usize) * PER_PAGE;
    let to = (from + PER_PAGE).min(total);
    let showing = if total == 0 {
        String::new()
    } else {
        format!("<p class=\"showing\">Showing {}–{} of {}</p>", thousands(from as i64 + 1), thousands(to as i64), thousands(total as i64))
    };
    if pages <= 1 {
        return (showing, String::new());
    }
    let link = |n: i64| format!("{}{}", esc(path), view.query(|x| x.page = n));
    let mut o = String::from("<nav class=\"pager\" aria-label=\"Pages\">");
    if page > 1 {
        let _ = write!(o, "<a href=\"{}\" rel=\"prev\">‹ Previous</a>", link(page - 1));
    }
    let first = (page - 4).max(1);
    for n in first..=(first + 9).min(pages) {
        if n == page {
            let _ = write!(o, "<span class=\"cur\" aria-current=\"page\">{n}</span>");
        } else {
            let _ = write!(o, "<a href=\"{}\">{n}</a>", link(n));
        }
    }
    if page < pages {
        let _ = write!(o, "<a href=\"{}\" rel=\"next\">Next ›</a>", link(page + 1));
    }
    o.push_str("</nav>");
    (showing, o)
}

/// The rows of a page of a table.
fn page_of<'a, T>(rows: &'a [T], view: &View) -> &'a [T] {
    let pages = rows.len().div_ceil(PER_PAGE).max(1) as i64;
    let from = ((view.page.min(pages) - 1) as usize) * PER_PAGE;
    &rows[from.min(rows.len())..(from + PER_PAGE).min(rows.len())]
}

/// The table of the areas below.
fn children_table(e: &Election, v: &AreaView, view: &View) -> String {
    let Some(len) = v.child_len else { return String::new() };
    let rows = page_of(&v.children, view);
    let q = view.query(|_| {});
    let mut o = format!(
        "<table class=\"areas\"><thead><tr><th scope=\"col\">{}</th><th scope=\"col\" class=\"num\">Reported</th><th scope=\"col\" class=\"share\"><span class=\"sr-only\">Share reported</span></th></tr></thead><tbody>",
        esc(areas::level_label(len))
    );
    for c in rows {
        let seg = areas::segments(&c.code).last().copied().unwrap_or("");
        let other = if c.count.other > 0 && v.register {
            format!(" <span class=\"other\" title=\"Forms the register doesn't expect: second copies, or stations it doesn't list\">+{}</span>", thousands(c.count.other))
        } else {
            String::new()
        };
        let _ = write!(
            o,
            "<tr><th scope=\"row\"><a href=\"{href}{q}\">{name}</a> <span class=\"code\">{seg}</span></th><td class=\"num\">{n}{other}</td><td class=\"share\">{bar}</td></tr>",
            href = esc(&area_path(&e.id, &c.code)),
            name = esc(&c.name),
            seg = esc(seg),
            n = esc(&count_words(&c.count)),
            bar = bar(&c.count),
        );
    }
    o.push_str("</tbody></table>");
    o
}

/// The portal's table of forms: one row per station (or area) and
/// position, Reported (with View and Download) or Pending.
fn forms_table(rows: &[FormRow], place_label: &str, register: bool) -> String {
    let mut o = format!(
        "<table class=\"forms\"><thead><tr><th scope=\"col\">Election/Date – Position</th><th scope=\"col\">{}</th><th scope=\"col\">Status</th><th scope=\"col\">View</th><th scope=\"col\">Download</th></tr></thead><tbody>",
        esc(place_label)
    );
    let mut anchored = std::collections::BTreeSet::new();
    for r in rows {
        let id = if r.area_code.len() == 15 && anchored.insert(r.area_code.clone()) { format!(" id=\"s{}\"", &r.area_code[13..]) } else { String::new() };
        let what = format!("{} – {}", r.date.as_deref().map(date_words).unwrap_or_else(|| "Undated".into()), r.position.map(short).unwrap_or("Form"));
        let note = match (&r.doc, r.expected, register) {
            (Some(_), false, true) => " <span class=\"note\">not expected by the register, or a second copy</span>",
            _ => "",
        };
        // a station by its whole code (its name has its stream); an area by its own
        let seg = if r.area_code.len() == 15 { r.area_code.as_str() } else { areas::segments(&r.area_code).last().copied().unwrap_or("") };
        let place = format!("{} <span class=\"code\">{}</span>{note}", esc(&r.name), esc(seg));
        match &r.doc {
            Some(d) => {
                let _ = write!(
                    o,
                    "<tr{id}><td data-label=\"Election/Date – Position\">{what}</td><td data-label=\"{pl}\">{place}</td><td data-label=\"Status\"><span class=\"status ok\">Reported</span></td>\
                     <td data-label=\"View\"><a href=\"/library/{did}\">View<span class=\"sr-only\"> {title}</span></a></td>\
                     <td data-label=\"Download\"><a href=\"/library/{did}/download\" title=\"The PDF with its personal data removed\">PDF<span class=\"size\"> · {bytes}</span><span class=\"sr-only\"> of {title}</span></a></td></tr>",
                    what = esc(&what),
                    pl = esc(place_label),
                    did = esc(&d.id),
                    title = esc(&d.title),
                    bytes = size(d.pdf_bytes),
                );
            }
            None => {
                let _ = write!(
                    o,
                    "<tr{id} class=\"pending\"><td data-label=\"Election/Date – Position\">{what}</td><td data-label=\"{pl}\">{place}</td><td data-label=\"Status\"><span class=\"status pending\">Pending</span></td>\
                     <td data-label=\"View\" class=\"none\">—</td><td data-label=\"Download\" class=\"none\">—</td></tr>",
                    what = esc(&what),
                    pl = esc(place_label),
                );
            }
        }
    }
    o.push_str("</tbody></table>");
    o
}

/// The box of what is reported, by position, and the download.
fn side(s: &AppState, e: &Election, v: &AreaView, view: &View, docs: i64, contest_names: &HashMap<String, String>) -> String {
    let f = &view.filter;
    let mut o = String::from("<aside class=\"browse-side\">");
    let what = match f.position {
        Some(p) => format!("Form {}{} · {}", areas::position(p).map(|p| p.form).unwrap_or(0), f.series, short(p)),
        None => format!("Form {}", f.series),
    };
    let _ = write!(o, "<section class=\"report\"><h2>Reported · {}</h2>", esc(&what));
    match v.total.expected {
        Some(exp) => {
            let _ = write!(
                o,
                "<p class=\"big\"><b>{}</b> of {}</p>{}<p class=\"pct\">{}</p>",
                thousands(v.total.reported),
                thousands(exp),
                bar(&v.total),
                v.total.basis_points().map(percent).unwrap_or_else(|| "—".into())
            );
            if exp > v.total.reported {
                let _ = write!(o, "<p class=\"small\">{} pending.</p>", plural(exp - v.total.reported, "form", "forms"));
            }
            if v.total.other > 0 {
                let _ =
                    write!(o, "<p class=\"small\">And {} the register doesn't expect (second copies, or stations it doesn't list).</p>", plural(v.total.other, "form", "forms"));
            }
        }
        None => {
            let _ = write!(o, "<p class=\"big\"><b>{}</b></p>", plural(v.total.reported, "form", "forms"));
            if e.listed() {
                o.push_str("<p class=\"small\">No register of polling stations is loaded for this election, so the forms still to come are not counted.</p>");
            } else {
                o.push_str("<p class=\"small\">Forms that no loaded election claims, by the year they are from.</p>");
            }
        }
    }
    o.push_str("</section>");
    // by position
    if f.position.is_none() && v.by_position.len() > 1 {
        o.push_str("<section><h2>By position</h2><table class=\"mini\"><tbody>");
        for (p, c) in &v.by_position {
            let q = view.query(|x| x.filter.position = Some(p));
            let _ = write!(
                o,
                "<tr><th scope=\"row\"><a href=\"{}{q}\">{}</a></th><td class=\"num\">{}</td></tr>",
                esc(&area_path(&e.id, &v.code)),
                esc(short(p)),
                esc(&match c.expected {
                    Some(x) => format!("{} of {}", thousands(c.reported), thousands(x)),
                    None => thousands(c.reported),
                })
            );
        }
        o.push_str("</tbody></table></section>");
    }
    // the download
    let cap = s.cfg.library_zip_max_forms as i64;
    o.push_str("<section><h2>Download all</h2>");
    if docs == 0 {
        o.push_str("<p class=\"small\">Nothing to download here yet.</p>");
    } else if docs > cap {
        let _ = write!(o, "<p class=\"small\">{} are here; one download holds at most {}. Choose a position, or an area below.</p>", plural(docs, "form", "forms"), thousands(cap));
    } else {
        let zip = format!("{}/forms.zip{}", area_path(&e.id, &v.code).trim_end_matches('/'), view.query(|x| x.page = 1));
        let zip = if v.code.is_empty() { format!("/library/elections/{}/forms.zip{}", e.id, view.query(|x| x.page = 1)) } else { zip };
        let _ = write!(
            o,
            "<a class=\"button\" href=\"{}\" download>Download {} <small>zip · personal data removed</small></a>\
             <p class=\"small\">Each file is the form's PDF with its personal data removed, named as the commission names its forms (F34A-…).</p>",
            esc(&zip),
            plural(docs, "PDF", "PDFs")
        );
    }
    o.push_str("</section>");
    // a by-election's contests, from Kenya's page
    if v.code.is_empty() && e.kind == "by-election" {
        o.push_str("<section><h2>Contests</h2><ul class=\"contests\">");
        let mut items: Vec<(String, &'static str, String)> = Vec::new();
        for c in &e.contests {
            for a in &c.areas {
                items.push((a.clone(), c.position, c.date.clone()));
            }
        }
        items.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
        for (a, p, d) in items.iter().take(200) {
            let name = contest_names.get(a).cloned().unwrap_or_else(|| areas::code_name(a));
            let q = view.query(|x| x.filter.position = Some(p));
            let _ = write!(o, "<li><a href=\"{}{q}\"><b>{}</b> {}</a><span>{}</span></li>", esc(&area_path(&e.id, a)), esc(short(p)), esc(&name), esc(&date_words(d)));
        }
        o.push_str("</ul></section>");
    }
    o.push_str("</aside>");
    o
}

/// An area's page.
fn area_html(s: &AppState, c: &Connection, all: &[Election], e: &Election, code: &str, view: &View, canonical: Option<&str>) -> anyhow::Result<Built> {
    let mut v = areas::area_view(c, e, code, &view.filter)?;
    if v.total.is_empty()
        && v.children.is_empty()
        && v.forms.is_empty()
        && !code.is_empty()
        && v.stations.is_none()
        && areas::doc_count(c, &e.id, code, &Filter { series: 'A', ..Default::default() })? == 0
    {
        let any = areas::series_counts(c, &e.id, code)?.iter().any(|(_, n)| *n > 0);
        if !any && v.register {
            return Ok(Built::html(StatusCode::NOT_FOUND, not_found_html(s, "This area is not in the election's register", "Its code may be mistyped.")));
        }
    }
    let contest_names = if code.is_empty() && e.kind == "by-election" {
        let codes: Vec<String> = e.contests.iter().flat_map(|c| c.areas.clone()).collect();
        let refs: Vec<&str> = codes.iter().map(String::as_str).collect();
        areas::names(c, &e.id, &refs)?
    } else {
        HashMap::new()
    };
    let docs = areas::doc_count(c, &e.id, code, &view.filter)?;
    let path = area_path(&e.id, code);
    let level = code.len();

    // the head: what and where
    let mut facts: Vec<String> = Vec::new();
    if let Some(l) = v.child_len {
        let n = v.children.len() as i64;
        if n > 0 {
            facts.push(format!("{} {}", thousands(n), level_plural(l).to_lowercase()).replace("1 counties", "1 county"));
        }
    }
    // a by-election's stations are those of its contests
    let stations = match v.stations {
        Some(_) if level == 0 && e.kind == "by-election" => {
            Some(c.query_row("SELECT COUNT(DISTINCT area_code) FROM library_slots WHERE election_id = ?1 AND series = 'A'", [&e.id], |r| r.get::<_, i64>(0))?)
        }
        n => n,
    };
    if let Some(n) = stations {
        facts.push(plural(n, "polling station", "polling stations"));
    }
    let dates = e.dates();
    if !dates.is_empty() && level == 0 {
        facts.push(dates.iter().map(|d| date_words(d)).collect::<Vec<_>>().join(", "));
    }
    let kicker = if level == 0 { e.name.clone() } else { format!("{} {}", areas::level_label(level), areas::dashed(code)) };
    let title = if level == 0 { "Kenya".to_string() } else { v.name.clone() };
    let head_html = format!(
        "<div class=\"area-head\"><div class=\"area-title\"><p class=\"kicker\">{}</p><h1>{}</h1><p class=\"facts\">{}</p></div>{}</div>",
        esc(&kicker),
        esc(&title),
        esc(&facts.join(" · ")),
        picker(all, e)
    );

    // the tables
    let mut main = String::from("<main class=\"browse-main\" id=\"main\">");
    let series_label = |sr: char| areas::SERIES.iter().find(|(x, _)| *x == sr).map(|(_, w)| *w).unwrap_or("");
    if level == 13 {
        let rows = page_of(&v.forms, view);
        let (showing, pages) = pager(&path, view, v.forms.len());
        let _ = write!(main, "<div class=\"table-head\"><h2>Forms of this polling centre</h2>{showing}</div>");
        if v.forms.is_empty() {
            main.push_str(&empty(e, c, code, view, &path)?);
        } else {
            main.push_str(&forms_table(rows, "Polling station", v.register));
            main.push_str(&pages);
        }
    } else {
        if !v.forms.is_empty() {
            let _ = write!(main, "<div class=\"table-head\"><h2>Tallies of {}</h2><p class=\"showing\">{}</p></div>", esc(&title), esc(series_label(view.filter.series)));
            main.push_str(&forms_table(&v.forms, areas::level_label(level), v.register));
        }
        let shown: Vec<_> = v.children.iter().filter(|c| !c.count.is_empty()).cloned().collect();
        v.children = shown;
        if !v.children.is_empty() {
            let (showing, pages) = pager(&path, view, v.children.len());
            let _ = write!(main, "<div class=\"table-head\"><h2>{}</h2>{showing}</div>", esc(level_plural(v.child_len.unwrap_or(15))));
            main.push_str(&children_table(e, &v, view));
            main.push_str(&pages);
        } else if v.forms.is_empty() {
            main.push_str(&empty(e, c, code, view, &path)?);
        }
    }
    if v.unplaced > 0 {
        let _ = write!(
            main,
            "<p class=\"unplaced\">{} of this election {} no form number or polling-station code, so {} not placed above. <a href=\"{SEARCH}\">Search</a> finds {}.</p>",
            plural(v.unplaced, "form", "forms"),
            if v.unplaced == 1 { "has" } else { "have" },
            if v.unplaced == 1 { "it is" } else { "they are" },
            if v.unplaced == 1 { "it" } else { "them" }
        );
    }
    main.push_str("</main>");

    let content = format!(
        "{top}<div class=\"portal\">{crumbs}{head_html}{filters}<div class=\"browse-layout\">{main}{side}</div></div>",
        top = top_bar(s, "", false),
        crumbs = crumbs(e, &v, view),
        filters = filters(e, &v, view),
        side = side(s, e, &v, view, docs, &contest_names),
    );
    let mut head = format!(
        "<link rel=\"alternate\" type=\"application/json\" href=\"/v1/library/areas?election={}&amp;area={}\">\n<script src=\"/library/static/browse.js?v={}\" defer></script>\n",
        esc(&e.id),
        esc(code),
        *ASSETS
    );
    if let Some(c) = canonical {
        let _ = writeln!(head, "<link rel=\"canonical\" href=\"{}{}\">", esc(s.cfg.public_base_url.trim_end_matches('/')), esc(c));
    }
    let page_title = if level == 0 { format!("{} · {}", e.name, s.cfg.library_title) } else { format!("{} · {} · {}", v.name, e.name, s.cfg.library_title) };
    let heavy = v.total.reported + v.total.other + v.total.expected.unwrap_or(0) > HEAVY;
    Ok(Built { status: StatusCode::OK, body: layout(s, &page_title, &head, "browse-page", &content), json: false, heavy })
}

/// What a page says when it has nothing to show under its filter.
fn empty(e: &Election, c: &Connection, code: &str, view: &View, path: &str) -> anyhow::Result<String> {
    let f = &view.filter;
    let mut o = format!("<div class=\"empty\"><h2>No Form {} {} here yet</h2>", f.series, if f.position.is_some() || f.date.is_some() { "of this filter" } else { "is reported" });
    let others: Vec<(char, i64)> = areas::series_counts(c, &e.id, code)?.into_iter().filter(|(s, n)| *s != f.series && *n > 0).collect();
    if !others.is_empty() {
        o.push_str("<p>This area has ");
        let parts: Vec<String> = others
            .iter()
            .map(|(s, n)| {
                format!("<a href=\"{}{}\">{} of Form {s}</a>", esc(path), view.query(|x| x.filter = Filter { series: *s, ..Default::default() }), plural(*n, "form", "forms"))
            })
            .collect();
        o.push_str(&parts.join(" and "));
        o.push_str(".</p>");
    } else if *f != Filter::default() {
        let _ = write!(o, "<p><a href=\"{}\">Show every form of this area</a></p>", esc(path));
    }
    o.push_str("</div>");
    Ok(o)
}

/// A page that says something is not here.
fn not_found_html(s: &AppState, heading: &str, text: &str) -> String {
    let content = format!(
        "{top}<main class=\"message\"><h1>{}</h1><p>{}</p><p><a href=\"/library\">Browse the library</a> or <a href=\"{SEARCH}\">search it</a></p></main>",
        esc(heading),
        esc(text),
        top = top_bar(s, "", false),
    );
    layout(s, &format!("Not found · {}", s.cfg.library_title), "", "plain", &content)
}

fn not_found(s: &AppState, heading: &str, text: &str) -> Response {
    html(StatusCode::NOT_FOUND, not_found_html(s, heading, text))
}

/// The page of the elections.
fn elections_html(s: &AppState, all: &[Election]) -> String {
    let mut o = format!(
        "{}<div class=\"portal\"><div class=\"area-head\"><div class=\"area-title\"><p class=\"kicker\">{}</p><h1>Elections</h1></div></div>",
        top_bar(s, "", false),
        esc(&s.cfg.library_title)
    );
    if all.is_empty() {
        o.push_str("<div class=\"empty\"><h2>Nothing has been published yet</h2><p>Forms appear here when a job that asked to publish them ends.</p></div>");
    } else {
        o.push_str("<ul class=\"elections\">");
        for e in all {
            let what = match e.kind.as_str() {
                "general" => "General election",
                "by-election" => "By-elections",
                _ => "Forms no election claims",
            };
            let dates = e.dates().iter().map(|d| date_words(d)).collect::<Vec<_>>().join(", ");
            let positions = e.positions().iter().map(|p| p.short).collect::<Vec<_>>().join(", ");
            let register = if e.stations > 0 { format!("Register of {}", plural(e.stations, "polling station", "polling stations")) } else { String::new() };
            let facts: Vec<String> = [what.to_string(), dates, positions, register].into_iter().filter(|x| !x.is_empty()).collect();
            let _ = write!(
                o,
                "<li><a href=\"/library/elections/{}\"><b>{}</b>{}</a><p>{}</p></li>",
                esc(&e.id),
                esc(&e.name),
                if e.is_default { " <span class=\"tag\">Current</span>" } else { "" },
                esc(&facts.join(" · "))
            );
        }
        o.push_str("</ul>");
    }
    o.push_str("</div>");
    layout(s, &format!("Elections · {}", s.cfg.library_title), "", "browse-page", &o)
}

// ---------------------------------------------------------------- handlers

/// The query's pairs, leniently.
fn pairs(query: Result<Query<Vec<(String, String)>>, QueryRejection>) -> Vec<(String, String)> {
    query.map(|Query(q)| q).unwrap_or_default()
}

/// The key a page is cached under: its path and query.
fn key(uri: &Uri) -> String {
    uri.path_and_query().map(|p| p.as_str().to_string()).unwrap_or_else(|| uri.path().to_string())
}

/// `GET /library`: the current election's page, as the portal opens; an
/// old search link (`/library?q=...`) goes to the search.
pub async fn home(State(s): State<AppState>, headers: HeaderMap, uri: Uri, query: Result<Query<Vec<(String, String)>>, QueryRejection>) -> ApiResult<Response> {
    let q = pairs(query);
    if q.iter().any(|(k, _)| ["q", "form", "county", "year", "sort", "page"].contains(&k.as_str())) {
        let to = format!("{SEARCH}?{}", uri.query().unwrap_or(""));
        return Ok(Redirect::permanent(&to).into_response());
    }
    serve(&s, &headers, key(&uri), move |s, c| {
        let all = areas::elections(c)?;
        match areas::default_election(&all) {
            Some(e) => {
                let canonical = format!("/library/elections/{}", e.id);
                area_html(s, c, &all, e, "", &View::default(), Some(&canonical))
            }
            None => {
                let content = format!(
                    "{}<div class=\"portal\"><div class=\"empty\"><h1>{}</h1><h2>Nothing has been published yet</h2><p>Forms appear here when a job that asked to publish them ends.</p></div></div>",
                    top_bar(s, "", false),
                    esc(&s.cfg.library_title)
                );
                Ok(Built::html(StatusCode::OK, layout(s, &s.cfg.library_title, "", "browse-page", &content)))
            }
        }
    })
    .await
}

/// `GET /library/elections`: every election (`?election=ID` goes to it,
/// as the picker does without its script).
pub async fn elections_page(State(s): State<AppState>, headers: HeaderMap, uri: Uri, query: Result<Query<Vec<(String, String)>>, QueryRejection>) -> ApiResult<Response> {
    let q = pairs(query);
    if let Some((_, id)) = q.iter().find(|(k, _)| k == "election").filter(|(_, v)| areas::valid_id(v) || areas::year_id(v)) {
        return Ok(Redirect::to(&format!("/library/elections/{id}")).into_response());
    }
    serve(&s, &headers, key(&uri), move |s, c| Ok(Built::html(StatusCode::OK, elections_html(s, &areas::elections(c)?)))).await
}

/// `GET /library/elections/{election}`: Kenya's page of an election.
pub async fn election_page(
    State(s): State<AppState>,
    headers: HeaderMap,
    uri: Uri,
    Path(election): Path<String>,
    query: Result<Query<Vec<(String, String)>>, QueryRejection>,
) -> ApiResult<Response> {
    area_or_zip(s, headers, uri, election, String::new(), pairs(query)).await
}

/// `GET /library/elections/{election}/{*path}`: an area's page
/// (`001/001/0001/001`: county, constituency, ward, centre), a station's
/// (its centre's page, at its rows), or the area's forms as one zip
/// (`.../forms.zip`).
pub async fn area_page(
    State(s): State<AppState>,
    headers: HeaderMap,
    uri: Uri,
    Path((election, path)): Path<(String, String)>,
    query: Result<Query<Vec<(String, String)>>, QueryRejection>,
) -> ApiResult<Response> {
    area_or_zip(s, headers, uri, election, path, pairs(query)).await
}

async fn area_or_zip(s: AppState, headers: HeaderMap, uri: Uri, election: String, path: String, q: Vec<(String, String)>) -> ApiResult<Response> {
    let mut segs: Vec<&str> = path.split('/').filter(|x| !x.is_empty()).collect();
    let zip = segs.last() == Some(&"forms.zip");
    if zip {
        segs.pop();
    }
    let Some(code) = areas::code_of_segments(&segs) else {
        return Ok(not_found(&s, "There is no such area", "An area is named by its codes: county 001, constituency 001, ward 0001, centre 001."));
    };
    if !(areas::valid_id(&election) || areas::year_id(&election)) {
        return Ok(not_found(&s, "There is no such election", "It may have been renamed or removed."));
    }
    let id = election.clone();
    let Some(e) = db(&s, move |c| areas::find_election(c, &id)).await? else { return Ok(not_found(&s, "There is no such election", "It may have been renamed or removed.")) };
    let view = View::parse(&q, &e);
    if code.len() == 15 {
        // a station: its centre's page, at its rows
        let to = format!("{}{}#s{}", area_path(&e.id, &code[..13]), view.query(|_| {}).replace("&amp;", "&"), &code[13..]);
        return Ok(Redirect::to(&to).into_response());
    }
    if zip {
        return download_all(s, e, code, view).await;
    }
    serve(&s, &headers, key(&uri), move |s, c| {
        let all = areas::elections(c)?;
        area_html(s, c, &all, &e, &code, &view, None)
    })
    .await
}

// ---------------------------------------------------------------- download all

/// A writer into the response's pipe, from the thread the zip is made on.
struct Pipe {
    rt: tokio::runtime::Handle,
    w: tokio::io::DuplexStream,
}

impl std::io::Write for Pipe {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        use tokio::io::AsyncWriteExt;
        self.rt.block_on(self.w.write_all(buf))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A CSV field.
fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
}

/// The forms of an area under a filter, as one zip of their redacted PDFs
/// (stored, as PDFs don't compress), named as the commission names its
/// forms, with an index; streamed as it is made. At most
/// LIBRARY_ZIP_MAX_FORMS forms, and a few zips at once.
async fn download_all(s: AppState, e: Election, code: String, view: View) -> ApiResult<Response> {
    let cap = s.cfg.library_zip_max_forms;
    let Ok(permit) = ZIPS.clone().try_acquire_owned() else {
        let mut r = html(StatusCode::SERVICE_UNAVAILABLE, not_found_html(&s, "Downloads are busy", "Too many zips are being made just now. Try again in a minute."));
        r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("30"));
        return Ok(r);
    };
    let (eid, area, f) = (e.id.clone(), code.clone(), view.filter.clone());
    let docs = db(&s, move |c| areas::zip_docs(c, &eid, &area, &f, cap)).await?;
    if docs.is_empty() {
        return Ok(not_found(&s, "There are no forms to download here", "Nothing is reported in this area under this filter yet."));
    }
    if docs.len() > cap {
        let mut r = html(
            StatusCode::UNPROCESSABLE_ENTITY,
            not_found_html(&s, "Too many forms for one download", &format!("One download holds at most {cap} forms. Choose a position, a form series or a smaller area.")),
        );
        r.extensions_mut().insert(HtmlPage);
        return Ok(r);
    }
    // each counted as a download
    let ids: Vec<String> = docs.iter().map(|d| d.id.clone()).collect();
    db(&s, move |c| {
        for chunk in ids.chunks(500) {
            let marks = vec!["?"; chunk.len()].join(",");
            c.execute(&format!("UPDATE library_docs SET downloads = downloads + 1 WHERE id IN ({marks})"), rusqlite::params_from_iter(chunk))?;
        }
        Ok(())
    })
    .await?;
    let base = s.cfg.public_base_url.trim_end_matches('/').to_string();
    let data_dir = s.cfg.data_dir.clone();
    let (w, r) = tokio::io::duplex(256 * 1024);
    let rt = tokio::runtime::Handle::current();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let made = (|| -> anyhow::Result<()> {
            let mut z = zip::ZipWriter::new_stream(Pipe { rt, w });
            let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).large_file(false);
            let mut used: HashMap<String, usize> = HashMap::new();
            let mut index = String::from("file,document,title,form,position,area_code,pdf_sha256,reader\r\n");
            for d in &docs {
                let stem = d.form.as_deref().and_then(|f| areas::portal_name(f, &d.area_code)).unwrap_or_else(|| d.id.clone());
                let n = used.entry(stem.clone()).or_insert(0);
                *n += 1;
                let name = if *n == 1 { format!("{stem}.pdf") } else { format!("{stem}-{n}.pdf") };
                let Ok(bytes) = std::fs::read(crate::library::doc_dir(&data_dir, &d.id).join("redacted.pdf")) else { continue };
                z.start_file(name.as_str(), opts)?;
                std::io::Write::write_all(&mut z, &bytes)?;
                let _ = write!(
                    index,
                    "{},{},{},{},{},{},{},{}\r\n",
                    csv_field(&name),
                    d.id,
                    csv_field(&d.title),
                    csv_field(d.form.as_deref().unwrap_or("")),
                    d.position,
                    d.area_code,
                    d.pdf_sha256,
                    csv_field(&format!("{base}/library/{}", d.id))
                );
            }
            z.start_file("index.csv", opts.compression_method(zip::CompressionMethod::Deflated))?;
            std::io::Write::write_all(&mut z, index.as_bytes())?;
            z.finish()?;
            Ok(())
        })();
        if let Err(e) = made {
            tracing::info!(error = %format!("{e:#}"), "a library zip was not finished (the client may have gone)");
        }
    });
    let mut name = format!("{}-{}-form-{}", e.id, if code.is_empty() { "kenya".to_string() } else { areas::dashed(&code) }, view.filter.series.to_ascii_lowercase());
    if let Some(p) = view.filter.position {
        name.push_str(&format!("-{}", p.to_lowercase()));
    }
    if let Some(d) = &view.filter.date {
        name.push_str(&format!("-{d}"));
    }
    let mut res = Response::new(Body::from_stream(tokio_util::io::ReaderStream::new(r)));
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/zip"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(v) = HeaderValue::from_str(&format!("attachment; filename=\"{name}.zip\"")) {
        h.insert(header::CONTENT_DISPOSITION, v);
    }
    secure(h);
    Ok(res)
}

// ---------------------------------------------------------------- JSON

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct AreaQuery {
    pub election: Option<String>,
    pub area: Option<String>,
    pub position: Option<String>,
    pub series: Option<String>,
    pub date: Option<String>,
    pub limit: Option<i64>,
    pub offset: Option<i64>,
}

fn json_count(c: &Count) -> Value {
    c.to_value()
}

fn form_value(r: &FormRow) -> Value {
    json!({
        "area_code": r.area_code,
        "name": r.name,
        "position": r.position,
        "date": r.date,
        "status": if r.doc.is_some() { "reported" } else { "pending" },
        "expected": r.expected,
        "document": r.doc.as_ref().map(|d| json!({"id": d.id, "title": d.title, "form": d.form, "bytes": d.pdf_bytes,
            "links": {"reader": format!("/library/{}", d.id), "download": format!("/library/{}/download", d.id), "json": format!("/v1/library/{}", d.id)}})),
    })
}

/// `GET /v1/library/areas`: an area of an election with its counts, the
/// areas below it with theirs, and its forms (a centre's stations', or its
/// own tallies), Reported or Pending.
pub async fn areas_json(State(s): State<AppState>, headers: HeaderMap, uri: Uri, ApiQuery(q): ApiQuery<AreaQuery>) -> ApiResult<Response> {
    let limit = match q.limit {
        None => 100,
        Some(n) if (1..=1000).contains(&n) => n as usize,
        Some(_) => return Err(ApiError::bad_request("limit must be between 1 and 1000")),
    };
    let offset = match q.offset {
        None => 0,
        Some(n) if (0..=100_000).contains(&n) => n as usize,
        Some(_) => return Err(ApiError::bad_request("offset must be between 0 and 100000")),
    };
    let code = match q.area.as_deref().map(str::trim).filter(|a| !a.is_empty()) {
        None => String::new(),
        Some(a) => areas::plain_code(a)
            .filter(|c| c.len() < 15)
            .ok_or_else(|| ApiError::bad_request("area is an area's code: county (001), constituency (001001), ward (0010010001) or centre (0010010001001)"))?,
    };
    let position = match q.position.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
        None => None,
        Some(p) => Some(areas::position(p).ok_or_else(|| ApiError::bad_request("position is PRES, MNA, MCA, GOV, SEN or CWMNA"))?.code),
    };
    let series = match q.series.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
        None => 'A',
        Some(x) => areas::series(x).ok_or_else(|| ApiError::bad_request("series is A, B or C"))?,
    };
    let date = q.date.map(|d| d.trim().to_string()).filter(|d| !d.is_empty());
    if date.as_deref().is_some_and(|d| !areas::valid_date(d)) {
        return Err(ApiError::bad_request("date is YYYY-MM-DD"));
    }
    let election = q.election.map(|e| e.trim().to_string()).filter(|e| !e.is_empty());
    if election.as_deref().is_some_and(|e| !(areas::valid_id(e) || areas::year_id(e))) {
        return Err(ApiError::not_found("election"));
    }
    let filter = Filter { position, series, date };
    let found = serve(&s, &headers, format!("json|{}", key(&uri)), move |_, c| {
        let all = areas::elections(c)?;
        let e = match &election {
            Some(id) => all.iter().find(|e| e.id == *id).cloned(),
            None => areas::default_election(&all).cloned(),
        };
        let Some(e) = e else {
            let p = json!({"type": crate::problem::type_uri(Some("not-found")), "title": "Not found", "status": 404, "detail": "no such election"});
            return Ok(Built { status: StatusCode::NOT_FOUND, body: p.to_string(), json: true, heavy: false });
        };
        let v = areas::area_view(c, &e, &code, &filter)?;
        let children: Vec<Value> = v
            .children
            .iter()
            .filter(|c| !c.count.is_empty())
            .skip(offset)
            .take(limit)
            .map(|ch| {
                let mut x = json_count(&ch.count);
                x["code"] = json!(ch.code);
                x["name"] = json!(ch.name);
                x["level"] = json!(areas::level_key(ch.code.len()));
                x["links"] = json!({"html": area_path(&e.id, &ch.code), "json": format!("/v1/library/areas?election={}&area={}", e.id, ch.code)});
                x
            })
            .collect();
        let shown_children = v.children.iter().filter(|c| !c.count.is_empty()).count();
        let forms: Vec<Value> = v.forms.iter().skip(offset).take(limit).map(form_value).collect();
        let body = json!({
            "object": "library_area",
            "election": e.resource(),
            "area": {"code": v.code, "level": areas::level_key(v.code.len()), "name": if v.code.is_empty() { "Kenya".to_string() } else { v.name.clone() },
                     "stations": v.stations,
                     "links": {"html": area_path(&e.id, &v.code), "download": format!("{}/forms.zip", area_path(&e.id, &v.code))}},
            "breadcrumb": v.crumbs.iter().map(|(c, n)| json!({"code": c, "level": areas::level_key(c.len()), "name": if c.is_empty() { "Kenya" } else { n }})).collect::<Vec<_>>(),
            "filters": {"position": filter.position, "series": filter.series.to_string(), "date": filter.date},
            "register": v.register,
            "totals": json_count(&v.total),
            "by_position": v.by_position.iter().map(|(p, c)| { let mut x = json_count(c); x["position"] = json!(p); x }).collect::<Vec<_>>(),
            "children": children,
            "children_total": shown_children,
            "forms": forms,
            "forms_total": v.forms.len(),
            "unplaced": v.unplaced,
            "offset": offset,
            "limit": limit,
        });
        let heavy = v.total.reported + v.total.other + v.total.expected.unwrap_or(0) > HEAVY;
        Ok(Built { status: StatusCode::OK, body: body.to_string(), json: true, heavy })
    })
    .await?;
    Ok(found)
}

/// `GET /v1/library/elections`: the elections to browse.
pub async fn elections_json(State(s): State<AppState>) -> ApiResult<axum::Json<Value>> {
    let all = db(&s, |c| areas::elections(c)).await?;
    Ok(axum::Json(json!({"object": "list", "data": all.iter().map(Election::resource).collect::<Vec<_>>(), "has_more": false})))
}

// ---------------------------------------------------------------- loading (the operator's)

/// Whether a body is CSV (else JSON), by its Content-Type; or a 415.
fn is_csv(headers: &HeaderMap) -> ApiResult<bool> {
    let ct = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    match ct.as_str() {
        "text/csv" => Ok(true),
        "application/json" => Ok(false),
        _ => Err(ApiError::new(StatusCode::UNSUPPORTED_MEDIA_TYPE, Some("invalid-request"), "Unsupported media type", "send text/csv or application/json")),
    }
}

/// `PUT /v1/admin/library/elections/{election}`: add or replace an
/// election (JSON, or CSV of its contests); its documents and slots follow.
pub async fn put_election(State(s): State<AppState>, Path(id): Path<String>, headers: HeaderMap, body: Bytes) -> ApiResult<axum::Json<Value>> {
    let e = if is_csv(&headers)? { areas::election_from_csv(&id, &body) } else { areas::election_from_json(&id, &body) }.map_err(ApiError::validation)?;
    let now = s.clock.now();
    let saved = db(&s, move |c| areas::save_election(c, now, &e)).await?;
    tracing::info!(election = %id, "an election was loaded into the library");
    Ok(axum::Json(saved))
}

/// `DELETE /v1/admin/library/elections/{election}`.
pub async fn delete_election(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<Value>> {
    let now = s.clock.now();
    let id2 = id.clone();
    if !areas::valid_id(&id) || !db(&s, move |c| areas::delete_election(c, now, &id2)).await? {
        return Err(ApiError::not_found("election"));
    }
    Ok(axum::Json(json!({"id": id, "object": "library_election", "deleted": true})))
}

/// `PUT /v1/admin/library/elections/{election}/register`: replace an
/// election's register of polling stations (CSV or JSON).
pub async fn put_register(State(s): State<AppState>, Path(id): Path<String>, headers: HeaderMap, body: Bytes) -> ApiResult<axum::Json<Value>> {
    if !areas::valid_id(&id) {
        return Err(ApiError::not_found("election"));
    }
    let stations = if is_csv(&headers)? { areas::register_from_csv(&body) } else { areas::register_from_json(&body) }.map_err(ApiError::validation)?;
    if stations.is_empty() {
        return Err(ApiError::validation("the register lists no station"));
    }
    let now = s.clock.now();
    let id2 = id.clone();
    let out = s.db.call(move |c| Ok(areas::load_register(c, now, &id2, &stations))).await.map_err(|e| ApiError::internal(&e))?;
    match out {
        Ok(v) => {
            tracing::info!(election = %id, "a register was loaded into the library");
            Ok(axum::Json(v))
        }
        Err(areas::RegisterError::NoElection) => Err(ApiError::not_found("election")),
        Err(areas::RegisterError::Invalid(m)) => Err(ApiError::validation(m)),
        Err(areas::RegisterError::Db(e)) => Err(ApiError::internal(&e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ge() -> Election {
        areas::election_from_json(
            "ge-2022",
            br#"{"name":"GE","kind":"general","date":"2022-08-09","positions":["PRES","MNA","MCA","GOV","SEN","CWMNA"],"contests":[{"position":"GOV","date":"2022-08-29","areas":["001"]}]}"#,
        )
        .unwrap()
    }

    #[test]
    fn browse_filters_are_read_leniently_and_written_back() {
        let pairs = |v: &[(&str, &str)]| v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>();
        let e = ge();
        let v = View::parse(&pairs(&[("position", "MNA"), ("series", "b"), ("date", "2022-08-29"), ("page", "3")]), &e);
        assert_eq!(v, View { filter: Filter { position: Some("MNA"), series: 'B', date: Some("2022-08-29".into()) }, page: 3 });
        assert_eq!(v.query(|_| {}), "?position=mna&amp;series=B&amp;date=2022-08-29");
        assert_eq!(v.query(|x| x.page = 2), "?position=mna&amp;series=B&amp;date=2022-08-29&amp;page=2");
        let bad = View::parse(&pairs(&[("position", "mayor"), ("series", "<x>"), ("date", "2021-01-01"), ("page", "-1")]), &e);
        assert_eq!(bad, View { filter: Filter::default(), page: 1 });
        assert_eq!(bad.query(|_| {}), "");
        assert_eq!(area_path("ge-2022", "0010010001001"), "/library/elections/ge-2022/001/001/0001/001");
        assert_eq!(area_path("ge-2022", ""), "/library/elections/ge-2022");
    }

    #[test]
    fn a_page_is_built_again_when_the_library_changes_unless_it_counts_many_forms_and_only_forms_came() {
        let page = |heavy: bool, age: u64| Page {
            status: StatusCode::OK,
            body: String::new(),
            json: false,
            etag: String::new(),
            generation: 5,
            withdrawn: 2,
            built: Instant::now() - Duration::from_secs(age),
            heavy,
        };
        assert!(page(false, 0).shown_at(5, 2));
        assert!(!page(false, 0).shown_at(6, 2), "a form was added");
        assert!(page(true, 3).shown_at(9, 2), "a heavy page waits a little");
        assert!(!page(true, 11).shown_at(9, 2), "but not long");
        assert!(!page(true, 0).shown_at(6, 3), "and never after a take-down or the operator's change");
    }

    #[test]
    fn counts_read_as_the_portal_writes_them() {
        assert_eq!(count_words(&Count { reported: 5318, expected: Some(6246), other: 0 }), "5,318 of 6,246 (85.14%)");
        assert_eq!(count_words(&Count { reported: 750, expected: Some(750), other: 0 }), "750 of 750 (100%)");
        assert_eq!(count_words(&Count { reported: 3, expected: None, other: 0 }), "3 forms");
        assert_eq!(bar(&Count { reported: 3, expected: Some(4), other: 0 }), "<progress max=\"4\" value=\"3\">75%</progress>");
        assert_eq!(csv_field("a,\"b\""), "\"a,\"\"b\"\"\"");
    }
}
