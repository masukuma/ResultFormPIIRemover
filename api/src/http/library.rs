//! The public library's pages: the search (`/library/search`), the reader
//! (`/library/{id}`), its page images, the download (only ever the redacted
//! PDF), the manifest, and the same as JSON (`/v1/library`); and the
//! take-down routes. The browse pages, by election and area, are in
//! `browse.rs`. The pages are plain HTML with one stylesheet and two small
//! scripts, all served from here under a strict Content-Security-Policy;
//! every value put in a page is escaped. The operator's name, logo, links
//! and colour are configuration (LIBRARY_ORG_NAME, LIBRARY_LOGO,
//! LIBRARY_LINKS, LIBRARY_ACCENT).

use axum::Extension;
use axum::body::Body;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::sync::LazyLock;

use super::{ApiQuery, HtmlPage, db};
use crate::auth::{Caller, Scope};
use crate::library::{self, Doc, Found, Search};
use crate::problem::{ApiError, ApiResult};
use crate::server::AppState;

const CSS: &str = include_str!("../../static/library.css");
const JS: &str = include_str!("../../static/reader.js");
const BROWSE_JS: &str = include_str!("../../static/browse.js");
/// The stylesheet's and scripts' version, for their URLs (so a new build
/// is never served from a stale cache).
pub(crate) static ASSETS: LazyLock<String> = LazyLock::new(|| crate::ids::sha256_hex(format!("{CSS}{JS}{BROWSE_JS}").as_bytes())[..12].to_string());

/// Results on a page of the search.
const PER_PAGE: i64 = 10;
/// The search page.
pub(crate) const SEARCH: &str = "/library/search";
/// The last page of results the search goes to.
const MAX_PAGE: i64 = 50;
/// The pages' Content-Security-Policy: nothing but this server's own
/// stylesheet, script and images.
const CSP: &str = "default-src 'none'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";

// ---------------------------------------------------------------- helpers

/// `s` as HTML text or an attribute value.
pub(crate) fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#39;"),
            _ => o.push(c),
        }
    }
    o
}

/// `s` as a query-string value.
pub(crate) fn enc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => o.push(b as char),
            b' ' => o.push('+'),
            _ => {
                let _ = write!(o, "%{b:02X}");
            }
        }
    }
    o
}

/// 1234567 as "1,234,567".
pub(crate) fn thousands(n: i64) -> String {
    let d = n.abs().to_string();
    let mut o = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i).is_multiple_of(3) {
            o.push(',');
        }
        o.push(c);
    }
    if n < 0 { format!("-{o}") } else { o }
}

/// A size in bytes as people read it.
pub(crate) fn size(bytes: i64) -> String {
    match bytes {
        b if b >= 1_000_000 => format!("{:.1} MB", b as f64 / 1_000_000.0),
        b if b >= 1_000 => format!("{} KB", (b + 500) / 1_000),
        b => format!("{b} bytes"),
    }
}

/// "1 page", "3 pages".
pub(crate) fn plural(n: i64, one: &str, many: &str) -> String {
    format!("{} {}", thousands(n), if n == 1 { one } else { many })
}

const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/// "2022-08-09T17:42:01" as "9 Aug 2022, 17:42" (the time only if given).
pub(crate) fn when(s: &str) -> Option<String> {
    let (y, m, d) = (s.get(0..4)?, s.get(5..7)?.parse::<usize>().ok()?, s.get(8..10)?.parse::<u32>().ok()?);
    let month = MONTHS.get(m.checked_sub(1)?)?;
    let mut o = format!("{d} {month} {y}");
    if let Some(t) = s.get(11..16).filter(|t| t.as_bytes().get(2) == Some(&b':')) {
        let _ = write!(o, ", {t}");
    }
    Some(o)
}

/// A timestamp's day, "18 Dec 2026".
pub(crate) fn day(ts: i64) -> String {
    let t = crate::clock::rfc3339(ts);
    when(&t[..t.len().min(10)]).unwrap_or(t)
}

/// The words of a query, as search matches them (lowercase prefixes).
fn query_words(q: &str) -> Vec<String> {
    q.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).take(12).map(|w| w.to_lowercase()).collect()
}

/// `text`, escaped, with the words a query matched in bold.
fn highlight(text: &str, words: &[String]) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        if word.is_empty() {
            return;
        }
        let lw = word.to_lowercase();
        if words.iter().any(|q| lw.starts_with(q.as_str())) {
            let _ = write!(out, "<b>{}</b>", esc(word));
        } else {
            out.push_str(&esc(word));
        }
        word.clear();
    };
    for c in text.chars() {
        if c.is_alphanumeric() {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push_str(&esc(c.encode_utf8(&mut [0; 4])));
        }
    }
    flush(&mut word, &mut out);
    out
}

/// "presidential" as "Presidential".
pub(crate) fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

/// Where a form is from and what it is, on one line: "Form 34A ·
/// Presidential election, 2022 · Garissa County · Constituency 032".
fn where_line(d: &Doc) -> String {
    let m = &d.meta;
    let mut parts = Vec::new();
    if let Some(f) = &m.form {
        parts.push(format!("Form {f}"));
    }
    match (&m.election, &m.year) {
        (Some(e), Some(y)) => parts.push(format!("{} election, {y}", capital(e))),
        (Some(e), None) => parts.push(format!("{} election", capital(e))),
        (None, Some(y)) => parts.push(y.clone()),
        (None, None) => {}
    }
    if let Some(c) = m.county.as_deref().and_then(library::county_name) {
        parts.push(format!("{c} County"));
    }
    if let Some(c) = &m.constituency {
        parts.push(format!("Constituency {c}"));
    }
    if let Some(w) = &m.ward {
        parts.push(format!("Ward {w}"));
    }
    parts.join(" · ")
}

/// How many of each kind of personal data the download has removed:
/// "3 signatures", "2 ID numbers".
fn masked_counts(d: &Doc) -> Vec<String> {
    [
        ("signature", "signature", "signatures"),
        ("id", "ID number", "ID numbers"),
        ("phone", "phone number", "phone numbers"),
        ("block", "block of personal details", "blocks of personal details"),
        ("comment", "comment", "comments"),
        ("other", "other field", "other fields"),
    ]
    .iter()
    .filter_map(|(k, one, many)| d.meta.masked.get(*k).filter(|n| **n > 0).map(|n| plural(*n, one, many)))
    .collect()
}

/// "a, b and c".
fn and_list(items: &[impl AsRef<str>]) -> String {
    match items {
        [] => String::new(),
        [a] => a.as_ref().into(),
        [rest @ .., last] => format!("{} and {}", rest.iter().map(|s| s.as_ref()).collect::<Vec<_>>().join(", "), last.as_ref()),
    }
}

/// What the download has removed, as a sentence's end ("signatures, ID
/// numbers and phone numbers"), or None when nothing was masked.
fn removed_words(d: &Doc) -> Option<String> {
    let w = d.masked_words();
    (!w.is_empty()).then(|| and_list(&w))
}

/// The redacted PDF's name when downloaded.
fn download_name(d: &Doc) -> String {
    let m = &d.meta;
    let base = match (&m.form, &m.station) {
        (Some(f), Some(s)) => format!("form-{f}-{s}"),
        (Some(f), None) if m.county.is_some() => format!("form-{f}-{}-{}", m.county.as_deref().unwrap_or(""), m.constituency.as_deref().unwrap_or("")),
        _ => m.source_name.rsplit_once('.').map(|(b, _)| b).unwrap_or(&m.source_name).to_string(),
    };
    let clean: String = base.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).take(80).collect();
    let clean = clean.trim_matches('-');
    format!("{}-redacted.pdf", if clean.is_empty() { "form" } else { clean }.to_lowercase())
}

/// Whether `id` is a document id as the library makes them.
fn plausible_id(id: &str) -> bool {
    id.strip_prefix("doc_").is_some_and(|h| h.len() == 32 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

// ---------------------------------------------------------------- responses

pub(crate) fn secure(h: &mut HeaderMap) {
    h.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static(CSP));
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    h.insert(header::REFERRER_POLICY, HeaderValue::from_static("same-origin"));
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
}

/// An HTML page (errors too: they are marked so the problem-details
/// middleware lets them through as they are).
pub(crate) fn html(status: StatusCode, body: String) -> Response {
    let mut r = (status, body).into_response();
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    secure(h);
    if status.as_u16() >= 400 {
        r.extensions_mut().insert(HtmlPage);
    }
    r
}

/// A file's bytes.
pub(crate) fn file(bytes: Vec<u8>, ctype: &'static str, cache: &'static str) -> Response {
    let mut r = Response::new(Body::from(bytes));
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(ctype));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    secure(h);
    r
}

/// The operator's links above the pages: (label, URL) from LIBRARY_LINKS.
pub(crate) fn links(cfg: &crate::config::Config) -> Vec<(String, String)> {
    cfg.library_links.iter().filter_map(|l| l.split_once('=')).map(|(a, b)| (a.trim().to_string(), b.trim().to_string())).collect()
}

/// The checks of LIBRARY_LINKS, LIBRARY_ACCENT and LIBRARY_LOGO.
pub fn check_branding(cfg: &crate::config::Config) -> anyhow::Result<()> {
    for l in &cfg.library_links {
        let Some((label, url)) = l.split_once('=') else { anyhow::bail!("LIBRARY_LINKS: {l:?} is not LABEL=URL") };
        let scheme_ok = ["https://", "http://", "mailto:", "tel:"].iter().any(|p| url.trim().starts_with(p));
        anyhow::ensure!(!label.trim().is_empty() && scheme_ok, "LIBRARY_LINKS: {l:?} is not LABEL=URL with an https, http, mailto or tel URL");
    }
    if let Some(a) = &cfg.library_accent {
        let a = a.trim();
        anyhow::ensure!(a.len() == 7 && a.starts_with('#') && a[1..].bytes().all(|b| b.is_ascii_hexdigit()), "LIBRARY_ACCENT is a colour as #RRGGBB, not {a:?}");
    }
    if let Some(logo) = &cfg.library_logo {
        anyhow::ensure!(logo_type(logo).is_some(), "LIBRARY_LOGO is a PNG, JPEG, SVG, WebP or GIF file");
        anyhow::ensure!(logo.is_file(), "LIBRARY_LOGO: {} is not a file", logo.display());
    }
    Ok(())
}

/// A logo's media type, by its extension.
fn logo_type(p: &std::path::Path) -> Option<&'static str> {
    match p.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "svg" => Some("image/svg+xml"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}

/// The stylesheet LIBRARY_ACCENT makes, if it is set.
fn theme_css(cfg: &crate::config::Config) -> Option<String> {
    cfg.library_accent.as_deref().map(|a| format!(":root {{ --accent: {a}; --brand: {a}; --on-accent: #ffffff; }}\n", a = a.trim()))
}

/// The theme's version, for its URL.
fn theme_version(cfg: &crate::config::Config) -> String {
    crate::ids::sha256_hex(cfg.library_accent.as_deref().unwrap_or("").as_bytes())[..8].to_string()
}

/// The page around a page's content: the operator's strip (name and
/// links), the content, the footer.
pub(crate) fn layout(s: &AppState, title: &str, head: &str, body_class: &str, content: &str) -> String {
    let v = &*ASSETS;
    let cfg = &s.cfg;
    let theme = if cfg.library_accent.is_some() { format!("<link rel=\"stylesheet\" href=\"/library/static/theme.css?v={}\">\n", theme_version(cfg)) } else { String::new() };
    let links: String = links(cfg).iter().map(|(l, u)| format!("<a href=\"{}\">{}</a>", esc(u), esc(l))).collect();
    let org = cfg.library_org_name.trim();
    let strip = if org.is_empty() && links.is_empty() {
        String::new()
    } else {
        format!("<div class=\"org\"><span class=\"org-name\">{}</span><nav class=\"org-links\" aria-label=\"Contact and help\">{links}</nav></div>\n", esc(org))
    };
    let owner = if org.is_empty() { String::new() } else { format!("{} · ", esc(org)) };
    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>{title}</title>\n<link rel=\"icon\" href=\"data:,\">\n<link rel=\"stylesheet\" href=\"/library/static/library.css?v={v}\">\n{theme}{head}</head>\n\
         <body class=\"{body_class}\">\n{strip}{content}\n<footer class=\"foot\"><p>{owner}{lib} · <a href=\"/library/elections\">Elections</a> · <a href=\"{SEARCH}\">Search</a> · \
         <a href=\"/v1/library/elections\">JSON</a> · <a href=\"/v1/openapi.json\">API</a></p></footer>\n</body>\n</html>\n",
        title = esc(title),
        lib = esc(&cfg.library_title),
    )
}

/// The page that says a document isn't there.
pub(crate) fn missing(s: &AppState) -> Response {
    let content = format!(
        "{top}<main class=\"message\"><h1>This form is not in the library</h1><p>It may have been taken down, or the link is mistyped.</p>\
         <p><a href=\"/library\">Browse the library</a> or <a href=\"/library/search\">search it</a></p></main>",
        top = top_bar(s, "", false)
    );
    html(StatusCode::NOT_FOUND, layout(s, &format!("Not found · {}", s.cfg.library_title), "", "plain", &content))
}

/// The sentence on what the pages show and what the download is.
pub(crate) fn pages_note(s: &AppState) -> &'static str {
    if s.cfg.library_pages == "original" {
        "Pages are shown as the forms were submitted, personal data included. Every download is the PDF with that personal data removed."
    } else {
        "Pages are shown with personal data removed, as in the PDF you download."
    }
}

// ---------------------------------------------------------------- the search

/// What the search page was asked for.
#[derive(Clone, Debug, Default, PartialEq)]
struct Params {
    q: String,
    form: Option<String>,
    county: Option<String>,
    year: Option<String>,
    by_date: bool,
    page: i64,
}

impl Params {
    /// Read leniently: a value that can't be what it names is ignored.
    fn parse(pairs: &[(String, String)]) -> Params {
        let get = |k: &str| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.trim().to_string()).filter(|v| !v.is_empty());
        Params {
            q: get("q").map(|q| q.chars().take(200).collect()).unwrap_or_default(),
            form: get("form").map(|f| f.to_uppercase()).filter(|f| f.len() <= 8 && f.chars().all(|c| c.is_ascii_alphanumeric())),
            county: get("county").filter(|c| c.len() <= 3 && library::county_name(c).is_some()).and_then(|c| c.parse::<u32>().ok()).map(|n| format!("{n:03}")),
            year: get("year").filter(|y| y.len() == 4 && y.chars().all(|c| c.is_ascii_digit())),
            by_date: get("sort").as_deref() == Some("date"),
            page: get("page").and_then(|p| p.parse::<i64>().ok()).unwrap_or(1).clamp(1, MAX_PAGE),
        }
    }

    fn filtered(&self) -> bool {
        self.form.is_some() || self.county.is_some() || self.year.is_some()
    }

    /// This search's URL with `change` made (on its first page unless
    /// `change` says otherwise), for an `href`.
    fn href(&self, change: impl FnOnce(&mut Params)) -> String {
        let mut p = self.clone();
        p.page = 1;
        change(&mut p);
        let mut parts = Vec::new();
        if !p.q.is_empty() {
            parts.push(format!("q={}", enc(&p.q)));
        }
        for (k, v) in [("form", &p.form), ("county", &p.county), ("year", &p.year)] {
            if let Some(v) = v {
                parts.push(format!("{k}={}", enc(v)));
            }
        }
        if p.by_date {
            parts.push("sort=date".into());
        }
        if p.page > 1 {
            parts.push(format!("page={}", p.page));
        }
        if parts.is_empty() { SEARCH.into() } else { format!("{SEARCH}?{}", parts.join("&amp;")) }
    }
}

/// The top of every page but the reader: the logo and the library's name,
/// and the search box (holding `q`).
pub(crate) fn top_bar(s: &AppState, q: &str, by_date: bool) -> String {
    let logo = if s.cfg.library_logo.is_some() { format!("<img class=\"logo\" src=\"/library/static/logo?v={}\" alt=\"\" height=\"36\">", *ASSETS) } else { String::new() };
    format!(
        "<header class=\"top\"><a class=\"brand\" href=\"/library\">{logo}<span>{lib}</span></a>\
         <form class=\"search\" action=\"{SEARCH}\" method=\"get\" role=\"search\">\
         <input type=\"search\" name=\"q\" value=\"{q}\" placeholder=\"Polling station, centre, ward, county, form 34A…\" aria-label=\"Search the library\" maxlength=\"200\">\
         {sort}<button type=\"submit\">Search</button></form></header>",
        lib = esc(&s.cfg.library_title),
        q = esc(q),
        sort = if by_date { "<input type=\"hidden\" name=\"sort\" value=\"date\">" } else { "" },
    )
}

/// One list of the facets column: "Any time", 2022 (12), 2017 (3).
fn facet(
    p: &Params,
    heading: &str,
    any: &str,
    values: &[(String, i64)],
    chosen: &Option<String>,
    label: impl Fn(&str) -> String,
    set: impl Fn(&mut Params, Option<String>),
) -> String {
    if values.is_empty() && chosen.is_none() {
        return String::new();
    }
    let mut o = format!("<h2>{}</h2><ul>", esc(heading));
    let on = |yes: bool| if yes { " class=\"on\" aria-current=\"true\"" } else { "" };
    let _ = write!(o, "<li><a href=\"{}\"{}>{}</a></li>", p.href(|q| set(q, None)), on(chosen.is_none()), esc(any));
    let mut listed = false;
    for (v, n) in values.iter().take(15) {
        let yes = chosen.as_deref() == Some(v.as_str());
        listed |= yes;
        let _ = write!(o, "<li><a href=\"{}\"{}>{}</a><span class=\"n\">{}</span></li>", p.href(|q| set(q, Some(v.clone()))), on(yes), esc(&label(v)), thousands(*n));
    }
    if let (Some(c), false) = (chosen, listed) {
        let _ = write!(o, "<li><a href=\"{}\" class=\"on\" aria-current=\"true\">{}</a><span class=\"n\">0</span></li>", p.href(|q| set(q, Some(c.clone()))), esc(&label(c)));
    }
    o.push_str("</ul>");
    o
}

fn facets(p: &Params, f: &Found) -> String {
    let mut o = String::from("<nav class=\"facets\" aria-label=\"Narrow the search\">");
    o.push_str(&facet(p, "Year", "Any time", &f.years, &p.year, |y| y.to_string(), |q, v| q.year = v));
    if !p.q.is_empty() {
        let on = |yes: bool| if yes { " class=\"on\" aria-current=\"true\"" } else { "" };
        let _ = write!(
            o,
            "<h2>Order</h2><ul><li><a href=\"{}\"{}>By relevance</a></li><li><a href=\"{}\"{}>Newest first</a></li></ul>",
            p.href(|q| q.by_date = false),
            on(!p.by_date),
            p.href(|q| q.by_date = true),
            on(p.by_date)
        );
    }
    o.push_str(&facet(p, "Form", "Any form", &f.forms, &p.form, |f| format!("Form {f}"), |q, v| q.form = v));
    o.push_str(&facet(p, "County", "Any county", &f.counties, &p.county, |c| library::county_name(c).unwrap_or(c).to_string(), |q, v| q.county = v));
    o.push_str("</nav>");
    o
}

fn result_item(d: &Doc, shown: &str, words: &[String]) -> String {
    let id = &d.id;
    let pages = d.page_count(shown);
    let thumb = if pages > 0 {
        let (w, h) = d.page_size(shown, 1);
        let tw = w.clamp(1, 200);
        format!(
            "<a class=\"thumb\" href=\"/library/{id}\" tabindex=\"-1\" aria-hidden=\"true\"><img src=\"/library/{id}/pages/t001.jpg\" width=\"{tw}\" height=\"{th}\" alt=\"\" loading=\"lazy\" decoding=\"async\"></a>",
            th = (h * tw + w / 2) / w.max(1)
        )
    } else {
        "<span class=\"thumb\"></span>".into()
    };
    let m = &d.meta;
    let mut what = Vec::new();
    if let Some(st) = &m.station {
        what.push(format!("Polling station {}", highlight(st, words)));
    }
    if let Some(t) = m.captured_at.as_deref().and_then(when) {
        what.push(format!("captured {}", esc(&t)));
    }
    let what = if what.is_empty() { String::new() } else { format!("{}. ", what.join(", ")) };
    let removed = match removed_words(d) {
        Some(w) => format!("The download has {} removed.", esc(&w)),
        None => "Nothing needed removing.".into(),
    };
    format!(
        "<article class=\"result\">{thumb}<div class=\"body\"><h2><a href=\"/library/{id}\">{title}</a></h2>\
         <p class=\"where\">{place}</p><p class=\"what\">{what}{removed}</p>\
         <p class=\"acts\"><a href=\"/library/{id}\">Read</a><a href=\"/library/{id}/download\">Download PDF</a><span>{pages}</span><span>{bytes}</span><span>{reads}</span></p></div>\
         <a class=\"pdf\" href=\"/library/{id}/download\" aria-label=\"Download the redacted PDF\"><b>[PDF]</b> redacted</a></article>",
        title = highlight(&m.title, words),
        place = esc(&where_line(d)),
        pages = plural(pages as i64, "page", "pages"),
        bytes = size(d.pdf_bytes),
        reads = plural(d.views, "read", "reads"),
    )
}

fn pager(p: &Params, total: i64) -> String {
    let last = ((total + PER_PAGE - 1) / PER_PAGE).clamp(1, MAX_PAGE);
    if last <= 1 {
        return String::new();
    }
    let mut o = String::from("<nav class=\"pager\" aria-label=\"Result pages\">");
    if p.page > 1 {
        let _ = write!(o, "<a href=\"{}\" rel=\"prev\">‹ Previous</a>", p.href(|q| q.page = p.page - 1));
    }
    let from = (p.page - 4).max(1);
    let to = (from + 9).min(last);
    for n in from..=to {
        if n == p.page {
            let _ = write!(o, "<span class=\"cur\" aria-current=\"page\">{n}</span>");
        } else {
            let _ = write!(o, "<a href=\"{}\">{n}</a>", p.href(|q| q.page = n));
        }
    }
    if p.page < last {
        let _ = write!(o, "<a href=\"{}\" rel=\"next\">Next ›</a>", p.href(|q| q.page = p.page + 1));
    }
    o.push_str("</nav>");
    o
}

/// `GET /library/search`: the search page.
pub async fn search_page(State(s): State<AppState>, query: Result<Query<Vec<(String, String)>>, QueryRejection>) -> ApiResult<Response> {
    let pairs = query.map(|Query(q)| q).unwrap_or_default();
    let p = Params::parse(&pairs);
    let shown = s.cfg.library_pages.clone();
    let search =
        Search { q: p.q.clone(), form: p.form.clone(), county: p.county.clone(), year: p.year.clone(), by_date: p.by_date, offset: (p.page - 1) * PER_PAGE, limit: PER_PAGE };
    let found = db(&s, move |c| library::search(c, &search)).await?;
    let words = query_words(&p.q);
    let mut main = String::from("<main class=\"results\" id=\"results\">");
    let blank = p.q.is_empty() && !p.filtered();
    if blank {
        let _ = write!(main, "<section class=\"intro\"><h1>{}</h1><p>{}</p></section>", esc(&s.cfg.library_title), esc(pages_note(&s)));
    }
    if found.total == 0 {
        if blank {
            main.push_str("<div class=\"empty\"><h2>Nothing has been published yet</h2><p>Forms appear here when a job that asked to publish them ends.</p></div>");
        } else {
            let _ = write!(main, "<div class=\"empty\"><h2>No forms match {}</h2><ul>", if p.q.is_empty() { "these filters".into() } else { format!("<q>{}</q>", esc(&p.q)) });
            main.push_str("<li>Search by county, constituency or polling station code, or by form (34A, 34B).</li><li>Use fewer words: every word must match.</li>");
            if p.filtered() {
                let _ = write!(main, "<li><a href=\"{}\">Search without the filters</a></li>", p.href(|q| (q.form, q.county, q.year) = (None, None, None)));
            }
            main.push_str("</ul></div>");
        }
    } else {
        let first = (p.page - 1) * PER_PAGE + 1;
        let stats = if blank {
            format!("{}, newest first", plural(found.total, "form", "forms"))
        } else if p.page > 1 {
            format!("Page {} of {}", p.page, plural(found.total, "result", "results"))
        } else {
            plural(found.total, "result", "results")
        };
        let _ = write!(main, "<p class=\"stats\" role=\"status\">{}</p>", esc(&stats));
        if found.docs.is_empty() {
            let _ = write!(
                main,
                "<div class=\"empty\"><p>There are no more results after {}. <a href=\"{}\">Back to the first page</a></p></div>",
                thousands(first - 1),
                p.href(|_| {})
            );
        }
        for d in &found.docs {
            main.push_str(&result_item(d, &shown, &words));
        }
        main.push_str(&pager(&p, found.total));
    }
    main.push_str("</main>");
    // nothing to narrow or order when nothing matched
    let side = if found.total > 0 || p.filtered() { facets(&p, &found) } else { String::new() };
    let content = format!("{}<div class=\"results-layout\">{}{}</div>", top_bar(&s, &p.q, p.by_date), main, side);
    let title = if p.q.is_empty() { s.cfg.library_title.clone() } else { format!("{} · {}", p.q, s.cfg.library_title) };
    let head = "<link rel=\"alternate\" type=\"application/json\" href=\"/v1/library\">\n";
    Ok(html(StatusCode::OK, layout(&s, &title, head, "search-page", &content)))
}

// ---------------------------------------------------------------- the reader

/// A document, counted as read (or downloaded) when `count` says so.
async fn doc(s: &AppState, id: String, count: Option<bool>) -> ApiResult<Option<Doc>> {
    if !plausible_id(&id) {
        return Ok(None);
    }
    db(s, move |c| {
        let mut d = library::load(c, &id)?;
        if let (Some(d), Some(download)) = (&mut d, count) {
            library::count(c, &id, download)?;
            // this reading or download included
            if download {
                d.downloads += 1;
            } else {
                d.views += 1;
            }
        }
        Ok(d)
    })
    .await
}

/// Where a document is, for its reader: the areas above it, and the
/// forms of its station before and after it.
fn place_nav(d: &Doc, p: &crate::areas::DocPlace) -> String {
    let e = &p.election;
    let mut crumbs = format!("<li><a href=\"/library/elections/{}\">{}</a></li>", esc(&e.id), esc(&e.name));
    let mut path = format!("/library/elections/{}", e.id);
    for (i, (code, name)) in p.crumbs.iter().enumerate() {
        if i > 0 {
            path = super::browse::area_path(&e.id, code);
        }
        let label = if code.len() == 15 {
            name.clone()
        } else if i == 0 {
            "Kenya".to_string()
        } else {
            name.clone()
        };
        if code.len() == 15 {
            let _ = write!(crumbs, "<li aria-current=\"page\">{}</li>", esc(&label));
        } else {
            let q = d.meta.series.as_deref().filter(|s| *s != "A").map(|s| format!("?series={s}")).unwrap_or_default();
            let _ = write!(crumbs, "<li><a href=\"{}{q}\">{}</a></li>", esc(&path), esc(&label));
        }
    }
    let step = |rel: &str, x: &Option<(String, String)>| match x {
        Some((id, name)) if rel == "prev" => format!("<a rel=\"prev\" href=\"/library/{}\" title=\"The same form at the station before\">‹ {}</a>", esc(id), esc(name)),
        Some((id, name)) => format!("<a rel=\"next\" href=\"/library/{}\" title=\"The same form at the station after\">{} ›</a>", esc(id), esc(name)),
        None => String::new(),
    };
    let stepper = if p.prev.is_some() || p.next.is_some() { format!("<span class=\"stepper\">{}{}</span>", step("prev", &p.prev), step("next", &p.next)) } else { String::new() };
    format!("<nav class=\"doc-crumbs\" aria-label=\"Where this form is from\"><ol class=\"crumbs\">{crumbs}</ol>{stepper}</nav>")
}

/// The other forms of a document's station (or tallied area), with each
/// one's status.
fn others_section(d: &Doc, p: &crate::areas::DocPlace) -> String {
    let heading = match d.meta.area_code.as_deref().map(str::len) {
        Some(15) => "Other forms at this polling station".to_string(),
        Some(n) => format!("Other tallies of this {}", crate::areas::level_label(n).to_lowercase()),
        None => return String::new(),
    };
    if p.others.is_empty() {
        return format!("<section><h2>{heading}</h2><p class=\"small\">No other form of this station is listed.</p></section>");
    }
    let mut o = format!("<section><h2>{heading}</h2><ul class=\"others\">");
    for r in &p.others {
        let what = match (r.position.and_then(crate::areas::position), &r.doc) {
            (Some(pos), Some(doc)) => format!("{} <span class=\"n\">Form {}</span>", esc(pos.short), esc(doc.form.as_deref().unwrap_or(""))),
            (Some(pos), None) => esc(pos.short),
            (None, _) => "Form".into(),
        };
        match &r.doc {
            Some(doc) => {
                let _ = write!(o, "<li><a href=\"/library/{}\">{what}</a><span class=\"status ok\">Reported</span></li>", esc(&doc.id));
            }
            None => {
                let _ = write!(o, "<li><span>{what}</span><span class=\"status pending\">Pending</span></li>");
            }
        }
    }
    o.push_str("</ul></section>");
    o
}

fn reader(s: &AppState, d: &Doc, place: Option<&crate::areas::DocPlace>) -> String {
    let shown = s.cfg.library_pages.as_str();
    let (id, m) = (&d.id, &d.meta);
    let n = d.page_count(shown);
    let base = s.cfg.public_base_url.trim_end_matches('/');
    let url = format!("{base}/library/{id}");
    let where_ = where_line(d);
    let removed = removed_words(d);

    let mut head = String::new();
    let mut meta = |name: &str, content: &str| {
        let _ = writeln!(head, "<meta name=\"{name}\" content=\"{}\">", esc(content));
    };
    meta("description", &format!("{}. {}", if where_.is_empty() { &m.title } else { &where_ }, pages_note(s)));
    // what Google Scholar and reference managers read; no page images
    meta("citation_title", &m.title);
    meta("citation_publisher", &s.cfg.library_title);
    let date = m.captured_at.clone().unwrap_or_else(|| crate::clock::rfc3339(d.published_at));
    meta("citation_publication_date", &date.get(0..10).unwrap_or(&date).replace('-', "/"));
    meta("citation_online_date", &crate::clock::rfc3339(d.published_at).get(..10).unwrap_or_default().replace('-', "/"));
    meta("citation_pdf_url", &format!("{url}/download"));
    meta("citation_abstract_html_url", &url);
    // the pages may hold personal data: keep them out of image search
    meta("robots", "noimageindex");
    let _ = write!(
        head,
        "<link rel=\"canonical\" href=\"{u}\">\n<link rel=\"alternate\" type=\"application/json\" href=\"/v1/library/{id}\">\n\
         <meta property=\"og:type\" content=\"article\">\n<meta property=\"og:title\" content=\"{t}\">\n<meta property=\"og:url\" content=\"{u}\">\n\
         <script src=\"/library/static/reader.js?v={v}\" defer></script>\n",
        u = esc(&url),
        t = esc(&m.title),
        v = *ASSETS,
    );

    let mut rail = String::from("<nav class=\"rail\" id=\"rail\" aria-label=\"Pages\">");
    let mut pages = format!("<main class=\"pages\" id=\"pages\" data-pages=\"{n}\">");
    for k in 1..=n {
        let (w, h) = d.page_size(shown, k);
        let tw = w.clamp(1, 200);
        let _ = write!(
            rail,
            "<a href=\"#p{k}\"{cur}><img src=\"/library/{id}/pages/t{k:03}.jpg\" width=\"{tw}\" height=\"{th}\" alt=\"\" loading=\"lazy\" decoding=\"async\"><span>{k}</span></a>",
            cur = if k == 1 { " aria-current=\"page\"" } else { "" },
            th = (h * tw + w / 2) / w.max(1),
        );
        let _ = write!(
            pages,
            "<figure class=\"page\" id=\"p{k}\"><img src=\"/library/{id}/pages/p{k:03}.jpg\" width=\"{w}\" height=\"{h}\" alt=\"Page {k} of {n}: {t}\"{lazy} decoding=\"async\"></figure>",
            t = esc(&m.title),
            lazy = if k > 2 { " loading=\"lazy\"" } else { "" },
        );
    }
    rail.push_str("</nav>");
    pages.push_str("</main>");

    let notice = match (shown, &removed) {
        ("original", Some(w)) => format!("You are seeing the form as it was submitted, personal data included. The PDF you download has its {} removed.", esc(w)),
        ("original", None) => "You are seeing the form as it was submitted. The PDF you download is the released copy.".into(),
        (_, Some(w)) => format!("Its {} are removed here and in the PDF you download.", esc(w)),
        (_, None) => "This is the released copy, as in the PDF you download.".into(),
    };

    let mut about = String::from("<dl>");
    let mut row = |k: &str, v: Option<String>| {
        if let Some(v) = v {
            let _ = write!(about, "<dt>{}</dt><dd>{}</dd>", esc(k), v);
        }
    };
    // the register's names of the areas, with their codes
    let named = |len: usize| -> Option<String> {
        let (code, name) = place?.crumbs.iter().find(|(c, _)| c.len() == len)?;
        Some(format!("{} <span class=\"n\">{}</span>", esc(name), esc(&code[code.len() - crate::areas::segments(code).last()?.len()..])))
    };
    row("Form", m.form.as_deref().map(esc));
    row("Position", m.position.as_deref().and_then(crate::areas::position).map(|p| esc(p.name)));
    if let Some(p) = place {
        row(
            "Election",
            Some(match d.election_date.as_deref().and_then(when) {
                Some(day) => format!("<a href=\"/library/elections/{}\">{}</a>, {}", esc(&p.election.id), esc(&p.election.name), esc(&day)),
                None => format!("<a href=\"/library/elections/{}\">{}</a>", esc(&p.election.id), esc(&p.election.name)),
            }),
        );
    }
    if place.is_none() {
        row(
            "Election",
            match (&m.election, &m.year) {
                (Some(e), Some(y)) => Some(esc(&format!("{}, {y}", capital(e)))),
                (Some(e), None) => Some(esc(&capital(e))),
                (None, y) => y.as_deref().map(esc),
            },
        );
    }
    row("County", named(3).or_else(|| m.county.as_deref().map(|c| esc(&library::county_name(c).map(|nm| format!("{nm} ({c})")).unwrap_or_else(|| c.to_string())))));
    row("Constituency", named(6).or_else(|| m.constituency.as_deref().map(esc)));
    row("Ward", named(10).or_else(|| m.ward.as_deref().map(esc)));
    row("Polling centre", named(13));
    row(
        "Polling station",
        m.station.as_deref().map(|st| match place.and_then(|p| p.crumbs.iter().find(|(c, _)| c.len() == 15)) {
            Some((_, name)) => format!("{}<br><code>{}</code>", esc(name), esc(st)),
            None => format!("<code>{}</code>", esc(st)),
        }),
    );
    row("Captured", m.captured_at.as_deref().and_then(when).map(|t| esc(&t)));
    row("Pages", Some(n.to_string()));
    row("Published", Some(esc(&day(d.published_at))));
    row("Read", Some(esc(&format!("{} · {}", plural(d.views, "time", "times"), plural(d.downloads, "download", "downloads")))));
    about.push_str("</dl>");

    let counts = masked_counts(d);
    let masked = if counts.is_empty() {
        "<p>No personal data was masked on this form.</p>".to_string()
    } else {
        format!("<ul class=\"masked\">{}</ul>", counts.iter().map(|c| format!("<li>{}</li>", esc(c))).collect::<String>())
    };
    let cite = format!("{}. {}, {}. {}", m.title, s.cfg.library_title, day(d.published_at), url);

    let (back_href, back_label) = match (place, d.area_href()) {
        (Some(p), Some(h)) => (h, p.crumbs.iter().rev().find(|(c, _)| c.len() < 15).map(|(c, n)| if c.is_empty() { "Kenya".to_string() } else { n.clone() }).unwrap_or_default()),
        _ => ("/library".to_string(), "Library".to_string()),
    };
    let nav = place.map(|p| place_nav(d, p)).unwrap_or_default();
    let others = place.map(|p| others_section(d, p)).unwrap_or_default();
    let content = format!(
        "<header class=\"bar\">\
           <a class=\"back\" href=\"{back_href}\" aria-label=\"Back to {back_aria}\">‹<span> {back_label}</span></a>\
           <div class=\"doc-head\"><h1>{title}</h1><p>{place}</p></div>\
           <div class=\"tools\" id=\"tools\" hidden>\
             <button type=\"button\" data-zoom=\"out\" aria-label=\"Zoom out\" title=\"Zoom out (−)\">−</button>\
             <output id=\"zoom\" aria-live=\"polite\">100%</output>\
             <button type=\"button\" data-zoom=\"in\" aria-label=\"Zoom in\" title=\"Zoom in (+)\">+</button>\
             <button type=\"button\" data-zoom=\"fit\" title=\"Fit to width (0)\">Fit</button>\
             <span class=\"count\">Page <span id=\"current\">1</span> of {n}</span>\
           </div>\
           <a class=\"download\" href=\"/library/{id}/download\"><span>Download PDF</span><small>personal data removed</small></a>\
         </header>\
         {nav}<p class=\"notice\" role=\"note\">{notice}</p>\
         <div class=\"reader\">{rail}{pages}\
           <aside class=\"info\">\
             <section><h2>About this form</h2>{about}</section>{others}\
             <section><h2>Removed from the download</h2>{masked}<a class=\"button\" href=\"/library/{id}/download\">Download PDF · {bytes}</a></section>\
             <section><h2>Check it</h2><p>The PDF's SHA-256 is <code>{pdf_sha}</code>. Its <a href=\"/library/{id}/manifest.json\">manifest</a> records what was masked; \
               anyone can check the two with <code>POST /v1/verify</code>.</p><p class=\"small\">Made from <code>{src}</code> (SHA-256 <code>{src_sha}</code>).</p></section>\
             <section><h2>Cite</h2><p class=\"cite\">{cite}</p></section>\
           </aside>\
         </div>",
        title = esc(&m.title),
        place = esc(&where_),
        bytes = size(d.pdf_bytes),
        pdf_sha = esc(&m.pdf_sha256),
        src = esc(&m.source_name),
        src_sha = esc(&m.source_sha256),
        cite = esc(&cite),
        back_href = esc(&back_href),
        back_aria = esc(&back_label),
        back_label = esc(&back_label),
    );
    layout(s, &format!("{} · {}", m.title, s.cfg.library_title), &head, "reader-page", &content)
}

/// `GET /library/{id}`: the reader.
pub async fn read(State(s): State<AppState>, method: Method, Path(id): Path<String>) -> ApiResult<Response> {
    match doc(&s, id, (method == Method::GET).then_some(false)).await? {
        Some(d) => {
            let doc_id = d.id.clone();
            let place = db(&s, move |c| crate::areas::doc_place(c, &doc_id)).await?;
            Ok(html(StatusCode::OK, reader(&s, &d, place.as_ref())))
        }
        None => Ok(missing(&s)),
    }
}

/// `GET /library/{id}/pages/{file}`: a page image (`p001.jpg`) or its
/// thumbnail (`t001.jpg`), of the pages LIBRARY_PAGES names.
pub async fn page_image(State(s): State<AppState>, Path((id, name)): Path<(String, String)>) -> ApiResult<Response> {
    let b = name.as_bytes();
    let plain = b.len() == 8 && matches!(b[0], b'p' | b't') && b[1..4].iter().all(u8::is_ascii_digit) && &b[4..] == b".jpg";
    let not_found = || ApiError::new(StatusCode::NOT_FOUND, Some("not-found"), "Not found", "no such page");
    if !plain {
        return Err(not_found());
    }
    let Some(d) = doc(&s, id, None).await? else { return Err(not_found()) };
    let path = library::doc_dir(&s.cfg.data_dir, &d.id).join(&s.cfg.library_pages).join(&name);
    let bytes = tokio::fs::read(&path).await.map_err(|_| not_found())?;
    let mut r = file(bytes, "image/jpeg", "public, max-age=3600");
    // the pages may hold personal data: keep them out of image search
    r.headers_mut().insert("x-robots-tag", HeaderValue::from_static("noindex, noimageindex"));
    Ok(r)
}

/// `GET /library/{id}/download`: the redacted PDF, the only file of a
/// document anyone can download.
pub async fn download(State(s): State<AppState>, method: Method, Path(id): Path<String>) -> ApiResult<Response> {
    let Some(d) = doc(&s, id, (method == Method::GET).then_some(true)).await? else { return Ok(missing(&s)) };
    let bytes = tokio::fs::read(library::doc_dir(&s.cfg.data_dir, &d.id).join("redacted.pdf")).await.map_err(|e| ApiError::internal(&e.into()))?;
    let mut r = file(bytes, "application/pdf", "public, max-age=3600");
    let h = r.headers_mut();
    if let Ok(v) = HeaderValue::from_str(&format!("attachment; filename=\"{}\"", download_name(&d))) {
        h.insert(header::CONTENT_DISPOSITION, v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("\"{}\"", d.meta.pdf_sha256)) {
        h.insert(header::ETAG, v);
    }
    Ok(r)
}

/// `GET /library/{id}/manifest.json`: the redacted PDF's manifest.
pub async fn manifest(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<Response> {
    let Some(d) = doc(&s, id, None).await? else { return Err(ApiError::not_found("library document")) };
    let bytes = tokio::fs::read(library::doc_dir(&s.cfg.data_dir, &d.id).join("manifest.json")).await.map_err(|e| ApiError::internal(&e.into()))?;
    Ok(file(bytes, "application/json", "public, max-age=3600"))
}

/// `GET /library/static/{file}`: the pages' stylesheet and scripts, the
/// operator's theme (LIBRARY_ACCENT) and logo (LIBRARY_LOGO).
pub async fn asset(State(s): State<AppState>, Path(name): Path<String>) -> ApiResult<Response> {
    let none = || ApiError::new(StatusCode::NOT_FOUND, Some("not-found"), "Not found", "no such file");
    match name.as_str() {
        "library.css" => Ok(file(CSS.as_bytes().to_vec(), "text/css; charset=utf-8", "public, max-age=86400")),
        "reader.js" => Ok(file(JS.as_bytes().to_vec(), "text/javascript; charset=utf-8", "public, max-age=86400")),
        "browse.js" => Ok(file(BROWSE_JS.as_bytes().to_vec(), "text/javascript; charset=utf-8", "public, max-age=86400")),
        "theme.css" => theme_css(&s.cfg).map(|c| file(c.into_bytes(), "text/css; charset=utf-8", "public, max-age=86400")).ok_or_else(none),
        "logo" => {
            let path = s.cfg.library_logo.as_ref().ok_or_else(none)?;
            let ctype = logo_type(path).ok_or_else(none)?;
            let bytes = tokio::fs::read(path).await.map_err(|_| none())?;
            Ok(file(bytes, ctype, "public, max-age=86400"))
        }
        _ => Err(none()),
    }
}

// ---------------------------------------------------------------- JSON

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct ListQuery {
    pub q: Option<String>,
    pub form: Option<String>,
    pub county: Option<String>,
    pub year: Option<String>,
    pub sort: Option<String>,
    pub limit: Option<i64>,
    pub offset: Option<i64>,
}

/// `GET /v1/library`: search, as JSON.
pub async fn list(State(s): State<AppState>, ApiQuery(lq): ApiQuery<ListQuery>) -> ApiResult<axum::Json<Value>> {
    let limit = match lq.limit {
        None => 20,
        Some(n) if (1..=100).contains(&n) => n,
        Some(_) => return Err(ApiError::bad_request("limit must be between 1 and 100")),
    };
    let offset = match lq.offset {
        None => 0,
        Some(n) if (0..=10_000).contains(&n) => n,
        Some(_) => return Err(ApiError::bad_request("offset must be between 0 and 10000")),
    };
    let by_date = match lq.sort.as_deref() {
        None | Some("relevance") => false,
        Some("date") => true,
        Some(_) => return Err(ApiError::bad_request("sort is \"relevance\" or \"date\"")),
    };
    let blank = |v: Option<String>| v.map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let form = blank(lq.form).map(|f| f.to_uppercase());
    if form.as_ref().is_some_and(|f| f.len() > 8 || !f.chars().all(|c| c.is_ascii_alphanumeric())) {
        return Err(ApiError::bad_request("form is a form's name, such as 34A"));
    }
    let county = match blank(lq.county) {
        None => None,
        Some(c) if c.len() <= 3 && library::county_name(&c).is_some() => c.parse::<u32>().ok().map(|n| format!("{n:03}")),
        Some(_) => return Err(ApiError::bad_request("county is a county's code, 001 to 047")),
    };
    let year = blank(lq.year);
    if year.as_ref().is_some_and(|y| y.len() != 4 || !y.chars().all(|c| c.is_ascii_digit())) {
        return Err(ApiError::bad_request("year is four digits"));
    }
    let q: String = blank(lq.q).unwrap_or_default().chars().take(200).collect();
    let search = Search { q, form, county, year, by_date, offset, limit };
    let found = db(&s, move |c| library::search(c, &search)).await?;
    let shown = s.cfg.library_pages.as_str();
    let count = |v: &[(String, i64)]| v.iter().map(|(k, n)| json!({"value": k, "count": n})).collect::<Vec<_>>();
    let counties: Vec<Value> = found.counties.iter().map(|(c, n)| json!({"value": c, "name": library::county_name(c), "count": n})).collect();
    let more = offset + (found.docs.len() as i64) < found.total;
    Ok(axum::Json(json!({
        "object": "list",
        "data": found.docs.iter().map(|d| d.resource(shown)).collect::<Vec<_>>(),
        "total": found.total,
        "has_more": more,
        "next_offset": more.then_some(offset + limit),
        "facets": {"form": count(&found.forms), "county": counties, "year": count(&found.years)},
    })))
}

/// `GET /v1/library/{id}`.
pub async fn get(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<Value>> {
    match doc(&s, id, None).await? {
        Some(d) => Ok(axum::Json(d.resource(&s.cfg.library_pages))),
        None => Err(ApiError::not_found("library document")),
    }
}

/// `DELETE /v1/library/{id}`: take down a document the caller's account
/// published.
pub async fn take_down(State(s): State<AppState>, Extension(caller): Extension<Caller>, Path(id): Path<String>) -> ApiResult<axum::Json<Value>> {
    caller.require(Scope::JobsWrite)?;
    let (data_dir, now, account, actor, doc_id) = (s.cfg.data_dir.clone(), s.clock.now(), caller.account_id.clone(), caller.actor(), id.clone());
    let done = plausible_id(&id) && db(&s, move |c| library::take_down(c, &data_dir, now, &doc_id, Some(&account), &actor, "taken down by its publisher")).await?;
    if !done {
        return Err(ApiError::not_found("library document"));
    }
    tracing::info!(document = %id, "taken down from the library by its publisher");
    Ok(axum::Json(json!({"id": id, "object": "library_document", "deleted": true})))
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct TakeDownQuery {
    pub reason: Option<String>,
}

/// `DELETE /v1/admin/library/{id}`: take down any document.
pub async fn admin_take_down(State(s): State<AppState>, Path(id): Path<String>, ApiQuery(tq): ApiQuery<TakeDownQuery>) -> ApiResult<axum::Json<Value>> {
    let reason: String = tq.reason.unwrap_or_else(|| "taken down by the operator".into()).chars().take(500).collect();
    let (data_dir, now, doc_id) = (s.cfg.data_dir.clone(), s.clock.now(), id.clone());
    let done = plausible_id(&id) && db(&s, move |c| library::take_down(c, &data_dir, now, &doc_id, None, "admin-api", &reason)).await?;
    if !done {
        return Err(ApiError::not_found("library document"));
    }
    tracing::info!(document = %id, "taken down from the library by the operator");
    Ok(axum::Json(json!({"id": id, "object": "library_document", "deleted": true})))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_escaped_for_html_and_urls() {
        assert_eq!(esc("<a href=\"x\">'&'</a>"), "&lt;a href=&quot;x&quot;&gt;&#39;&amp;&#39;&lt;/a&gt;");
        assert_eq!(enc("Form 34A & <b>/é"), "Form+34A+%26+%3Cb%3E%2F%C3%A9");
    }

    #[test]
    fn numbers_sizes_and_dates_read_as_people_write_them() {
        assert_eq!((thousands(0), thousands(999), thousands(1000), thousands(1234567)), ("0".into(), "999".into(), "1,000".into(), "1,234,567".into()));
        assert_eq!((size(900), size(245_300), size(1_250_000)), ("900 bytes".into(), "245 KB".into(), "1.2 MB".into()));
        assert_eq!(when("2022-08-09T17:42:01").as_deref(), Some("9 Aug 2022, 17:42"));
        assert_eq!(when("2022-12-01").as_deref(), Some("1 Dec 2022"));
        assert_eq!(when("2022-13-01"), None);
        assert_eq!(and_list(&["a", "b", "c"]), "a, b and c");
    }

    #[test]
    fn matched_words_are_bold_and_the_rest_escaped() {
        let w = query_words("garissa 0070");
        assert_eq!(highlight("Form 34A — Garissa County, station 007032 <x>", &w), "Form 34A — <b>Garissa</b> County, station <b>007032</b> &lt;x&gt;");
        assert_eq!(highlight("a<b", &[]), "a&lt;b");
    }

    #[test]
    fn search_parameters_are_read_leniently_and_written_back() {
        let pairs = |v: &[(&str, &str)]| v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>();
        let p = Params::parse(&pairs(&[("q", " garissa "), ("form", "34a"), ("county", "7"), ("year", "2022"), ("sort", "date"), ("page", "3"), ("x", "y")]));
        assert_eq!(p, Params { q: "garissa".into(), form: Some("34A".into()), county: Some("007".into()), year: Some("2022".into()), by_date: true, page: 3 });
        assert_eq!(p.href(|q| q.page = 2), "/library/search?q=garissa&amp;form=34A&amp;county=007&amp;year=2022&amp;sort=date&amp;page=2");
        assert_eq!(p.href(|q| (q.form, q.county) = (None, None)), "/library/search?q=garissa&amp;year=2022&amp;sort=date");
        let bad = Params::parse(&pairs(&[("form", "<script>"), ("county", "99"), ("year", "22"), ("page", "-4")]));
        assert_eq!(bad, Params { page: 1, ..Default::default() });
        assert_eq!(Params::parse(&pairs(&[("page", "100000")])).page, MAX_PAGE);
        assert_eq!(Params::default().href(|_| {}), "/library/search");
    }

    #[test]
    fn ids_must_look_like_the_library_makes_them() {
        assert!(plausible_id(&crate::ids::new_id("doc")));
        assert!(!plausible_id("doc_../../etc"));
        assert!(!plausible_id("job_0123456789abcdef0123456789abcdef"));
    }
}
