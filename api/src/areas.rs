//! Elections, the register of polling stations, and the areas the library
//! is browsed by, as a commission's result-forms portal is: an election,
//! then Kenya, a county, a constituency, a county assembly ward, a polling
//! centre, and one row per station and position.
//!
//! An election (a general election, or a set of by-elections) contests
//! positions on dates, everywhere or in named areas. Its register lists the
//! polling stations by their 15-digit code (county 3, constituency 3, ward
//! 4, centre 3, stream 2, as KIEMS and the portal number them) and names
//! their areas. From the two the library knows every form the election
//! should have: its slots, one per station and position for Series A, one
//! per tallying area for Series B and C. So an area says "Reported X of Y"
//! and lists the stations still pending. Without a register an area counts
//! the forms it has, under their codes.
//!
//! A form belongs to the election that contests its position where it is
//! from on the date it was captured (or in its year); a form no election
//! claims is shown under its year.

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params, params_from_iter};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};

// ---------------------------------------------------------------- positions

/// An elective position, by the number of its forms.
#[derive(Debug, PartialEq, Eq)]
pub struct Position {
    /// as stored and in URLs: PRES, MNA, MCA, GOV, SEN, CWMNA
    pub code: &'static str,
    /// its forms' number: 34 to 39
    pub form: u32,
    /// as a filter or a table names it
    pub short: &'static str,
    /// in full
    pub name: &'static str,
    /// the series of its tally forms, each with the length of the code of
    /// the area it tallies
    pub tallies: &'static [(char, usize)],
}

/// The six positions of a general election, in the order of their forms.
pub const POSITIONS: [Position; 6] = [
    Position { code: "PRES", form: 34, short: "President", name: "President", tallies: &[('B', 6), ('C', 0)] },
    Position { code: "MNA", form: 35, short: "MNA", name: "Member of the National Assembly", tallies: &[('B', 6)] },
    Position { code: "MCA", form: 36, short: "MCA", name: "Member of the County Assembly", tallies: &[('B', 10)] },
    Position { code: "GOV", form: 37, short: "Governor", name: "Governor", tallies: &[('B', 6), ('C', 3)] },
    Position { code: "SEN", form: 38, short: "Senate", name: "Senator", tallies: &[('B', 6), ('C', 3)] },
    Position { code: "CWMNA", form: 39, short: "CWMNA", name: "County Woman Member of the National Assembly", tallies: &[('B', 6), ('C', 3)] },
];

/// The series of forms: a polling station's, a constituency's (or ward's)
/// tally, a county's (or the national) tally.
pub const SERIES: [(char, &str); 3] = [('A', "Polling station forms"), ('B', "Constituency and ward tallies"), ('C', "County and national tallies")];

/// A position by its code, its name or its forms' number ("mna",
/// "President", "35").
pub fn position(s: &str) -> Option<&'static Position> {
    let s = s.trim();
    POSITIONS.iter().find(|p| {
        p.code.eq_ignore_ascii_case(s)
            || p.short.eq_ignore_ascii_case(s)
            || p.name.eq_ignore_ascii_case(s)
            || s.parse::<u32>().ok() == Some(p.form)
            || (p.code == "SEN" && s.eq_ignore_ascii_case("senator"))
    })
}

/// Where a position sorts: by its forms' number.
pub fn position_rank(code: &str) -> usize {
    POSITIONS.iter().position(|p| p.code == code).unwrap_or(POSITIONS.len())
}

/// A form's position and series ("34A": President, A).
pub fn form_parts(form: &str) -> Option<(&'static Position, char)> {
    let f = form.trim().to_ascii_uppercase();
    let b = f.as_bytes();
    if b.len() != 3 || !b[0].is_ascii_digit() || !b[1].is_ascii_digit() || !matches!(b[2], b'A'..=b'C') {
        return None;
    }
    let p = position(&f[..2])?;
    Some((p, b[2] as char))
}

/// The length of the code of the area a form of `p` in `series` belongs
/// to: a station (15) for Series A; for a tally, the area it tallies.
pub fn area_len(p: &Position, series: char) -> Option<usize> {
    if series == 'A' { Some(15) } else { p.tallies.iter().find(|(s, _)| *s == series).map(|(_, l)| *l) }
}

/// A series letter ("a", "B").
pub fn series(s: &str) -> Option<char> {
    match s.trim() {
        "A" | "a" => Some('A'),
        "B" | "b" => Some('B'),
        "C" | "c" => Some('C'),
        _ => None,
    }
}

// ---------------------------------------------------------------- levels and codes

/// The lengths of the areas' codes, from Kenya down to a station.
pub const LEVELS: [usize; 6] = [0, 3, 6, 10, 13, 15];

/// The level's name, as the JSON says it.
pub fn level_key(len: usize) -> &'static str {
    match len {
        0 => "national",
        3 => "county",
        6 => "constituency",
        10 => "ward",
        13 => "centre",
        _ => "station",
    }
}

/// The level's name, as a page says it.
pub fn level_label(len: usize) -> &'static str {
    match len {
        0 => "Kenya",
        3 => "County",
        6 => "Constituency",
        10 => "County Assembly Ward",
        13 => "Polling Centre",
        _ => "Polling Station",
    }
}

/// The level below.
pub fn child_len(len: usize) -> Option<usize> {
    LEVELS.iter().position(|l| *l == len).and_then(|i| LEVELS.get(i + 1)).copied()
}

/// The level above.
pub fn parent_len(len: usize) -> Option<usize> {
    LEVELS.iter().position(|l| *l == len).filter(|i| *i > 0).map(|i| LEVELS[i - 1])
}

/// The code of the area named by URL segments ("001", "001", "0001"),
/// each of its level's width; None if they aren't.
pub fn code_of_segments(segs: &[&str]) -> Option<String> {
    let widths = [3, 3, 4, 3, 2];
    if segs.len() > widths.len() {
        return None;
    }
    let mut code = String::new();
    for (s, w) in segs.iter().zip(widths) {
        if s.len() != w || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        code.push_str(s);
    }
    Some(code)
}

/// An area's code as URL segments ("0010010001" → 001, 001, 0001).
pub fn segments(code: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut from = 0;
    for l in LEVELS[1..].iter().copied() {
        if code.len() < l {
            break;
        }
        out.push(&code[from..l]);
        from = l;
    }
    out
}

/// An area's code, dashed as the portal writes it ("001-001-0001").
pub fn dashed(code: &str) -> String {
    segments(code).join("-")
}

/// A code as an operator may write it ("001-001", "001 001 0001", "1")
/// made plain: digits only, its parts zero-padded to their widths when the
/// dashes say where they end. None if it isn't an area's code.
pub fn plain_code(s: &str) -> Option<String> {
    let s = s.trim();
    let code: String = if s.contains(['-', ' ', '/']) {
        let parts: Vec<&str> = s.split(['-', ' ', '/']).filter(|p| !p.is_empty()).collect();
        let widths = [3, 3, 4, 3, 2];
        if parts.len() > widths.len() {
            return None;
        }
        let mut c = String::new();
        for (p, w) in parts.iter().zip(widths) {
            if p.is_empty() || p.len() > w || !p.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            c.push_str(&format!("{p:0>w$}"));
        }
        c
    } else if (1..=2).contains(&s.len()) {
        // a county's number, its zeros lost to a spreadsheet
        format!("{s:0>3}")
    } else {
        s.to_string()
    };
    (LEVELS.contains(&code.len()) && code.bytes().all(|b| b.is_ascii_digit())).then_some(code)
}

/// The end of the range of codes starting with `prefix` (':' follows '9').
pub fn range_end(prefix: &str) -> String {
    format!("{prefix}:")
}

/// A name for an area the register doesn't name: the county's, or its
/// level and code ("Ward 0138").
pub fn code_name(code: &str) -> String {
    match code.len() {
        0 => "Kenya".into(),
        3 => crate::library::county_name(code).map(String::from).unwrap_or_else(|| format!("County {code}")),
        6 => format!("Constituency {}", &code[3..]),
        10 => format!("Ward {}", &code[6..]),
        13 => format!("Centre {}", &code[10..]),
        15 => format!("Stream {}", &code[13..]),
        _ => code.to_string(),
    }
}

// ---------------------------------------------------------------- file names

/// The portal's name of a form's file, F<form>-<county>-<constituency>-
/// <ward>-<centre>-<stream> (F35A-001-001-0001-001-02: Form 35A of stream
/// 02 of centre 001 of ward 0001 of constituency 001 of county 001); a
/// tally's name stops at the area it tallies (F35B-001-001, F34C). The form
/// ("35A") and the code, if `name` is one.
pub fn parse_portal_name(name: &str) -> Option<(String, String)> {
    let stem = stem(name);
    let up = stem.to_ascii_uppercase();
    let mut parts = up.strip_prefix('F')?.split('-');
    let form = parts.next()?;
    form_parts(form)?;
    let segs: Vec<&str> = parts.collect();
    let code = code_of_segments(&segs)?;
    Some((form.to_string(), code))
}

/// A KIEMS file name, 1_34_A_<station>_<kit>_<YYYYMMDD>_<HHMMSS> (or with
/// the form and its letter together, 1_34A_...): the form ("34A"), the
/// station's code and when it was captured ("2022-08-09T17:42:01").
pub fn parse_kiems_name(name: &str) -> Option<(String, String, String)> {
    let stem = stem(name);
    let p: Vec<&str> = stem.split('_').collect();
    let (form, rest) = match p.as_slice() {
        [e, f, s, rest @ ..] if e.len() == 1 && f.len() == 2 && s.len() == 1 => (format!("{f}{s}"), rest),
        [e, f, rest @ ..] if e.len() == 1 && f.len() == 3 => (f.to_string(), rest),
        _ => return None,
    };
    let [station, kit, d, t] = rest else { return None };
    let digits = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(station, 15) || kit.is_empty() || !digits(d, 8) || !digits(t, 6) {
        return None;
    }
    let (pos, series) = form_parts(&form)?;
    let at = format!("{}-{}-{}T{}:{}:{}", &d[..4], &d[4..6], &d[6..], &t[..2], &t[2..4], &t[4..]);
    Some((format!("{}{series}", pos.form), station.to_string(), at))
}

/// A file name without its folder and extension.
fn stem(name: &str) -> &str {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    match base.rsplit_once('.') {
        Some((s, ext)) if !s.is_empty() && ext.len() <= 5 && ext.bytes().all(|b| b.is_ascii_alphanumeric()) => s,
        _ => base,
    }
}

/// The portal's file name for a form ("F34A-001-001-0001-001-02"), when
/// its form and area are known.
pub fn portal_name(form: &str, area_code: &str) -> Option<String> {
    let (p, s) = form_parts(form)?;
    (area_len(p, s) == Some(area_code.len())).then(|| {
        let mut n = format!("F{}{s}", p.form);
        for seg in segments(area_code) {
            n.push('-');
            n.push_str(seg);
        }
        n
    })
}

// ---------------------------------------------------------------- elections

/// A position contested on a date, everywhere (no areas) or in the areas
/// named by their codes.
#[derive(Clone, Debug, PartialEq)]
pub struct Contest {
    pub position: &'static str,
    pub date: String,
    pub areas: Vec<String>,
}

impl Contest {
    /// How closely the contest covers `area`: the length of its area that
    /// holds it (0 when it is everywhere), or None.
    fn covers(&self, area: &str) -> Option<usize> {
        if self.areas.is_empty() {
            return Some(0);
        }
        self.areas.iter().filter(|a| area.starts_with(a.as_str()) || a.starts_with(area)).map(|a| a.len().min(area.len())).max()
    }
}

/// An election: one the operator loaded, or, for forms none claims, a
/// year's forms (kind "other").
#[derive(Clone, Debug)]
pub struct Election {
    pub id: String,
    pub name: String,
    /// general, by-election or other
    pub kind: String,
    pub is_default: bool,
    pub contests: Vec<Contest>,
    /// polling stations in its register (0: none loaded)
    pub stations: i64,
    pub updated_at: i64,
}

impl Election {
    /// Whether the operator loaded it (not a year's forms).
    pub fn listed(&self) -> bool {
        self.kind != "other"
    }

    /// Its contests' dates, earliest first.
    pub fn dates(&self) -> Vec<String> {
        self.contests.iter().map(|c| c.date.clone()).collect::<BTreeSet<_>>().into_iter().collect()
    }

    /// The positions it contests, in the order of their forms.
    pub fn positions(&self) -> Vec<&'static Position> {
        POSITIONS.iter().filter(|p| self.contests.iter().any(|c| c.position == p.code)).collect()
    }

    /// Its last contest's date, for ordering.
    fn last_date(&self) -> String {
        self.dates().pop().unwrap_or_default()
    }

    pub fn resource(&self) -> Value {
        json!({
            "id": self.id,
            "object": "library_election",
            "name": self.name,
            "kind": self.kind,
            "default": self.is_default,
            "dates": self.dates(),
            "positions": self.positions().iter().map(|p| p.code).collect::<Vec<_>>(),
            "contests": self.contests.iter().map(|c| json!({"position": c.position, "date": c.date, "areas": c.areas})).collect::<Vec<_>>(),
            "register": {"stations": self.stations},
            "links": {"html": format!("/library/elections/{}", self.id), "areas": format!("/v1/library/areas?election={}", self.id)},
        })
    }
}

/// Whether `id` can name an election the operator loads: a letter, then
/// letters, digits and dashes (so it never looks like a year's forms).
pub fn valid_id(id: &str) -> bool {
    let b = id.as_bytes();
    (2..=48).contains(&b.len()) && b[0].is_ascii_lowercase() && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
}

/// Whether `id` names a year's forms ("2022", "undated").
pub fn year_id(id: &str) -> bool {
    id == "undated" || (id.len() == 4 && id.bytes().all(|b| b.is_ascii_digit()))
}

/// A date as YYYY-MM-DD, if it is a real one.
pub fn valid_date(d: &str) -> bool {
    let b = d.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    let (Ok(y), Ok(m), Ok(day)) = (d[..4].parse::<i32>(), d[5..7].parse::<u8>(), d[8..].parse::<u8>()) else { return false };
    time::Month::try_from(m).ok().and_then(|m| time::Date::from_calendar_date(y, m, day).ok()).is_some()
}

/// Days from `a` to `b` (both YYYY-MM-DD).
fn days_between(a: &str, b: &str) -> Option<i64> {
    let d = |s: &str| -> Option<time::Date> {
        let m = time::Month::try_from(s.get(5..7)?.parse::<u8>().ok()?).ok()?;
        time::Date::from_calendar_date(s.get(..4)?.parse().ok()?, m, s.get(8..10)?.parse().ok()?).ok()
    };
    Some((d(b)? - d(a)?).whole_days())
}

/// A text value of a loaded file: trimmed, no control characters, at most
/// `max` characters.
fn clean(s: &str, what: &str, max: usize) -> std::result::Result<String, String> {
    let t = s.trim();
    if t.chars().any(char::is_control) {
        return Err(format!("{what} has a control character"));
    }
    if t.chars().count() > max {
        return Err(format!("{what} is longer than {max} characters"));
    }
    Ok(t.to_string())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ContestInput {
    position: String,
    date: String,
    #[serde(default)]
    areas: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ElectionInput {
    name: String,
    kind: String,
    #[serde(default)]
    default: bool,
    /// with `positions`: one contest of each position on this date
    date: Option<String>,
    #[serde(default)]
    positions: Vec<String>,
    /// with `date` and `positions`: where they are contested
    #[serde(default)]
    areas: Vec<String>,
    #[serde(default)]
    contests: Vec<ContestInput>,
}

/// The most contests an election may have.
const MAX_CONTESTS: usize = 5000;

/// An election from its JSON (API.md, "Elections").
pub fn election_from_json(id: &str, body: &[u8]) -> std::result::Result<Election, String> {
    let e: ElectionInput = serde_json::from_slice(body).map_err(|e| format!("not an election: {e}"))?;
    let mut raw: Vec<(String, String, Vec<String>)> = Vec::new();
    if e.date.is_some() || !e.positions.is_empty() {
        let date = e.date.clone().ok_or("positions need a date")?;
        if e.positions.is_empty() {
            return Err("a date needs positions".into());
        }
        for p in &e.positions {
            raw.push((p.clone(), date.clone(), e.areas.clone()));
        }
    } else if !e.areas.is_empty() {
        return Err("areas go with a date and positions, or in each contest".into());
    }
    raw.extend(e.contests.into_iter().map(|c| (c.position, c.date, c.areas)));
    election(id, &e.name, &e.kind, e.default, raw)
}

/// An election from CSV: a header, then one row per contest and area
/// (name, kind, position, date, area; an empty area is everywhere; and an
/// optional default column), name and kind the same on every row.
pub fn election_from_csv(id: &str, body: &[u8]) -> std::result::Result<Election, String> {
    let rows = csv(body)?;
    let t = Table::new(&rows, &["name", "kind", "position", "date"], &["area", "default", "election"])?;
    let (mut name, mut kind, mut default) = (None::<String>, None::<String>, None::<bool>);
    let mut raw: Vec<(String, String, Vec<String>)> = Vec::new();
    for (line, r) in t.rows() {
        if let Some(e) = t.get(r, "election").filter(|e| !e.is_empty() && *e != id) {
            return Err(format!("line {line}: election {e:?} is not {id:?}"));
        }
        let same = |slot: &mut Option<String>, v: &str, what: &str| -> std::result::Result<(), String> {
            match slot {
                Some(s) if s != v => Err(format!("line {line}: the {what} differs from the first row's")),
                Some(_) => Ok(()),
                None => {
                    *slot = Some(v.to_string());
                    Ok(())
                }
            }
        };
        same(&mut name, t.get(r, "name").unwrap_or(""), "name")?;
        same(&mut kind, t.get(r, "kind").unwrap_or(""), "kind")?;
        let d = match t.get(r, "default").unwrap_or("").to_ascii_lowercase().as_str() {
            "" | "no" | "false" | "0" => false,
            "yes" | "true" | "1" => true,
            v => return Err(format!("line {line}: default is yes or no, not {v:?}")),
        };
        if default.is_some_and(|x| x != d) {
            return Err(format!("line {line}: default differs from the first row's"));
        }
        default = Some(d);
        let area = t.get(r, "area").unwrap_or("");
        raw.push((t.get(r, "position").unwrap_or("").into(), t.get(r, "date").unwrap_or("").into(), if area.is_empty() { vec![] } else { vec![area.into()] }));
    }
    let (Some(name), Some(kind)) = (name, kind) else { return Err("the file has no contests".into()) };
    // rows of one position and date are one contest in all their areas
    let mut merged: Vec<(String, String, Vec<String>)> = Vec::new();
    for (p, d, a) in raw {
        match merged.iter_mut().find(|(mp, md, ma)| mp.eq_ignore_ascii_case(&p) && *md == d && !ma.is_empty() && !a.is_empty()) {
            Some(m) => m.2.extend(a),
            None => merged.push((p, d, a)),
        }
    }
    election(id, &name, &kind, default.unwrap_or(false), merged)
}

/// An election checked: its id, name and kind, and contests of known
/// positions on real dates in areas named by their codes, no two of one
/// position in one area; a by-election names the areas of each contest.
fn election(id: &str, name: &str, kind: &str, is_default: bool, raw: Vec<(String, String, Vec<String>)>) -> std::result::Result<Election, String> {
    if !valid_id(id) {
        return Err("an election's id is 2 to 48 lowercase letters, digits and dashes, starting with a letter (ge-2022)".into());
    }
    let name = clean(name, "the name", 120)?;
    if name.is_empty() {
        return Err("an election needs a name".into());
    }
    if !matches!(kind, "general" | "by-election") {
        return Err("kind is \"general\" or \"by-election\"".into());
    }
    if raw.is_empty() {
        return Err("an election needs at least one contest: a position and a date".into());
    }
    if raw.len() > MAX_CONTESTS {
        return Err(format!("an election has at most {MAX_CONTESTS} contests"));
    }
    let mut contests: Vec<Contest> = Vec::new();
    let mut seen: BTreeSet<(&'static str, String)> = BTreeSet::new();
    for (p, d, areas) in raw {
        let pos = position(&p).ok_or_else(|| format!("{p:?} is not a position: PRES, MNA, MCA, GOV, SEN or CWMNA"))?;
        if !valid_date(&d) {
            return Err(format!("{d:?} is not a date (YYYY-MM-DD)"));
        }
        let mut codes = Vec::new();
        for a in &areas {
            let c = plain_code(a).filter(|c| !c.is_empty()).ok_or_else(|| format!("{a:?} is not an area's code (county 001, constituency 001-001, ward 001-001-0001, ...)"))?;
            if !codes.contains(&c) {
                codes.push(c);
            }
        }
        if kind == "by-election" && codes.is_empty() {
            return Err(format!("a by-election names the areas of each contest ({} on {d} names none)", pos.code));
        }
        for c in if codes.is_empty() { vec![String::new()] } else { codes.clone() } {
            if !seen.insert((pos.code, c.clone())) {
                return Err(format!("{} is contested twice in {}", pos.code, if c.is_empty() { "Kenya".into() } else { dashed(&c) }));
            }
        }
        codes.sort();
        contests.push(Contest { position: pos.code, date: d, areas: codes });
    }
    Ok(Election { id: id.into(), name, kind: kind.into(), is_default, contests, stations: 0, updated_at: 0 })
}

fn election_row(r: &rusqlite::Row) -> rusqlite::Result<Election> {
    let raw: String = r.get(4)?;
    let v: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
    let contests = v
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| {
            Some(Contest {
                position: position(c["position"].as_str()?)?.code,
                date: c["date"].as_str()?.to_string(),
                areas: c["areas"].as_array().into_iter().flatten().filter_map(|a| a.as_str().map(String::from)).collect(),
            })
        })
        .collect();
    Ok(Election { id: r.get(0)?, name: r.get(1)?, kind: r.get(2)?, is_default: r.get::<_, i64>(3)? != 0, contests, stations: r.get(5)?, updated_at: r.get(6)? })
}

const ELECTION_SELECT: &str = "SELECT e.id, e.name, e.kind, e.is_default, e.contests_json,
       (SELECT COUNT(*) FROM library_stations s WHERE s.election_id = e.id), e.updated_at FROM library_elections e";

/// The elections the operator loaded: the default first, then the latest.
pub fn listed_elections(conn: &Connection) -> Result<Vec<Election>> {
    let mut v: Vec<Election> = conn.prepare(ELECTION_SELECT)?.query_map([], election_row)?.collect::<rusqlite::Result<_>>()?;
    v.sort_by(|a, b| b.is_default.cmp(&a.is_default).then_with(|| b.last_date().cmp(&a.last_date())).then_with(|| a.id.cmp(&b.id)));
    Ok(v)
}

/// The election ids documents have, read by skipping through the index.
fn doc_election_ids(conn: &Connection) -> Result<Vec<String>> {
    let mut st = conn.prepare_cached("SELECT election_id FROM library_docs WHERE election_id > ?1 ORDER BY election_id LIMIT 1")?;
    let mut out = Vec::new();
    let mut last = String::new();
    while let Some(id) = st.query_row([&last], |r| r.get::<_, String>(0)).optional()? {
        last = id.clone();
        out.push(id);
    }
    Ok(out)
}

/// A year's forms, as an election.
fn year_election(id: &str) -> Election {
    let name = if id == "undated" { "Undated forms".to_string() } else { format!("Forms of {id}") };
    Election { id: id.into(), name, kind: "other".into(), is_default: false, contests: vec![], stations: 0, updated_at: 0 }
}

/// Every election to browse: those loaded, then the years of forms none
/// claims, latest first.
pub fn elections(conn: &Connection) -> Result<Vec<Election>> {
    let mut v = listed_elections(conn)?;
    let mut years: Vec<String> = doc_election_ids(conn)?.into_iter().filter(|id| year_id(id)).collect();
    years.sort_by(|a, b| (b != "undated").cmp(&(a != "undated")).then(b.cmp(a)));
    v.extend(years.iter().map(|y| year_election(y)));
    Ok(v)
}

/// The election the library opens on: the one marked default, else the
/// latest loaded, else the latest year's forms.
pub fn default_election(all: &[Election]) -> Option<&Election> {
    all.first()
}

/// One election to browse, by its id.
pub fn find_election(conn: &Connection, id: &str) -> Result<Option<Election>> {
    if year_id(id) {
        let has: bool = conn.query_row("SELECT EXISTS (SELECT 1 FROM library_docs WHERE election_id = ?1)", [id], |r| r.get(0))?;
        return Ok(has.then(|| year_election(id)));
    }
    Ok(conn.query_row(&format!("{ELECTION_SELECT} WHERE e.id = ?1"), [id], election_row).optional()?)
}

// ---------------------------------------------------------------- the generation

/// A number that changes whenever what the browse pages show may have.
pub fn generation(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("SELECT value FROM library_meta WHERE key = 'generation'", [], |r| r.get(0))?)
}

/// A number that changes only when something leaves the library or the
/// operator changes an election or register (not when a form is added):
/// a page built before it changed is never shown again.
pub fn withdrawn(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("SELECT value FROM library_meta WHERE key = 'withdrawn'", [], |r| r.get(0))?)
}

/// Change both (documents change them themselves, by triggers).
pub fn bump(conn: &Connection) -> Result<()> {
    conn.execute("UPDATE library_meta SET value = value + 1 WHERE key IN ('generation', 'withdrawn')", [])?;
    Ok(())
}

// ---------------------------------------------------------------- where a form belongs

/// What a document says of where and when it is from.
#[derive(Clone, Debug, Default)]
pub struct DocKey {
    pub position: Option<String>,
    pub area_code: Option<String>,
    pub captured_at: Option<String>,
    pub year: Option<String>,
}

/// The election a document belongs to, and its contest's date: the one
/// that contests its position where it is from, captured within 30 days of
/// the contest (or in its year; or, with no date, the default election,
/// else the latest); the most closely placed contest of it. Else its
/// year's forms, and the day it was captured.
pub fn match_election(listed: &[Election], k: &DocKey) -> (String, Option<String>) {
    let day = k.captured_at.as_deref().and_then(|c| c.get(..10)).filter(|d| valid_date(d));
    let year = k.year.as_deref().filter(|y| y.len() == 4).or(day.map(|d| &d[..4]));
    // (how the date matches, how closely the area does, nearness, default, election's last date)
    type Rank = (u8, usize, i64, bool, String);
    let mut best: Option<(Rank, &Election, &Contest)> = None;
    if let (Some(pos), Some(area)) = (k.position.as_deref(), k.area_code.as_deref()) {
        for e in listed {
            for c in e.contests.iter().filter(|c| c.position == pos) {
                let Some(spec) = c.covers(area) else { continue };
                let (fit, near) = match (day, year) {
                    (Some(d), _) => match days_between(&c.date, d) {
                        Some(n) if (-1..=30).contains(&n) => (3, -n.abs()),
                        _ => continue,
                    },
                    (None, Some(y)) if c.date.starts_with(y) => (2, 0),
                    (None, Some(_)) => continue,
                    (None, None) => (1, 0),
                };
                let score = (fit, spec, near, e.is_default, e.last_date());
                if best.as_ref().is_none_or(|(b, _, _)| score > *b) {
                    best = Some((score, e, c));
                }
            }
        }
    }
    match best {
        Some((_, e, c)) => (e.id.clone(), Some(c.date.clone())),
        None => (year.map(String::from).unwrap_or_else(|| "undated".into()), day.map(String::from)),
    }
}

/// Place every document in its election; the elections whose documents
/// changed (those they left and joined).
pub fn reassign_all(conn: &Connection) -> Result<BTreeSet<String>> {
    let listed = listed_elections(conn)?;
    let rows: Vec<(String, DocKey, Option<String>, Option<String>)> = conn
        .prepare("SELECT id, position, area_code, captured_at, year, election_id, election_date FROM library_docs")?
        .query_map([], |r| Ok((r.get(0)?, DocKey { position: r.get(1)?, area_code: r.get(2)?, captured_at: r.get(3)?, year: r.get(4)? }, r.get(5)?, r.get(6)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let mut changed = BTreeSet::new();
    let mut up = conn.prepare("UPDATE library_docs SET election_id = ?2, election_date = ?3 WHERE id = ?1")?;
    for (id, key, old, old_date) in rows {
        let (e, d) = match_election(&listed, &key);
        if old.as_deref() != Some(e.as_str()) || old_date != d {
            up.execute(params![id, e, d])?;
            changed.extend(old);
            changed.insert(e);
        }
    }
    Ok(changed)
}

/// Place one document (just published) in its election, and let it report
/// its slot if that is still pending.
pub fn place_doc(conn: &Connection, doc_id: &str) -> Result<()> {
    let listed = listed_elections(conn)?;
    let (key, series): (DocKey, Option<String>) = conn.query_row("SELECT position, area_code, captured_at, year, series FROM library_docs WHERE id = ?1", [doc_id], |r| {
        Ok((DocKey { position: r.get(0)?, area_code: r.get(1)?, captured_at: r.get(2)?, year: r.get(3)? }, r.get(4)?))
    })?;
    let (e, d) = match_election(&listed, &key);
    conn.execute("UPDATE library_docs SET election_id = ?2, election_date = ?3 WHERE id = ?1", params![doc_id, e, d])?;
    if let (Some(s), Some(p), Some(a)) = (series, key.position, key.area_code) {
        conn.execute(
            "UPDATE library_slots SET doc_id = ?1 WHERE election_id = ?2 AND series = ?3 AND area_code = ?4 AND position = ?5 AND doc_id IS NULL",
            params![doc_id, e, s, a, p],
        )?;
    }
    Ok(())
}

/// Before a document goes: the slot it reported is reported by another
/// copy, if there is one, else pending again.
pub fn unlink_doc(conn: &Connection, doc_id: &str) -> Result<()> {
    conn.execute(
        "UPDATE library_slots SET doc_id = (SELECT d.id FROM library_docs d WHERE d.election_id = library_slots.election_id AND d.series = library_slots.series
             AND d.area_code = library_slots.area_code AND d.position = library_slots.position AND d.id != ?1 ORDER BY d.published_at, d.id LIMIT 1)
         WHERE doc_id = ?1",
        [doc_id],
    )?;
    Ok(())
}

/// Let each of an election's slots be reported by its first document.
pub fn link_slots(conn: &Connection, election: &str) -> Result<()> {
    conn.execute(
        "UPDATE library_slots SET doc_id = (SELECT d.id FROM library_docs d WHERE d.election_id = library_slots.election_id AND d.series = library_slots.series
             AND d.area_code = library_slots.area_code AND d.position = library_slots.position ORDER BY d.published_at, d.id LIMIT 1)
         WHERE election_id = ?1",
        [election],
    )?;
    Ok(())
}

/// Make an election's slots again from its contests and its register: for
/// each contest, every station of its areas (Series A) and every area of
/// theirs its tallies count (B, C); where contests of a position overlap,
/// the more closely placed one's date.
pub fn rebuild_slots(conn: &Connection, e: &Election) -> Result<()> {
    conn.execute("DELETE FROM library_slots WHERE election_id = ?1", [&e.id])?;
    let mut work: Vec<(&Contest, &str)> = Vec::new();
    for c in &e.contests {
        if c.areas.is_empty() {
            work.push((c, ""));
        } else {
            work.extend(c.areas.iter().map(|a| (c, a.as_str())));
        }
    }
    work.sort_by_key(|(_, a)| a.len());
    let insert = |distinct: &str| {
        format!(
            "INSERT OR REPLACE INTO library_slots (election_id, series, area_code, position, election_date)
             SELECT {distinct} ?1, ?2, substr(code, 1, ?3), ?4, ?5 FROM library_stations WHERE election_id = ?1 AND code >= ?6 AND code < ?7"
        )
    };
    let (mut stations, mut tallies) = (conn.prepare(&insert(""))?, conn.prepare(&insert("DISTINCT"))?);
    for (c, area) in work {
        let Some(p) = position(c.position) else { continue };
        let mut series: Vec<(char, usize)> = vec![('A', 15)];
        series.extend(p.tallies.iter().copied());
        for (s, len) in series {
            let st = if s == 'A' { &mut stations } else { &mut tallies };
            st.execute(params![e.id, s.to_string(), len as i64, p.code, c.date, area, range_end(area)])?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- loading

/// What saving an election did.
pub fn save_election(conn: &mut Connection, now: i64, e: &Election) -> Result<Value> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let contests: Vec<Value> = e.contests.iter().map(|c| json!({"position": c.position, "date": c.date, "areas": c.areas})).collect();
    if e.is_default {
        tx.execute("UPDATE library_elections SET is_default = 0 WHERE id != ?1", [&e.id])?;
    }
    tx.execute(
        "INSERT INTO library_elections (id, name, kind, is_default, contests_json, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT (id) DO UPDATE SET name = excluded.name, kind = excluded.kind, is_default = excluded.is_default, contests_json = excluded.contests_json, updated_at = excluded.updated_at",
        params![e.id, e.name, e.kind, e.is_default as i64, Value::Array(contests).to_string(), now],
    )?;
    let saved = find_election(&tx, &e.id)?.ok_or_else(|| anyhow::anyhow!("the election was not saved"))?;
    rebuild_slots(&tx, &saved)?;
    let mut changed = reassign_all(&tx)?;
    changed.insert(e.id.clone());
    relink(&tx, &changed)?;
    bump(&tx)?;
    crate::audit::record(&tx, now, None, "admin-api", "library.election_saved", &json!({"election": e.id, "contests": e.contests.len()}))?;
    let out = election_report(&tx, &saved)?;
    tx.commit()?;
    Ok(out)
}

/// Delete an election, its register and its slots; its documents go to
/// another election or their year's forms. Whether it was there.
pub fn delete_election(conn: &mut Connection, now: i64, id: &str) -> Result<bool> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    if tx.execute("DELETE FROM library_elections WHERE id = ?1", [id])? == 0 {
        return Ok(false);
    }
    let changed = reassign_all(&tx)?;
    relink(&tx, &changed)?;
    bump(&tx)?;
    crate::audit::record(&tx, now, None, "admin-api", "library.election_deleted", &json!({"election": id}))?;
    tx.commit()?;
    Ok(true)
}

/// Link the slots of, and retitle the documents of, the elections named.
fn relink(conn: &Connection, elections: &BTreeSet<String>) -> Result<()> {
    for id in elections {
        if !year_id(id) {
            link_slots(conn, id)?;
        }
        crate::library::retitle(conn, id)?;
    }
    Ok(())
}

/// An election as saved, with what it expects and has.
fn election_report(conn: &Connection, e: &Election) -> Result<Value> {
    let mut v = e.resource();
    let mut expected = serde_json::Map::new();
    for (s, _) in SERIES {
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM library_slots WHERE election_id = ?1 AND series = ?2", params![e.id, s.to_string()], |r| r.get(0))?;
        expected.insert(s.to_string(), json!(n));
    }
    let reported: i64 = conn.query_row("SELECT COUNT(*) FROM library_slots WHERE election_id = ?1 AND doc_id IS NOT NULL", [&e.id], |r| r.get(0))?;
    let documents: i64 = conn.query_row("SELECT COUNT(*) FROM library_docs WHERE election_id = ?1", [&e.id], |r| r.get(0))?;
    v["expected_forms"] = Value::Object(expected);
    v["reported_forms"] = json!(reported);
    v["documents"] = json!(documents);
    Ok(v)
}

/// A polling station of a register.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Station {
    /// 15 digits
    pub code: String,
    pub county: Option<String>,
    pub constituency: Option<String>,
    pub ward: Option<String>,
    pub centre: Option<String>,
    /// the station's own name ("BOMU PRIMARY SCHOOL 01")
    pub name: Option<String>,
    pub voters: Option<i64>,
}

/// The most stations a register may hold.
pub const MAX_STATIONS: usize = 200_000;

/// The columns of a register: a station's code, whole or in its parts,
/// and the names of its areas.
const REGISTER_COLUMNS: [&str; 13] = [
    "station_code",
    "county_code",
    "constituency_code",
    "ward_code",
    "centre_code",
    "stream_code",
    "county_name",
    "constituency_name",
    "ward_name",
    "centre_name",
    "station_name",
    "registered_voters",
    "election",
];

/// A station from its fields (by column name).
fn station(get: &dyn Fn(&str) -> Option<String>, at: &str) -> std::result::Result<Station, String> {
    let pad = |v: String, w: usize, what: &str| -> std::result::Result<String, String> {
        let v = v.trim().to_string();
        if v.is_empty() || v.len() > w || !v.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("{at}: {what} is {w} digits, not {v:?}"));
        }
        Ok(format!("{v:0>w$}"))
    };
    let code = match get("station_code").filter(|v| !v.trim().is_empty()) {
        Some(c) => pad(c, 15, "station_code")?,
        None => {
            let mut c = String::new();
            for (k, w) in [("county_code", 3), ("constituency_code", 3), ("ward_code", 4), ("centre_code", 3), ("stream_code", 2)] {
                c.push_str(&pad(get(k).ok_or_else(|| format!("{at}: no station_code, and no {k}"))?, w, k)?);
            }
            c
        }
    };
    let name = |k: &str| -> std::result::Result<Option<String>, String> {
        match get(k) {
            None => Ok(None),
            Some(v) => Ok(Some(clean(&v, &format!("{at}: {k}"), 200)?).filter(|s| !s.is_empty())),
        }
    };
    let voters = match get("registered_voters").map(|v| v.trim().replace(',', "")).filter(|v| !v.is_empty()) {
        None => None,
        Some(v) => Some(v.parse::<i64>().ok().filter(|n| *n >= 0).ok_or_else(|| format!("{at}: registered_voters is a whole number, not {v:?}"))?),
    };
    Ok(Station {
        code,
        county: name("county_name")?,
        constituency: name("constituency_name")?,
        ward: name("ward_name")?,
        centre: name("centre_name")?,
        name: name("station_name")?,
        voters,
    })
}

/// A register from CSV (API.md, "The register").
pub fn register_from_csv(body: &[u8]) -> std::result::Result<Vec<Station>, String> {
    let rows = csv(body)?;
    let t = Table::new(&rows, &[], &REGISTER_COLUMNS)?;
    let mut out = Vec::new();
    for (line, r) in t.rows() {
        let get = |k: &str| t.get(r, k).map(String::from);
        out.push(station(&get, &format!("line {line}"))?);
        if out.len() > MAX_STATIONS {
            return Err(format!("a register has at most {MAX_STATIONS} stations"));
        }
    }
    Ok(out)
}

/// A register from JSON: an array of stations, or {"stations": [...]},
/// each an object of the CSV's columns (codes as strings or numbers).
pub fn register_from_json(body: &[u8]) -> std::result::Result<Vec<Station>, String> {
    let v: Value = serde_json::from_slice(body).map_err(|e| format!("not JSON: {e}"))?;
    let list = match &v {
        Value::Array(a) => a,
        Value::Object(o) if o.len() == 1 && o.contains_key("stations") => o["stations"].as_array().ok_or("stations is an array")?,
        _ => return Err("a register is an array of stations, or {\"stations\": [...]}".into()),
    };
    if list.len() > MAX_STATIONS {
        return Err(format!("a register has at most {MAX_STATIONS} stations"));
    }
    let mut out = Vec::with_capacity(list.len());
    for (i, s) in list.iter().enumerate() {
        let o = s.as_object().ok_or_else(|| format!("station {}: not an object", i + 1))?;
        if let Some(k) = o.keys().find(|k| !REGISTER_COLUMNS.contains(&k.as_str())) {
            return Err(format!("station {}: unknown field {k:?}", i + 1));
        }
        let get = |k: &str| match o.get(k) {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Number(n)) => Some(n.to_string()),
            _ => None,
        };
        out.push(station(&get, &format!("station {}", i + 1))?);
    }
    Ok(out)
}

/// Replace an election's register: its stations, the names of their
/// areas, its slots; what it now holds.
pub fn load_register(conn: &mut Connection, now: i64, election: &str, stations: &[Station]) -> std::result::Result<Value, RegisterError> {
    let mut seen = BTreeSet::new();
    for s in stations {
        if !seen.insert(&s.code) {
            return Err(RegisterError::Invalid(format!("station {} is listed twice", dashed(&s.code))));
        }
    }
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let Some(e) = find_election(&tx, election)?.filter(Election::listed) else { return Err(RegisterError::NoElection) };
    for t in ["library_slots", "library_areas", "library_stations"] {
        tx.execute(&format!("DELETE FROM {t} WHERE election_id = ?1"), [election])?;
    }
    // each area's name (the first given) and how many stations it has
    let mut areas: BTreeMap<String, (Option<&str>, i64)> = BTreeMap::new();
    let mut conflicts = 0;
    {
        let mut ins = tx.prepare("INSERT INTO library_stations (election_id, code, name, voters) VALUES (?1, ?2, ?3, ?4)")?;
        for s in stations {
            let name = s.name.clone().or_else(|| s.centre.as_ref().map(|c| format!("{c} {}", &s.code[13..])));
            ins.execute(params![election, s.code, name, s.voters])?;
            for (len, n) in [(3, &s.county), (6, &s.constituency), (10, &s.ward), (13, &s.centre)] {
                let a = areas.entry(s.code[..len].to_string()).or_insert((None, 0));
                a.1 += 1;
                match (a.0, n.as_deref()) {
                    (None, Some(n)) => a.0 = Some(n),
                    (Some(had), Some(n)) if had != n => conflicts += 1,
                    _ => {}
                }
            }
        }
    }
    {
        let mut ins = tx.prepare("INSERT INTO library_areas (election_id, level, code, name, stations) VALUES (?1, ?2, ?3, ?4, ?5)")?;
        for (code, (name, n)) in &areas {
            ins.execute(params![election, code.len() as i64, code, name.map(String::from).unwrap_or_else(|| code_name(code)), n])?;
        }
    }
    let e = Election { stations: stations.len() as i64, ..e };
    rebuild_slots(&tx, &e)?;
    link_slots(&tx, election)?;
    crate::library::retitle(&tx, election)?;
    bump(&tx)?;
    crate::audit::record(&tx, now, None, "admin-api", "library.register_loaded", &json!({"election": election, "stations": stations.len()}))?;
    let count = |len: usize| areas.keys().filter(|c| c.len() == len).count();
    let mut out = election_report(&tx, &e)?;
    tx.commit()?;
    out["object"] = json!("library_register");
    out["areas"] = json!({"counties": count(3), "constituencies": count(6), "wards": count(10), "centres": count(13)});
    out["name_conflicts"] = json!(conflicts);
    Ok(out)
}

/// Why a register was not loaded.
#[derive(Debug, thiserror::Error)]
pub enum RegisterError {
    #[error("no such election")]
    NoElection,
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Db(#[from] anyhow::Error),
}

impl From<rusqlite::Error> for RegisterError {
    fn from(e: rusqlite::Error) -> Self {
        RegisterError::Db(e.into())
    }
}

// ---------------------------------------------------------------- CSV

/// The records of a CSV file (RFC 4180: quoted fields, doubled quotes,
/// CRLF or LF; a byte-order mark is skipped), blank lines left out.
pub fn csv(body: &[u8]) -> std::result::Result<Vec<Vec<String>>, String> {
    let text = std::str::from_utf8(body).map_err(|_| "the CSV is not UTF-8".to_string())?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut rows: Vec<Vec<String>> = Vec::new();
    let (mut row, mut field) = (Vec::new(), String::new());
    let (mut quoted, mut was_quoted) = (false, false);
    let mut chars = text.chars().peekable();
    let end_row = |row: &mut Vec<String>, field: &mut String, was_quoted: &mut bool, rows: &mut Vec<Vec<String>>| {
        row.push(std::mem::take(field));
        let r = std::mem::take(row);
        if !(r.len() == 1 && r[0].is_empty() && !*was_quoted) {
            rows.push(r);
        }
        *was_quoted = false;
    };
    while let Some(c) = chars.next() {
        if quoted {
            match c {
                '"' if chars.peek() == Some(&'"') => {
                    chars.next();
                    field.push('"');
                }
                '"' => quoted = false,
                _ => field.push(c),
            }
            continue;
        }
        match c {
            '"' if field.is_empty() => {
                quoted = true;
                was_quoted = true;
            }
            ',' => {
                row.push(std::mem::take(&mut field));
                was_quoted = false;
            }
            '\r' if chars.peek() == Some(&'\n') => {}
            '\n' | '\r' => end_row(&mut row, &mut field, &mut was_quoted, &mut rows),
            _ => field.push(c),
        }
    }
    if quoted {
        return Err("the CSV ends inside a quoted field".into());
    }
    if !field.is_empty() || !row.is_empty() || was_quoted {
        end_row(&mut row, &mut field, &mut was_quoted, &mut rows);
    }
    Ok(rows)
}

/// A CSV file read by its header's column names.
struct Table<'a> {
    rows: &'a [Vec<String>],
    cols: HashMap<String, usize>,
}

impl<'a> Table<'a> {
    fn new(rows: &'a [Vec<String>], required: &[&str], known: &[&str]) -> std::result::Result<Table<'a>, String> {
        let header = rows.first().ok_or("the CSV is empty")?;
        let mut cols = HashMap::new();
        for (i, h) in header.iter().enumerate() {
            let k = h.trim().to_ascii_lowercase();
            if !required.contains(&k.as_str()) && !known.contains(&k.as_str()) {
                return Err(format!("unknown column {:?} (the columns are {})", h.trim(), required.iter().chain(known).copied().collect::<Vec<_>>().join(", ")));
            }
            if cols.insert(k.clone(), i).is_some() {
                return Err(format!("column {k:?} appears twice"));
            }
        }
        if let Some(m) = required.iter().find(|k| !cols.contains_key(**k)) {
            return Err(format!("the CSV has no {m:?} column"));
        }
        Ok(Table { rows, cols })
    }

    /// The data rows, with their line numbers (the header is line 1).
    fn rows(&self) -> impl Iterator<Item = (usize, &'a Vec<String>)> {
        self.rows.iter().enumerate().skip(1).map(|(i, r)| (i + 1, r))
    }

    fn get<'r>(&self, row: &'r [String], col: &str) -> Option<&'r str> {
        self.cols.get(col).and_then(|i| row.get(*i)).map(|s| s.trim())
    }
}

// ---------------------------------------------------------------- names

/// The names of areas and stations, by their codes: the register's of
/// `election`, else another election's, else their codes'.
pub fn names(conn: &Connection, election: &str, codes: &[&str]) -> Result<HashMap<String, String>> {
    let mut out: HashMap<String, String> = HashMap::new();
    let mut area = conn.prepare_cached("SELECT name FROM library_areas WHERE level = ?1 AND code = ?2 ORDER BY (election_id = ?3) DESC LIMIT 1")?;
    let mut station = conn.prepare_cached("SELECT name FROM library_stations WHERE code = ?1 AND name IS NOT NULL ORDER BY (election_id = ?2) DESC LIMIT 1")?;
    for c in codes {
        if out.contains_key(*c) {
            continue;
        }
        let found: Option<String> = match c.len() {
            0 => None,
            15 => station.query_row(params![c, election], |r| r.get(0)).optional()?,
            l => area.query_row(params![l as i64, c, election], |r| r.get(0)).optional()?.filter(|n: &String| !n.is_empty()),
        };
        let name = match (found, c.len()) {
            (Some(n), _) => n,
            // a station the register doesn't name: its centre's name and stream
            (None, 15) => match area.query_row(params![13, &c[..13], election], |r| r.get::<_, String>(0)).optional()? {
                Some(centre) => format!("{centre} {}", &c[13..]),
                None => code_name(c),
            },
            (None, _) => code_name(c),
        };
        out.insert(c.to_string(), name);
    }
    Ok(out)
}

/// Every name of an election's register, by code.
pub fn all_names(conn: &Connection, election: &str) -> Result<HashMap<String, String>> {
    let mut out: HashMap<String, String> = HashMap::new();
    let mut st = conn.prepare("SELECT code, name FROM library_areas WHERE election_id = ?1")?;
    for r in st.query_map([election], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (c, n) = r?;
        out.insert(c, n);
    }
    let mut st = conn.prepare("SELECT code, name FROM library_stations WHERE election_id = ?1 AND name IS NOT NULL")?;
    for r in st.query_map([election], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (c, n) = r?;
        out.insert(c, n);
    }
    Ok(out)
}

// ---------------------------------------------------------------- browsing

/// What a browse page shows of an election: a series (A unless asked), and
/// maybe one position and one date.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Filter {
    pub position: Option<&'static str>,
    pub series: char,
    pub date: Option<String>,
}

impl Default for Filter {
    fn default() -> Self {
        Filter { position: None, series: 'A', date: None }
    }
}

/// Forms reported, and expected (with a register).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    /// expected forms that a document reports (with a register), or
    /// documents (without)
    pub reported: i64,
    /// the forms expected (None without a register)
    pub expected: Option<i64>,
    /// documents no expected form is reported by: a second copy, or a form
    /// of a station or area the register doesn't list
    pub other: i64,
}

impl Count {
    fn add(&mut self, o: &Count) {
        self.reported += o.reported;
        self.other += o.other;
        self.expected = match (self.expected, o.expected) {
            (None, None) => None,
            (a, b) => Some(a.unwrap_or(0) + b.unwrap_or(0)),
        };
    }

    pub fn is_empty(&self) -> bool {
        self.reported == 0 && self.other == 0 && self.expected.unwrap_or(0) == 0
    }

    /// The share reported, in hundredths of a percent.
    pub fn basis_points(&self) -> Option<i64> {
        self.expected.filter(|e| *e > 0).map(|e| (self.reported * 10_000 + e / 2) / e)
    }

    pub fn to_value(&self) -> Value {
        json!({"reported": self.reported, "expected": self.expected, "other": self.other,
               "percent": self.basis_points().map(|b| b as f64 / 100.0)})
    }
}

/// A child area, with its counts.
#[derive(Clone, Debug)]
pub struct Child {
    pub code: String,
    pub name: String,
    pub count: Count,
}

/// A form of an area's table: expected (with or without a document) or a
/// document no slot expects.
#[derive(Clone, Debug)]
pub struct FormRow {
    pub area_code: String,
    pub name: String,
    pub position: Option<&'static str>,
    pub date: Option<String>,
    pub doc: Option<DocRef>,
    /// whether a slot expects it
    pub expected: bool,
}

/// A document, as a table links to it.
#[derive(Clone, Debug)]
pub struct DocRef {
    pub id: String,
    pub title: String,
    pub form: Option<String>,
    pub pdf_bytes: i64,
}

/// An area of an election, as its page shows it.
#[derive(Clone, Debug)]
pub struct AreaView {
    pub election: Election,
    pub code: String,
    pub name: String,
    /// Kenya, then each area above it, with their names
    pub crumbs: Vec<(String, String)>,
    pub register: bool,
    pub stations: Option<i64>,
    pub total: Count,
    pub by_position: Vec<(&'static str, Count)>,
    /// the level below, unless this is a polling centre
    pub child_len: Option<usize>,
    pub children: Vec<Child>,
    /// the forms of this area: a centre's stations', or the tallies of this area
    pub forms: Vec<FormRow>,
    /// documents of the election placed nowhere (no form or no code), at Kenya's level
    pub unplaced: i64,
}

/// The filters as SQL conditions and their values (from ?3 on).
fn filter_sql(f: &Filter, area: &str) -> (String, Vec<String>) {
    let mut sql = String::new();
    let mut vals = Vec::new();
    if !area.is_empty() {
        sql.push_str(" AND area_code >= ?3 AND area_code < ?4");
        vals.push(area.to_string());
        vals.push(range_end(area));
    }
    if let Some(p) = f.position {
        vals.push(p.to_string());
        sql.push_str(&format!(" AND position = ?{}", vals.len() + 2));
    }
    if let Some(d) = &f.date {
        vals.push(d.clone());
        sql.push_str(&format!(" AND election_date = ?{}", vals.len() + 2));
    }
    (sql, vals)
}

/// Counts of an area by the code of the level `len` below it (or of the
/// area itself, for its own forms) and position: from the slots (expected,
/// reported) or the documents.
fn grouped(conn: &Connection, table: &str, e: &str, area: &str, len: usize, f: &Filter) -> Result<Vec<(String, String, i64, i64)>> {
    let (cond, vals) = filter_sql(f, area);
    let linked = if table == "library_slots" { "COUNT(doc_id)" } else { "COUNT(*)" };
    let sql = format!(
        "SELECT substr(area_code, 1, {len}) AS c, position, COUNT(*), {linked} FROM {table} WHERE election_id = ?1 AND series = ?2 AND area_code IS NOT NULL AND position IS NOT NULL{cond} GROUP BY c, position"
    );
    let mut st = conn.prepare_cached(&sql)?;
    let mut all: Vec<rusqlite::types::Value> = vec![e.to_string().into(), f.series.to_string().into()];
    all.extend(vals.into_iter().map(Into::into));
    let rows = st.query_map(params_from_iter(all), |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?.collect::<rusqlite::Result<_>>()?;
    Ok(rows)
}

/// An area of an election, as its page shows it.
pub fn area_view(conn: &Connection, e: &Election, code: &str, f: &Filter) -> Result<AreaView> {
    let register = e.stations > 0;
    let child = child_len(code.len()).filter(|l| *l < 15);
    let len = child.unwrap_or(15);
    // counts by child (or this area's own forms) and position
    let mut cells: BTreeMap<(String, String), Count> = BTreeMap::new();
    if register {
        for (c, p, n, linked) in grouped(conn, "library_slots", &e.id, code, len, f)? {
            let cell = cells.entry((c, p)).or_default();
            cell.expected = Some(n);
            cell.reported = linked;
        }
    }
    for (c, p, n, _) in grouped(conn, "library_docs", &e.id, code, len, f)? {
        let cell = cells.entry((c, p)).or_default();
        if register {
            cell.other = n - cell.reported;
            cell.expected.get_or_insert(0);
        } else {
            cell.reported = n;
        }
    }
    let mut total = Count { expected: register.then_some(0), ..Default::default() };
    let mut by_pos: BTreeMap<usize, Count> = BTreeMap::new();
    let mut kids: BTreeMap<String, Count> = BTreeMap::new();
    for ((c, p), n) in &cells {
        total.add(n);
        by_pos.entry(position_rank(p)).or_insert(Count { expected: register.then_some(0), ..Default::default() }).add(n);
        if child.is_some() && c.len() == len {
            kids.entry(c.clone()).or_insert(Count { expected: register.then_some(0), ..Default::default() }).add(n);
        }
    }
    let by_position = by_pos.into_iter().filter_map(|(i, n)| POSITIONS.get(i).map(|p| (p.code, n))).collect();
    let kid_codes: Vec<&str> = kids.keys().map(String::as_str).collect();
    let kid_names = names(conn, &e.id, &kid_codes)?;
    let mut children: Vec<Child> = kids.iter().map(|(c, n)| Child { code: c.clone(), name: kid_names.get(c).cloned().unwrap_or_else(|| code_name(c)), count: *n }).collect();
    children.sort_by(|a, b| a.code.cmp(&b.code));

    // the forms of this area: a centre's stations', or this area's tallies
    let form_len = if code.len() == 13 { 15 } else { code.len() };
    let forms = if code.len() == 13 || cells.keys().any(|(c, _)| c.len() < len) { form_rows(conn, e, code, form_len, f)? } else { vec![] };

    let prefixes: Vec<&str> = LEVELS.iter().filter(|l| **l <= code.len()).map(|l| &code[..*l]).collect();
    let crumb_names = names(conn, &e.id, &prefixes)?;
    let crumbs: Vec<(String, String)> = prefixes.iter().map(|p| (p.to_string(), crumb_names.get(*p).cloned().unwrap_or_else(|| code_name(p)))).collect();
    let name = crumbs.last().map(|c| c.1.clone()).unwrap_or_else(|| "Kenya".into());
    let stations = if code.is_empty() {
        register.then_some(e.stations)
    } else {
        conn.query_row("SELECT stations FROM library_areas WHERE election_id = ?1 AND level = ?2 AND code = ?3", params![e.id, code.len() as i64, code], |r| r.get(0)).optional()?
    };
    let unplaced = if code.is_empty() {
        let mut n: i64 = conn.query_row("SELECT COUNT(*) FROM library_docs WHERE election_id = ?1 AND series IS NULL", [&e.id], |r| r.get(0))?;
        for (s, _) in SERIES {
            n += conn.query_row("SELECT COUNT(*) FROM library_docs WHERE election_id = ?1 AND series = ?2 AND area_code IS NULL", params![e.id, s.to_string()], |r| {
                r.get::<_, i64>(0)
            })?;
        }
        n
    } else {
        0
    };
    Ok(AreaView { election: e.clone(), code: code.into(), name, crumbs, register, stations, total, by_position, child_len: child, children, forms, unplaced })
}

/// The most rows a polling centre's table reads.
const MAX_FORM_ROWS: usize = 5000;

/// The forms whose area codes are `len` long within `area`: the slots that
/// expect them, with the documents that report them, and documents no slot
/// expects; by station, then position.
fn form_rows(conn: &Connection, e: &Election, area: &str, len: usize, f: &Filter) -> Result<Vec<FormRow>> {
    let (cond, vals) = filter_sql(f, area);
    let mut base: Vec<rusqlite::types::Value> = vec![e.id.clone().into(), f.series.to_string().into()];
    base.extend(vals.into_iter().map(Into::into));
    let mut docs: Vec<(DocRef, String, String, Option<String>)> = conn
        .prepare_cached(&format!(
            "SELECT id, title, form, pdf_bytes, area_code, position, election_date FROM library_docs
             WHERE election_id = ?1 AND series = ?2 AND length(area_code) = {len} AND position IS NOT NULL{cond} ORDER BY published_at, id LIMIT {MAX_FORM_ROWS}"
        ))?
        .query_map(params_from_iter(base.clone()), |r| Ok((DocRef { id: r.get(0)?, title: r.get(1)?, form: r.get(2)?, pdf_bytes: r.get(3)? }, r.get(4)?, r.get(5)?, r.get(6)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let mut rows: Vec<FormRow> = Vec::new();
    if e.stations > 0 {
        let slots: Vec<(String, String, String, Option<String>)> = conn
            .prepare_cached(&format!(
                "SELECT area_code, position, election_date, doc_id FROM library_slots WHERE election_id = ?1 AND series = ?2 AND length(area_code) = {len}{cond} LIMIT {MAX_FORM_ROWS}"
            ))?
            .query_map(params_from_iter(base), |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (a, p, d, doc_id) in slots {
            let doc = doc_id.and_then(|id| docs.iter().position(|x| x.0.id == id)).map(|i| docs.swap_remove(i).0);
            rows.push(FormRow { area_code: a, name: String::new(), position: position(&p).map(|p| p.code), date: Some(d), doc, expected: true });
        }
    }
    for (doc, a, p, d) in docs {
        rows.push(FormRow { area_code: a, name: String::new(), position: position(&p).map(|p| p.code), date: d, doc: Some(doc), expected: false });
    }
    rows.sort_by(|a, b| {
        a.area_code.cmp(&b.area_code).then(position_rank(a.position.unwrap_or("")).cmp(&position_rank(b.position.unwrap_or("")))).then(b.expected.cmp(&a.expected))
    });
    let codes: Vec<&str> = rows.iter().map(|r| r.area_code.as_str()).collect::<BTreeSet<_>>().into_iter().collect();
    let n = names(conn, &e.id, &codes)?;
    for r in &mut rows {
        r.name = n.get(&r.area_code).cloned().unwrap_or_else(|| code_name(&r.area_code));
    }
    Ok(rows)
}

/// Where a document is, for its reader: the areas above it, the other
/// forms of its station (or tallied area), and the forms of the same
/// position at the stations (or areas) before and after it.
#[derive(Clone, Debug)]
pub struct DocPlace {
    pub election: Election,
    pub crumbs: Vec<(String, String)>,
    /// the station's (or area's) name
    pub name: String,
    pub others: Vec<FormRow>,
    pub prev: Option<(String, String)>,
    pub next: Option<(String, String)>,
}

/// Where the document `id` is, if it is placed.
pub fn doc_place(conn: &Connection, id: &str) -> Result<Option<DocPlace>> {
    type Place = (Option<String>, Option<String>, Option<String>, Option<String>);
    let row: Option<Place> =
        conn.query_row("SELECT election_id, series, area_code, position FROM library_docs WHERE id = ?1", [id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).optional()?;
    let Some((Some(eid), Some(series), Some(code), Some(pos))) = row else { return Ok(None) };
    let Some(e) = find_election(conn, &eid)? else { return Ok(None) };
    let s = series.chars().next().unwrap_or('A');
    let f = Filter { position: None, series: s, date: None };
    let others: Vec<FormRow> = form_rows(conn, &e, &code, code.len(), &f)?.into_iter().filter(|r| r.doc.as_ref().is_none_or(|d| d.id != id)).collect();
    let prefixes: Vec<&str> = LEVELS.iter().filter(|l| **l <= code.len()).map(|l| &code[..*l]).collect();
    let n = names(conn, &e.id, &prefixes)?;
    let crumbs: Vec<(String, String)> = prefixes.iter().map(|p| (p.to_string(), n.get(*p).cloned().unwrap_or_else(|| code_name(p)))).collect();
    let name = crumbs.last().map(|c| c.1.clone()).unwrap_or_else(|| "Kenya".into());
    // the same position's form at the neighbouring stations of the centre
    // (or the neighbouring areas of the area above)
    let (prev, next) = match parent_len(code.len()).map(|l| if code.len() == 15 { 13 } else { l }) {
        Some(pl) if !code.is_empty() => {
            let parent = &code[..pl];
            let near = |op: &str, order: &str| -> Result<Option<(String, String)>> {
                Ok(conn
                    .query_row(
                        &format!(
                            "SELECT id, area_code FROM library_docs WHERE election_id = ?1 AND series = ?2 AND position = ?3 AND area_code >= ?4 AND area_code < ?5
                             AND length(area_code) = ?6 AND area_code {op} ?7 ORDER BY area_code {order}, published_at LIMIT 1"
                        ),
                        params![e.id, series, pos, parent, range_end(parent), code.len() as i64, code],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()?)
            };
            let (p, nx) = (near("<", "DESC")?, near(">", "ASC")?);
            let codes: Vec<&str> = p.iter().chain(nx.iter()).map(|(_, c)| c.as_str()).collect();
            let nm = names(conn, &e.id, &codes)?;
            let label = |x: Option<(String, String)>| x.map(|(id, c)| (id, nm.get(&c).cloned().unwrap_or_else(|| code_name(&c))));
            (label(p), label(nx))
        }
        _ => (None, None),
    };
    Ok(Some(DocPlace { election: e, crumbs, name, others, prev, next }))
}

/// A document as a zip of an area holds it.
#[derive(Clone, Debug)]
pub struct ZipDoc {
    pub id: String,
    pub title: String,
    pub form: Option<String>,
    pub area_code: String,
    pub position: String,
    pub pdf_sha256: String,
    pub source_name: String,
}

/// The documents of an area under a filter, by area and form; at most
/// `cap` + 1 (so a caller knows there are more than `cap`).
pub fn zip_docs(conn: &Connection, e: &str, area: &str, f: &Filter, cap: usize) -> Result<Vec<ZipDoc>> {
    let (cond, vals) = filter_sql(f, area);
    let mut all: Vec<rusqlite::types::Value> = vec![e.to_string().into(), f.series.to_string().into()];
    all.extend(vals.into_iter().map(Into::into));
    let sql = format!(
        "SELECT id, title, form, area_code, position, pdf_sha256, source_name FROM library_docs WHERE election_id = ?1 AND series = ?2 AND area_code IS NOT NULL AND position IS NOT NULL{cond}
         ORDER BY area_code, form, published_at LIMIT {}",
        cap + 1
    );
    let mut st = conn.prepare_cached(&sql)?;
    let out = st
        .query_map(params_from_iter(all), |r| {
            Ok(ZipDoc { id: r.get(0)?, title: r.get(1)?, form: r.get(2)?, area_code: r.get(3)?, position: r.get(4)?, pdf_sha256: r.get(5)?, source_name: r.get(6)? })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(out)
}

/// How many documents an area has under a filter.
pub fn doc_count(conn: &Connection, e: &str, area: &str, f: &Filter) -> Result<i64> {
    let (cond, vals) = filter_sql(f, area);
    let mut all: Vec<rusqlite::types::Value> = vec![e.to_string().into(), f.series.to_string().into()];
    all.extend(vals.into_iter().map(Into::into));
    Ok(conn.query_row(
        &format!("SELECT COUNT(*) FROM library_docs WHERE election_id = ?1 AND series = ?2 AND area_code IS NOT NULL AND position IS NOT NULL{cond}"),
        params_from_iter(all),
        |r| r.get(0),
    )?)
}

/// How many documents each series has in an area (for a page that shows none).
pub fn series_counts(conn: &Connection, e: &str, area: &str) -> Result<Vec<(char, i64)>> {
    let mut out = Vec::new();
    for (s, _) in SERIES {
        let f = Filter { series: s, ..Default::default() };
        out.push((s, doc_count(conn, e, area, &f)?));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forms_have_positions_series_and_areas() {
        let (p, s) = form_parts("34a").unwrap();
        assert_eq!((p.code, s, area_len(p, s)), ("PRES", 'A', Some(15)));
        let tallies: Vec<(&str, Option<usize>)> = ["34B", "34C", "35B", "35C", "36B", "37C", "38C", "39B"]
            .iter()
            .map(|f| {
                let (p, s) = form_parts(f).unwrap();
                (p.code, area_len(p, s))
            })
            .collect();
        assert_eq!(tallies, [("PRES", Some(6)), ("PRES", Some(0)), ("MNA", Some(6)), ("MNA", None), ("MCA", Some(10)), ("GOV", Some(3)), ("SEN", Some(3)), ("CWMNA", Some(6))]);
        assert_eq!(form_parts("40A"), None);
        assert_eq!(form_parts("34D"), None);
        assert_eq!(form_parts("34"), None);
        for (s, want) in [("mna", "MNA"), ("President", "PRES"), ("37", "GOV"), ("senator", "SEN"), ("Senate", "SEN"), ("cwmna", "CWMNA")] {
            assert_eq!(position(s).map(|p| p.code), Some(want), "{s}");
        }
        assert!(position("mayor").is_none());
    }

    #[test]
    fn the_portals_file_names_are_read() {
        assert_eq!(parse_portal_name("F35A-001-001-0001-001-02.PDF"), Some(("35A".into(), "001001000100102".into())));
        assert_eq!(parse_portal_name("scans/f34a-047-288-1375-002-01.pdf"), Some(("34A".into(), "047288137500201".into())));
        assert_eq!(parse_portal_name("F35B-001-001"), Some(("35B".into(), "001001".into())));
        assert_eq!(parse_portal_name("F36B-001-001-0001.pdf"), Some(("36B".into(), "0010010001".into())));
        assert_eq!(parse_portal_name("F34C.pdf"), Some(("34C".into(), "".into())));
        for bad in ["F35A-1-001-0001-001-02", "F35A-001-001-0001-001-02-01", "F40A-001", "X35A-001", "F35A_001_001", "F35A-001-001-0001-001-2x"] {
            assert_eq!(parse_portal_name(bad), None, "{bad}");
        }
        assert_eq!(portal_name("35A", "001001000100102").as_deref(), Some("F35A-001-001-0001-001-02"));
        assert_eq!(portal_name("34C", "").as_deref(), Some("F34C"));
        assert_eq!(portal_name("35A", "001001"), None);
    }

    #[test]
    fn kiems_file_names_are_read_with_or_without_the_forms_underscore() {
        let want = Some(("34A".into(), "007029014000102".into(), "2022-08-10T13:21:55".into()));
        assert_eq!(parse_kiems_name("1_34_A_007029014000102_F230450M00203609_20220810_132155.PDF"), want);
        assert_eq!(parse_kiems_name("1_34A_007029014000102_KIEMS1_20220810_132155.jpg"), want);
        assert_eq!(parse_kiems_name("1_34_A_0070290140001_KIT_20220810_132155"), None);
        assert_eq!(parse_kiems_name("photo_12.jpg"), None);
    }

    #[test]
    fn codes_are_written_and_read_by_level() {
        assert_eq!(code_of_segments(&["001", "001", "0001", "001"]).as_deref(), Some("0010010001001"));
        assert_eq!(code_of_segments(&[]).as_deref(), Some(""));
        assert_eq!(code_of_segments(&["1"]), None);
        assert_eq!(code_of_segments(&["001", "001", "001"]), None);
        assert_eq!(segments("001001000100102"), ["001", "001", "0001", "001", "02"]);
        assert_eq!(dashed("0010010001"), "001-001-0001");
        assert_eq!(plain_code("1-1").as_deref(), Some("001001"));
        assert_eq!(plain_code("001 001 0001").as_deref(), Some("0010010001"));
        assert_eq!(plain_code("0470288").as_deref(), None);
        assert_eq!(plain_code("").as_deref(), Some(""));
        assert_eq!((child_len(0), child_len(13), child_len(15), parent_len(10), parent_len(0)), (Some(3), Some(15), None, Some(6), None));
        assert_eq!((code_name("007"), code_name("007032"), code_name("0070320138")), ("Garissa".into(), "Constituency 032".into(), "Ward 0138".into()));
    }

    #[test]
    fn elections_are_read_from_json_and_csv_and_checked() {
        let e = election_from_json(
            "ge-2022",
            br#"{"name": "2022 General Elections", "kind": "general", "default": true, "date": "2022-08-09",
                 "positions": ["PRES", "MNA", "MCA", "GOV", "SEN", "CWMNA"],
                 "contests": [{"position": "GOV", "date": "2022-08-29", "areas": ["001", "37"]}]}"#,
        )
        .unwrap();
        assert_eq!((e.contests.len(), e.dates(), e.positions().len(), e.is_default), (7, vec!["2022-08-09".into(), "2022-08-29".into()], 6, true));
        assert_eq!(e.contests[6].areas, ["001", "037"]);
        let text = "election,name,kind,position,date,area\n\
                   by-2025,By-elections 2025,by-election,MNA,2025-11-27,003-013\n\
                   by-2025,By-elections 2025,by-election,MCA,2025-11-27,003-013-0067\n\
                   by-2025,By-elections 2025,by-election,MCA,2025-11-27,\"047-288-1375\"\n";
        let b = election_from_csv("by-2025", text.as_bytes()).unwrap();
        assert_eq!(b.kind, "by-election");
        assert_eq!(
            b.contests,
            [
                Contest { position: "MNA", date: "2025-11-27".into(), areas: vec!["003013".into()] },
                Contest { position: "MCA", date: "2025-11-27".into(), areas: vec!["0030130067".into(), "0472881375".into()] },
            ]
        );
        let bad = |id: &str, j: &str| election_from_json(id, j.as_bytes()).unwrap_err();
        assert!(bad("2022", r#"{"name":"x","kind":"general","date":"2022-08-09","positions":["PRES"]}"#).contains("id"));
        assert!(bad("ge", r#"{"name":"x","kind":"local","date":"2022-08-09","positions":["PRES"]}"#).contains("kind"));
        assert!(bad("ge", r#"{"name":"x","kind":"general","date":"2022-02-30","positions":["PRES"]}"#).contains("date"));
        assert!(bad("ge", r#"{"name":"x","kind":"general","date":"2022-08-09","positions":["MAYOR"]}"#).contains("position"));
        assert!(bad("ge", r#"{"name":"x","kind":"by-election","date":"2022-08-09","positions":["MNA"]}"#).contains("areas"));
        assert!(bad("ge", r#"{"name":"x","kind":"general","date":"2022-08-09","positions":["MNA","MNA"]}"#).contains("twice"));
        assert!(bad("ge", r#"{"name":"x","kind":"general","contests":[{"position":"MNA","date":"2022-08-09","areas":["1234"]}]}"#).contains("code"));
        assert!(bad("ge", r#"{"name":"x","kind":"general","date":"2022-08-09","positions":["MNA"],"extra":1}"#).contains("unknown field"));
        assert!(election_from_csv("by", b"name,kind,position,date\nA,general,MNA,2022-08-09\nB,general,MCA,2022-08-09\n").unwrap_err().contains("name differs"));
    }

    #[test]
    fn a_form_goes_to_the_election_that_contests_it_where_and_when_it_was_captured() {
        let ge = election_from_json(
            "ge-2022",
            br#"{"name":"GE","kind":"general","date":"2022-08-09","positions":["PRES","MNA","MCA","GOV","SEN","CWMNA"],
                 "contests":[{"position":"GOV","date":"2022-08-29","areas":["001"]}]}"#,
        )
        .unwrap();
        let by = election_from_json("by-2025", br#"{"name":"By","kind":"by-election","contests":[{"position":"MNA","date":"2025-11-27","areas":["003013"]}]}"#).unwrap();
        let listed = [ge, by];
        let key = |p: &str, a: &str, at: Option<&str>, y: Option<&str>| DocKey {
            position: Some(p.into()),
            area_code: Some(a.into()),
            captured_at: at.map(String::from),
            year: y.map(String::from),
        };
        let m = |k: DocKey| match_election(&listed, &k);
        assert_eq!(m(key("PRES", "001001000100102", Some("2022-08-09T19:00:00"), None)), ("ge-2022".into(), Some("2022-08-09".into())));
        // Mombasa's governor was elected on the 29th
        assert_eq!(m(key("GOV", "001001000100102", Some("2022-08-29T20:00:00"), None)), ("ge-2022".into(), Some("2022-08-29".into())));
        assert_eq!(m(key("GOV", "002001000100102", Some("2022-08-10T08:00:00"), None)), ("ge-2022".into(), Some("2022-08-09".into())));
        assert_eq!(m(key("MNA", "003013006700101", Some("2025-11-27T21:00:00"), None)), ("by-2025".into(), Some("2025-11-27".into())));
        // a by-election's form from outside its areas, or long after: its year's
        assert_eq!(m(key("MNA", "004013006700101", Some("2025-11-27T21:00:00"), None)), ("2025".into(), Some("2025-11-27".into())));
        assert_eq!(m(key("PRES", "001001000100102", Some("2022-12-01T10:00:00"), None)), ("2022".into(), Some("2022-12-01".into())));
        // a tally, by its year
        assert_eq!(m(key("PRES", "047288", None, Some("2022"))), ("ge-2022".into(), Some("2022-08-09".into())));
        // a portal file has no date: the election that contests it
        assert_eq!(m(key("MNA", "003013006700101", None, None)), ("by-2025".into(), Some("2025-11-27".into())));
        assert_eq!(m(DocKey::default()), ("undated".into(), None));
    }

    #[test]
    fn registers_are_read_from_csv_and_json_with_their_codes_padded() {
        let text = "\u{feff}county_code,county_name,constituency_code,constituency_name,ward_code,ward_name,centre_code,centre_name,stream_code,registered_voters\r\n\
                   1,MOMBASA,1,CHANGAMWE,1,PORT REITZ,1,\"BOMU PRIMARY SCHOOL\",1,\"1,200\"\r\n\
                   001,MOMBASA,001,CHANGAMWE,0001,PORT REITZ,001,\"BOMU \"\"PRIMARY\"\" SCHOOL\",02,\r\n";
        let r = register_from_csv(text.as_bytes()).unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].code.as_str(), r[0].centre.as_deref(), r[0].voters), ("001001000100101", Some("BOMU PRIMARY SCHOOL"), Some(1200)));
        assert_eq!((r[1].code.as_str(), r[1].centre.as_deref(), r[1].voters), ("001001000100102", Some("BOMU \"PRIMARY\" SCHOOL"), None));
        let j = register_from_json(br#"{"stations": [{"station_code": "001001000100103", "centre_name": "BOMU", "station_name": "BOMU 03"}]}"#).unwrap();
        assert_eq!((j[0].code.as_str(), j[0].name.as_deref()), ("001001000100103", Some("BOMU 03")));
        assert!(register_from_csv(b"station_code,colour\n001001000100101,red\n").unwrap_err().contains("unknown column"));
        assert!(register_from_csv(b"county_code,county_name\n1,MOMBASA\n").unwrap_err().contains("line 2"));
        assert!(register_from_csv(b"station_code\n0010010001001012\n").unwrap_err().contains("15 digits"));
        assert!(register_from_json(br#"[{"station_code": "001001000100101", "x": 1}]"#).unwrap_err().contains("unknown field"));
        assert_eq!(csv(b"a,b\n\n\"x\ny\",\"\"\n").unwrap(), vec![vec!["a".to_string(), "b".into()], vec!["x\ny".into(), "".into()]]);
        assert!(csv(b"a,\"b\n").is_err());
    }

    #[test]
    fn counts_say_their_share() {
        let c = Count { reported: 5318, expected: Some(6246), other: 0 };
        assert_eq!(c.basis_points(), Some(8514));
        assert_eq!(Count { reported: 3, expected: None, other: 0 }.basis_points(), None);
        assert_eq!(Count { reported: 0, expected: Some(0), other: 0 }.basis_points(), None);
    }
}
