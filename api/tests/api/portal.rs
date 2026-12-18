//! The library browsed as a result-forms portal: an election, Kenya, a
//! county, a constituency, a ward, a polling centre and its stations'
//! forms; "Reported X of Y" with the election's register, counts of forms
//! without one; filters, "Download all", redirects from the old links, and
//! the operator's elections, registers and branding.

use crate::common::{TestServer, problem};
use serde_json::{Value, json};
use std::io::Read;

async fn library_server(edit: impl FnOnce(&mut rfpii_api::config::Config)) -> TestServer {
    let t = TestServer::start(1, |c| {
        c.library_publishers = vec!["*".into()];
        edit(c);
    })
    .await;
    t.fake("FORMS=3\nRELEASED=3\nLIBRARY=1\n");
    t
}

/// Publish the fake's three forms: Garissa 34A (007/032/0138/001, stream
/// 01), Nairobi 34A (047/288/1375/002, stream 02) and Nairobi 34B
/// (constituency 047/288).
async fn publish(t: &TestServer) {
    let (_, key) = t.account(0, true).await;
    let f = t.upload(&key, "1_34A_007032013800101_KIEMS1_20220809_174201.jpg").await;
    let r = t.create_job(&key, json!({"file_ids": [f], "library": true})).await;
    assert_eq!(r.status(), 202);
    let j: Value = r.json().await.unwrap();
    let j = t.wait_end(&key, j["id"].as_str().unwrap()).await;
    assert_eq!(j["status"], "succeeded", "{j}");
}

/// A client that doesn't follow redirects.
fn plain() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build().unwrap()
}

async fn get(t: &TestServer, path: &str) -> reqwest::Response {
    t.client.get(t.url(path)).send().await.unwrap()
}

async fn page(t: &TestServer, path: &str) -> String {
    let r = get(t, path).await;
    assert_eq!(r.status(), 200, "{path}");
    assert_eq!(header(&r, "content-type"), "text/html; charset=utf-8");
    assert!(header(&r, "content-security-policy").contains("script-src 'self'"));
    r.text().await.unwrap()
}

async fn json_of(t: &TestServer, path: &str) -> Value {
    let r = get(t, path).await;
    assert_eq!(r.status(), 200, "{path}");
    r.json().await.unwrap()
}

fn header<'a>(r: &'a reqwest::Response, name: &str) -> &'a str {
    r.headers().get(name).map(|v| v.to_str().unwrap()).unwrap_or("")
}

async fn admin_put(t: &TestServer, path: &str, ctype: &str, body: &str) -> reqwest::Response {
    t.client.put(t.url(path)).bearer_auth("test-admin-token").header("content-type", ctype).body(body.to_string()).send().await.unwrap()
}

/// The library's document whose search finds `q`.
async fn doc_id(t: &TestServer, q: &str) -> String {
    let l = json_of(t, &format!("/v1/library?q={q}")).await;
    assert_eq!(l["total"], 1, "{l}");
    l["data"][0]["id"].as_str().unwrap().to_string()
}

/// The names of a zip's files, and the text of one of them.
fn zip_names(bytes: &[u8], read: &str) -> (Vec<String>, String) {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(bytes.to_vec())).unwrap();
    let names = (0..z.len()).map(|i| z.by_index(i).unwrap().name().unwrap().to_string()).collect();
    let mut text = String::new();
    if let Ok(mut f) = z.by_name(read) {
        f.read_to_string(&mut text).unwrap();
    }
    (names, text)
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_register_the_library_is_browsed_by_its_forms_codes() {
    let t = library_server(|_| {}).await;
    let html = page(&t, "/library").await;
    assert!(html.contains("Nothing has been published yet"), "{html}");
    publish(&t).await;

    // no election is loaded: the forms are under their year
    let e = json_of(&t, "/v1/library/elections").await;
    assert_eq!(e["data"].as_array().unwrap().len(), 1, "{e}");
    assert_eq!((e["data"][0]["id"].as_str(), e["data"][0]["kind"].as_str()), (Some("2022"), Some("other")));

    // Kenya: the counties with forms, by their codes' names
    let html = page(&t, "/library").await;
    for want in [
        "<link rel=\"canonical\" href=\"http://localhost/library/elections/2022\">",
        "<h1>Kenya</h1>",
        "<a href=\"/library/elections/2022/007\">Garissa</a> <span class=\"code\">007</span></th><td class=\"num\">1 form</td>",
        "<a href=\"/library/elections/2022/047\">Nairobi</a>",
        "<b>2 forms</b>",
        "Forms that no loaded election claims",
        "<script src=\"/library/static/browse.js?v=",
        "action=\"/library/search\"",
    ] {
        assert!(html.contains(want), "{want} not in {html}");
    }
    assert!(!html.contains("<script>") && !html.contains("style=\""), "no inline script or style");

    // down to the centre: a row per form, View and Download
    let html = page(&t, "/library/elections/2022/047").await;
    assert!(html.contains("<a href=\"/library/elections/2022/047/288\">Constituency 288</a>"), "{html}");
    let html = page(&t, "/library/elections/2022/047/288/1375").await;
    assert!(html.contains("<h1>Ward 1375</h1>") && html.contains("/library/elections/2022/047/288/1375/002\">Centre 002</a>"), "{html}");
    let nairobi = doc_id(&t, "047288137500202").await;
    let html = page(&t, "/library/elections/2022/047/288/1375/002").await;
    for want in [
        "<th scope=\"col\">Election/Date – Position</th>",
        "<tr id=\"s02\"><td data-label=\"Election/Date – Position\">9 Aug 2022 – President</td>",
        "<span class=\"status ok\">Reported</span>",
        &format!("<a href=\"/library/{nairobi}\">View"),
        &format!("<a href=\"/library/{nairobi}/download\""),
        "<li><a href=\"/library/elections/2022/047\">Nairobi</a></li>",
    ] {
        assert!(html.contains(want), "{want} not in {html}");
    }
    assert!(!html.contains("Pending"), "no register, so nothing is pending");

    // a constituency's tallies are series B
    let html = page(&t, "/library/elections/2022/047/288?series=B").await;
    assert!(html.contains("<h2>Tallies of Constituency 288</h2>") && html.contains(" – President</td>"), "{html}");
    assert!(html.contains("<option value=\"B\" selected>"), "{html}");
    let a = json_of(&t, "/v1/library/areas?election=2022&area=047-288&series=b").await;
    assert_eq!((a["area"]["level"].as_str(), a["forms_total"].as_i64(), a["register"].as_bool()), (Some("constituency"), Some(1), Some(false)), "{a}");
    assert_eq!(a["forms"][0]["status"], "reported");
    let k = json_of(&t, "/v1/library/areas").await;
    assert_eq!(k["totals"], json!({"reported": 2, "expected": null, "other": 0, "percent": null}), "{k}");
    assert_eq!(k["children"].as_array().unwrap().iter().map(|c| c["code"].as_str().unwrap()).collect::<Vec<_>>(), ["007", "047"]);
    problem(get(&t, "/v1/library/areas?area=12345").await, 400).await;
    problem(get(&t, "/v1/library/areas?series=D").await, 400).await;
    problem(get(&t, "/v1/library/areas?election=nope").await, 404).await;

    // filters that match nothing say so
    let html = page(&t, "/library/elections/2022/007?position=mna").await;
    assert!(html.contains("No Form A of this filter here yet"), "{html}");

    // a station is its centre's page, at its rows; the old search links
    // go to the search; bad areas and elections are pages that say so
    let c = plain();
    let r = c.get(t.url("/library/elections/2022/047/288/1375/002/02")).send().await.unwrap();
    assert_eq!((r.status().as_u16(), header(&r, "location")), (303, "/library/elections/2022/047/288/1375/002#s02"));
    let r = c.get(t.url("/library?q=garissa&form=34A")).send().await.unwrap();
    assert_eq!((r.status().as_u16(), header(&r, "location")), (308, "/library/search?q=garissa&form=34A"));
    let r = c.get(t.url("/library/elections?election=2022")).send().await.unwrap();
    assert_eq!((r.status().as_u16(), header(&r, "location")), (303, "/library/elections/2022"));
    let html = page(&t, "/library/search?q=garissa").await;
    assert!(html.contains(">1 result<"), "{html}");
    for bad in ["/library/elections/nope", "/library/elections/2022/7", "/library/elections/2022/047/28", "/library/elections/2022/047/288/1375/002/02/1"] {
        let r = get(&t, bad).await;
        assert_eq!((r.status().as_u16(), header(&r, "content-type")), (404, "text/html; charset=utf-8"), "{bad}");
    }

    // cached, with an ETag
    let r = get(&t, "/library/elections/2022/047").await;
    let etag = header(&r, "etag").to_string();
    assert!(etag.starts_with("W/\"") && header(&r, "cache-control") == "public, max-age=60", "{etag}");
    let r = t.client.get(t.url("/library/elections/2022/047")).header("if-none-match", &etag).send().await.unwrap();
    assert_eq!(r.status(), 304);
    let r = t.client.get(t.url("/v1/library/areas?area=047")).header("if-none-match", &etag).send().await.unwrap();
    assert_eq!(r.status(), 200, "another page, another tag");

    // download all: the redacted PDFs, named as the portal names them
    let r = get(&t, "/library/elections/2022/forms.zip").await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (200, "application/zip"));
    assert_eq!(header(&r, "content-disposition"), "attachment; filename=\"2022-kenya-form-a.zip\"");
    let (names, index) = zip_names(&r.bytes().await.unwrap(), "index.csv");
    assert_eq!(names, ["F34A-007-032-0138-001-01.pdf", "F34A-047-288-1375-002-02.pdf", "index.csv"]);
    assert!(index.starts_with("file,document,title,form,position,area_code,pdf_sha256,reader\r\n") && index.contains(&format!("http://localhost/library/{nairobi}")), "{index}");
    let r = get(&t, "/library/elections/2022/047/288/forms.zip?series=B").await;
    let (names, _) = zip_names(&r.bytes().await.unwrap(), "");
    assert_eq!(names, ["F34B-047-288.pdf", "index.csv"]);
    let r = get(&t, "/library/elections/2022/007/forms.zip?position=mna").await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (404, "text/html; charset=utf-8"));
    let d = json_of(&t, &format!("/v1/library/{nairobi}")).await;
    assert_eq!(d["downloads"], 1, "the zip counted as its download");
    assert_eq!((d["position"].as_str(), d["series"].as_str(), d["area_code"].as_str()), (Some("PRES"), Some("A"), Some("047288137500202")));
    assert_eq!((d["portal_name"].as_str(), d["links"]["area"].as_str()), (Some("F34A-047-288-1375-002-02"), Some("/library/elections/2022/047/288/1375/002")));
    t.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_download_has_a_cap() {
    let t = library_server(|c| c.library_zip_max_forms = 1).await;
    publish(&t).await;
    let r = get(&t, "/library/elections/2022/forms.zip").await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (422, "text/html; charset=utf-8"));
    assert!(r.text().await.unwrap().contains("One download holds at most 1 forms"));
    let html = page(&t, "/library").await;
    assert!(html.contains("2 forms are here; one download holds at most 1"), "{html}");
    assert_eq!(get(&t, "/library/elections/2022/007/forms.zip").await.status(), 200);
    t.stop().await;
}

const REGISTER: &str = "county_code,county_name,constituency_code,constituency_name,ward_code,ward_name,centre_code,centre_name,stream_code,registered_voters\n\
007,GARISSA,032,DADAAB,0138,DERTU,001,DERTU PRIMARY SCHOOL,01,512\n\
007,GARISSA,032,DADAAB,0138,DERTU,001,DERTU PRIMARY SCHOOL,02,498\n\
47,NAIROBI CITY,288,STAREHE,1375,NAIROBI CENTRAL,002,ST PETERS PRIMARY SCHOOL,01,700\n\
047,NAIROBI CITY,288,STAREHE,1375,NAIROBI CENTRAL,002,ST PETERS PRIMARY SCHOOL,02,\"1,012\"\n";

#[tokio::test(flavor = "multi_thread")]
async fn with_a_register_each_area_says_reported_x_of_y_and_lists_what_is_pending() {
    let t = library_server(|_| {}).await;
    publish(&t).await;
    let nairobi = doc_id(&t, "047288137500202").await;

    // the operator's: only with the admin token, CSV or JSON, checked
    let r = t.client.put(t.url("/v1/admin/library/elections/ge-2022")).json(&json!({"name": "x", "kind": "general"})).send().await.unwrap();
    assert_eq!(r.status(), 401);
    problem(admin_put(&t, "/v1/admin/library/elections/ge-2022/register", "text/csv", REGISTER).await, 404).await;
    problem(admin_put(&t, "/v1/admin/library/elections/ge-2022", "text/plain", "x").await, 415).await;
    let p = problem(
        admin_put(&t, "/v1/admin/library/elections/ge-2022", "application/json", r#"{"name": "GE", "kind": "general", "date": "2022-08-09", "positions": ["MAYOR"]}"#).await,
        422,
    )
    .await;
    assert!(p["detail"].as_str().unwrap().contains("MAYOR"), "{p}");
    problem(admin_put(&t, "/v1/admin/library/elections/GE_2022", "application/json", r#"{"name": "GE", "kind": "general"}"#).await, 422).await;

    let r = admin_put(
        &t,
        "/v1/admin/library/elections/ge-2022",
        "application/json",
        r#"{"name": "General Election 2022", "kind": "general", "default": true, "date": "2022-08-09", "positions": ["PRES", "MNA"]}"#,
    )
    .await;
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let e: Value = r.json().await.unwrap();
    assert_eq!((e["object"].as_str(), e["documents"].as_i64(), e["register"]["stations"].as_i64()), (Some("library_election"), Some(3), Some(0)), "{e}");
    let html = page(&t, "/library").await;
    assert!(html.contains("<b>2 forms</b>") && html.contains("No register of polling stations is loaded for this election"), "{html}");

    let bad = "station_code,county_name\n00703201380010A,GARISSA\n";
    let p = problem(admin_put(&t, "/v1/admin/library/elections/ge-2022/register", "text/csv", bad).await, 422).await;
    assert!(p["detail"].as_str().unwrap().contains("line 2"), "{p}");
    let r = admin_put(&t, "/v1/admin/library/elections/ge-2022/register", "text/csv", REGISTER).await;
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let reg: Value = r.json().await.unwrap();
    assert_eq!(reg["object"], "library_register");
    assert_eq!(reg["areas"], json!({"counties": 2, "constituencies": 2, "wards": 2, "centres": 2}));
    // 4 stations × 2 positions; 2 constituencies × (34B, 35B); Kenya's 34C
    assert_eq!(reg["expected_forms"], json!({"A": 8, "B": 4, "C": 1}), "{reg}");
    assert_eq!((reg["reported_forms"].as_i64(), reg["documents"].as_i64()), (Some(3), Some(3)));

    // Kenya: reported of expected, by county and position
    let html = page(&t, "/library").await;
    for want in [
        "<link rel=\"canonical\" href=\"http://localhost/library/elections/ge-2022\">",
        "<b>General Election 2022</b>",
        "<b>2</b> of 8</p>",
        "6 forms pending.",
        ">GARISSA</a> <span class=\"code\">007</span></th><td class=\"num\">1 of 4 (25%)</td>",
        "<progress max=\"4\" value=\"1\">25%</progress>",
        ">NAIROBI CITY</a>",
        "<th scope=\"row\"><a href=\"/library/elections/ge-2022?position=pres\">President</a></th><td class=\"num\">2 of 4</td>",
        "4 polling stations",
    ] {
        assert!(html.contains(want), "{want} not in {html}");
    }
    let html = page(&t, "/library/elections/ge-2022?position=mna").await;
    assert!(html.contains("<b>0</b> of 4</p>") && html.contains("<option value=\"mna\" selected>"), "{html}");

    // the centre: a row per station and position, Reported or Pending
    let html = page(&t, "/library/elections/ge-2022/047/288/1375/002").await;
    for want in [
        "<h1>ST PETERS PRIMARY SCHOOL</h1>",
        "<li><a href=\"/library/elections/ge-2022/047/288\">STAREHE</a></li>",
        "<tr id=\"s01\" class=\"pending\"><td data-label=\"Election/Date – Position\">9 Aug 2022 – President</td>",
        "<tr id=\"s02\"><td data-label=\"Election/Date – Position\">9 Aug 2022 – President</td>",
        "<span class=\"status pending\">Pending</span>",
        &format!("<a href=\"/library/{nairobi}\">View"),
        "Showing 1–4 of 4",
    ] {
        assert!(html.contains(want), "{want} not in {html}");
    }
    assert_eq!(html.matches("status pending").count(), 3, "{html}");
    let a = json_of(&t, "/v1/library/areas?election=ge-2022&area=0472881375002&position=MNA").await;
    assert_eq!(a["forms"].as_array().unwrap().iter().map(|f| f["status"].as_str().unwrap()).collect::<Vec<_>>(), ["pending", "pending"], "{a}");
    assert_eq!(a["totals"], json!({"reported": 0, "expected": 2, "other": 0, "percent": 0.0}));
    let a = json_of(&t, "/v1/library/areas?election=ge-2022&area=047&series=B").await;
    assert_eq!(a["totals"]["reported"], 1);
    assert_eq!(a["children"][0]["name"], "STAREHE");

    // the reader: where the form is from, the station's other forms
    let html = page(&t, &format!("/library/{nairobi}")).await;
    for want in [
        "<nav class=\"doc-crumbs\" aria-label=\"Where this form is from\">",
        "<li><a href=\"/library/elections/ge-2022/047/288/1375/002\">ST PETERS PRIMARY SCHOOL</a></li>",
        "<h2>Other forms at this polling station</h2>",
        "<li><span>MNA</span><span class=\"status pending\">Pending</span></li>",
        "<dt>Polling centre</dt><dd>ST PETERS PRIMARY SCHOOL",
        "<a href=\"/library/elections/ge-2022\">General Election 2022</a>, 9 Aug 2022",
    ] {
        assert!(html.contains(want), "{want} not in {html}");
    }
    let d = json_of(&t, &format!("/v1/library/{nairobi}")).await;
    assert_eq!(d["title"], "Form 34A — ST PETERS PRIMARY SCHOOL 02, NAIROBI CENTRAL Ward, NAIROBI CITY County");
    assert_eq!(d["election_id"], "ge-2022");
    assert_eq!(doc_id(&t, "dertu").await, doc_id(&t, "007032013800101").await, "the register's names are searched");

    // the register as JSON replaces it; a second station reports
    let stations: Vec<Value> =
        (1..=2).map(|s| json!({"station_code": format!("04728813750020{s}"), "centre_name": "ST PETERS", "station_name": format!("ST PETERS {s}")})).collect();
    let r = admin_put(&t, "/v1/admin/library/elections/ge-2022/register", "application/json", &json!({"stations": stations}).to_string()).await;
    assert_eq!(r.status(), 200);
    let reg: Value = r.json().await.unwrap();
    assert_eq!((reg["expected_forms"]["A"].as_i64(), reg["reported_forms"].as_i64()), (Some(4), Some(2)), "{reg}");
    let k = json_of(&t, "/v1/library/areas?election=ge-2022").await;
    assert_eq!(k["totals"], json!({"reported": 1, "expected": 4, "other": 1, "percent": 25.0}), "Garissa's form is no longer expected: {k}");

    // a by-election from CSV; the elections page lists both
    let csv = "name,kind,position,date,area\nBy-elections 2023,by-election,MCA,2023-03-02,0472881375\n";
    let r = admin_put(&t, "/v1/admin/library/elections/by-2023", "text/csv", csv).await;
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let html = page(&t, "/library/elections").await;
    assert!(html.contains("General Election 2022</b> <span class=\"tag\">Current</span>") && html.contains("By-elections 2023"), "{html}");
    let html = page(&t, "/library/elections/by-2023").await;
    assert!(html.contains("<h2>Contests</h2>") && html.contains("<b>MCA</b> Ward 1375"), "{html}");

    // deleted: its forms go back to their year
    let r = t.client.delete(t.url("/v1/admin/library/elections/ge-2022")).bearer_auth("test-admin-token").send().await.unwrap();
    assert_eq!(r.status(), 200);
    problem(t.client.delete(t.url("/v1/admin/library/elections/ge-2022")).bearer_auth("test-admin-token").send().await.unwrap(), 404).await;
    assert_eq!(json_of(&t, &format!("/v1/library/{nairobi}")).await["election_id"], "2022");
    let log: i64 = t
        .state
        .db
        .call(|c| Ok(c.query_row("SELECT COUNT(*) FROM audit_log WHERE action LIKE 'library.election%' OR action = 'library.register_loaded'", [], |r| r.get(0))?))
        .await
        .unwrap();
    assert_eq!(log, 5);
    t.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_branding_is_the_operators() {
    // by default: no organisation, no logo, no colours of anyone's
    let t = library_server(|_| {}).await;
    let html = page(&t, "/library").await;
    assert!(!html.contains("class=\"org\"") && !html.contains("theme.css") && !html.contains("class=\"logo\""), "{html}");
    for name in ["IEBC", "Independent Electoral"] {
        assert!(!html.contains(name));
    }
    assert_eq!(get(&t, "/library/static/theme.css").await.status(), 404);
    assert_eq!(get(&t, "/library/static/logo").await.status(), 404);
    assert_eq!(header(&get(&t, "/library/static/browse.js").await, "content-type"), "text/javascript; charset=utf-8");
    t.stop().await;

    let logo = crate::common::tmpdir("logo").join("logo.png");
    std::fs::write(&logo, b"\x89PNG\r\n\x1a\n a logo").unwrap();
    let t = library_server(|c| {
        c.library_org_name = "Example Electoral Commission".into();
        c.library_title = "Results portal".into();
        c.library_links = vec!["FAQ=https://example.org/faq".into(), "Contact us=mailto:info@example.org".into()];
        c.library_accent = Some("#0b6e4f".into());
        c.library_logo = Some(logo.clone());
    })
    .await;
    let html = page(&t, "/library").await;
    for want in [
        "<div class=\"org\"><span class=\"org-name\">Example Electoral Commission</span>",
        "<a href=\"https://example.org/faq\">FAQ</a><a href=\"mailto:info@example.org\">Contact us</a>",
        "<link rel=\"stylesheet\" href=\"/library/static/theme.css?v=",
        "<img class=\"logo\" src=\"/library/static/logo?v=",
        "<span>Results portal</span>",
    ] {
        assert!(html.contains(want), "{want} not in {html}");
    }
    let r = get(&t, "/library/static/theme.css").await;
    assert_eq!(header(&r, "content-type"), "text/css; charset=utf-8");
    assert!(r.text().await.unwrap().contains("--accent: #0b6e4f"));
    let r = get(&t, "/library/static/logo").await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (200, "image/png"));
    t.stop().await;

    // what can't be a link or a colour is refused at start
    let mut c = crate::common::test_config(&crate::common::tmpdir("brand"));
    c.library_links = vec!["x=javascript:alert(1)".into()];
    c.normalize();
    assert!(c.validate().unwrap_err().to_string().contains("LIBRARY_LINKS"));
    let mut c = crate::common::test_config(&crate::common::tmpdir("brand"));
    c.library_accent = Some("red;}body{display:none".into());
    c.normalize();
    assert!(c.validate().unwrap_err().to_string().contains("LIBRARY_ACCENT"));
}
