//! The public library: a publishing account's job puts its released forms
//! there (pages made before the originals are deleted); anyone can search
//! and read them; the only download is the redacted PDF; publishers and the
//! operator can take a form down.

use crate::common::{TestServer, problem};
use rfpii_api::auth::Scope;
use serde_json::{Value, json};

/// A server whose accounts may all publish, with the fake told to write
/// library manifests; `edit` changes its configuration further.
async fn library_server(conf: &str, edit: impl FnOnce(&mut rfpii_api::config::Config)) -> TestServer {
    let t = TestServer::start(1, |c| {
        c.library_publishers = vec!["*".into()];
        edit(c);
    })
    .await;
    t.fake(&format!("FORMS=3\nRELEASED=3\nLIBRARY=1\n{conf}"));
    t
}

/// Run a job that asks to be published; the job when it has ended.
async fn publish(t: &TestServer, key: &str) -> Value {
    let f = t.upload(key, "1_34A_007032013800101_KIEMS1_20220809_174201.jpg").await;
    let r = t.create_job(key, json!({"file_ids": [f], "library": true})).await;
    assert_eq!(r.status(), 202, "{}", r.text().await.unwrap());
    let j: Value = r.json().await.unwrap();
    assert_eq!(j["library"], true);
    let j = t.wait_end(key, j["id"].as_str().unwrap()).await;
    assert_eq!(j["status"], "succeeded", "{j}");
    j
}

async fn get(t: &TestServer, path: &str) -> reqwest::Response {
    t.client.get(t.url(path)).send().await.unwrap()
}

async fn list(t: &TestServer, query: &str) -> Value {
    let r = get(t, &format!("/v1/library{query}")).await;
    assert_eq!(r.status(), 200);
    r.json().await.unwrap()
}

/// The id of the one document `query` finds.
async fn find(t: &TestServer, query: &str) -> String {
    let l = list(t, query).await;
    assert_eq!(l["total"], 1, "{l}");
    l["data"][0]["id"].as_str().unwrap().to_string()
}

fn header<'a>(r: &'a reqwest::Response, name: &str) -> &'a str {
    r.headers().get(name).map(|v| v.to_str().unwrap()).unwrap_or("")
}

#[tokio::test(flavor = "multi_thread")]
async fn a_publishers_forms_are_searched_read_and_downloaded_redacted() {
    let t = library_server("", |_| {}).await;
    let (_, key) = t.account(0, true).await;
    publish(&t, &key).await;
    // the pages were made while the originals were still there
    let inputs = t.fake_file("last-pages-inputs.txt").unwrap();
    assert!(!inputs.trim().is_empty() && inputs == t.fake_file("last-inputs.txt").unwrap());
    let staged: Vec<_> = std::fs::read_dir(t.state.cfg.data_dir.join("library").join("tmp")).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    assert!(staged.is_empty(), "{staged:?}");

    // the JSON search, with what each form, county and year has
    let l = list(&t, "").await;
    assert_eq!((l["total"].as_i64(), l["has_more"].as_bool()), (Some(3), Some(false)));
    assert_eq!(l["facets"]["form"], json!([{"value": "34A", "count": 2}, {"value": "34B", "count": 1}]));
    assert_eq!(l["facets"]["county"], json!([{"value": "047", "name": "Nairobi", "count": 2}, {"value": "007", "name": "Garissa", "count": 1}]));
    assert_eq!(l["facets"]["year"], json!([{"value": "2022", "count": 3}]));
    let id = find(&t, "?q=garissa").await;
    let d: Value = get(&t, &format!("/v1/library/{id}")).await.json().await.unwrap();
    assert_eq!(d["title"], "Form 34A — Garissa County, polling station 007032013800101");
    assert_eq!(d["masked"], json!({"id": 1, "phone": 1, "signature": 1}));
    assert_eq!((d["pages"].as_i64(), d["pages_shown"].as_str()), (Some(1), Some("original")));
    assert_eq!(d["links"]["download"], format!("/library/{id}/download"));
    find(&t, "?q=nairobi&form=34b").await;
    find(&t, "?q=0472881").await;
    assert_eq!(list(&t, "?county=7").await["total"], 1);
    assert_eq!(list(&t, "?q=mombasa").await["total"], 0);
    let page = list(&t, "?limit=2&sort=date").await;
    assert_eq!((page["data"].as_array().unwrap().len(), page["has_more"].as_bool(), page["next_offset"].as_i64()), (2, Some(true), Some(2)));
    problem(get(&t, "/v1/library?county=99").await, 400).await;
    problem(get(&t, "/v1/library?sort=title").await, 400).await;

    // the search page
    let r = get(&t, "/library/search").await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (200, "text/html; charset=utf-8"));
    assert!(header(&r, "content-security-policy").contains("script-src 'self'"));
    assert_eq!(header(&r, "x-content-type-options"), "nosniff");
    let html = r.text().await.unwrap();
    assert!(html.contains("3 forms, newest first") && html.contains("Polling station 007032013800101"), "{html}");
    let html = get(&t, "/library?q=garissa").await.text().await.unwrap();
    assert!(html.contains("<b>Garissa</b> County") && html.contains(">1 result<"), "{html}");
    assert!(html.contains("The download has signatures, ID numbers and phone numbers removed."));
    let html = get(&t, "/library?q=%3Cscript%3Ealert(1)%3C%2Fscript%3E&page=x&county=%22").await.text().await.unwrap();
    assert!(!html.contains("<script") && html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"), "{html}");
    assert!(html.contains("No forms match"));

    // the reader: the pages as sent, a count of reads
    let r = get(&t, &format!("/library/{id}")).await;
    assert_eq!(r.status(), 200);
    let html = r.text().await.unwrap();
    for want in [
        "<meta name=\"citation_title\" content=\"Form 34A — Garissa County, polling station 007032013800101\">",
        "<meta name=\"citation_pdf_url\" content=\"http://localhost/library/",
        "<meta name=\"robots\" content=\"noimageindex\">",
        &format!("src=\"/library/{id}/pages/p001.jpg\" width=\"1400\" height=\"1980\""),
        &format!("href=\"/library/{id}/download\""),
        "as it was submitted, personal data included",
        "<script src=\"/library/static/reader.js?v=",
    ] {
        assert!(html.contains(want), "{want} not in {html}");
    }
    assert!(html.contains("<dd>1 time · 0 downloads</dd>"), "{html}");
    let d: Value = get(&t, &format!("/v1/library/{id}")).await.json().await.unwrap();
    assert_eq!(d["views"], 1);

    // page images, from the original
    let r = get(&t, &format!("/library/{id}/pages/p001.jpg")).await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (200, "image/jpeg"));
    assert!(header(&r, "x-robots-tag").contains("noimageindex"));
    let b = r.bytes().await.unwrap();
    assert!(b.starts_with(&[0xFF, 0xD8, 0xFF]) && String::from_utf8_lossy(&b).contains("fake original p001"));
    assert!(String::from_utf8_lossy(&get(&t, &format!("/library/{id}/pages/t001.jpg")).await.bytes().await.unwrap()).contains("fake original t001"));
    for bad in ["p002.jpg", "p1.jpg", "x001.jpg", "p001.png", "..%2Fredacted.pdf"] {
        assert_eq!(get(&t, &format!("/library/{id}/pages/{bad}")).await.status(), 404, "{bad}");
    }

    // the download is the redacted PDF
    let r = get(&t, &format!("/library/{id}/download")).await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (200, "application/pdf"));
    assert_eq!(header(&r, "content-disposition"), "attachment; filename=\"form-34a-007032013800101-redacted.pdf\"");
    assert_eq!(r.text().await.unwrap(), "%PDF-1.4 fake form 1\n");
    let d: Value = get(&t, &format!("/v1/library/{id}")).await.json().await.unwrap();
    assert_eq!((d["views"].as_i64(), d["downloads"].as_i64()), (Some(1), Some(1)));
    let m: Value = get(&t, &format!("/library/{id}/manifest.json")).await.json().await.unwrap();
    assert_eq!(m["output"]["pdf_sha256"], d["pdf"]["sha256"]);

    // its stylesheet and script; what isn't there
    let r = get(&t, "/library/static/library.css").await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (200, "text/css; charset=utf-8"));
    assert_eq!(header(&get(&t, "/library/static/reader.js").await, "content-type"), "text/javascript; charset=utf-8");
    assert_eq!(get(&t, "/library/static/x.js").await.status(), 404);
    let r = get(&t, "/library/doc_0123456789abcdef0123456789abcdef").await;
    assert_eq!((r.status().as_u16(), header(&r, "content-type")), (404, "text/html; charset=utf-8"));
    assert!(r.text().await.unwrap().contains("This form is not in the library"));
    problem(get(&t, "/v1/library/doc_0123456789abcdef0123456789abcdef").await, 404).await;

    // the files kept: the pages, the redacted PDF and its manifest
    let dir = t.state.cfg.data_dir.join("library").join(&id);
    for f in ["original/p001.jpg", "original/t001.jpg", "redacted/p001.jpg", "redacted/t001.jpg", "redacted.pdf", "manifest.json"] {
        assert!(dir.join(f).is_file(), "{f}");
    }
    t.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn publishers_and_the_operator_take_forms_down() {
    let t = library_server("", |_| {}).await;
    let (account, key) = t.account(0, true).await;
    let (_, other) = t.account(0, true).await;
    publish(&t, &key).await;
    let id = find(&t, "?q=garissa").await;

    problem(t.delete(&other, &format!("/v1/library/{id}")).await, 404).await;
    let read_only = t.key_with(&account, &[Scope::JobsRead]).await;
    problem(t.delete(&read_only, &format!("/v1/library/{id}")).await, 403).await;
    let r = t.delete(&key, &format!("/v1/library/{id}")).await;
    assert_eq!(r.status(), 200);
    assert_eq!(r.json::<Value>().await.unwrap(), json!({"id": id, "object": "library_document", "deleted": true}));
    assert_eq!(get(&t, &format!("/library/{id}")).await.status(), 404);
    assert_eq!(get(&t, &format!("/library/{id}/download")).await.status(), 404);
    assert_eq!(get(&t, &format!("/library/{id}/pages/p001.jpg")).await.status(), 404);
    assert!(!t.state.cfg.data_dir.join("library").join(&id).exists());
    assert_eq!(list(&t, "?q=garissa").await["total"], 0);
    problem(t.delete(&key, &format!("/v1/library/{id}")).await, 404).await;

    let id2 = find(&t, "?form=34b").await;
    let admin = |path: String| t.client.delete(t.url(&path)).bearer_auth("test-admin-token").send();
    let r = admin(format!("/v1/admin/library/{id2}?reason=a%20complaint")).await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(list(&t, "").await["total"], 1);
    problem(admin(format!("/v1/admin/library/{id2}")).await.unwrap(), 404).await;
    let log: Vec<(String, String)> = t
        .state
        .db
        .call(|c| {
            let mut st = c.prepare("SELECT actor, detail FROM audit_log WHERE action = 'library.taken_down' ORDER BY id")?;
            Ok(st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<Vec<_>>>()?)
        })
        .await
        .unwrap();
    assert_eq!(log.len(), 2);
    assert!(log[0].0.starts_with("key:") && log[0].1.contains("taken down by its publisher"));
    assert!(log[1].0 == "admin-api" && log[1].1.contains("a complaint"));
    t.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn only_publishers_may_ask_to_publish() {
    let t = TestServer::start(1, |_| {}).await;
    t.fake("FORMS=1\nRELEASED=1\nLIBRARY=1\n");
    let (_, key) = t.account(0, true).await;
    let f = t.upload(&key, "a.jpg").await;
    let p = problem(t.create_job(&key, json!({"file_ids": [f], "library": true})).await, 403).await;
    assert!(p["type"].as_str().unwrap().ends_with("#problem-library-not-allowed"), "{p}");
    let r = t.create_job(&key, json!({"file_ids": [f]})).await;
    assert_eq!(r.status(), 202);
    let j: Value = r.json().await.unwrap();
    assert_eq!(j["library"], false);
    t.wait_end(&key, j["id"].as_str().unwrap()).await;
    assert_eq!(list(&t, "").await["total"], 0);
    assert!(t.fake_file("last-pages.txt").is_none());
    let html = get(&t, "/library").await.text().await.unwrap();
    assert!(html.contains("Nothing has been published yet"));
    t.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_reader_can_show_the_redacted_pages_instead() {
    let t = library_server("", |c| c.library_pages = "redacted".into()).await;
    let (_, key) = t.account(0, true).await;
    publish(&t, &key).await;
    let id = find(&t, "?q=garissa").await;
    let b = get(&t, &format!("/library/{id}/pages/p001.jpg")).await.bytes().await.unwrap();
    assert!(String::from_utf8_lossy(&b).contains("fake redacted p001"));
    let html = get(&t, &format!("/library/{id}")).await.text().await.unwrap();
    assert!(html.contains("are removed here and in the PDF you download") && !html.contains("personal data included"), "{html}");
    assert_eq!(list(&t, "").await["data"][0]["pages_shown"], "redacted");
    t.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_form_whose_pages_cannot_be_made_is_left_out() {
    let t = library_server("PAGES_FAIL=form2.manifest.json\n", |_| {}).await;
    let (_, key) = t.account(0, true).await;
    publish(&t, &key).await;
    let l = list(&t, "").await;
    assert_eq!(l["total"], 2);
    assert_eq!(list(&t, "?q=047288137500202").await["total"], 0);
    t.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_library_has_its_own_rate_limit() {
    let t = library_server("", |c| {
        c.library_rate_limit_per_sec = 0.01;
        c.library_rate_limit_burst = 2;
    })
    .await;
    assert_eq!(get(&t, "/library").await.status(), 200);
    assert_eq!(get(&t, "/v1/library").await.status(), 200);
    problem(get(&t, "/library").await, 429).await;
    // the API's own public routes are not counted with it
    assert_eq!(get(&t, "/v1/pricing").await.status(), 200);
    t.stop().await;
}
