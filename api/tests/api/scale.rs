//! The library at the size of a general election: about 46,000 polling
//! stations, six positions, so some 280,000 forms. Ignored by default (it
//! takes a minute or two); run it optimised, as a server runs:
//!
//!     cargo test --release --test api scale -- --ignored --nocapture
//!
//! It prints how long loading, placing and each page take.

use crate::common::TestServer;
use rfpii_api::areas::{self, Filter};
use std::time::Instant;

/// A synthetic register: 47 counties, about 290 constituencies, 1,450
/// wards, 24,000 centres and 46,000 stations (no real names).
fn register() -> String {
    let mut csv = String::from("station_code,county_name,constituency_name,ward_name,centre_name,registered_voters\n");
    let mut n = 0usize;
    for county in 1..=47 {
        let constituencies = 5 + (county * 7) % 4; // 5 to 8
        for k in 1..=constituencies {
            let constituency = (county - 1) * 8 + k;
            for w in 1..=5 {
                let ward = (constituency - 1) * 5 + w;
                let centres = 14 + (ward * 3) % 5; // 14 to 18
                for c in 1..=centres {
                    let streams = [2, 1, 2, 2, 1, 3, 2, 2, 1, 2, 3, 2][(ward + c) % 12];
                    for s in 1..=streams {
                        n += 1;
                        csv.push_str(&format!(
                            "{county:03}{constituency:03}{ward:04}{c:03}{s:02},COUNTY {county},CONSTITUENCY {constituency},WARD {ward},CENTRE {ward}-{c} SCHOOL,{}\n",
                            300 + n % 400
                        ));
                    }
                }
            }
        }
    }
    csv
}

fn time<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let out = f();
    println!("{what:<58} {:>9.1} ms", t.elapsed().as_secs_f64() * 1000.0);
    out
}

#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn a_general_election_at_full_size() {
    let t = TestServer::start(0, |_| {}).await;
    let reg = register();
    let stations = areas::register_from_csv(reg.as_bytes()).unwrap();
    let codes: Vec<String> = stations.iter().map(|s| s.code.clone()).collect();
    println!("register: {} stations", stations.len());
    let db = t.state.db.clone();

    let report = db
        .with(|c| {
            // every station's six Series A forms, published before the
            // portal (placed from their columns and file names), and the tallies
            c.execute_batch(
                "INSERT INTO accounts (id, name, created_at) VALUES ('acct_scale', 'Scale', 0);
                 INSERT INTO jobs (id, account_id, status, request_json, period, forms_requested, max_attempts, created_at) VALUES ('job_scale', 'acct_scale', 'succeeded', '{}', '2022-08', 0, 3, 0);",
            )?;
            let n = time("insert 280k documents (unplaced)", || -> anyhow::Result<usize> {
                let tx = c.transaction()?;
                let mut n = 0;
                {
                    let mut st = tx.prepare(
                        "INSERT INTO library_docs (id, account_id, job_id, unit, title, form, election, year, county, constituency, ward, station, captured_at,
                           source_name, source_sha256, pdf_sha256, pdf_bytes, masked_json, pages_json, published_at, placed)
                         VALUES (?1, 'acct_scale', 'job_scale', ?1, ?2, ?3, NULL, '2022', ?4, ?5, ?6, ?7, '2022-08-09T18:00:00', ?8, 'aa', 'bb', 250000, '{}', '{}', ?9, 0)",
                    )?;
                    let mut add = |form: &str, code: &str, station: Option<&str>| -> anyhow::Result<()> {
                        n += 1;
                        let name = areas::portal_name(form, code).unwrap();
                        let part = |a: usize, b: usize| (code.len() >= b).then(|| code[a..b].to_string());
                        st.execute(rusqlite::params![format!("doc_{n:032}"), format!("Form {form}"), form, part(0, 3), part(3, 6), part(6, 10), station, format!("{name}.pdf"), n as i64])?;
                        Ok(())
                    };
                    for code in &codes {
                        for f in ["34A", "35A", "36A", "37A", "38A", "39A"] {
                            add(f, code, Some(code))?;
                        }
                    }
                    let constituencies: std::collections::BTreeSet<&str> = codes.iter().map(|c| &c[..6]).collect();
                    let wards: std::collections::BTreeSet<&str> = codes.iter().map(|c| &c[..10]).collect();
                    let counties: std::collections::BTreeSet<&str> = codes.iter().map(|c| &c[..3]).collect();
                    for k in &constituencies {
                        for f in ["34B", "35B", "37B", "38B", "39B"] {
                            add(f, k, None)?;
                        }
                    }
                    for w in &wards {
                        add("36B", w, None)?;
                    }
                    for k in &counties {
                        for f in ["37C", "38C", "39C"] {
                            add(f, k, None)?;
                        }
                    }
                    add("34C", "", None)?;
                }
                tx.commit()?;
                Ok(n)
            })?;
            println!("documents: {n}");
            time("backfill: place and index them all (no election yet)", || rfpii_api::library::backfill(c, &t.state.cfg.data_dir))?;
            let e = areas::election_from_json(
                "ge-2022",
                br#"{"name": "General Election 2022", "kind": "general", "default": true, "date": "2022-08-09", "positions": ["PRES", "MNA", "MCA", "GOV", "SEN", "CWMNA"]}"#,
            )
            .map_err(anyhow::Error::msg)?;
            time("save the election (reassign and retitle 280k)", || areas::save_election(c, 1, &e))?;
            let r = time("load the register (46k stations; slots, links, titles)", || areas::load_register(c, 2, "ge-2022", &stations)).map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(r)
        })
        .unwrap();
    println!("expected {}, reported {}, documents {}", report["expected_forms"], report["reported_forms"], report["documents"]);
    assert_eq!(report["reported_forms"], report["documents"]);

    let some = codes[codes.len() / 2].clone();
    db.with(|c| {
        let e = areas::find_election(c, "ge-2022")?.unwrap();
        let a = Filter::default();
        let pres = Filter { position: Some("PRES"), ..Default::default() };
        for (what, code, f) in [
            ("area view: Kenya, Form A", "", &a),
            ("area view: Kenya, Form A, President", "", &pres),
            ("area view: a county", &some[..3], &a),
            ("area view: a constituency", &some[..6], &a),
            ("area view: a ward", &some[..10], &a),
            ("area view: a centre (its stations' forms)", &some[..13], &a),
        ] {
            let v = time(what, || areas::area_view(c, &e, code, f))?;
            assert!(v.total.expected.unwrap() > 0);
        }
        let b = Filter { series: 'B', ..Default::default() };
        time("area view: Kenya, Form B", || areas::area_view(c, &e, "", &b))?;
        time("area view: a county, Form B (its constituencies' tallies)", || areas::area_view(c, &e, &some[..3], &b))?;
        let cs = Filter { series: 'C', ..Default::default() };
        time("area view: a county, Form C", || areas::area_view(c, &e, &some[..3], &cs))?;
        let id: String = c.query_row("SELECT id FROM library_docs WHERE area_code = ?1 AND position = 'MCA'", [&some], |r| r.get(0))?;
        time("a form's place (breadcrumb, others, previous and next)", || areas::doc_place(c, &id))?;
        time("download all of a county (count the forms)", || areas::doc_count(c, "ge-2022", &some[..3], &a))?;
        time("download all of a constituency (list them)", || areas::zip_docs(c, "ge-2022", &some[..6], &a, 2000))?;
        let s = rfpii_api::library::Search { q: "centre 700".into(), limit: 10, ..Default::default() };
        time("search: two words", || rfpii_api::library::search(c, &s))?;
        Ok(())
    })
    .unwrap();

    // the pages over HTTP: built, then from the cache
    for path in [
        "/library".to_string(),
        format!("/library/elections/ge-2022/{}", &some[..3]),
        format!("/library/elections/ge-2022/{}/{}", &some[..3], &some[3..6]),
        format!("/library/elections/ge-2022/{}/{}/{}", &some[..3], &some[3..6], &some[6..10]),
        format!("/library/elections/ge-2022/{}/{}/{}/{}", &some[..3], &some[3..6], &some[6..10], &some[10..13]),
        format!("/v1/library/areas?area={}", &some[..6]),
    ] {
        for round in ["built", "cached"] {
            let at = Instant::now();
            let r = t.client.get(t.url(&path)).send().await.unwrap();
            assert_eq!(r.status(), 200, "{path}");
            let body = r.bytes().await.unwrap();
            println!("GET {path:<50} {round:<6} {:>7.1} ms  {:>7} bytes", at.elapsed().as_secs_f64() * 1000.0, body.len());
        }
    }
    t.stop().await;
}
