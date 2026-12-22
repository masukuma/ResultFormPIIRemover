"""The gate for stages B and C (NEURAL.md §7; the owner's decision of 19
December 2026): planted-leak tests in place of a person's check. A
version passes a stage when, together,

- **the gold set** meets §6.2's targets that apply to M1 and M2: field
  recall at IoU 0.3 at least the teacher's (and at least 0.99 for ID and
  phone numbers), page class and turn at least 0.995, no more names or
  results regions touched than the teacher, under 2 s a page, and the same
  answers when read again;
- **the flagged disagreements** pass §6.3's rule for the stage
  (`disagree.gate`: on all the shadow's published pages, and on those of
  constituencies the round never trained on);
- **the planted-leak test** finds every leak planted locally on held-out
  real redacted pages (`review measure --split test`), and there are at
  least 199 of them, so that the 95% lower bound on the recall (0.05 to the
  power 1/n with all n found) reaches 0.985, the recall at which HARNESS.md
  §8's leak-rate bound still holds (NEURAL.md §12, milestone 4). For stage
  B the leaks are those stage B masks (M2's boxes at its own thresholds on
  the page before any mask); for stage C, those the local review finds.

Stage D (the owner's decision of 19 December 2026: degraded-copy tests in
place of a person's check of live output) passes when, with the gold
targets and §6.3's rule for D, `rfpii_nn.stage_d`'s three tests pass
(`--stage-d DIR`: its degraded.json, synthetic.json and plant.json):

- **degraded copies** of held-out real published pages (constituencies no
  round trained on), the teacher's masks moved with them, read as held
  pages: every block the teacher blacked black on what stage D publishes,
  no page missed, no results region touched, on at least 600 published
  pages;
- **synthetic held-like pages**: field recall 1.0;
- **leaks planted on stage D's own output**: all found, at least 199.

A stamp M2 misses counts against D and E (kind 3) only where the stage's
own stamp finder misses it too (the owner's decision of 19 December 2026;
`--stamp-rule all` counts every one, milestone 5's rule): in §6.3's rule
when the report was made with `disagree --stage-stamps`, and on the
degraded copies from what the stage protects on the page it publishes.

Stage E (`--stage-e DIR`: the networks the primary reader, the templates a
check) passes when, with the gold targets and §6.3's rule for E (every
flagged miss, kinds 2 and 4, counts; none is allowed), `rfpii_nn.stage_d`'s
three tests pass on stage E's runs (degraded copies: at least 5,000
published pages), stage E's own checks flag no miss (no block the
templates black and the networks don't), DIR holds the passing results of
the shortcut tests (shortcuts.json), of the weight reading (weights.json:
every flag tested and dismissed or fixed) and of a round of live sampling
(live.json: the job's leak-rate condition, HARNESS.md), and, by the
owner's decisions of 22 December 2026:

- that round was reviewed by **the product's cloud review** (a job the
  owner runs); one reviewed by the local reviewer is reported, not counted;
- the version was **trained from scratch without one county** (RUN's
  run.json: M1 and M2 each from no earlier weights, the same county kept
  out of both) and passes the county test on it (shortcuts.json). A round
  that starts from weights that saw the county doesn't show what the
  networks do on a county they never saw.

No person looks. Prints JSON: aggregates only.

    python3 -I nn/run.py rfpii_nn.promote --run RUN [--report DIR] --review RUN/review-test.json [--stage-d DIR] [--stage-e DIR] \
        [--stamp-rule real_misses|all]
"""

import argparse
import json
import math
import os
import statistics
import sys

from . import disagree

FIELDS = ("signature", "id_number", "phone_number")
RECALL_NEEDED = 0.985
PLANTED_NEEDED = math.ceil(math.log(0.05) / math.log(RECALL_NEEDED))  # 199
CLASS_AND_TURN = 0.995
NUMBER_RECALL = 0.99
TIME_MS = 2000
PAGES_NEEDED_E = 5000  # degraded copies stage E publishes (`stage_d.PAGES_NEEDED_E`)


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def median_ms(shadow):
    tot = []
    with open(shadow, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tot.append((json.loads(line).get("ms") or {}).get("total", 0.0))
    return round(statistics.median(tot), 1) if tot else None


def gold_targets(scores, repeat, ms):
    """§6.2's targets that apply to M1 and M2, from `score`'s output."""
    syn = scores["synthetic"]
    t, s = syn["fields_teacher_on_its_published_pages"], syn["fields_student_on_the_same_pages"]
    checks = {}
    for c in FIELDS:
        need = t[c]["recall@0.3"] if c == "signature" else max(t[c]["recall@0.3"], NUMBER_RECALL)
        v = s[c]["recall@0.3"]
        checks[c + "_recall"] = {"value": v, "limit": need, "pass": v >= need}
    ct = syn["page_class_and_turn"]["student"]["class_and_turn"]["accuracy"]
    checks["class_and_turn"] = {"value": ct, "limit": CLASS_AND_TURN, "pass": ct >= CLASS_AND_TURN}
    col = syn["collateral"]
    for k, sk, tk in (("names_touched", "student_names_touched_published", "teacher_names_touched"),
                      ("regions_touched", "student_regions_touched_published", "teacher_regions_touched")):
        checks[k] = {"value": col[sk], "limit": col[tk], "pass": col[sk] <= col[tk]}
    checks["time_per_page_ms"] = {"value": ms, "limit": TIME_MS, "pass": ms is not None and ms < TIME_MS}
    checks["repeatable"] = {"value": "%d of %d" % (repeat["identical"], repeat["pages_in_both"]),
                            "pass": repeat["different"] == 0 and repeat["identical"] > 0}
    return checks


def planted(review, stage):
    """The planted-leak test of a stage, from `review measure` on held-out
    real pages."""
    r = review["real"]
    found = r["found_by_stage_b"] if stage == "B" else r["found"]
    return {"leaks": r["leaks"], "found": found, "needed": PLANTED_NEEDED,
            "pass": r["leaks"] >= PLANTED_NEEDED and found == r["leaks"]}


def with_stamp_rule(gate, summary, stamps):
    """A stage's gate from the report, its kind-3 check counted again under
    the stamp rule `stamps` (stages D and E)."""
    if gate is None or "kind3_flagged_share_of_pages" not in gate["checks"]:
        return gate
    g = dict(gate, checks=dict(gate["checks"]))
    g["checks"]["kind3_flagged_share_of_pages"] = disagree.kind3_check(summary, stamps)
    g["pass"] = all(c["pass"] for c in g["checks"].values())
    return g


def flagged(summary, stage, stamps=disagree.STAMP_RULE):
    fl = with_stamp_rule(summary["gates"].get(stage), summary, stamps)
    if fl is None:
        return {"flagged_rule": {"pass": False, "why": "not in the report"}}
    gu = summary.get("gates_untrained") or {}
    un = (gu.get("gates") or {}).get(stage)
    if un is not None and gu.get("groups"):
        un = with_stamp_rule(un, disagree.group_summary(summary, gu["groups"]), stamps)
    g = {"flagged_rule": {"pass": fl["pass"], "failing": sorted(k for k, c in fl["checks"].items() if not c["pass"])}}
    k3 = fl["checks"].get("kind3_flagged_share_of_pages")
    if k3:
        g["flagged_rule"]["kind3"] = {k: k3[k] for k in ("value", "flagged", "stamp_rule")}
    if un:
        g["flagged_rule_untrained_pages"] = {"pass": un["pass"], "failing": sorted(k for k, c in un["checks"].items() if not c["pass"])}
    return g


def stage_d(gt, summary, d, stage="D", stamps=disagree.STAMP_RULE):
    """Stage D (or E's same three tests): the gold targets, §6.3's rule for
    the stage, and the three tests of `rfpii_nn.stage_d` (files in `d`) in
    place of a person's check."""
    g = {"gold_targets": {"pass": all(c["pass"] for c in gt.values()), "failing": sorted(k for k, c in gt.items() if not c["pass"])}}
    g.update(flagged(summary, stage, stamps))
    have = lambda name: os.path.exists(os.path.join(d, name)) if d else False
    if have("degraded.json"):
        x = load(os.path.join(d, "degraded.json"))
        st = x.get("stamps") or {}
        g["degraded_copies"] = {"published": x["published"], "needed": x["gate"]["pages_needed"], "held": x["held"], "block_recall": x["block_recall"],
                                "pages_missed": x["pages_missed"], "results_region_pages_touched": x["results_region_pages_touched"],
                                "stamps": {"rule": st.get("rule"), "pages_counted": st.get("pages_counted"), "share_of_pages": st.get("share_of_pages")},
                                "pass": x["gate"]["passes"]}
        if x["gate"].get("stamp_rule") not in (None, stamps):
            g["degraded_copies"]["why"] = "scored under stamp rule %s, not %s" % (x["gate"]["stamp_rule"], stamps)
            g["degraded_copies"]["pass"] = False
        if stage == "E":
            if x["gate"]["pages_needed"] < PAGES_NEEDED_E:
                g["degraded_copies"]["pass"] = False
                g["degraded_copies"]["why"] = "scored for fewer than %d pages" % PAGES_NEEDED_E
            se = x.get("stage_e") or {}
            n = sum((se.get(k) or {}).get("regions", 0) for k in ("kind2", "kind4"))
            g["stage_e_own_checks"] = {"flagged_misses": n, "pages_with_flagged_misses": se.get("pages_with_flagged_misses"),
                                       "networks_block_recall": se.get("networks_block_recall"),
                                       "pages_read_by_stage_e": (x.get("stages") or {}).get("E", 0),
                                       "pass": bool(se) and n == 0 and (x.get("stages") or {}).get("E", 0) == x["published"]}
    else:
        g["degraded_copies"] = {"pass": False, "why": "not measured"}
    if have("synthetic.json"):
        x = load(os.path.join(d, "synthetic.json"))
        g["synthetic_held_pages"] = {"published": x["published"], "fields": x["fields"], "field_recall": x["field_recall"],
                                     "results_region_pages_touched": x["results_region_pages_touched"], "pass": x["gate"]["passes"]}
    else:
        g["synthetic_held_pages"] = {"pass": False, "why": "not measured"}
    if have("plant.json"):
        x = load(os.path.join(d, "plant.json"))
        g["planted_on_stage_d_output"] = {"leaks": x["leaks"], "found": x["found"], "needed": PLANTED_NEEDED,
                                          "pass": x["leaks"] >= PLANTED_NEEDED and x["found"] == x["leaks"]}
    else:
        g["planted_on_stage_d_output"] = {"pass": False, "why": "not measured"}
    g["pass"] = all(x["pass"] for x in g.values())
    return g


def live_sampling(x):
    """The round of live sampling (`rfpii_nn.live`): counted when the
    product's cloud review made it, else only reported."""
    by = x.get("review") or "none"
    g = {"pass": bool(x.get("passes")) and by == "cloud", "review": by, "round_passes": bool(x.get("passes"))}
    if by != "cloud":
        g["why"] = "not a job reviewed by the product's cloud review: reported, not counted"
    return g


def untrained_county(run, shortcuts):
    """The version was trained from scratch without one county, and reads
    that county as well as others it never trained on: `run` its run.json,
    `shortcuts` its shortcuts.json."""
    if not run:
        return {"pass": False, "why": "no run.json"}
    parts = {m: run.get(m) or {} for m in ("m1", "m2")}
    scratch = sorted(m for m, x in parts.items() if "init" in x and x["init"] is None)
    out = [sorted((x.get("data") or {}).get("held_out_counties") or []) for x in parts.values()]
    kept = bool(out[0]) and out[0] == out[1]
    test = ((shortcuts or {}).get("tests") or {}).get("county") or {}
    g = {"trained_from_scratch": scratch, "same_county_kept_out_of_both": kept, "county_test": bool(test.get("pass"))}
    g["pass"] = len(scratch) == 2 and kept and g["county_test"]
    if not g["pass"]:
        g["why"] = ("started from an earlier round's weights" if len(scratch) < 2 else
                    "no one county kept out of both M1 and M2" if not kept else "the county test failed or wasn't made")
    return g


def stage_e(gt, summary, d, stamps=disagree.STAMP_RULE, run=None):
    """Stage E: stage D's tests on stage E's runs (at least 5,000 degraded
    copies published), its own checks flagging no miss, the results in `d`
    of the shortcut tests and the weight reading, each of which must say it
    passed, a round of live sampling with the cloud review, and a version
    trained from scratch without one county (`run`: its run.json)."""
    g = stage_d(gt, summary, d, "E", stamps)
    if "planted_on_stage_d_output" in g:
        g["planted_on_stage_e_output"] = g.pop("planted_on_stage_d_output")
    read = {}
    for name, key in (("shortcuts.json", "shortcut_tests"), ("weights.json", "weight_reading"), ("live.json", "live_sampling")):
        p = os.path.join(d, name) if d else None
        if p and os.path.exists(p):
            x = read[key] = load(p)
            g[key] = live_sampling(x) if key == "live_sampling" else {"pass": bool(x.get("passes")), "why": x.get("why")}
        else:
            g[key] = {"pass": False, "why": "not measured"}
    g["untrained_county"] = untrained_county(run, read.get("shortcut_tests"))
    g["pass"] = all(x["pass"] for k, x in g.items() if k != "pass")
    return g


def gate(scores, summary, repeat, ms, review, d=None, e=None, stamps=disagree.STAMP_RULE, run=None):
    """Stages B, C, D and E: each check, and whether the stage passes."""
    gt = gold_targets(scores, repeat, ms)
    out = {}
    for stage in ("B", "C"):
        g = {"gold_targets": {"pass": all(c["pass"] for c in gt.values()), "failing": sorted(k for k, c in gt.items() if not c["pass"])}}
        g.update(flagged(summary, stage))
        g["planted_leaks"] = planted(review, stage) if review else {"pass": False, "why": "not measured"}
        g["pass"] = all(x["pass"] for x in g.values())
        out[stage] = g
    out["D"] = stage_d(gt, summary, d, "D", stamps)
    if e is not None:
        out["E"] = stage_e(gt, summary, e, stamps, run)
    return {"gold_targets": gt, "stamp_rule": stamps, "stages": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="a round's run folder: scores.json, report/summary.json, repeat.json, shadow.jsonl, "
                                                 "and for stage E run.json")
    ap.add_argument("--report", help="the disagreement report to read (default RUN/report)")
    ap.add_argument("--review", help="`review measure`'s output on the test split")
    ap.add_argument("--stage-d", help="`rfpii_nn.stage_d`'s outputs: degraded.json, synthetic.json, plant.json")
    ap.add_argument("--stage-e", help="stage E's: degraded.json, synthetic.json, plant.json (`rfpii_nn.stage_d` on stage E's runs), "
                                      "shortcuts.json, weights.json, live.json")
    ap.add_argument("--stamp-rule", choices=disagree.STAMP_RULES, default=disagree.STAMP_RULE,
                    help="how a stamp M2 misses counts against D and E (default the owner's: real misses only)")
    a = ap.parse_args(argv)
    d = a.run
    rep = a.report or os.path.join(d, "report")
    run = os.path.join(d, "run.json")
    res = gate(load(os.path.join(d, "scores.json")), load(os.path.join(rep, "summary.json")), load(os.path.join(d, "repeat.json")),
               median_ms(os.path.join(d, "shadow.jsonl")), load(a.review) if a.review else None, a.stage_d, a.stage_e, a.stamp_rule,
               load(run) if os.path.exists(run) else None)
    json.dump(res, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
