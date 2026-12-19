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

No person looks. Prints JSON: aggregates only.

    python3 -I nn/run.py rfpii_nn.promote --run RUN [--report DIR] --review RUN/review-test.json [--stage-d DIR]
"""

import argparse
import json
import math
import os
import statistics
import sys

FIELDS = ("signature", "id_number", "phone_number")
RECALL_NEEDED = 0.985
PLANTED_NEEDED = math.ceil(math.log(0.05) / math.log(RECALL_NEEDED))  # 199
CLASS_AND_TURN = 0.995
NUMBER_RECALL = 0.99
TIME_MS = 2000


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


def flagged(summary, stage):
    fl = summary["gates"].get(stage)
    if fl is None:
        return {"flagged_rule": {"pass": False, "why": "not in the report"}}
    un = ((summary.get("gates_untrained") or {}).get("gates") or {}).get(stage)
    g = {"flagged_rule": {"pass": fl["pass"], "failing": sorted(k for k, c in fl["checks"].items() if not c["pass"])}}
    if un:
        g["flagged_rule_untrained_pages"] = {"pass": un["pass"], "failing": sorted(k for k, c in un["checks"].items() if not c["pass"])}
    return g


def stage_d(gt, summary, d):
    """Stage D: the gold targets, §6.3's rule for D, and the three tests of
    `rfpii_nn.stage_d` (files in `d`) in place of a person's check."""
    g = {"gold_targets": {"pass": all(c["pass"] for c in gt.values()), "failing": sorted(k for k, c in gt.items() if not c["pass"])}}
    g.update(flagged(summary, "D"))
    have = lambda name: os.path.exists(os.path.join(d, name)) if d else False
    if have("degraded.json"):
        x = load(os.path.join(d, "degraded.json"))
        g["degraded_copies"] = {"published": x["published"], "needed": x["gate"]["pages_needed"], "held": x["held"], "block_recall": x["block_recall"],
                                "pages_missed": x["pages_missed"], "results_region_pages_touched": x["results_region_pages_touched"],
                                "pass": x["gate"]["passes"]}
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


def gate(scores, summary, repeat, ms, review, d=None):
    """Stages B, C and D: each check, and whether the stage passes."""
    gt = gold_targets(scores, repeat, ms)
    out = {}
    for stage in ("B", "C"):
        g = {"gold_targets": {"pass": all(c["pass"] for c in gt.values()), "failing": sorted(k for k, c in gt.items() if not c["pass"])}}
        g.update(flagged(summary, stage))
        g["planted_leaks"] = planted(review, stage) if review else {"pass": False, "why": "not measured"}
        g["pass"] = all(x["pass"] for x in g.values())
        out[stage] = g
    out["D"] = stage_d(gt, summary, d)
    return {"gold_targets": gt, "stages": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="a round's run folder: scores.json, report/summary.json, repeat.json, shadow.jsonl")
    ap.add_argument("--report", help="the disagreement report to read (default RUN/report)")
    ap.add_argument("--review", help="`review measure`'s output on the test split")
    ap.add_argument("--stage-d", help="`rfpii_nn.stage_d`'s outputs: degraded.json, synthetic.json, plant.json")
    a = ap.parse_args(argv)
    d = a.run
    rep = a.report or os.path.join(d, "report")
    res = gate(load(os.path.join(d, "scores.json")), load(os.path.join(rep, "summary.json")), load(os.path.join(d, "repeat.json")),
               median_ms(os.path.join(d, "shadow.jsonl")), load(a.review) if a.review else None, a.stage_d)
    json.dump(res, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
