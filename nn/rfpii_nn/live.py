"""A job's round of live sampling as stage E's gate reads it (`promote
--stage-e`: live.json), from the job's report.json. Counts only: no group,
folder, document or page names.

    python3 -I -m rfpii_nn.live JOB_OUT_DIR > live.json

HARNESS.md §8 and §9: every page reviewed, no more than 0.5% of a group's
leaking (fewer than three in a group under 800), or, where the job samples,
the risky pages and a random sample bounding each group's leak rate. The
round passes if every group meets that, no pattern is open, the job was not
stopped, every `verify` and `verify --rerun` passed, and no held page went
to a cloud model. The job's other release conditions (the DPIA, the
controller record, the instructions) are the job's, not the networks': they
are listed among the failed conditions but not counted.

`review` says who reviewed, as the job's report does: `cloud` (a vision
model on another machine, the product's review), `local` (rfpii's own
reviewer, or a vision model on this machine: the lab's round) or `none`.
Only a cloud round counts for stage E (the owner's decision of 22 December
2026; `promote.live_sampling`); a lab round is reported.
"""
import argparse
import json
import os
import sys

COUNTS = ("documents", "published", "held", "released", "withdrawn", "verified", "verify_failed", "reruns", "reruns_failed",
          "at_risk", "findings", "quarantined")


def reviewer(r):
    """Who reviewed the job's pages, from its report: cloud, local or none
    (a report older than the field doesn't say: none)."""
    v = r.get("review") or {}
    if v.get("by") == "vision model":
        return "local" if v.get("on_this_machine") else "cloud"
    return "local" if v.get("by") == "local reviewer" else "none"


def summarise(r):
    res = {k: 0 for k in COUNTS}
    res.update({"groups": 0, "reviewed": {}, "population": 0, "sampled": 0, "sample_leaks": 0, "groups_bound_met": 0, "patterns": 0,
                "conditions_failed": {}, "stopped": bool(r.get("stopped")),
                "held_reasons": len((r.get("held") or {}).get("reasons") or {}), "model_requests": r.get("model_requests"),
                "held_sent_to_cloud": len(r.get("held_sent_to_cloud") or [])})
    for g in r.get("groups") or []:
        res["groups"] += 1
        for k in COUNTS:
            res[k] += int(g.get(k) or 0)
        for k, v in (g.get("reviewed") or {}).items():
            res["reviewed"][k] = res["reviewed"].get(k, 0) + int(v or 0)
        lr = g.get("leak_rate") or {}
        res["population"] += int(lr.get("population") or 0)
        res["sampled"] += int(lr.get("sampled") or 0)
        res["sample_leaks"] += int(lr.get("leaks") or 0)
        res["groups_bound_met"] += 1 if lr.get("met") else 0
        res["patterns"] += len(g.get("patterns") or [])
        for c in g.get("gate") or []:
            if not c.get("ok"):
                name = str(c.get("condition") or "")[:60]
                res["conditions_failed"][name] = res["conditions_failed"].get(name, 0) + 1
    res["passes"] = bool(res["groups"] and res["groups_bound_met"] == res["groups"] and res["patterns"] == 0 and not res["stopped"]
                         and res["verify_failed"] == 0 and res["reruns_failed"] == 0 and res["held_sent_to_cloud"] == 0)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="the job's output folder (holding report.json)")
    a = ap.parse_args(argv)
    with open(os.path.join(a.out, "report.json"), encoding="utf-8") as f:
        r = json.load(f)
    res = summarise(r)
    res["review"] = reviewer(r)
    if res["review"] != "cloud":
        res["note"] = "not reviewed by the product's cloud review: reported, not counted for stage E"
    json.dump(res, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
