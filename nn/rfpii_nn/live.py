"""A job's round of live sampling as stage E's gate reads it (`promote
--stage-e`: live.json), from the job's report.json. Counts only: no group,
folder, document or page names.

    python3 -I -m rfpii_nn.live JOB_OUT_DIR > live.json

HARNESS.md §8 and §9: the pages above the risk threshold reviewed, and a
random sample from each group bounding its leak rate (700 random pages with
no leak, more after one; a group of 700 or fewer reviewed whole). The round
passes if every group's sample bounds its leak rate, no pattern is open,
the job was not stopped, every `verify` and `verify --rerun` passed, and no
held page went to a cloud model. The job's other release conditions (the
DPIA, the controller record, the instructions) are the job's, not the
networks': they are listed among the failed conditions but not counted.
"""
import argparse
import json
import os
import sys

COUNTS = ("documents", "published", "held", "released", "withdrawn", "verified", "verify_failed", "reruns", "reruns_failed",
          "at_risk", "findings", "quarantined")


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
    ap.add_argument("--review", default="local", choices=("local", "cloud"),
                    help="the job's review: the local reviewer (the lab's round) or the cloud review (the product's)")
    a = ap.parse_args(argv)
    with open(os.path.join(a.out, "report.json"), encoding="utf-8") as f:
        res = summarise(json.load(f))
    res["review"] = a.review
    if a.review == "local":
        res["note"] = ("the lab's round: the job's own review by the local reviewer in place of the cloud review; "
                       "the product would send the pages the networks alone decide, the risky pages and the sample to the cloud review")
    json.dump(res, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
