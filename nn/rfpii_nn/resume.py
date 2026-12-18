"""Before `rfpii redact --resume` after the machine restarted: keep only the
documents a teacher run wrote whole.

    python3 -I nn/run.py rfpii_nn.resume --run RUN --sources SRC --done SAMPLE.done.jsonl [--apply]
    python3 -I nn/run.py rfpii_nn.resume --run RUN --expected N        # after: is the run whole?

`redact --resume` keeps a document whose PDF and manifest exist from a run
with the same settings; a restart can leave a file cut off, which it would
keep. This checks, and with `--apply` mends:

- the sources: each extracted file's size and SHA-256 against the
  extraction's list (a bad one fails the check: extract again);
- the ledger: a last line cut off is dropped; a broken chain fails;
- each published document: its manifest must parse, its PDF exist and
  match the manifest's output SHA-256, and the pair be in the ledger;
  otherwise both are removed, so the document is redone. A PDF without a
  manifest is removed;
- the review folder: `--resume` redoes every held document (only a
  published one counts as done), so it is removed and made anew, and its
  report.jsonl lists each held document once.

`--expected N`: published documents and held ones together make N.
Prints counts only; exits 1 when the run can't be resumed as it is or is
not whole.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def check_sources(done_list, src):
    n = bad = 0
    with open(done_list, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            e = json.loads(l)
            p = e["path"] if os.path.isabs(e["path"]) else os.path.join(src, e["path"])
            n += 1
            if not os.path.isfile(p) or os.path.islink(p) or os.path.getsize(p) != e["size"] or sha256(p) != e["sha256"]:
                bad += 1
    return {"sources": n, "sources_bad": bad}


def _ledger(path, apply):
    if not os.path.exists(path):
        return [], {"ledger_entries": 0, "ledger_last_line_cut": False, "ledger_chain_ok": True}
    raw = open(path, "rb").read()
    lines = [l for l in raw.split(b"\n") if l.strip()]
    entries, cut, broken = [], False, False
    for i, l in enumerate(lines):
        try:
            entries.append(json.loads(l))
        except ValueError:
            if i == len(lines) - 1:
                cut = True
            else:
                broken = True
    chain = not broken and all(e.get("seq") == i and (i == 0 or e.get("prev") == entries[i - 1].get("entry_hash"))
                               for i, e in enumerate(entries))
    if cut and chain and apply:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(b"".join(l + b"\n" for l in lines[:-1]))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    return entries, {"ledger_entries": len(entries), "ledger_last_line_cut": cut, "ledger_chain_ok": chain}


def check_run(run, apply=False):
    pub = os.path.join(run, "public")
    entries, out = _ledger(os.path.join(pub, "ledger.jsonl"), apply)
    in_ledger = {(e.get("source_sha256"), e.get("output_sha256")) for e in entries}
    kept = removed = orphans = 0
    why = {}
    listing = [(root, sorted(files, key=lambda f: not f.endswith(".manifest.json"))) for root, _, files in os.walk(pub)] if os.path.isdir(pub) else []
    for root, files in listing:
        for fn in files:
            p = os.path.join(root, fn)
            if fn.endswith(".manifest.json"):
                pdf = p[: -len(".manifest.json")] + ".pdf"
                bad = None
                try:
                    m = json.load(open(p, encoding="utf-8"))
                except ValueError:
                    bad = "manifest cut off"
                if bad is None and not os.path.isfile(pdf):
                    bad = "PDF missing"
                if bad is None and sha256(pdf) != m["output"]["pdf_sha256"]:
                    bad = "PDF not the manifest's"
                if bad is None and (m["source"]["sha256"], m["output"]["pdf_sha256"]) not in in_ledger:
                    bad = "not in the ledger"
                if bad is None:
                    kept += 1
                    continue
                removed += 1
                why[bad] = why.get(bad, 0) + 1
                if apply:
                    for q in (p, pdf):
                        if os.path.exists(q):
                            os.remove(q)
            elif fn.endswith(".pdf") and os.path.exists(p) and not os.path.exists(p[: -len(".pdf")] + ".manifest.json"):
                orphans += 1
                if apply:
                    os.remove(p)
    out.update({"published_kept": kept, "published_removed": removed, "removed_because": why, "pdf_without_manifest": orphans})
    rv = os.path.join(run, "review")
    out["review_removed"] = os.path.isdir(rv) and apply
    if out["review_removed"]:
        shutil.rmtree(rv)
    out["applied"] = apply
    return out


def count(run):
    pub = sum(1 for _, _, f in os.walk(os.path.join(run, "public")) for x in f if x.endswith(".manifest.json"))
    held = set()
    rp = os.path.join(run, "review", "report.jsonl")
    if os.path.exists(rp):
        for l in open(rp, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("ok") is not True:
                    held.add(r.get("sha256") or r.get("file"))
    return {"published": pub, "held": len(held), "total": pub + len(held)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.resume", description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--sources")
    ap.add_argument("--done", help="the extraction's list (corpus extract --done)")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--expected", type=int)
    a = ap.parse_args(argv)
    if a.expected is not None:
        c = count(a.run)
        c["expected"] = a.expected
        print(json.dumps(c))
        return 0 if c["total"] == a.expected else 1
    out = check_sources(a.done, a.sources) if a.done else {}
    out.update(check_run(a.run, a.apply))
    print(json.dumps(out))
    return 1 if out.get("sources_bad") or not out["ledger_chain_ok"] else 0


if __name__ == "__main__":
    sys.exit(main())
