"""The model registry (`nn/registry.json`, NEURAL.md §6.4): every version of
every model, its stage, the SHA-256 of its ONNX file and where it is kept.
The weights themselves are not in the repository.

    python3 -I nn/run.py rfpii_nn.registry add --run RUN --version S_0 --stage A --round 0 --where HOST:PATH [--reviewer R1RUN] [--registry nn/registry.json]
    python3 -I nn/run.py rfpii_nn.registry check --run RUN [--registry nn/registry.json]

`add` reads the run's `run.json` and `export.json` and records, per model:
its name, version, stage, round, the ONNX file's SHA-256 and size, where it
is kept, the recipe and its seed, the code's commit, the library versions,
the counts and the SHA-256 of its data list, and its model card; for M2
also its input side, classes and thresholds, the version it was trained
from and any repair (milestone 4). A file already registered under another
version of the same model (M1 of a repaired version, which is its round's
own) is not added again. With `--reviewer`, R1 of that run is added too
(`rfpii_nn.review`: its check threshold and its find thresholds). With
`--ink RUN` (repeated), M3 or M4 of each run (`rfpii_nn.m3`,
`rfpii_nn.m4`: its `run.json` and `export-m3.json` or `export-m4.json`) is
added too (milestone 5). `check` says whether the run's ONNX files are the ones
registered.
"""

import argparse
import hashlib
import json
import os
import sys

SCHEMA = "rfpii/nn-registry/1"
STAGES = ("A", "B", "C", "D", "E")
CARDS = {"m1": "cards/m1-%s.md", "m2": "cards/m2-%s.md", "r1": "cards/r1-%s.md", "m3": "cards/m3-%s.md", "m4": "cards/m4-%s.md"}
NAMES = {"m1": "M1 page classifier", "m2": "M2 field detector", "r1": "R1 leak checker", "m3": "M3 ink segmenter", "m4": "M4 character slots"}


def card_name(key, version):
    """cards/m2-s1.md for S_1; cards/m2-s1-repaired.md for S_1'."""
    return "nn/" + CARDS[key] % version.lower().replace("_", "").replace("'", "-repaired")


def put(reg, entry):
    """Add `entry`, replacing the same model's same version; a file already
    registered under another version is not added again."""
    same = [m for m in reg["models"] if m["model"] == entry["model"] and m["onnx"]["sha256"] == entry["onnx"]["sha256"] and m["version"] != entry["version"]]
    if same:
        return False
    reg["models"] = [m for m in reg["models"] if not (m["model"] == entry["model"] and m["version"] == entry["version"])] + [entry]
    return True


def load(path):
    if not os.path.exists(path):
        return {"schema": SCHEMA, "rule": "every version is added, none removed; a version's stage only moves by the gate (NEURAL.md §7)", "models": []}
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    if r.get("schema") != SCHEMA:
        raise ValueError("%s: schema %r" % (path, r.get("schema")))
    return r


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ink_where(where, ink_dir):
    """Where an ink model's weights are kept: the host named in `where`
    ("host:folder") and the ink run's own folder."""
    host = where.split(":", 1)[0] if ":" in where else where
    return "%s:%s" % (host, os.path.abspath(ink_dir).rstrip("/"))


def add_ink(reg, ink_dir, version, stage, rnd, where, real_forms=True):
    """M3 and M4 of a run (milestone 5)."""
    run = json.load(open(os.path.join(ink_dir, "run.json"), encoding="utf-8"))
    for key in ("m3", "m4"):
        ep = os.path.join(ink_dir, "export-%s.json" % key)
        if key not in run or not os.path.exists(ep):
            continue
        r = run[key]
        e = json.load(open(ep, encoding="utf-8"))
        path = os.path.join(ink_dir, e["onnx"])
        sha = sha256(path)
        if sha != e["sha256"]:
            raise ValueError("%s changed since it was exported" % path)
        parity = {"max_abs_diff": e["max_abs_diff"]}
        if key == "m3":
            parity["same_marks_per_million"] = e["same_marks_per_million"]
            data = {"tiles": r["tiles"], "by_source": r["tiles_by_source"]}
        else:
            parity["same_slots"] = e["same_slots"]
            data = {"strips": r["strips"]}
        data.update({"data_list_sha256": r["data_list_sha256"], "real_forms": real_forms})
        entry = {
            "model": key.upper(), "name": NAMES[key], "version": version, "stage": stage, "round": rnd,
            "onnx": {"file": e["onnx"], "sha256": sha, "bytes": os.path.getsize(path), "opset": e["opset"], "parity": parity},
            "kept_at": "%s/%s" % (ink_where(where, ink_dir), e["onnx"]),
            "created": r["finished"], "recipe": "nn/recipes/%s.json" % key, "seed": r["recipe"].get("seed"), "commit": r["commit"],
            "versions": r["versions"], "params": r["params"], "data": data,
            "card": card_name(key, version),
        }
        if r.get("repair"):
            entry["repair"] = r["repair"]
        if key == "m3":
            entry["outputs"] = ["paper", "print", "pen", "stamp"]
            entry["input"] = {"tile": 512, "overlap": 64}
        else:
            entry["outputs"] = ["inside", "cut"]
            entry["input"] = {"strip_height": 48, "max_width": 640}
        put(reg, entry)


def add(registry, run_dir, version, stage, rnd, where, real_forms=True, reviewer=None, ink=None):
    if stage not in STAGES:
        raise ValueError("stage %r" % stage)
    from .models import CLASSES
    reg = load(registry)
    run = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))
    ep = os.path.join(run_dir, "export.json")
    exp = json.load(open(ep, encoding="utf-8")) if os.path.exists(ep) else {}
    for key in ("m1", "m2"):
        if key not in run or key not in exp:
            continue
        r, e = run[key], exp[key]
        path = os.path.join(run_dir, e["onnx"])
        sha = sha256(path)
        if sha != e["sha256"]:
            raise ValueError("%s changed since it was exported" % path)
        entry = {
            "model": key.upper(), "name": NAMES[key], "version": version, "stage": stage, "round": rnd,
            "onnx": {"file": e["onnx"], "sha256": sha, "bytes": os.path.getsize(path), "opset": e["opset"],
                     "parity": {"max_abs_diff": e["max_abs_diff"], "same_answers": e["same_answers"], "inputs": e["checked_inputs"]}},
            "kept_at": "%s/%s" % (where.rstrip("/"), e["onnx"]),
            "created": r["created"], "recipe": "nn/recipes/" + r["recipe_file"], "seed": r["seed"], "commit": r["commit"],
            "versions": r["versions"], "params": r["params"],
            "data": {"train_pages": r["data"]["train_pages"], "val_pages": r["data"]["val_pages"], "by_source": r["data"]["train_by_source"],
                     "data_list_sha256": r["data"]["data_list_sha256"], "real_forms": real_forms},
            "card": card_name(key, version),
        }
        if r.get("init"):
            entry["trained_from"] = r["init"]
        if key == "m2":
            entry["thresholds"] = r.get("thresholds")
            rec = r.get("recipe") or {}
            entry["input"] = {"side": rec.get("side", 768)}
            entry["classes"] = list(CLASSES[: int(rec.get("classes", 9))])
            if r.get("repair"):
                entry["repair"] = r["repair"]
        put(reg, entry)
    if reviewer:
        meta = json.load(open(os.path.join(reviewer, "r1_run.json"), encoding="utf-8"))
        e = json.load(open(os.path.join(reviewer, "r1_export.json"), encoding="utf-8"))
        path = os.path.join(reviewer, e["onnx"])
        sha = sha256(path)
        if sha != e["sha256"]:
            raise ValueError("%s changed since it was exported" % path)
        m2 = [m for m in reg["models"] if m["model"] == "M2" and m["version"] == version]
        th = m2[0]["thresholds"] if m2 else None
        from .review import find_thresholds_of
        entry = {
            "model": "R1", "name": NAMES["r1"], "version": version, "stage": stage, "round": rnd,
            "onnx": {"file": e["onnx"], "sha256": sha, "bytes": os.path.getsize(path), "opset": 17,
                     "parity": {"max_abs_diff": e["max_abs_diff"], "same_answers": e["same_answers"], "inputs": 5}},
            "kept_at": "%s/%s" % (where.rstrip("/"), e["onnx"]),
            "created": meta.get("created"), "recipe": "nn/recipes/" + meta["recipe_file"], "seed": meta["seed"],
            "commit": meta.get("commit"), "versions": meta.get("versions"), "params": meta["params"],
            "data": {"crops": meta["crops"], "train": meta["train"], "val": meta["val"], "real_forms": real_forms},
            "classes": ["ok", "leak_signature", "leak_number"],
            "check_threshold": meta["check_threshold"],
            "find_thresholds": find_thresholds_of(th) if th else None,
            "card": card_name("r1", version),
        }
        put(reg, entry)
    for d in ink or []:
        add_ink(reg, d, version, stage, rnd, where, real_forms)
    reg["models"].sort(key=lambda m: (m["model"], m["round"], m["version"]))
    with open(registry, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1)
        f.write("\n")
    return reg


def check(registry, run_dir):
    reg = load(registry)
    out = {}
    for m in reg["models"]:
        p = os.path.join(run_dir, m["onnx"]["file"])
        if os.path.exists(p):
            out["%s %s" % (m["model"], m["version"])] = sha256(p) == m["onnx"]["sha256"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I nn/run.py rfpii_nn.registry", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--run", required=True)
    a.add_argument("--version", required=True)
    a.add_argument("--stage", default="A")
    a.add_argument("--round", type=int, default=0)
    a.add_argument("--where", required=True, help="where the weights are kept (host and folder)")
    a.add_argument("--reviewer", help="a run of rfpii_nn.review with r1.onnx: R1 is added with the version")
    a.add_argument("--ink", action="append", default=[], help="a run of rfpii_nn.m3 or rfpii_nn.m4 (m3.onnx, m4.onnx): its model is added with the version; repeat for both")
    a.add_argument("--registry", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry.json"))
    c = sub.add_parser("check")
    c.add_argument("--run", required=True)
    c.add_argument("--registry", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry.json"))
    args = ap.parse_args(argv)
    if args.cmd == "add":
        r = add(args.registry, args.run, args.version, args.stage, args.round, args.where, reviewer=args.reviewer, ink=args.ink)
        print(json.dumps([{k: m[k] for k in ("model", "version", "stage")} | {"sha256": m["onnx"]["sha256"]} for m in r["models"]]))
    else:
        print(json.dumps(check(args.registry, args.run)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
