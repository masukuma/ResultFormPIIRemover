"""The model registry (`nn/registry.json`, NEURAL.md §6.4): every version of
every model, its stage, the SHA-256 of its ONNX file and where it is kept.
The weights themselves are not in the repository.

    python3 -I nn/run.py rfpii_nn.registry add --run RUN --version S_0 --stage A --round 0 --where HOST:PATH [--registry nn/registry.json]
    python3 -I nn/run.py rfpii_nn.registry check --run RUN [--registry nn/registry.json]

`add` reads the run's `run.json` and `export.json` and records, per model:
its name, version, stage, round, the ONNX file's SHA-256 and size, where it
is kept, the recipe and its seed, the code's commit, the library versions,
the counts and the SHA-256 of its data list, and its model card. `check`
says whether the run's ONNX files are the ones registered.
"""

import argparse
import hashlib
import json
import os
import sys

SCHEMA = "rfpii/nn-registry/1"
STAGES = ("A", "B", "C", "D", "E")
CARDS = {"m1": "cards/m1-%s.md", "m2": "cards/m2-%s.md"}
NAMES = {"m1": "M1 page classifier", "m2": "M2 field detector"}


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


def add(registry, run_dir, version, stage, rnd, where, real_forms=True):
    if stage not in STAGES:
        raise ValueError("stage %r" % stage)
    reg = load(registry)
    run = json.load(open(os.path.join(run_dir, "run.json"), encoding="utf-8"))
    exp = json.load(open(os.path.join(run_dir, "export.json"), encoding="utf-8"))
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
            "card": "nn/" + CARDS[key] % version.lower().replace("_", ""),
        }
        if key == "m2":
            entry["thresholds"] = r.get("thresholds")
        reg["models"] = [m for m in reg["models"] if not (m["model"] == entry["model"] and m["version"] == version)] + [entry]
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
    a.add_argument("--registry", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry.json"))
    c = sub.add_parser("check")
    c.add_argument("--run", required=True)
    c.add_argument("--registry", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry.json"))
    args = ap.parse_args(argv)
    if args.cmd == "add":
        r = add(args.registry, args.run, args.version, args.stage, args.round, args.where)
        print(json.dumps([{k: m[k] for k in ("model", "version", "stage")} | {"sha256": m["onnx"]["sha256"]} for m in r["models"]]))
    else:
        print(json.dumps(check(args.registry, args.run)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
