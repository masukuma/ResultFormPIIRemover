"""Sample the real corpus for a round, and extract the sample safely
(NEURAL.md §3, §6; nn/README.md, "Milestone 3").

The corpus is a folder of county zips of KIEMS transmissions (the 2022 Forms
34A of the owner's Dropbox archive: one zip per county, one PDF per polling
station, named 1_34_A_<station>_<kit>_<date>_<time>.pdf). The zips are
untrusted: `sample` reads only their member names, and `extract` writes the
sampled members into a new, empty folder, refusing any member whose name is
absolute, climbs out (`..`), is a link or a folder, or is not a KIEMS file
name, and any member that is too large or compressed too far.

    python3 -I -m rfpii_nn.corpus sample --zips DIR --out LIST.jsonl --count 3000 [--skip OTHER.jsonl] [--min-county 20]
    python3 -I -m rfpii_nn.corpus extract --zips DIR --list LIST.jsonl --out NEW_EMPTY_DIR
    python3 -I -m rfpii_nn.corpus summary --list LIST.jsonl

A sample is stratified by county (every county gets at least `--min-county`
pages, the rest in proportion to its size) and, inside a county, spread over
its constituencies in turn; each pick is ranked by a fixed hash of the file
name, so the same corpus gives the same sample. `--skip` leaves out the
pages of an earlier sample (a second, disjoint sample for the shadow run).
The list is per-page data (file names, stations): keep it with the pages,
never commit it.
"""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import zipfile

KIEMS = re.compile(r"^(?P<election>\d)_(?P<form>\d{2})_(?P<suffix>[A-Z])_(?P<station>\d{15})_(?P<kit>[A-Z0-9]+)_(?P<date>\d{8})_(?P<time>\d{6})\.pdf$", re.I)
SAMPLE_KEY = "rfpii-m3-sample-1"
MAX_MEMBER = 32 << 20      # a KIEMS PDF is well under 1 MB
MAX_RATIO = 200            # uncompressed / compressed


class Refused(ValueError):
    pass


def check_member(info):
    """The member's base name if it is safe to extract, else raise Refused."""
    name = info.filename
    if not name or "\x00" in name or "\\" in name:
        raise Refused("bad characters in a member name")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise Refused("absolute member name")
    parts = name.split("/")
    if any(p in ("..", ".") for p in parts):
        raise Refused("member name climbs out (..)")
    if info.is_dir():
        raise Refused("folder")
    mode = (info.external_attr >> 16) & 0o170000
    if mode and mode != stat.S_IFREG:
        raise Refused("not a plain file (link or device)")
    if info.flag_bits & 0x1:
        raise Refused("encrypted member")
    if info.file_size > MAX_MEMBER:
        raise Refused("member too large")
    if info.compress_size and info.file_size / max(info.compress_size, 1) > MAX_RATIO:
        raise Refused("member compressed too far")
    base = parts[-1]
    if not KIEMS.match(base):
        raise Refused("not a KIEMS file name")
    return base


def _rank(name):
    return hashlib.sha256((SAMPLE_KEY + ":" + name).encode()).hexdigest()


def listing(zips):
    """Every KIEMS member of every zip: (zip, member, base, station). Members
    that fail the checks are counted, not listed."""
    out, refused = [], {}
    for f in sorted(os.listdir(zips)):
        if not f.endswith(".zip"):
            continue
        with zipfile.ZipFile(os.path.join(zips, f)) as z:
            for info in z.infolist():
                try:
                    base = check_member(info)
                except Refused as e:
                    refused[str(e)] = refused.get(str(e), 0) + 1
                    continue
                st = KIEMS.match(base).group("station")
                out.append({"zip": f, "member": info.filename, "file": base, "station": st,
                            "county": st[:3], "constituency": st[3:6], "size": info.file_size})
    return out, refused


def allocate(sizes, total, minimum):
    """Pages per stratum: `minimum` each (or all it has), the rest in
    proportion to size, by largest remainder."""
    keys = sorted(sizes)
    out = {k: min(minimum, sizes[k]) for k in keys}
    left = total - sum(out.values())
    if left <= 0:
        return out
    rest = {k: sizes[k] - out[k] for k in keys}
    grand = sum(rest.values())
    shares = {k: left * rest[k] / grand if grand else 0 for k in keys}
    for k in keys:
        out[k] += min(int(shares[k]), rest[k])
    left = total - sum(out.values())
    for k in sorted(keys, key=lambda k: (-(shares[k] - int(shares[k])), k)):
        if left <= 0:
            break
        if out[k] < sizes[k]:
            out[k] += 1
            left -= 1
    return out


def sample(entries, count, minimum=20, skip=()):
    """A stratified sample: by county, then round-robin over its
    constituencies, each ranked by the file name's hash."""
    skip = set(skip)
    # one file per station: the first by rank (a station transmitted twice keeps one)
    by_station = {}
    for e in sorted(entries, key=lambda e: _rank(e["file"])):
        by_station.setdefault(e["station"], e)
    pool = [e for e in by_station.values() if e["file"] not in skip and e["station"] not in skip]
    counties = {}
    for e in pool:
        counties.setdefault(e["county"], []).append(e)
    quota = allocate({k: len(v) for k, v in counties.items()}, count, minimum)
    chosen = []
    for c in sorted(counties):
        cons = {}
        for e in sorted(counties[c], key=lambda e: _rank(e["file"])):
            cons.setdefault(e["constituency"], []).append(e)
        order = sorted(cons, key=lambda k: _rank(c + k))
        taken, i = 0, 0
        while taken < quota[c]:
            k = order[i % len(order)]
            if cons[k]:
                chosen.append(cons[k].pop(0))
                taken += 1
            i += 1
            if i > 10 * len(order) * (quota[c] + 1):
                break
    return chosen


def extract(zips, entries, out):
    """Write each listed member into `out` (new, or empty), as
    <county>/<file>, owner-only, without following links. Returns the
    entries with their SHA-256 and path."""
    if os.path.lexists(out):
        if os.path.islink(out) or not os.path.isdir(out) or os.listdir(out):
            raise Refused("%s must be a new or empty folder" % out)
    os.makedirs(out, mode=0o700, exist_ok=True)
    os.chmod(out, 0o700)
    done = []
    by_zip = {}
    for e in entries:
        by_zip.setdefault(e["zip"], []).append(e)
    for zf in sorted(by_zip):
        if "/" in zf or zf.startswith("."):
            raise Refused("zip name")
        with zipfile.ZipFile(os.path.join(zips, zf)) as z:
            for e in by_zip[zf]:
                info = z.getinfo(e["member"])
                base = check_member(info)
                if base != e["file"]:
                    raise Refused("member changed since sampling")
                sub = os.path.join(out, e["county"])
                if not re.fullmatch(r"\d{3}", e["county"]):
                    raise Refused("county code")
                os.makedirs(sub, mode=0o700, exist_ok=True)
                path = os.path.join(sub, base)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                h = hashlib.sha256()
                n = 0
                with os.fdopen(fd, "wb") as w, z.open(info) as r:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        n += len(chunk)
                        if n > MAX_MEMBER:
                            raise Refused("member larger than it says")
                        h.update(chunk)
                        w.write(chunk)
                d = dict(e)
                d["sha256"] = h.hexdigest()
                d["path"] = os.path.relpath(path, out)
                done.append(d)
    return done


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_list(path, entries):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, sort_keys=True) + "\n")


def summary(entries):
    counties = {}
    cons = set()
    for e in entries:
        counties[e["county"]] = counties.get(e["county"], 0) + 1
        cons.add(e["county"] + e["constituency"])
    v = sorted(counties.values())
    return {"pages": len(entries), "counties": len(counties), "constituencies": len(cons),
            "per_county_min": v[0] if v else 0, "per_county_median": v[len(v) // 2] if v else 0, "per_county_max": v[-1] if v else 0}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -I -m rfpii_nn.corpus", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--zips", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--count", type=int, required=True)
    s.add_argument("--min-county", type=int, default=20)
    s.add_argument("--skip", action="append", default=[], help="an earlier sample's list: its pages and stations are left out")
    x = sub.add_parser("extract")
    x.add_argument("--zips", required=True)
    x.add_argument("--list", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--done", help="write the list with each file's SHA-256 and path here")
    m = sub.add_parser("summary")
    m.add_argument("--list", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "sample":
        entries, refused = listing(a.zips)
        skip = set()
        for p in a.skip:
            for e in read_list(p):
                skip.add(e["file"])
                skip.add(e["station"])
        chosen = sample(entries, a.count, a.min_county, skip)
        write_list(a.out, chosen)
        print(json.dumps({"corpus": summary(entries), "refused": refused, "sample": summary(chosen)}))
    elif a.cmd == "extract":
        done = extract(a.zips, read_list(a.list), a.out)
        if a.done:
            write_list(a.done, done)
        print(json.dumps({"extracted": len(done), "bytes": sum(e["size"] for e in done)}))
    else:
        print(json.dumps(summary(read_list(a.list))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
