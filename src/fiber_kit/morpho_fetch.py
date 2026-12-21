#!/usr/bin/env python3
# ════════════════════════════════════════════════════════════════════════════
#  morpho_fetch.py — acquire reconstructions, validate them, record provenance.
#
#  Adding a morphology to this project is not "download a file".  Three things
#  have gone wrong already in ways that only showed up much later:
#
#    * a dentate basket cell was used where a CA1 one was needed, and the region
#      substitution had to be carried as a caveat through five patches;
#    * four of twelve NeuroMorpho files tested here have NO AXON, and for this
#      work a dendrite-only interneuron is useless -- the axon carries 46-109%
#      of the off-peak extracellular field;
#    * a reconstruction loaded as 977 disconnected roots because of a parser
#      gap, and only failed loudly because morpho_geom refuses that.
#
#  So every acquisition goes through a validation GATE and lands in a manifest
#  that records what it is and where it came from.  A morphology that is not in
#  the manifest is not a morphology this project uses, and a result naming a
#  cell can be traced to its archive, species and region without asking anyone.
#
#  ═══ NETWORK CODE HERE IS UNVERIFIED ═══
#  neuromorpho.org is unreachable from the environment this was written in --
#  the egress proxy blocks the host and its robots.txt disallows automated
#  access -- so search() and download() have never been executed against the
#  live service.  Their URL construction follows the documented API and an
#  observed file URL, and is unit-tested against those; the HTTP round trip is
#  not.  Everything downstream of a file existing on disk IS tested, which is
#  the path that matters if you fetch by hand.
# ════════════════════════════════════════════════════════════════════════════
import argparse
import json
from pathlib import Path
import os
import sys
import time
import urllib.parse
import urllib.request

BASE = "https://neuromorpho.org"
API = BASE + "/api/neuron"
MANIFEST = "morphologies.tsv"
UA = "fiber-kit/morpho_fetch (research use; contact via repository)"

# Fields kept in the manifest.  Chosen so a caveat can be checked rather than
# remembered: region and species catch the dentate-for-CA1 substitution, and
# the axonal length catches a dendrite-only reconstruction.
FIELDS = ("neuron_name", "archive", "species", "brain_region", "cell_type",
          "note", "axon_um", "dend_um", "n_sections", "n_points", "sha1", "url", "diam")

# What to do with a reconstruction whose diameters are not measurements
# (morpho_diam.status == "placeholder"):
#   gate      refuse it, as the axon gate refuses a dendrite-only cell (default)
#   estimate  write a copy with estimated diameters and adopt THE COPY
#   off       adopt it as it is and record `placeholder` in the manifest
DIAM_MODES = ("gate", "estimate", "off")


def _get(url, timeout=30, retries=3, pause=1.0):
    """GET with a retry and a declared user agent.

    NeuroMorpho is a shared academic service; the pause and the identifying
    agent are the minimum courtesy for a script that may issue hundreds of
    requests, and the retry is because a shared service returns transient 5xx.
    """
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                return fh.read()
        except Exception as e:                        # noqa: BLE001
            last = e
            time.sleep(pause * (k + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url}\n  {last}")


def search(query=None, filters=None, size=100, max_pages=20, pause=0.5):
    """Query the NeuroMorpho REST API, following pagination.

    filters is a list of "field:value" strings passed as repeated fq
    parameters, e.g. ["brain_region:CA1", "cell_type:interneuron"].  Returned
    records are the API's own dicts, unmodified -- this does not reshape them,
    so a field that later matters is still there.
    """
    out = []
    for page in range(int(max_pages)):
        params = [("q", query or "*:*"), ("size", str(int(size))), ("page", str(page))]
        for f in (filters or []):
            params.append(("fq", f))
        url = f"{API}/select?" + urllib.parse.urlencode(params)
        data = json.loads(_get(url))
        emb = data.get("_embedded", {}).get("neuronResources", [])
        out.extend(emb)
        pg = data.get("page", {})
        if not emb or page + 1 >= int(pg.get("totalPages", 1)):
            break
        time.sleep(pause)
    return out


def swc_urls(rec):
    """Candidate download URLs for a record, standardized version first.

    Two candidates because the archive path segment is the archive name
    lower-cased with spaces removed, which is inferred from one observed URL
    (`dableFiles/hamad/CNG version/int27_3_1.CNG.swc`) and not from
    documentation.  If a multi-word archive breaks that rule the second form
    -- the raw archive string -- is tried, and if both fail the caller should
    fall back to the neuron's own page, which carries the link explicitly.
    """
    name = rec.get("neuron_name")
    arch = rec.get("archive") or ""
    if not name or not arch:
        raise ValueError(f"record lacks neuron_name/archive: {sorted(rec)[:6]}")
    outs = []
    for slug in (arch.lower().replace(" ", ""), arch):
        for sub, suffix in (("CNG version", ".CNG.swc"), ("Source-Version", ".swc")):
            outs.append(f"{BASE}/dableFiles/{urllib.parse.quote(slug)}/"
                        f"{urllib.parse.quote(sub)}/{urllib.parse.quote(name)}{suffix}")
    seen, uniq = set(), []
    for u in outs:
        if u not in seen:
            seen.add(u); uniq.append(u)
    return uniq


def _file_name(name):
    """The record's neuron_name as a file name in dest.  The name comes from the archive's answer,
    so one with a path in it (`../x`, `/x`, `a\\b`) would put the file elsewhere: refused."""
    name = str(name)
    if (not name or name.startswith(".") or "\0" in name
            or any(c in name for c in ("/", "\\", os.sep, os.altsep or "/"))):
        raise ValueError(f"neuron_name {name!r} is not a plain file name")
    return name


def download(rec, dest, overwrite=False):
    """Fetch one reconstruction, trying each candidate URL.  Returns the path."""
    name = _file_name(rec["neuron_name"])
    path = os.path.join(dest, f"{name}.CNG.swc")
    if os.path.exists(path) and not overwrite:
        return path, None
    errs = []
    for url in swc_urls(rec):
        try:
            body = _get(url)
        except Exception as e:                        # noqa: BLE001
            errs.append(f"{url}: {e}"); continue
        if b"#" not in body[:4096] and b" " not in body[:4096]:
            errs.append(f"{url}: does not look like SWC"); continue
        os.makedirs(dest, exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(body)
        return path, url
    raise RuntimeError("no candidate URL worked:\n  " + "\n  ".join(errs))


# ── validation ──────────────────────────────────────────────────────────────
def validate(path, min_axon_um=0.0, max_comp=4000, d_lambda=0.25, diam="off"):
    """Load a reconstruction and report what it is; raise if unusable.

    The hard failures are the ones experience has produced: a morphology that
    does not form a single tree (which morpho_geom refuses rather than
    simulating as fragments), one whose axon is missing when the caller said
    the axon matters, and -- with diam="gate" -- one whose diameters are a
    placeholder: such a file loads and runs, as a cell with a tenth of a
    neuron's membrane.  Everything else is reported for the manifest and left
    to the caller's judgement.  The function itself defaults to diam="off" so
    that a caller who only wants the measurements gets them; the command line
    defaults to the gate.
    """
    try:
        from . import morpho_geom as mg, morpho_diam as mdm
    except ImportError:
        import morpho_geom as mg
        import morpho_diam as mdm
    dst = mdm.status(path) if str(path).lower().endswith(".swc") else dict(
        status="traced", distinct=0, median_um=float("nan"), soma_um=float("nan"))
    if diam == "gate" and dst["status"] == "placeholder":
        raise ValueError(
            f"{os.path.basename(path)}: placeholder diameters ({dst['distinct']} distinct "
            f"value(s), median {dst['median_um']:.2f} um, soma {dst['soma_um']:.1f} um) — "
            "traced without diameters; --diam estimate writes a copy with estimated ones")
    secs = mg.load(path)
    c = mg.compartmentalize(secs, d_lambda=d_lambda, max_comp=max_comp)
    axon = float(c.L[c.type == mg.AXON].sum())
    dend = float(c.L[(c.type == mg.BASAL) | (c.type == mg.APICAL)].sum())
    if min_axon_um > 0 and axon < min_axon_um:
        raise ValueError(f"{os.path.basename(path)}: axon is {axon:.0f} um, below the "
                         f"{min_axon_um:.0f} um required — a dendrite-only reconstruction "
                         f"cannot carry the off-peak extracellular field")
    npts = sum(1 for ln in Path(path).read_text(errors="ignore").splitlines()
               if ln.strip() and not ln.lstrip().startswith("#"))
    return dict(n_sections=len(secs), n_comps=len(c), axon_um=axon, dend_um=dend,
                diam=dst["status"], diam_distinct=dst["distinct"],
                diam_median_um=dst["median_um"], soma_um=dst["soma_um"],
                n_points=npts, total_um=float(c.L.sum()),
                y_min=float(c.mid[:, 1].min()), y_max=float(c.mid[:, 1].max()),
                roots=int((c.parent < 0).sum()))


def sha1_of(path, nbytes=1 << 20):
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(nbytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ── manifest ────────────────────────────────────────────────────────────────
def read_manifest(path):
    if not os.path.exists(path):
        return []
    rows, hdr = [], None
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            f = line.split("\t")
            if hdr is None:
                hdr = f; continue
            rows.append(dict(zip(hdr, f)))
    return rows


def write_manifest(path, rows):
    """Rewrite the manifest, sorted and de-duplicated by neuron_name.

    Sorted so a diff between two runs shows what changed rather than how the
    API happened to order its response.
    """
    by = {}
    for r in rows:
        by[r.get("neuron_name", "")] = r
    with open(path, "w") as fh:
        fh.write("# morphologies used by fiber-morpho — written by morpho_fetch.\n")
        fh.write("# axon_um is the gate: a dendrite-only reconstruction cannot carry\n")
        fh.write("# the off-peak extracellular field and must not be used for one.\n")
        fh.write("# diam: traced | placeholder (adopted with --diam off) | "
                 "estimated:<calibration> (a copy written by morpho_diam).\n")
        fh.write("\t".join(FIELDS) + "\n")
        for k in sorted(by):
            fh.write("\t".join(str(by[k].get(c, "")) for c in FIELDS) + "\n")
    return len(by)


def _name(path):
    return os.path.basename(str(path)).replace(".CNG.swc", "").replace(".swc", "")


def gate_diameters(path, diam="gate", cal=None, dest=None, min_axon_um=0.0):
    """validate() with the diameter policy applied.  Returns (path_to_adopt, v, diam_field).

    With diam="estimate" a placeholder file is not adopted: a copy with estimated
    diameters is written beside it (or into `dest`) and validated in its place.
    A file whose diameters were traced is adopted as it is under every policy.
    """
    if diam not in DIAM_MODES:
        raise ValueError(f"diam must be one of {DIAM_MODES}, not {diam!r}")
    try:
        from . import morpho_diam as mdm
    except ImportError:
        import morpho_diam as mdm
    if diam == "estimate" and str(path).lower().endswith(".swc") \
            and mdm.status(path)["status"] == "placeholder":
        if cal is None:
            raise ValueError("--diam estimate needs --diam-cal: a shipped calibration "
                             f"({', '.join(sorted(mdm.CALIBRATIONS))}) or a json from "
                             "`fiber-morpho-fetch diameters fit`.  The calibration must be "
                             "of the cell class being estimated")
        c = mdm.load_calibration(cal) if isinstance(cal, str) else cal
        out = os.path.join(dest or os.path.dirname(os.path.abspath(path)),
                           mdm.estimated_name(path))
        mdm.estimate_file(path, out, c)
        v = validate(out, min_axon_um=min_axon_um, diam="off")
        return out, v, "estimated:" + str(c.get("label", ""))
    v = validate(path, min_axon_um=min_axon_um, diam=diam)
    return path, v, v["diam"]


def adopt(paths, manifest, meta=None, min_axon_um=0.0, diam="off", diam_cal=None):
    """Validate local files and add them to the manifest.

    This is the path that does not need the network, and the one to use for
    files fetched by hand.  Metadata that only the archive knows -- species,
    region, cell type -- is taken from `meta` if supplied and left blank
    otherwise, blank being honest rather than guessed.

    diam: the diameter policy (DIAM_MODES).  With "estimate" the row describes
    the estimated copy, named <name>.diam-est, and keeps the source's metadata.
    """
    rows = read_manifest(manifest)
    added, failed = [], []
    for p in paths:
        try:
            src_name = _name(p)
            p, v, dfield = gate_diameters(p, diam=diam, cal=diam_cal, min_axon_um=min_axon_um)
        except Exception as e:                        # noqa: BLE001
            failed.append((p, str(e))); continue
        name = _name(p)
        r = dict((meta or {}).get(src_name, (meta or {}).get(name, {})))
        r.update(neuron_name=name, axon_um="%.0f" % v["axon_um"],
                 dend_um="%.0f" % v["dend_um"], n_sections=v["n_sections"],
                 n_points=v["n_points"], sha1=sha1_of(p), diam=dfield)
        r.setdefault("url", "local")
        rows.append(r); added.append((p, v))
    write_manifest(manifest, rows)
    return added, failed


# ── CLI ─────────────────────────────────────────────────────────────────────
def _diam_status(path):
    try:
        from . import morpho_diam as mdm
    except ImportError:
        import morpho_diam as mdm
    try:
        return mdm.status(path)["status"] if str(path).lower().endswith(".swc") else "traced"
    except Exception:                                 # noqa: BLE001
        return "unreadable"


def _diam_args(p):
    p.add_argument("--diam", choices=DIAM_MODES, default="gate",
                   help="a reconstruction with placeholder diameters: refuse it (gate), "
                        "adopt a copy with estimated diameters (estimate), or adopt it as "
                        "it is (off)")
    p.add_argument("--diam-cal", default=None, dest="diam_cal",
                   help="calibration for --diam estimate: a shipped name or a json from "
                        "`diameters fit`; must be of the cell class being estimated")


def _cmd_diameters(args):
    try:
        from . import morpho_diam as mdm
    except ImportError:
        import morpho_diam as mdm
    if args.action == "status":
        cnt = {}
        for p in args.files:
            st = mdm.status(p)
            cnt[st["status"]] = cnt.get(st["status"], 0) + 1
            print("  %-12s %-30s %4d distinct  median %5.2f um  soma %5.1f um  rho %5.2f%s"
                  % (st["status"], os.path.basename(p)[:30], st["distinct"], st["median_um"],
                     st["soma_um"], st["rho"],
                     "  can calibrate" if mdm.can_calibrate(st) else ""))
        print("\n" + ", ".join(f"{v} {k}" for k, v in sorted(cnt.items())))
        return 1 if cnt.get("placeholder") else 0
    if args.action == "fit":
        cal = mdm.fit(args.files, label=args.label)
        with open(args.out, "w") as fh:
            json.dump(cal, fh, indent=1)
        print(f"{cal['n_cells']} of {len(args.files)} files can calibrate; soma "
              f"{cal['soma_um']:.1f} um")
        for k, q in cal["types"].items():
            print("  %-6s log d = %+.3f %+.3f log(tips) %+.4f (dist/100 um);  sd %.2f,  "
                  "%d points,  %.2f..%.2f um"
                  % (k, q["a"], q["b"], q["c"], q["sd_log"], q["n"], q["d_min"], q["d_max"]))
        for n_, why in cal["left_out"][:8]:
            print(f"  left out {n_}: {why}")
        if len(cal["left_out"]) > 8:
            print(f"  ... and {len(cal['left_out']) - 8} more left out")
        print(f"wrote {args.out}")
        return 0
    cal = mdm.load_calibration(args.cal)
    os.makedirs(args.dest, exist_ok=True)
    src_rows = {r.get("neuron_name", ""): r for r in read_manifest(args.manifest)} \
        if args.manifest else {}
    man = os.path.join(args.dest, MANIFEST)
    rows = read_manifest(man)
    done = skipped = bad = 0
    for p in args.files:
        try:
            st = mdm.status(p)
            if st["status"] != "placeholder" and not args.all:
                print("  keep %-30s %s, not estimated" % (os.path.basename(p)[:30], st["status"]))
                skipped += 1; continue
            out = os.path.join(args.dest, mdm.estimated_name(p))
            info = mdm.estimate_file(p, out, cal)
            v_ = validate(out, min_axon_um=args.min_axon, diam="off")
        except Exception as e:                        # noqa: BLE001
            print("  FAIL %-30s %s" % (os.path.basename(p)[:30], str(e)[:70])); bad += 1; continue
        r = dict(src_rows.get(_name(p), {}))
        r.update(neuron_name=_name(out), axon_um="%.0f" % v_["axon_um"],
                 dend_um="%.0f" % v_["dend_um"], n_sections=v_["n_sections"],
                 n_points=v_["n_points"], sha1=sha1_of(out),
                 diam="estimated:" + str(cal.get("label", "")))
        r.setdefault("url", "local")
        rows.append(r); done += 1
        print("  ok   %-30s membrane %7.0f -> %7.0f um2, soma %.1f um"
              % (os.path.basename(out)[:30], info["area_before_um2"], info["area_after_um2"],
                 info["soma_um"]))
    if done:
        write_manifest(man, rows)
    print(f"\n{done} estimated, {skipped} kept as traced, {bad} failed -> {args.dest}"
          + (f" ({man})" if done else ""))
    return 1 if bad and not done else 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="fiber-morpho-fetch",
        description="Acquire, validate and record neuronal reconstructions.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="query NeuroMorpho and list matches (no download)")
    s.add_argument("--q", default="*:*")
    s.add_argument("--fq", action="append", default=[],
                   help="repeatable filter, e.g. --fq brain_region:CA1")
    s.add_argument("--size", type=int, default=100)
    s.add_argument("--max-pages", type=int, default=5, dest="max_pages")
    s.add_argument("--json", default=None, help="write the raw records here")

    d = sub.add_parser("fetch", help="download matches into a directory")
    d.add_argument("--q", default="*:*")
    d.add_argument("--fq", action="append", default=[])
    d.add_argument("--size", type=int, default=100)
    d.add_argument("--max-pages", type=int, default=5, dest="max_pages")
    d.add_argument("--dest", required=True)
    d.add_argument("--manifest", default=None)
    d.add_argument("--min-axon", type=float, default=0.0, dest="min_axon")
    d.add_argument("--limit", type=int, default=0)
    _diam_args(d)

    a = sub.add_parser("adopt", help="validate local .swc files and record them")
    a.add_argument("files", nargs="+")
    a.add_argument("--manifest", required=True)
    a.add_argument("--min-axon", type=float, default=0.0, dest="min_axon")
    a.add_argument("--meta", default=None, help="json mapping neuron_name -> fields")
    _diam_args(a)

    v = sub.add_parser("verify", help="re-validate everything in a manifest")
    v.add_argument("--manifest", required=True)
    v.add_argument("--dir", required=True)

    g = sub.add_parser("diameters", help="are the diameters measurements; fit a calibre "
                                         "rule on traced cells; estimate where they are not")
    gs = g.add_subparsers(dest="action", required=True)
    g1 = gs.add_parser("status", help="traced / placeholder / estimated, per file")
    g1.add_argument("files", nargs="+")
    g2 = gs.add_parser("fit", help="fit the rule on reconstructions with traced diameters")
    g2.add_argument("files", nargs="+")
    g2.add_argument("--out", required=True, help="calibration json")
    g2.add_argument("--label", default="")
    g3 = gs.add_parser("estimate", help="write copies with estimated diameters")
    g3.add_argument("files", nargs="+")
    g3.add_argument("--cal", required=True, help="shipped calibration name or a json from fit")
    g3.add_argument("--dest", required=True, help="directory for the copies (not the source's)")
    g3.add_argument("--manifest", default=None,
                    help="the SOURCE manifest: its rows are carried over to "
                         "<dest>/morphologies.tsv for the copies")
    g3.add_argument("--all", action="store_true",
                    help="also files whose diameters were traced (default: placeholders only)")
    g3.add_argument("--min-axon", type=float, default=0.0, dest="min_axon")

    args = ap.parse_args(argv)

    if args.cmd == "diameters":
        return _cmd_diameters(args)

    if args.cmd in ("search", "fetch"):
        recs = search(args.q, args.fq, size=args.size, max_pages=args.max_pages)
        print(f"{len(recs)} records")
        for r in recs[:40]:
            print("  %-28s %-12s %-8s %-22s %s" % (
                r.get("neuron_name", "?")[:28], (r.get("archive") or "")[:12],
                (r.get("species") or "")[:8],
                ",".join(r.get("brain_region") or [])[:22],
                ",".join(r.get("cell_type") or [])[:34]))
        if args.cmd == "search":
            if getattr(args, "json", None):
                Path(args.json).write_text(json.dumps(recs, indent=1))
                print(f"wrote {args.json}")
            return 0
        if args.limit:
            recs = recs[:args.limit]
        man = args.manifest or os.path.join(args.dest, MANIFEST)
        rows = read_manifest(man)
        okn = bad = 0
        for r in recs:
            try:
                path, url = download(r, args.dest)
                path, v_, dfield = gate_diameters(path, diam=args.diam, cal=args.diam_cal,
                                                  min_axon_um=args.min_axon)
            except Exception as e:                    # noqa: BLE001
                print("  SKIP %-26s %s" % (r.get("neuron_name", "?")[:26], str(e)[:110]))
                bad += 1; continue
            rows.append(dict(neuron_name=_name(path), diam=dfield, archive=r.get("archive"),
                             species=r.get("species"),
                             brain_region=",".join(r.get("brain_region") or []),
                             cell_type=",".join(r.get("cell_type") or []),
                             note=r.get("note", ""), axon_um="%.0f" % v_["axon_um"],
                             dend_um="%.0f" % v_["dend_um"], n_sections=v_["n_sections"],
                             n_points=v_["n_points"], sha1=sha1_of(path), url=url or ""))
            print("  ok   %-26s axon %8.0f um  dend %8.0f um  %d sections  diameters %s"
                  % (_name(path)[:26], v_["axon_um"], v_["dend_um"],
                     v_["n_sections"], dfield))
            okn += 1
        n = write_manifest(man, rows)
        print(f"\n{okn} added, {bad} skipped; manifest now lists {n} ({man})")
        return 0

    if args.cmd == "adopt":
        meta = json.loads(Path(args.meta).read_text()) if args.meta else None
        added, failed = adopt(args.files, args.manifest, meta, args.min_axon,
                              diam=args.diam, diam_cal=args.diam_cal)
        for p, v_ in added:
            print("  ok   %-30s %5d sections  axon %8.0f um  dend %8.0f um"
                  % (os.path.basename(p)[:30], v_["n_sections"], v_["axon_um"], v_["dend_um"]))
        for p, e in failed:
            print("  FAIL %-30s %s" % (os.path.basename(p)[:30], e[:110]))
        print(f"\n{len(added)} adopted, {len(failed)} rejected -> {args.manifest}")
        return 1 if failed and not added else 0

    rows = read_manifest(args.manifest)
    bad = 0
    for r in rows:
        p = os.path.join(args.dir, r["neuron_name"] + ".CNG.swc")
        if not os.path.exists(p):
            p = os.path.join(args.dir, r["neuron_name"] + ".swc")
        if not os.path.exists(p):
            print("  MISSING %s" % r["neuron_name"]); bad += 1; continue
        h = sha1_of(p)
        if r.get("sha1") and h != r["sha1"]:
            print("  CHANGED %-28s manifest %s, file %s"
                  % (r["neuron_name"][:28], r["sha1"][:10], h[:10])); bad += 1; continue
        dst = _diam_status(p)
        rec = r.get("diam", "")
        if dst == "placeholder" and rec != "placeholder":
            print("  PLACEHOLDER %-24s diameters are not measurements (manifest: %s); "
                  "re-adopt with --diam estimate or --diam off"
                  % (r["neuron_name"][:24], rec or "not recorded")); bad += 1; continue
        print("  ok      %-28s axon %8s um  diameters %s"
              % (r["neuron_name"][:28], r.get("axon_um", "?"), dst))
    print(f"\n{len(rows) - bad}/{len(rows)} verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())


# ── biophysics inference ────────────────────────────────────────────────────
# Checked IN ORDER, most specific class first.  Not sorted by key length: a
# cell labeled "Parvalbumin (PV)-positive, Chandelier" must map to axoaxonic,
# and `parvalbumin (pv)-positive` is the longer string, so length ordering
# silently routed chandelier cells to pvbasket.  Marker terms are therefore
# placed AFTER the anatomical class terms they co-occur with.
TYPE_RULES = (
    # anatomical class — unambiguous, and takes precedence over any marker
    ("chandelier", "axoaxonic"),
    ("axo-axonic", "axoaxonic"),
    ("axoaxonic", "axoaxonic"),
    ("bistratified", "bistratified"),
    ("neurogliaform", "ngf"),
    ("ivy", "ivy"),
    ("oriens-lacunosum moleculare", "olm"),
    ("olm", "olm"),
    ("schaffer-collateral associated", "sca"),
    ("schaffer collateral associated", "sca"),
    ("perforant pathway-associated", "cck"),
    ("back-projecting", "olm"),
    ("trilaminar", "bistratified"),
    ("pyramidal", "pyramidal"),
    ("principal cell", "pyramidal"),
    # marker terms — only reached when no class term matched
    ("cannabinoid receptor (cb1r)-negative", "pvbasket"),
    ("cannabinoid receptor (cb1r)-positive", "cck"),
    ("cholecystokinin (cck)-positive", "cck"),
    ("parvalbumin (pv)-positive", "pvbasket"),
    ("fast-spiking", "pvbasket"),
    ("perisomatic targeting", "pvbasket"),
    ("basket", "pvbasket"),
)

# Classes with no preset of their own, and what they are routed to.  Kept
# separate and reported so an approximation is never mistaken for an identity.
# O-LM now has its own preset (Bezaire's class_olmcell), so it is no longer
# approximated.  The three that remain have no published CA1 biophysics in the
# Bezaire model and are routed to the nearest class on marker grounds:
# trilaminar and back-projecting are SOM+ dendrite-targeting cells, and
# perforant-path associated cells are CCK+.
APPROXIMATED = {"trilaminar": "bistratified", "perforant pathway-associated": "cck",
                "back-projecting": "olm"}


def infer_kind(cell_type, default=None):
    """Map a NeuroMorpho cell_type string onto a CA1_TYPES preset.

    Rules are checked IN ORDER with anatomical class before marker, because the
    two co-occur and the class is the more specific statement: "Parvalbumin
    (PV)-positive, Chandelier" is an axo-axonic cell that happens to be PV+.

    Two entries carry real interpretation.  CB1R-NEGATIVE basket cells are the
    PV/fast-spiking population and CB1R-positive ones the CCK population --
    the standard CA1 dichotomy, but an inference from what the label says the
    cell LACKS.  And several classes have no preset of their own; `APPROXIMATED`
    names them and what they are routed to, so the substitution is visible.

    Returns None when nothing matches, so a caller can refuse rather than
    silently simulate with the wrong conductances.  A pyramidal reconstruction
    run with pvbasket densities gives a plausible waveform that is simply
    wrong, and nothing downstream would flag it.
    """
    s = (cell_type or "").lower()
    if not s.strip():
        return default
    for key, kind in TYPE_RULES:
        if key in s:
            return kind
    return default


def approximated_as(cell_type):
    """The APPROXIMATED entry a cell_type triggered, or None."""
    s = (cell_type or "").lower()
    for key in APPROXIMATED:
        if key in s:
            return key
    return None


def kinds_from_manifest(manifest, paths=None, default=None, strict=False):
    """{path: preset} for a set of .swc files, read from a manifest.

    Keyed by neuron_name, which is the .swc basename with the .CNG suffix
    stripped -- the same convention `adopt` writes.  Files absent from the
    manifest, or whose cell_type matches no rule, take `default`; with
    strict=True they raise instead, which is what a pipeline wants.
    """
    import os
    rows = read_manifest(manifest)
    by = {r.get("neuron_name", ""): r.get("cell_type", "") for r in rows}
    if paths is None:
        base = os.path.dirname(manifest)
        paths = [os.path.join(base, n + ".CNG.swc") for n in by]
    out, unknown = {}, []
    for p in paths:
        name = os.path.basename(p).replace(".CNG.swc", "").replace(".swc", "")
        k = infer_kind(by.get(name, ""), default)
        if k is None:
            unknown.append((name, by.get(name, "<not in manifest>")))
        else:
            out[p] = k
    if unknown and strict:
        raise ValueError("no biophysics rule for: " +
                         "; ".join(f"{n} [{t[:50]}]" for n, t in unknown[:5]))
    return out, unknown
