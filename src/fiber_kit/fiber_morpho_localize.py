#!/usr/bin/env python3
"""fiber-morpho-localize -- where the cells of a sort sit, from a package of reconstructions.

The pipeline stage of `fiber-morpho localize` (docs/morphology.md): the same fit, called the way
every stage is called and writing files named the way every stage names them.

    fiber-morpho-localize <session> <group> [--clu-method stderiv] [--clu-stage <tag>] [--out-tag <tag>]
                          [--lineage <codes>]      e.g. e: the sort of <session>-e

Reads   <base>.clu.<method>.<g>.<in>  (+ .clc when it has one), the raw <base>.spk.standard.<g>,
        the session's parameter file (channels, samples, rate, probe) and the pyramidal package
        (FK_MORPHO_PYR), held to its contract (FK_MORPHO_PYR_CONTRACT).
Writes  <base>.fk-cpos.<method>.<g>.<out>          a position per cluster and per atom
        <base>.clu.<method>.<g>.morpho             the sort by place (FK_MORPHO_CLU; .clc/.clp too)
        <base>.clu.<method>.<g>.morpho-<stage>     its intersection with the sort (morpho_clu)
        <base>.morpho-audit.<method>.<g>.<out>.tsv what each fit rests on (FK_MORPHO_AUDIT)
        <root>.morpho-table.<g>.npz                the position table of the group: it depends on the
                                                   sites, the package and the grid, not on the sort or
                                                   the signal, so it has no method and no tag and is
                                                   the ROOT session's (<session> for <session>-e);
                                                   rebuilt when one of those changed.
No .clu is written: the stage labels nothing.  <out> defaults to <in>.

Every FK_MORPHO_* knob is a flag here; precedence: flag > environment > $FK_CONFIG > default.
"""
import argparse
import os
import sys

import numpy as np

try:
    from . import config as cfgmod, neuro_io as nio, stages as _stages
    from . import morpho_study, morpho_audit as mau, session_yaml as sy, morpho_clu as mcl
    from . import npz_safe
except ImportError:                                   # pragma: no cover - script use
    import config as cfgmod, neuro_io as nio, stages as _stages
    import morpho_study, morpho_audit as mau, session_yaml as sy, morpho_clu as mcl
    import npz_safe

STAGE = "fiber-morpho-localize"

# name: (dest, type, default, help).  COMMON is shared with fiber-morpho-pack.
COMMON = {
    "FK_MORPHO_PYR": ("pyr", str, "morph_pyr_est",
                      "the pyramidal package: a directory with its morphologies.tsv (relative to the "
                      "session's directory)"),
    "FK_MORPHO_PYR_CONTRACT": ("pyr_contract", str, "ca1-pyramidal", "the contract that package is held to"),
    "FK_MORPHO_CONTRACT_MODE": ("contract_mode", str, "strict", "strict | warn | off: a broken contract "
                                "stops the stage, warns, or is not checked"),
    "FK_MORPHO_APICAL": ("apical", str, "tip", "tip | surface | file: the apical dendrites point towards the "
                         "probe tip (dorsal CA1 from above), towards the top site (neocortex), or as "
                         "FIBER_PROBE_FLIP_Y leaves the probe file"),
    "FK_MORPHO_MISSING": ("missing", str, "error", "error | skip: a morphology package that is not there (or, "
                          "for fiber-morpho-pack, no positions from fiber-morpho-localize) stops the stage, or "
                          "the stage writes nothing and succeeds -- for profiles where the morphology steps "
                          "are extras (cluster)"),
    "FK_MORPHO_JOBS": ("jobs", int, -1, "processes for simulating the cells, threads for the averages and the fits (-1 = all cores)"),
    "FK_MORPHO_LINEAGE": ("lineage", str, "", "the cleaning codes of the recording the sort was made on, as the "
                          "ndm pipeline names it: e = <session>-e (EMG removed), es1 = <session>-es1 (and the "
                          "round-1 units subtracted); empty = the session as given"),
}
KNOBS = {
    "FK_MORPHO_STEP": ("step", float, 5.0, "grid step along the shank and away from it, um"),
    "FK_MORPHO_DEPTH_MIN": ("depth_min", float, -60.0, "soma depth from the first site, low end (um; negative = "
                            "beyond the first site, away from where the apical dendrites point)"),
    "FK_MORPHO_DEPTH_MAX": ("depth_max", float, 200.0, "soma depth, high end (um)"),
    "FK_MORPHO_LAT_MIN": ("lat_min", float, 5.0, "distance from the probe face, low end (um)"),
    "FK_MORPHO_LAT_MAX": ("lat_max", float, 100.0, "distance from the probe face, high end (um)"),
    "FK_MORPHO_X_MIN": ("x_min", float, -40.0, "offset across the shank from the first site, low end (um)"),
    "FK_MORPHO_X_MAX": ("x_max", float, 80.0, "offset across the shank, high end (um)"),
    "FK_MORPHO_X_STEP": ("x_step", float, 10.0, "step of that offset (um)"),
    "FK_MORPHO_ROTATIONS": ("rotations", str, "0,90,180,270", "angles about the apical axis tried (degrees)"),
    "FK_MORPHO_AMP_FIT": ("amp_fit", int, 1, "1 = fit the size of each unit with its shape, on one scale for the "
                          "group; 0 = the normalized profile alone"),
    "FK_MORPHO_AMP_TOL": ("amp_tol", float, 1.5, "amp-fit: a size off by this factor weighs as much as ..."),
    "FK_MORPHO_AMP_RMSE_TOL": ("amp_rmse_tol", float, 0.03, "amp-fit: ... a shape error of this RMSE"),
    "FK_MORPHO_MIN_SPIKES": ("min_spikes", int, 150, "smallest cluster localized"),
    "FK_MORPHO_ATOMS": ("atoms", int, 1, "1 = the .clc children are localized too; 0 = clusters only"),
    "FK_MORPHO_AUDIT": ("audit", int, 1, "1 = write the audit table of the fits"),
    "FK_MORPHO_CLU": ("clu", int, 1, "1 = also write the sort by place, <base>.clu.<method>.<g>.morpho, and its "
                      "intersection with the sort, .morpho-<stage> (each with .clc/.clp)"),
    "FK_MORPHO_CLU_TOL": ("clu_tol", float, 15.0, "atoms fitted within this distance are one place (um)"),
    "FK_MORPHO_CLU_AMP_TOL": ("clu_amp_tol", float, 1.5, "... when their size agrees within this factor"),
    "FK_MORPHO_CLU_REALIGN": ("clu_realign", int, 1, "1 = realign the .morpho clusters that joined clusters of the "
                              "sort, as Klusters does after a merge (hann window +-12, largest shift +-8, 5 passes, "
                              "whatever their size): fiber-realign --only-clusters writes .res/.spk/.fet beside .morpho "
                              "under its tag, so Klusters opens .morpho on them; 0 = no realign"),
    "FK_MORPHO_CLU_MAX_RMSE": ("clu_max_rmse", float, 0.06, "a fit worse than this places nothing: the atom stays "
                               "with its cluster's other unplaced atoms"),
}
CLEAN = {"FK_MORPHO_CLEAN": ("clean", int, 0, "1 = a cluster is measured by its clean children alone (one shape, inside the cluster's "
                             "band) without the known collisions, in fiber-morpho-localize and fiber-morpho-drift; 0 = by every spike")}
KNOBS.update(CLEAN)
APICAL = ("tip", "surface", "file")


def add_knobs(ap, knobs, gcfg):
    for name, (dest, typ, fb, hlp) in knobs.items():
        d = cfgmod.knob_value(name, typ, fb, gcfg)
        ap.add_argument("--" + dest.replace("_", "-"), dest=dest, type=typ, default=d,
                        help=f"{hlp} [{name}; default {d}]")


def session_dir(base):
    """The directory a session's own files are named from: the parameter file's, else the base's."""
    yp = sy.find_session_yaml(base)
    if yp is None:
        root, codes = nio.parse_signal_base(base)
        yp = sy.find_session_yaml(root) if codes else None
    return os.path.dirname(os.path.abspath(yp)) if yp else (os.path.dirname(os.path.abspath(base)) or ".")


def package_dir(path, base):
    """A package path as given when it exists, else relative to the session's directory."""
    if not path:
        return path
    if os.path.isabs(path) or os.path.isdir(path):
        return path
    return os.path.join(session_dir(base), path)


def names(base, elec, method, tag):
    """The files the two morpho stages write, by the session naming convention.

    A cleaned recording is its own signal base (<session>-e, <session>-es1: neurosuite-3's
    lineage codes), and what is fitted on its spikes takes that base, like every product of it.
    The position table and the simulated cells do not come from the signal -- they depend on the
    sites, the packages and the grid -- so they are the ROOT session's: one table serves the raw
    session and every cleaned version of it.
    """
    root = nio.parse_signal_base(base)[0]
    return dict(
        cpos=nio.session_path(base, "fk-cpos", elec, variant=method, tag=tag),
        audit=nio.session_path(base, "morpho-audit", elec, variant=method, tag=tag) + ".tsv",
        table=nio.session_path(root, "morpho-table", elec) + ".npz",
        pack=nio.session_path(base, "morpho-pack", elec, variant=method, tag=tag) + ".tsv",
        cells=nio.session_path(base, "morpho-cells", elec, variant=method, tag=tag) + ".tsv",
        waves=nio.session_path(base, "morpho-pack", elec, variant=method, tag=tag) + ".npz",
        cache=nio.session_path(root, "morpho-src", elec),
    )


def apply_lineage(a):
    """a.base as the signal base FK_MORPHO_LINEAGE / --lineage names (neuro_io.with_lineage)."""
    try:
        new = nio.with_lineage(a.base, a.lineage)
    except ValueError as e:
        raise SystemExit(f"{a.stage}: {e}") from None
    if new != a.base:
        print(f"[{a.stage}] signal base {new} (lineage -{str(a.lineage).lstrip('-')})")
    a.base = new


def skip_missing(a, files=()):
    """FK_MORPHO_MISSING: True when the stage is to be skipped -- a package directory (or one of `files`)
    is not there and the setting is skip.  With error, the stage goes on and fails where it fails."""
    if a.missing not in ("error", "skip"):
        raise SystemExit(f"{a.stage}: FK_MORPHO_MISSING is error or skip, not {a.missing!r}")
    if a.missing != "skip":
        return False
    gone = [p for p in [package_dir(a.pyr, a.base)] + [package_dir(x, a.base) for x in getattr(a, "_extra_pkgs", ())]
            if p and not os.path.isdir(p)] + [f for f in files if not os.path.exists(f)]
    if gone:
        print(f"[{a.stage}] skipped (FK_MORPHO_MISSING: skip): no {', '.join(gone)}")
        return True
    return False


def common_args(a):
    """The flags both stages hand to fiber-morpho for the package and the orientation."""
    if a.apical not in APICAL:
        raise SystemExit(f"{a.stage}: FK_MORPHO_APICAL is one of {', '.join(APICAL)}, not {a.apical!r}")
    out = ["--morphologies", package_dir(a.pyr, a.base), "--kind", "pyramidal", "--jobs", str(a.jobs),
           "--contract-mode", a.contract_mode]
    if a.pyr_contract and a.contract_mode != "off":
        out += ["--contract", a.pyr_contract]
    if a.apical != "file":
        out += ["--apical", a.apical]
    return out


def table_stale(path, want_meta):
    """Why the cached table cannot serve this run ('' = it can).  Reads its record only."""
    if not os.path.exists(path):
        return ""
    try:
        z = npz_safe.load(path)
        meta = npz_safe.meta(z)
        has_amp = "amp" in z.files
    except Exception as e:                            # noqa: BLE001 - an unreadable cache is rebuilt
        return f"it cannot be read ({e})"
    why = []
    for k in ("geometry", "rotations", "depth", "lateral", "x", "n_morph"):
        if k in want_meta and meta.get(k) != want_meta[k]:
            why.append(f"{k} {meta.get(k, '-')} -> {want_meta[k]}")
    if want_meta.get("amp") and not has_amp:
        why.append("no amplitudes")
    return "; ".join(why)


def main(argv=None):
    gcfg = cfgmod.load_global_config()
    ap = argparse.ArgumentParser(prog=STAGE, description="Fit a position to every cluster and atom of a sort "
                                 "from a package of reconstructions (the stage of fiber-morpho localize).")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    nio.add_clu_args(ap, method_default="stderiv", stage_default="fc_cluster", stage_dest="clu_stage",
                     stage_alias=None, in_clu=False)
    ap.add_argument("--out-tag", default=None, help="tag of the files written (default: the clu stage)")
    add_knobs(ap, COMMON, gcfg); add_knobs(ap, KNOBS, gcfg)
    ap.add_argument("--rebuild", action="store_true", help="build the position table again")
    cfgmod.check_choice_defaults(ap)
    _stages.add_io_aliases(ap, STAGE)
    a = ap.parse_args(argv)
    a.stage = STAGE
    apply_lineage(a)
    if skip_missing(a):
        return 0
    tag = a.out_tag or a.clu_stage
    nm = names(a.base, a.elec, a.clu_method, tag)
    cmd = ["localize", "--base", a.base, "--group", str(a.elec), "--variant", a.clu_method, "--tag", a.clu_stage,
           "--spk-variant", "standard"] + common_args(a)
    cmd += ["--step", f"{a.step:g}", "--depth-min", f"{a.depth_min:g}", "--depth-max", f"{a.depth_max:g}",
            "--lat-min", f"{a.lat_min:g}", "--lat-max", f"{a.lat_max:g}", "--x-min", f"{a.x_min:g}",
            "--x-max", f"{a.x_max:g}", "--x-step", f"{a.x_step:g}", "--rotations", a.rotations,
            "--min-spikes", str(a.min_spikes), "--atoms", str(int(bool(a.atoms))), "--clean", str(int(bool(a.clean))),
            "--table", nm["table"], "--out", nm["cpos"]]
    if a.amp_fit:
        cmd += ["--amp-fit", "--amp-tol", f"{a.amp_tol:g}", "--amp-rmse-tol", f"{a.amp_rmse_tol:g}"]
    if a.audit:
        cmd += ["--audit", nm["audit"]]
    # The table is the group's, not the sort's: keep it while the grid, the sites and the package
    # are the ones it was built on, and say why when it is built again.
    if os.path.exists(nm["table"]):
        why = "asked for (--rebuild)" if a.rebuild else _stale(a, nm["table"])
        if why:
            print(f"[{STAGE}] the position table {nm['table']} is built again: {why}")
            os.remove(nm["table"])
    print(f"[{STAGE}] {nm['cpos']}" + (f" + {nm['audit']}" if a.audit else "") + f"; table {nm['table']}")
    rc = morpho_study.main(cmd)
    if rc or not a.clu:
        return rc
    # The sort by place and its intersection with the sort (morpho_clu): atoms the fits put in one
    # place are one cluster of .morpho; .morpho-<stage> splits each cluster by place.
    print()
    out = "morpho" if tag == a.clu_stage else f"morpho-{tag}"
    try:
        res = mcl.run(a.base, a.elec, a.clu_method, a.clu_stage, nm["cpos"], a.clu_tol, a.clu_amp_tol,
                      a.clu_max_rmse, out)
    except mcl.MorphoCluError as e:
        print(f"[{STAGE}] no sort by place: {e}", file=sys.stderr)
        return 2
    if a.clu_realign:
        return realign_merged(a, res, out)
    return 0


REALIGN_ARGS = ["--align-algo", "klusters", "--kernel", "hann", "--kernel-width", "12", "--max-shift", "8",
                "--iters", "5"]


def realign_merged(a, res, out):
    """Klusters' realign after a merge, for the .morpho clusters that joined clusters of the sort: the
    parts were aligned apart.  fiber-realign rolls their windows (--shift-spk; no .fil needed) and writes
    the .res, .spk and .fet under the tag of .morpho, beside the shared ones, which stay as they are.
    The .clu/.clc/.clp of .morpho are not rewritten (the labels do not change)."""
    # No size limit: Klusters' 64000-spike limit on its automatic realign is there to keep the GUI
    # responsive, which does not apply here.
    ids, _ = mcl.merged_places(res)
    if not ids:
        print(f"[{STAGE}] realign: no cluster of .{out} joins clusters of the sort; nothing to realign")
        return 0
    try:
        from . import fiber_realign as frl
    except ImportError:
        import fiber_realign as frl
    clu = nio.session_path(a.base, "clu", a.elec, variant=a.clu_method, tag=out)
    argv = [a.base, str(a.elec), "--clu", clu, "--out-tag", out, "--only-clusters", ",".join(map(str, ids)),
            "--shift-spk", "--refeaturize", "--no-emit-clu", "--no-park-duplicates",
            "--jobs", str(max(0, a.jobs))] + REALIGN_ARGS
    print(f"[{STAGE}] realign: {len(ids)} joined cluster(s) of .{out} ({', '.join(map(str, ids))}), "
          "hann +-12, shift +-8, 5 passes; the shared .res/.spk stay as they are")
    try:
        frl.main(argv)
    except SystemExit as e:
        if e.code not in (None, 0):
            print(f"[{STAGE}] realign failed: {e}", file=sys.stderr)
            return 2
    return 0


def _stale(a, path):
    """table_stale() for this run's grid; a geometry that cannot be read here is left to localize."""
    try:
        ns = argparse.Namespace(base=a.base, group=a.elec, channels=None, nsamp=None, sr=None, probe=None,
                                nchan=None, apical=None if a.apical == "file" else a.apical, flip_y=None)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            morpho_study._session_fill(ns, STAGE, 42)
            xy, _ = morpho_study._orientation(ns, STAGE)
    except SystemExit:
        return ""
    rot = [float(v) for v in a.rotations.split(",")]
    dep = np.arange(a.depth_min, a.depth_max + 1e-9, a.step)
    lat = np.arange(a.lat_min, a.lat_max + 1e-9, a.step)
    xs = np.arange(a.x_min, a.x_max + 1e-9, a.x_step) if a.x_max > a.x_min else np.array([float(a.x_min)])
    want = mau.table_meta(xy, rot, dep, lat, {}, xs=xs)
    want = {k: want[k] for k in ("geometry", "rotations", "depth", "lateral", "x")}
    want["amp"] = bool(a.amp_fit)
    return table_stale(path, want)


if __name__ == "__main__":
    sys.exit(main())
