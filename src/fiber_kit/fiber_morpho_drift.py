#!/usr/bin/env python3
"""fiber-morpho-drift -- the shank's drift along its axis, from the units fiber-morpho-localize placed.

The pipeline stage of `fiber-morpho drift` (docs/morphology.md), called and named as every stage is.

    fiber-morpho-drift <session> <group> [--clu-method stderiv] [--clu-stage <tag>] [--out-tag <tag>]

Reads   the sort at <in>, <base>.fk-cpos.<method>.<g>.<in> that fiber-morpho-localize wrote for it, the
        raw .spk and the .res, the session's parameter file, and the simulated cells (the pyramidal package,
        FK_MORPHO_PYR, simulated once and kept in <root>.morpho-src.<g>.pyr.npz).
Writes  <base>.morpho-drift.<method>.<g>.<out>.tsv   the drift per bin (um, + = the cells sit further from
                                                     the first site), its sd, the units per bin, and the
                                                     sites' coordinates along the shank (fiber-autosort's
                                                     --drift reads it).
        <base>.morpho-moves.<method>.<g>.<out>.npz   per cluster, each site's amplitude at every shift over the
                                                     one at the mean place, from the cell's one fixed place fitted to
                                                     all times (morpho_places; FK_MORPHO_DRIFT_REFIT)
No .clu is written.  <out> defaults to <in>.  FK_MORPHO_MISSING: skip writes nothing when the package or the
fk-cpos file is not there, or when fewer than 4 units are placed well enough to measure a drift, so a profile
goes on without the drift.
"""
import argparse
import os
import sys

try:
    from . import config as cfgmod, neuro_io as nio, stages as _stages
    from . import morpho_study, fiber_morpho_localize as fml
except ImportError:                                   # pragma: no cover - script use
    import config as cfgmod, neuro_io as nio, stages as _stages
    import morpho_study, fiber_morpho_localize as fml

STAGE = "fiber-morpho-drift"
KNOBS = {
    "FK_MORPHO_DRIFT_MAX_RMSE": ("max_rmse", float, 0.07, "units whose localize fit is worse are not used"),
    "FK_MORPHO_DRIFT_MIN_UNIT_SPIKES": ("min_unit_spikes", int, 400, "a unit needs this many spikes to be used"),
    "FK_MORPHO_DRIFT_MIN_SPIKES": ("min_spikes", int, 20, "spikes of a unit a time window needs to use it"),
    "FK_MORPHO_DRIFT_SCALES": ("scales", str, "30,60,120,300,900", "window lengths, s; the shortest is the bin"),
    "FK_MORPHO_DRIFT_RANGE": ("range", float, 40.0, "largest shift tried, um"),
    "FK_MORPHO_DRIFT_REFIT": ("refit", int, 12, "rounds of fitting each unit's fixed place to all times and the drift to the "
                              "places; 0 = the places localize fitted to the mean profile, no morpho-moves file"),
}
KNOBS.update(fml.CLEAN)


def main(argv=None):
    gcfg = cfgmod.load_global_config()
    ap = argparse.ArgumentParser(prog=STAGE, description="The shank's drift along its axis from the units "
                                 "fiber-morpho-localize placed (the stage of fiber-morpho drift).")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    nio.add_clu_args(ap, method_default="stderiv", stage_default="fc_cluster", stage_dest="clu_stage",
                     stage_alias=None, in_clu=False)
    ap.add_argument("--out-tag", default=None, help="tag of the table written (default: the clu stage)")
    ap.add_argument("--cpos-tag", default=None,
                    help="tag of the fk-cpos file of fiber-morpho-localize (default: the clu stage)")
    fml.add_knobs(ap, fml.COMMON, gcfg); fml.add_knobs(ap, KNOBS, gcfg)
    cfgmod.check_choice_defaults(ap)
    _stages.add_io_aliases(ap, STAGE)
    a = ap.parse_args(argv)
    a.stage = STAGE
    fml.apply_lineage(a)
    tag = a.out_tag or a.clu_stage
    nm = fml.names(a.base, a.elec, a.clu_method, tag)
    cpos = nio.session_path(a.base, "fk-cpos", a.elec, variant=a.clu_method, tag=a.cpos_tag or a.clu_stage)
    if fml.skip_missing(a, [cpos]):
        return 0
    if not os.path.exists(cpos):
        raise SystemExit(f"{STAGE}: no {cpos}: run fiber-morpho-localize on .{a.clu_stage} first")
    out = nio.session_path(a.base, "morpho-drift", a.elec, variant=a.clu_method, tag=tag) + ".tsv"
    if a.apical not in fml.APICAL:
        raise SystemExit(f"{STAGE}: FK_MORPHO_APICAL is one of {', '.join(fml.APICAL)}, not {a.apical!r}")
    cmd = ["drift", "--base", a.base, "--group", str(a.elec), "--variant", a.clu_method, "--tag", a.clu_stage,
           "--cpos", cpos, "--jobs", str(a.jobs), "--max-rmse", f"{a.max_rmse:g}",
           "--min-unit-spikes", str(a.min_unit_spikes), "--min-spikes", str(a.min_spikes), "--scales", a.scales,
           "--clean", str(int(bool(a.clean))), "--range", f"{a.range:g}", "--refit", str(a.refit), "--out", out]
    if a.apical != "file":
        cmd += ["--apical", a.apical]
    if not os.path.exists(nm["cache"] + ".pyr.npz"):          # the cells localize had: simulated once, kept
        cmd += ["--morphologies", fml.package_dir(a.pyr, a.base)]
    print(f"[{STAGE}] {out}")
    try:
        return morpho_study.main(cmd)
    except morpho_study.TooFewUnits as e:
        # A group with few cells the model places well: no drift can be measured, and the steps that read the
        # table go on without one (fiber-autosort, fiber-cells, fiber-divide), as when the package is missing.
        if a.missing != "skip":
            raise
        stale = "; the table of an earlier run stays and will be read" if os.path.exists(out) else ""
        print(f"[{STAGE}] skipped (FK_MORPHO_MISSING: skip): {e}; no drift table is written{stale}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
