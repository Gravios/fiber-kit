#!/usr/bin/env python3
"""fiber-morpho-pack -- the layer around the shank filled with cells, given what the sort holds.

The pipeline stage of `fiber-morpho pack` (docs/morphology.md), called and named as every stage is.

    fiber-morpho-pack <session> <group> [--clu-method stderiv] [--clu-stage <tag>] [--out-tag <tag>]

Reads   the packages (FK_MORPHO_PYR, FK_MORPHO_INTER), each held to its contract; the session's
        parameter file (channels, probe, the filter of ndm_hipass); and, seeded
        (FK_MORPHO_PACK_SEEDED: 1), the sort and <base>.fk-cpos.<method>.<g>.<in> that
        fiber-morpho-localize wrote for it.
Writes  <base>.morpho-pack.<method>.<g>.<out>.tsv   how many cells are missing at each level
                                                    (seeded), or the counts per packing
        <base>.morpho-cells.<method>.<g>.<out>.tsv  the cells of the first packing
        <base>.morpho-pack.<method>.<g>.<out>.npz   their waveforms
        <root>.morpho-src.<g>.pyr.npz / .inter.npz  the simulated cells, kept for the next run (the root
                                                    session's: the same for every cleaned signal base)
No .clu is written.  <out> defaults to <in>.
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

STAGE = "fiber-morpho-pack"

KNOBS = {
    "FK_MORPHO_INTER": ("inter", str, "", "the interneuron package (a directory with its morphologies.tsv); "
                        "empty = pyramidal cells only"),
    "FK_MORPHO_INTER_CONTRACT": ("inter_contract", str, "ca1-interneurons", "the contract that package is held to"),
    "FK_MORPHO_PACK_SEEDED": ("seeded", int, 1, "1 = the sorted units are put at the places fiber-morpho-localize "
                              "fitted and the rest is packed around them; 0 = a random volume (needs "
                              "FK_MORPHO_PACK_MATCH)"),
    "FK_MORPHO_PACK_LAYER": ("layer", str, "ca1-pyramidale", "density, thickness and rates of the pyramidal layer"),
    "FK_MORPHO_PACK_RADIUS": ("radius", float, 200.0, "radius of the packed cylinder around the shank, um"),
    "FK_MORPHO_PACK_SEEDS": ("seeds", int, 6, "random packings"),
    "FK_MORPHO_PACK_K_REF": ("k_ref", float, 10.0, "seeded: every cell at or above this many noise sds is taken "
                             "as sorted"),
    "FK_MORPHO_PACK_ACTIVE": ("active", float, 0.15, "share of the pyramidal cells firing at any one moment"),
    "FK_MORPHO_PACK_EVER": ("ever", float, 1.0, "share of the pyramidal cells that fire at all in the session "
                            "(not seeded; seeded, the share is found)"),
    "FK_MORPHO_PACK_INTER_DENSITY": ("inter_density", float, 10000.0, "interneuron somata per mm3 (assumed)"),
    "FK_MORPHO_PACK_MATCH": ("match", str, "", "not seeded: N@K, the noise is set so that N cells reach K sds"),
}


def main(argv=None):
    gcfg = cfgmod.load_global_config()
    ap = argparse.ArgumentParser(prog=STAGE, description="Pack the layer around the shank with cells and say "
                                 "what the probe should record (the stage of fiber-morpho pack).")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    nio.add_clu_args(ap, method_default="stderiv", stage_default="fc_cluster", stage_dest="clu_stage",
                     stage_alias=None, in_clu=False)
    ap.add_argument("--out-tag", default=None, help="tag of the files written (default: the clu stage)")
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
    a._extra_pkgs = (a.inter,) if a.inter else ()
    if fml.skip_missing(a, [cpos]):
        return 0
    cmd = ["pack", "--base", a.base, "--group", str(a.elec), "--variant", a.clu_method, "--tag", a.clu_stage] \
        + fml.common_args(a)
    cmd += ["--layer", a.layer, "--radius", f"{a.radius:g}", "--seeds", str(a.seeds), "--active", f"{a.active:g}",
            "--cache", nm["cache"], "--out-table", nm["pack"], "--out-cells", nm["cells"], "--out-npz", nm["waves"]]
    if a.inter:
        cmd += ["--inter", fml.package_dir(a.inter, a.base), "--inter-density", f"{a.inter_density:g}"]
        if a.inter_contract and a.contract_mode != "off":
            cmd += ["--inter-contract", a.inter_contract]
    if a.seeded:
        if not os.path.exists(cpos):
            raise SystemExit(f"[{STAGE}] no {cpos}: run fiber-morpho-localize on .{a.clu_stage} first, or set "
                             "FK_MORPHO_PACK_SEEDED: 0")
        cmd += ["--seed-from", cpos, "--layer-from", cpos, "--k-ref", f"{a.k_ref:g}"]
    else:
        if not a.match:
            raise SystemExit(f"[{STAGE}] not seeded: FK_MORPHO_PACK_MATCH (N@K) says how much noise there is")
        if not os.path.exists(cpos):
            raise SystemExit(f"[{STAGE}] no {cpos}: the layer's depth is read from it")
        cmd += ["--layer-from", cpos, "--match", a.match, "--ever-active", f"{a.ever:g}"]
    print(f"[{STAGE}] {nm['pack']} + {nm['cells']} + {nm['waves']}")
    return morpho_study.main(cmd)


if __name__ == "__main__":
    sys.exit(main())
