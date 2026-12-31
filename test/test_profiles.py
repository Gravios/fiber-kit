#!/usr/bin/env python3
# test_profiles.py -- the shipped config profiles, `fk list profiles` / `fk list config`, `fk set config`, `fk completion`.
#
#   * fiber-kit-best.yaml lists exactly fiber-kit-exp.yaml's knobs, once each, and differs from it in
#     exactly the exp-search winner (the knobs below); since 0.72.0 both run the same plan, the collision
#     plan, and best keeps the plan its knobs were tuned on commented under it; every step has a unique name;
#   * a profile is named by short name, file name (with/without .yaml) or a path; an unknown one fails;
#   * `fk set config --profile best` writes ./fiber-kit.yaml, refuses to overwrite without --force,
#     `fk list config` marks it (exact, then edited); `--names` lists the short names;
#   * `fk completion bash` / `zsh` is a complete script; bash completes the subcommands, the profiles and the steps
#     (the rest: test_completion.py).
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fiber_kit import init_config as ic, plan_steps as ps   # noqa: E402
from fiber_kit.config import yaml_load                      # noqa: E402

PKG = os.path.join(ROOT, "src", "fiber_kit")
fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += not ok


def load(name):
    with open(os.path.join(PKG, name)) as fh:
        return yaml_load(fh)


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def fk(*args, cwd=None):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (os.path.join(ROOT, "src"), os.environ.get("PYTHONPATH", "")) if x))
    return subprocess.run([sys.executable, "-c", "from fiber_kit.plan_steps import main; import sys; "
                           "sys.exit(main(sys.argv[1:]))", *args], cwd=cwd, env=env, capture_output=True, text=True)


def main():
    exp, best = load("fiber-kit-exp.yaml"), load("fiber-kit-best.yaml")
    ke, kb = {k for k in exp if k.startswith("FK_")}, {k for k in best if k.startswith("FK_")}
    check(ke == kb, f"best lists exactly exp's knobs ({len(kb)}; differ: {sorted(ke ^ kb)})")
    with open(os.path.join(PKG, "fiber-kit-best.yaml")) as fh:
        names = re.findall(r"^(FK_[A-Z0-9_]+):", fh.read(), re.M)
    check(len(names) == len(set(names)), "every knob appears once in best")
    diff = {k: (exp[k], best[k]) for k in ke if exp[k] != best[k]}
    want = {  # round 1 -- fiber-tune exp-search, g6 0316, 2026-11-07 (chunks 2-3, never confirmed at full scale)
            "FK_SESSION_CFIBER_Q": (0.9, 0.85), "FK_SESSION_INCL_ASSIGN": (0, 1), "FK_SESSION_DIP_ALPHA": (0.02, 0.03),
            "FK_CONSENSUS_THETA_CELL": (7.0, 5.0), "FK_XCM_COS_THR": (0.96, 0.94),
              # round 2 -- hybrid-search, 2026-11-15 (chunks 2-7 with the realign in the search; the search
              # order winner > PASSES 1 > +RKK_MIN 20 > plain reproduced exactly on `confirm --chunks all`)
            "FK_REALIGN_MIN_SCORE": (0.10, 0.70), "FK_SESSION_FEAT_HYBRID": (0, 1),
            "FK_SESSION_HYBRID_SCALE": (1.0, 2.0), "FK_SESSION_HYBRID_PCS": (2, 3),
            "FK_SESSION_NEIGH_COS": (0.7, 0.6), "FK_SESSION_NEIGH_PASSES": (0, 2),
              # HELD (0.67.33): exp moved these for the fiber-polish route; the profile keeps the values it
              # was confirmed with
            "FK_SESSION_RKK_REALIGN_ITERS": (5, 2), "FK_SESSION_RKK_REALIGN_MAXLAG": (12, 6),
            "FK_SESSION_RKK_DIMS": (9, 6)}
    check(diff == want, f"best differs from exp in exactly the winner's 11 knobs + the 3 held ones ({diff})")
    pb = [s["name"] for s in best["pipeline"]]
    check(best["pipeline"] == exp["pipeline"] and pb == ["flag", "flag-collisions", "session", "polish", "clean", "merge", "unmix",
                                                    "polish-pca", "clean-pca", "merge-pca", "unmix-pca"],
          f"best runs exp's plan, the collision plan and its polish-pca branch ({pb})")
    polish = next(s for s in best["pipeline"] if s["name"] == "polish")
    check(polish.get("params") == {"realign-topch": 2}, f"polish realigns on the top two channels ({polish.get('params')})")
    btext = read(os.path.join(PKG, "fiber-kit-best.yaml"))
    check("# - {stage: fiber-psame-merge,    name: psame,           in: exp_xcm, out: exp_psame, params: {theta: 0.9, chunk-aware: 1}}"
          in btext and "name: psame-chunk" not in btext.split("pipeline:")[1].split("# ====")[0],
          "best keeps, commented, the plan it was tuned on: no psame-chunk, psame at theta 0.9 / chunk-aware 1")
    base = load("fiber-kit.yaml")
    names = [s["name"] for s in base["pipeline"]]
    br = [s for s in exp["pipeline"] if s.get("name") in ("polish-pca", "clean-pca", "merge-pca", "unmix-pca")]
    check(base["pipeline"][:4] == exp["pipeline"][:4] and base["pipeline"][6:] == br
          and names[4:6] == ["recluster", "merge-rc"]
          and base["pipeline"][4].get("in") == "fc_polish",
          "the default profile: the collision plan's flag..polish, then recluster on fc_polish and an xcorr merge "
          "(0.87.4: no clean, no first merge, no unmix), then the polish-pca branch as in exp")
    for k in ("FK_SESSION_EXCLUDE", "FK_SESSION_LINK"):
        check(str(base[k]) == "1", f"the default profile's {k} is 1: the collision plan has no linker, and flag-collisions needs the exclusion")
    try:
        steps = ps.load_steps(os.path.join(PKG, "fiber-kit-best.yaml"))
        check(all(s["name"] for s in steps) and len({s["name"] for s in steps}) == len(steps), "best's plan names every step uniquely")
    except ps.PlanError as e:
        check(False, f"best's plan loads: {e}")

    # names
    for arg, want_short in [("best", "best"), ("best.yaml", "best"), ("fiber-kit-best.yaml", "best"), ("fiber-kit-exp", "exp"),
                            ("fiber-kit.yaml", "base"), ("base", "base")]:
        short, fn, text = ic.profile_text(arg)
        check(short == want_short and text.startswith("# ===="), f"profile_text({arg!r}) -> {short}")
    try:
        ic.profile_text("nope"); check(False, "unknown profile is refused")
    except ValueError as e:
        check("base, exp, best" in str(e), f"unknown profile is refused, naming the profiles: {e}")
    check(ic.describe(ic.profile_text("best")[2]).startswith("TUNED"), "describe() reads the tagline")

    # fk set / list config in a scratch folder
    tmp = tempfile.mkdtemp(prefix="fk-profiles-")
    try:
        r = fk("list", "config", cwd=tmp)
        check(r.returncode == 0 and "not present" in r.stdout and " best " in r.stdout, "fk list config: no ./fiber-kit.yaml yet")
        for word in ("profiles", "profile"):
            r2 = fk("list", word, cwd=tmp)
            check(r2.returncode == 0 and r2.stdout == r.stdout and "TUNED" in r2.stdout,
                  f"fk list {word} prints the profiles and their descriptions, as fk list config")
        r = fk("list", "profiles", "extra", cwd=tmp)
        check(r.returncode != 0 and "no further arguments" in (r.stderr + r.stdout), "fk list profiles takes no further arguments")
        r = fk("list", "profiles", "--names", cwd=tmp)
        check(r.stdout.split() == ["base", "exp", "best", "klusters", "klusters-manifold", "rounds", "cluster", "cluster-morpho", "cluster-gates", "morpho"], f"fk list profiles --names ({r.stdout.split()})")
        r = fk("list", "config", "--names", cwd=tmp)
        check(r.stdout.split() == ["base", "exp", "best", "klusters", "klusters-manifold", "rounds", "cluster", "cluster-morpho", "cluster-gates", "morpho"], f"fk list config --names ({r.stdout.split()})")
        r = fk("set", "config", "--profile", "best.yaml", cwd=tmp)
        same = os.path.exists(os.path.join(tmp, "fiber-kit.yaml")) and \
            read(os.path.join(tmp, "fiber-kit.yaml")) == read(os.path.join(PKG, "fiber-kit-best.yaml"))
        check(r.returncode == 0 and same, "fk set config --profile best.yaml writes ./fiber-kit.yaml = the best profile")
        r = fk("set", "config", "--profile", "exp", cwd=tmp)
        check(r.returncode == 1 and "already exists (the best profile)" in r.stderr, "a second set refuses to overwrite")
        r = fk("list", "config", cwd=tmp)
        check("*best" in r.stdout and "the best profile" in r.stdout, "fk list config marks the exact profile")
        with open(os.path.join(tmp, "fiber-kit.yaml"), "a") as fh:
            fh.write("FK_CHUNKS: \"1-3\"\n")
        r = fk("list", "config", cwd=tmp)
        check("~best" in r.stdout and "edited copy" in r.stdout, "an edited copy is marked ~")
        r = fk("set", "config", "--profile", "exp", "--force", cwd=tmp)
        check(r.returncode == 0 and ic.current_profile(os.path.join(tmp, "fiber-kit.yaml")) == ("exp", "exact"), "--force overwrites")
        r = fk("set", "config", "--profile", "nope", cwd=tmp)
        check(r.returncode == 2 and "no profile 'nope'" in r.stderr, "fk set config refuses an unknown profile")
        r = fk("set", "nothing", "--profile", "exp", cwd=tmp)
        check(r.returncode == 2 and "knows `config` only" in r.stderr, "fk set refuses anything but config")
        # ./fiber-kit.yaml is now the exp profile with a plan of its own, to tell the configs apart
        mine = os.path.join(tmp, "fiber-kit.yaml")
        with open(mine) as fh:
            txt = fh.read()
        with open(mine, "w") as fh:
            fh.write(txt.replace("  - {stage: fiber-unmix,           name: unmix,",
                                 "  - {stage: fiber-psame-merge,     name: psame-mine, in: fc_xcm, out: fc_psame}\n"
                                 "  - {stage: fiber-unmix,           name: unmix,", 1))
        r = fk("list", cwd=tmp)
        check(r.returncode == 0 and "psame-mine" in r.stdout, "fk list reads the plan of ./fiber-kit.yaml")
        # fk run --profile / --config choose the config for the run (dry run)
        r = fk("run", "6", "--profile", "best", "--dry-run", cwd=tmp)
        check(r.returncode == 0 and "psame-mine" not in r.stdout and "step 1/" in r.stdout, "fk run --profile best runs the best plan, not ./fiber-kit.yaml's")
        r = fk("run", "6", "--config", mine, "--dry-run", cwd=tmp)
        check(r.returncode == 0 and "psame-mine" in r.stdout, "fk run --config <file> runs that file's plan")
        r = fk("run", "6", "--profile", "nope", "--dry-run", cwd=tmp)
        check(r.returncode == 2 and "no profile" in r.stderr, "fk run --profile refuses an unknown profile")
        # fk install klusters-plugin
        r = fk("install", "klusters-plugin", "--dir", os.path.join(tmp, "plug"), cwd=tmp)
        desc = os.path.join(tmp, "plug", "fiber-kit-recluster.yaml")
        check(r.returncode == 0 and os.path.isfile(desc), "fk install klusters-plugin writes the descriptor")
        with open(desc) as fh:
            x = fh.read()
        check("  kind: recluster" in x and "  input: subsession" in x and "%final" in x,
              "the descriptor is a recluster plugin on the sub-session with a %final token")
        cfg = os.path.join(tmp, "fiber-kit-configs", "fiber-kit-klusters.yaml")
        check(os.path.isfile(cfg) and f"value: {json.dumps(cfg)}" in x and "@KLUSTERS_CONFIG@" not in x,
              "the klusters profile is installed in fiber-kit-configs beside the descriptor folder and the "
              "descriptor's config default points at that copy")
        check(sorted(os.listdir(os.path.join(tmp, "plug"))) == sorted(ps.KLUSTERS_PLUGIN_FILES)
              and "fiber-autoclean.yaml" in ps.KLUSTERS_PLUGIN_FILES,
              "the descriptor folder holds the shipped descriptors only (Klusters reads every *.yaml there)")
        with open(cfg) as fh:
            ky = fh.read()
        check("fiber-rdr" not in [ln.strip()[:30] for ln in ky.splitlines() if ln.strip().startswith("- {stage")]
              and 'FK_SESSION_SKIP_EXTANT:  0' in ky and 'FK_REALIGN_VARIANT:      ""' in ky,
              "the klusters profile: no rdr step, no resume, no fixed variant")
        with open(cfg, "a") as fh:
            fh.write("FK_CHUNKS: \"0-1\"\n")                      # the user tuned it
        r = fk("install", "klusters-plugin", "--dir", os.path.join(tmp, "plug"), cwd=tmp)
        check(r.returncode == 0 and "is current" in r.stdout and "edited -- kept" in r.stdout,
              "a second install sees the descriptor current and KEEPS the edited profile")
        with open(desc, "a") as fh:
            fh.write("# edited\n")
        r = fk("install", "klusters-plugin", "--dir", os.path.join(tmp, "plug"), cwd=tmp)
        check(r.returncode == 1 and "differs" in r.stderr, "an edited descriptor is not overwritten without --force")
        r = fk("install", "klusters-plugin", "--dir", os.path.join(tmp, "plug"), "--force", cwd=tmp)
        with open(cfg) as fh:
            restored = "FK_CHUNKS: \"0-1\"" not in fh.read()
        check(r.returncode == 0 and "wrote" in r.stdout and restored, "--force overwrites both, the profile back to the shipped one")
        r = fk("run", "6", "--profile", "klusters", "--dry-run", cwd=tmp)
        check(r.returncode == 0 and "fiber-rdr" not in r.stdout and "fiber-unmix" in r.stdout, "fk run --profile klusters: the collision plan, no rdr")
        # the manifold plugin: its descriptor and profile are installed beside the recluster one
        mdesc = os.path.join(tmp, "plug", "fiber-kit-manifold.yaml"); mcfg = os.path.join(tmp, "fiber-kit-configs", "fiber-kit-klusters-manifold.yaml")
        with open(mdesc) as fh:
            mx = fh.read()
        check(os.path.isfile(mdesc) and os.path.isfile(mcfg) and f"value: {json.dumps(mcfg)}" in mx and "@KLUSTERS_MANIFOLD_CONFIG@" not in mx
              and "  input: subsession" in mx and "%final" in mx and "FK_MANIFOLD_WINDOW_MIN" in mx,
              "fk install also writes the manifold descriptor, its profile in fiber-kit-configs, the config default pointing there")

        # an install before 0.88.4: the profiles IN the descriptor folder, the descriptors pointing at them
        old = os.path.join(tmp, "old", "plug"); os.makedirs(old)
        from importlib.resources import files as _files
        for fn in ps.KLUSTERS_PLUGIN_FILES:
            t = (_files("fiber_kit") / "klusters" / fn).read_text(encoding="utf-8")
            t = t.replace('"@KLUSTERS_CONFIG@"', json.dumps(os.path.join(old, "fiber-kit-klusters.yaml")))
            t = t.replace('"@KLUSTERS_MANIFOLD_CONFIG@"', json.dumps(os.path.join(old, "fiber-kit-klusters-manifold.yaml")))
            with open(os.path.join(old, fn), "w") as fh:
                fh.write(t)
        with open(os.path.join(old, "fiber-kit-klusters.yaml"), "w") as fh:
            fh.write(ic.profile_text("klusters")[2] + "FK_CHUNKS: \"0-1\"\n")       # edited by the user
        with open(os.path.join(old, "fiber-kit-klusters-manifold.yaml"), "w") as fh:
            fh.write(ic.profile_text("klusters-manifold")[2])                        # as shipped
        with open(os.path.join(old, "my-plugin.yaml"), "w") as fh:
            fh.write("program:\n  name: mine\n")
        r = fk("install", "klusters-plugin", "--dir", old, cwd=tmp)
        ncfg = os.path.join(tmp, "old", "fiber-kit-configs", "fiber-kit-klusters.yaml")
        check(r.returncode == 0 and sorted(os.listdir(old)) == sorted(ps.KLUSTERS_PLUGIN_FILES + ("my-plugin.yaml",)),
              f"upgrade: the profiles leave the descriptor folder without --force; NEGATIVE CONTROL: another descriptor stays ({sorted(os.listdir(old))}; {r.stderr.strip()})")
        with open(ncfg) as fh:
            moved = fh.read()
        with open(os.path.join(old, "fiber-kit-recluster.yaml")) as fh:
            nd = fh.read()
        check('FK_CHUNKS: "0-1"' in moved and f"value: {json.dumps(ncfg)}" in nd,
              "upgrade: the edited profile is moved with its edits and the descriptor points at the new copy")
        r = fk("run", "6", "--profile", "klusters-manifold", "--dry-run", cwd=tmp)
        check(r.returncode == 0 and "fiber-manifold" in r.stdout and "fiber-session" not in r.stdout,
              "fk run --profile klusters-manifold: the manifold stage alone")
        r = fk("run", "6", "--profile", "cluster", "--dry-run", cwd=tmp)
        check(r.returncode == 0 and "fiber-cluster" in r.stdout and "fc_cluster" in r.stdout
              and "fiber-autoclean" in r.stdout and "fc_cluster_autoclean" in r.stdout
              and r.stdout.index("fiber-cluster") < r.stdout.index("fiber-autoclean")
              and "fiber-session" not in r.stdout,
              "fk run --profile cluster: fiber-cluster into fc_cluster, then fiber-autoclean into "
              "fc_cluster_autoclean (NEGATIVE CONTROL: no fiber-session)")
        o = r.stdout
        check(r.returncode == 0 and "fc_cluster_sparse" in o and "fc_cluster_lowmix" in o
              and o.index("fiber-autoclean") < o.index("fiber-sparse") < o.index("fiber-lowmix")
              and "fiber-polish" not in o and "fiber-consensus" not in o,
              "fk run --profile cluster: then fiber-sparse into fc_cluster_sparse and fiber-lowmix into "
              "fc_cluster_lowmix, in that order (NEGATIVE CONTROL: no other post stage)")
        check(r.returncode == 0 and "fc_cluster_lowmix_autosort" in o and o.index("fiber-lowmix") < o.index("fiber-autosort"),
              "fk run --profile cluster: fiber-autosort last, fc_cluster_lowmix into fc_cluster_lowmix_autosort")
        import yaml as _yaml
        pl = _yaml.safe_load(ic.profile_text("cluster")[2])["pipeline"]
        chain = [(st["stage"], st.get("in"), st["out"]) for st in pl if "out" in st]
        check(all(chain[i][1] == chain[i - 1][2] for i in range(1, len(chain))) and chain[-1][2] == "fc_cluster_lowmix_autosort_placed"
              and chain[-1][0] == "fiber-place-collided" and len(chain) == 6,
              f"the cluster profile's sorting stages are chained, each on the one before; the last out is "
              f"fc_cluster_lowmix_autosort_placed ({chain})")
        r = fk("run", "6", "--profile", "cluster-morpho", "--dry-run", cwd=tmp)
        o = r.stdout
        order = ["fiber-cluster", "fiber-autoclean", "fiber-sparse", "fiber-lowmix",
                 "fiber-overlap-merge", "fiber-morpho-localize", "fiber-morpho-drift", "fiber-autosort", "fiber-xcorr-merge", "fiber-place-collided", "fiber-morpho-pack",
                 "fiber-pursue"]
        pos = [o.find(x) for x in order]
        check(r.returncode == 0 and all(p >= 0 for p in pos) and pos == sorted(pos)
              and o.count("fiber-morpho-localize") >= 2 and o.rfind("fiber-morpho-localize") > o.find("fiber-xcorr-merge"),
              "fk run --profile cluster-morpho: the chunked sort, autoclean, sparse, lowmix, the finish "
              "(the overlap merge joining the chunks, localize and the drift on the joined sort, autosort, xcorr merge), then "
              "localize again and pack on the final sort, and fiber-pursue last")
        cm = _yaml.safe_load(ic.profile_text("cluster-morpho")[2])
        cmp_ = [(st["stage"], st.get("in"), st.get("out")) for st in cm["pipeline"]]
        chain_cm = [(a_, i_, o_) for a_, i_, o_ in cmp_ if o_]
        check(("fiber-morpho-drift", "fc_cluster_lowmix_overlap", None) in cmp_
              and ("fiber-morpho-localize", "fc_cluster_final", None) in cmp_
              and ("fiber-morpho-pack", "fc_cluster_final", None) in cmp_
              and str(cm["FK_AUTOSORT_DRIFT"]) == "fc_cluster_lowmix_overlap" and cm["FK_AUTOSORT_DRIFT_MISSING"] == "skip"
              and cm["FK_MORPHO_MISSING"] == "skip"
              and cmp_.index(("fiber-overlap-merge", "fc_cluster_lowmix", "fc_cluster_lowmix_overlap"))
              < cmp_.index(("fiber-morpho-drift", "fc_cluster_lowmix_overlap", None)),
              "the cluster-morpho profile: the drift, measured on the joined sort, feeds fiber-autosort; without a "
              "package both go on")
        check(cm["FK_CLUSTER_CHUNK_MIN"] == 30 and cm["FK_CLUSTER_CHUNK_OVERLAP_MIN"] == 10 and cm["FK_CLUSTER_JOBS"] == 0,
              "the cluster-morpho profile sorts in 30-min chunks sharing 10, a process per chunk")
        check(cm["FK_CLUSTER_BANDS"] == 6 and _yaml.safe_load(ic.profile_text("cluster")[2])["FK_CLUSTER_BANDS"] == 4,
              "the cluster-morpho profile sorts in 6 energy bands (the cluster profile stays at 4)")
        check(all(chain_cm[i][1] == chain_cm[i - 1][2] for i in range(1, len(chain_cm)))
              and [a_ for a_, _, _ in chain_cm][-5:] == ["fiber-overlap-merge", "fiber-autosort", "fiber-xcorr-merge",
                                                          "fiber-place-collided", "fiber-pursue"]
              and chain_cm[-2][2] == "fc_cluster_final",
              f"the cluster-morpho profile finishes with three merges, each on the one before, and then "
              f"places the collided spikes, into fc_cluster_final ({chain_cm})")
        check(cm["FK_CLUSTER_COLLIDED"] == 1 and _yaml.safe_load(ic.profile_text("cluster")[2])["FK_CLUSTER_COLLIDED"] == 1,
              "both profiles set the collided spikes aside before the sort")
        check(cmp_[-1] == ("fiber-pursue", "fc_cluster_final", "fc_cluster_final_pursue")
              and "fc_cluster_final_pursue" not in [i_ for _, i_, _ in cmp_]
              and (cm["FK_PURSUE_CHUNK_MIN"], cm["FK_PURSUE_CHUNK_OVERLAP_MIN"], cm["FK_PURSUE_JOBS"])
              == (cm["FK_CLUSTER_CHUNK_MIN"], cm["FK_CLUSTER_CHUNK_OVERLAP_MIN"], cm["FK_CLUSTER_JOBS"])
              and "fiber-pursue" not in [st["stage"] for st in pl],
              "the cluster-morpho profile ends with fiber-pursue on fc_cluster_final, in the sort's chunks, and no step reads "
              "its added-rows stage (NEGATIVE CONTROL: the cluster profile has none)")
        check(cm["FK_CLUSTER_OVERLAP_RECORD"] == 1 and cm["FK_OVERLAP_REMOVE"] == 1 and str(cm["FK_OVERLAP_FROM"]) == "fc_cluster"
              and ("fiber-overlap-merge", "fc_cluster_lowmix", "fc_cluster_lowmix_overlap") in cmp_
              and cm["FK_OVERLAP_CHUNKS"] == "join" and ("fiber-morpho-localize", "fc_cluster_lowmix", None) not in cmp_,
              "the cluster-morpho profile: fiber-cluster records its overlaps, the overlap merge joins the chunks from them "
              "on fc_cluster_lowmix, no positions fitted before it, and deletes the record")
        ccl = _yaml.safe_load(ic.profile_text("cluster")[2])
        check(ccl["FK_CLUSTER_OVERLAP_RECORD"] == 0 and "fiber-overlap-merge" not in [st["stage"] for st in ccl["pipeline"]]
              and "FK_CLUSTER_CHUNK_MIN" not in ccl,
              "NEGATIVE CONTROL: the cluster profile records nothing, sorts the whole group and has no overlap merge")
        # cluster-gates: cluster-morpho's stages and knobs, its gates changed, without fiber-pursue for now
        cg = _yaml.safe_load(ic.profile_text("cluster-gates")[2])
        diff = {k: (cm.get(k), cg.get(k)) for k in sorted(set(cm) | set(cg)) if k != "pipeline" and cm.get(k) != cg.get(k)}
        # ... and fiber-sift and fiber-collide between fiber-place-collided and the final sort
        no_mark = [dict(st, out="fc_cluster_final") if st["stage"] == "fiber-place-collided" else st
                   for st in cg["pipeline"] if st["stage"] not in ("fiber-cells", "fiber-divide", "fiber-sift", "fiber-collide",
                                                                   "fiber-pursue", "fiber-partner-rows") and st.get("name") != "drift_final"]
        at = [st["stage"] for st in cg["pipeline"]].index("fiber-collide")
        check(cg["pipeline"][at] == {"stage": "fiber-collide", "name": "collide", "in": "fc_cluster_sifted", "out": "fc_cluster_final"}
              and cg["pipeline"][at - 1] == {"stage": "fiber-sift", "name": "sift", "in": "fc_cluster_divided", "out": "fc_cluster_sifted"}
              and cg["pipeline"][at - 2] == {"stage": "fiber-divide", "name": "divide", "in": "fc_cluster_cells", "out": "fc_cluster_divided"}
              and cg["pipeline"][at - 3] == {"stage": "fiber-cells", "name": "cells", "in": "fc_cluster_placed", "out": "fc_cluster_cells"}
              and cg["pipeline"][at - 4]["stage"] == "fiber-place-collided" and cg["pipeline"][at - 4]["out"] == "fc_cluster_placed"
              and not {"fiber-cells", "fiber-divide", "fiber-collide", "fiber-sift"} & {st["stage"] for st in cm["pipeline"]},
              "the cluster-gates profile builds the cells from the children right after the collided spikes are placed, takes the look-alikes in a parent apart, sifts the noisy ones, "
              "then marks the second spikes inside the units, into fc_cluster_final (NEGATIVE CONTROL: cluster-morpho has none of the four)")
        last = [(st["stage"], st.get("in")) for st in cg["pipeline"][at + 1:at + 4]]
        check(last == [("fiber-morpho-localize", "fc_cluster_final"), ("fiber-morpho-drift", "fc_cluster_final"), ("fiber-morpho-pack", "fc_cluster_final")]
              and cg["FK_MORPHO_CLEAN"] == 1 and cg["FK_CELLS_DRIFT"] in [st.get("in") for st in cg["pipeline"] if st["stage"] == "fiber-morpho-drift"],
              "it measures place and drift once more on the finished cells, by their clean children; fiber-cells reads the drift of the joined sort "
              f"({last})")
        grow = [(st["stage"], st.get("in"), st.get("out")) for st in cg["pipeline"][at + 4:]]
        check(no_mark == cm["pipeline"][:-1] and cm["pipeline"][-1]["stage"] == "fiber-pursue"
              and grow == [("fiber-pursue", "fc_cluster_final", "fc_cluster_pursued"), ("fiber-partner-rows", "fc_cluster_pursued", "fc_cluster_grown"),
                           ("fiber-cells", "fc_cluster_grown", "fc_cluster_grown_cells"), ("fiber-divide", "fc_cluster_grown_cells", "fc_cluster_grown_divided"),
                           ("fiber-sift", "fc_cluster_grown_divided", "fc_cluster_grown_sifted"), ("fiber-collide", "fc_cluster_grown_sifted", "fc_cluster_grown_final")]
              and len({st["name"] for st in cg["pipeline"]}) == len(cg["pipeline"])
              and "fiber-partner-rows" not in [st["stage"] for st in cm["pipeline"]]
              and cg["FK_PURSUE_CHUNK_MIN"] == cm["FK_PURSUE_CHUNK_MIN"],
              "the cluster-gates profile runs cluster-morpho's other steps, then makes rows of the spikes no row holds (fiber-pursue, "
              "fiber-partner-rows) and runs fiber-cells, fiber-divide, fiber-sift and fiber-collide once more on them, into fc_cluster_grown_final; fc_cluster_final stays the sort on the group's own rows; "
              f"every step has a name of its own (NEGATIVE CONTROL: cluster-morpho has no fiber-partner-rows) ({grow})")
        check(diff == {"FK_AUTOSORT_LEVELS": (0.1, 0), "FK_AUTOSORT_THR": (0.12, 0.04), "FK_CLUSTER_LEVELS": (0.1, 0),
                           "FK_OVERLAP_SPREAD": (1.25, 0), "FK_OVERLAP_SPREAD_RAW": (1.4, 0),
                           "FK_CLUSTER_BASELINE": (None, 0), "FK_AUTOSORT_BASELINE": (None, 0), "FK_OVERLAP_BASELINE": (None, 0),
                           "FK_CLUSTER_BAND_WIDTH": (2.0, 1.1), "FK_AUTOSORT_RESIDUAL": (0.4, 0.3),
                           "FK_CLUSTER_JOIN_BAND": (None, 1.1), "FK_OVERLAP_JOIN_BAND": (None, 1.1), "FK_OVERLAP_BURSTS": (None, 0.35),
                           "FK_CELLS_DRIFT": (None, "fc_cluster_lowmix_overlap"), "FK_CELLS_AGREE": (None, 1.6), "FK_CELLS_JOIN": (None, 1.8), "FK_CELLS_PLACE": (None, 1.2),
                           "FK_CLUSTER_BAND_GROW": (None, 0), "FK_CLUSTER_JOIN_GROW": (None, 0.15), "FK_OVERLAP_JOIN_GROW": (None, 0.15),
                           "FK_CELLS_GROW": (None, 0.15), "FK_SIFT_JOIN_GROW": (None, 0.15), "FK_CELLS_COBURST": (None, 0.5),
                           "FK_DIVIDE_DRIFT": (None, "fc_cluster_lowmix_overlap"), "FK_DIVIDE_SPKC": (None, "fc_cluster_placed"),
                           "FK_DIVIDE_DIP": (None, 0.3), "FK_DIVIDE_MIGRATE": (None, 1),
                           "FK_DIVIDE_STRETCH_MIN": (None, 90), "FK_DIVIDE_CARRY_ON": (None, 0.65),
                           "FK_SIFT_CHILD_SPLIT": (None, 1.2), "FK_MORPHO_CLEAN": (None, 1),
                           "FK_PARTNER_ROWS_SIGNAL": (None, ""), "FK_PARTNER_ROWS_GAP": (None, 8), "FK_PARTNER_ROWS_NULL_Q": (None, 0.99),
                           "FK_PARTNER_ROWS_MIN_DEPTH": (None, 3.0), "FK_PARTNER_ROWS_MIN_CORR": (None, 0.6),
                           "FK_PARTNER_ROWS_DROP_EMPTY": (None, 1),
                           "FK_SIFT_SURE": (None, 0.95), "FK_SIFT_RIVALS": (None, 3),
                           "FK_SIFT_JOIN_CHILDREN": (None, 0.9), "FK_SIFT_STRETCH_MIN": (None, 90),
                           "FK_COLLIDE_MIN_UNIT": (None, 200), "FK_COLLIDE_MAX_CHILDREN": (None, 5),
                           "FK_COLLIDE_MIN_SCORE": (None, 0.4), "FK_COLLIDE_MISLABELED": (None, 0.4)},
              f"the cluster-gates profile is cluster-morpho's knobs with its gates changed: no cut at a valley between two "
              f"sizes (fiber-cluster, fiber-autosort), no interquartile limit in fiber-overlap-merge, fiber-autosort's "
              f"threshold 0.04; no baseline in the three stages that align spikes, the band width and the residual limit "
              f"in that noise; joins within 1.1 of a cell's band, which grows with the amplitude, its burst spikes given back by their timing ({diff})")
        check(0 < cg["FK_AUTOSORT_RESIDUAL"] < cm["FK_AUTOSORT_RESIDUAL"] and 0.5 < cg["FK_CLUSTER_BAND_WIDTH"] < cm["FK_CLUSTER_BAND_WIDTH"]
              and cg["FK_OVERLAP_JOIN_COS"] == 0.97
              and cg["FK_CLUSTER_BASELINE"] == cg["FK_AUTOSORT_BASELINE"] == cg["FK_OVERLAP_BASELINE"] == 0
              and not any(k.endswith("_BASELINE") for k in cm)
              and cm["FK_CLUSTER_LEVELS"] == 0.1 and cm["FK_OVERLAP_SPREAD"] == 1.25 and cm["FK_AUTOSORT_THR"] == 0.12,
              "the cluster-gates profile keeps the tight first clusters, the residual limit of fiber-autosort and the join's "
              "cosine, and aligns without a baseline in all three stages (NEGATIVE CONTROL: cluster-morpho sets no baseline "
              "knob, so it keeps the 3 samples, its levels, its spread limit and its threshold)")
        # --prefix: every setting of a profile that names a stage of its plan follows it (one that did not stopped a run at step 5)
        from fiber_kit import plan_steps as _ps
        lost = {}
        for prof in ic.PROFILES:
            y = _yaml.safe_load(ic.profile_text(prof)[2])
            made = {st.get("out") for st in y.get("pipeline") or []} - {None}
            left = [k for k, v in y.items() if isinstance(v, str) and v in made and k not in _ps.TAG_KNOBS]
            if left:
                lost[prof] = left
        check(not lost, f"every setting of a shipped profile that names a stage of its own plan is one --prefix moves ({lost})")
        for prof in ("cluster-gates", "cluster-morpho"):
            r = fk("run", "6", "--profile", prof, "--prefix", "r2_", "--dry-run", cwd=tmp)
            check(r.returncode == 0 and "FK_OVERLAP_FROM=r2_fc_cluster\n" in r.stderr
                  and "FK_AUTOSORT_DRIFT=r2_fc_cluster_lowmix_overlap\n" in r.stderr
                  and ("FK_CELLS_DRIFT=r2_fc_cluster_lowmix_overlap\n" in r.stderr) == (prof == "cluster-gates"),
                  f"fk run --profile {prof} --prefix: the overlap record and the drift table are this run's own ({r.stderr[-300:]})")
        r = fk("run", "6", "--profile", "cluster-gates", "--dry-run", cwd=tmp)
        check("FK_OVERLAP_FROM=" not in r.stderr, "NEGATIVE CONTROL: without --prefix no setting is moved")
        r = fk("run", "6", "--profile", "cluster-gates", "--dry-run", cwd=tmp)
        pos = [r.stdout.find(x) for x in order[:-1]]
        check(order[-1] == "fiber-pursue" and r.returncode == 0 and all(p >= 0 for p in pos) and pos == sorted(pos)
              and r.stdout.count("fiber-morpho-localize") >= 2 and "fiber-pursue" in o
              and r.stdout.find("fiber-place-collided") < r.stdout.find("fiber-cells") < r.stdout.find("fiber-divide") < r.stdout.find("fiber-sift") < r.stdout.find("fiber-collide") < r.stdout.find("fiber-morpho-pack")
              < r.stdout.find("+ fiber-pursue") < r.stdout.find("+ fiber-partner-rows") < r.stdout.rfind("+ fiber-cells") < r.stdout.rfind("+ fiber-collide")
              and "--out-tag fc_cluster_grown_final" in r.stdout[r.stdout.rfind("+ fiber-collide"):],
              "fk run --profile cluster-gates: the steps of cluster-morpho, in its order, with fiber-cells, fiber-divide, fiber-sift and fiber-collide, then fiber-pursue, "
              "fiber-partner-rows and the four once more, the last writing fc_cluster_grown_final")
        head = ic.profile_text("cluster-gates")[2].splitlines()[1]
        check(ic.describe(ic.profile_text("cluster-gates")[2]).startswith("the `cluster-morpho` stages")
              and head != ic.profile_text("cluster-morpho")[2].splitlines()[1],
              "fk list profiles describes cluster-gates by its own header line (NEGATIVE CONTROL: not cluster-morpho's)")
        extra = [(st["stage"], st.get("in")) for st in pl if "out" not in st]
        check(extra == [("fiber-morpho-localize", "fc_cluster"), ("fiber-morpho-pack", "fc_cluster")]
              and [st["stage"] for st in pl].index("fiber-morpho-localize") == 1,
              f"the cluster profile runs the morphology steps on fc_cluster right after the sort, writing no .clu stage ({extra})")
        check(re.search(r"^FK_MORPHO_MISSING:\s+skip\b", ic.profile_text("cluster")[2], re.M)
              and re.search(r"^FK_MORPHO_MISSING:\s+error\b", ic.profile_text("morpho")[2], re.M),
              "the cluster profile skips them without a morphology package (NEGATIVE CONTROL: the morpho profile stops)")
        cy = ic.profile_text("cluster")[2]
        check(re.search(r"^FK_CLUSTER_REASSIGN:\s+cnn\b", cy, re.M) and re.search(r"^FK_CLUSTER_CLEAN:\s+1\b", cy, re.M)
              and re.search(r"^FK_CLUSTER_REASSIGN:\s+none\b", ic.profile_text("exp")[2], re.M),
              "the cluster profile turns the CNN reassignment and the clean-up on (NEGATIVE CONTROL: exp keeps reassign none)")
        check(re.search(r"^FK_CLUSTER_HYBRID:\s+1\b", cy, re.M) and re.search(r"^FK_CLUSTER_REALIGN:\s+postop\b", cy, re.M)
              and re.search(r"^FK_CLUSTER_HYBRID_SPACE:\s+standard\b", cy, re.M),
              "the cluster profile: the post-operation realign, the mixture on the standard features")
        # --FK_NAME value / --FK_NAME=value are exported to the run (they win over the config)
        r = fk("run", "6", "--profile", "klusters-manifold", "--FK_MANIFOLD_WINDOW_MIN", "30", "--FK_MANIFOLD_JOBS=1", "--dry-run", cwd=tmp)
        check(r.returncode == 0 and "FK_MANIFOLD_WINDOW_MIN=30 FK_MANIFOLD_JOBS=1" in r.stderr and "fiber-manifold" in r.stdout,
              "fk run --FK_NAME value and --FK_NAME=value are exported to the run (and said so)")
        r = subprocess.run([sys.executable, "-c", "from fiber_kit.fiber_manifold import main; main(['--help'])"],
                           env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), FK_CONFIG=os.devnull, FK_MANIFOLD_WINDOW_MIN="30"),
                           capture_output=True, text=True)
        check(r.returncode == 0 and "[FK_MANIFOLD_WINDOW_MIN; default 30" in r.stdout, "the stage takes an exported FK_ knob as its default")
        r = fk("list", "--FK_MANIFOLD_JOBS=1", cwd=tmp)
        check(r.returncode == 2 and "fk run" in r.stderr, "--FK_* is refused outside fk run")
        # completion
        for shell in ("bash", "zsh"):
            r = fk("completion", shell, cwd=tmp)
            ok = r.returncode == 0 and ("-F _fk_complete fk " in r.stdout if shell == "bash" else "compdef _fk_main fk " in r.stdout)
            if shell == "bash" and shutil.which("bash"):
                ok = ok and subprocess.run(["bash", "-n"], input=r.stdout, capture_output=True, text=True).returncode == 0
            check(ok, f"fk completion {shell} is a complete script" + (" (bash -n ok)" if shell == "bash" else ""))
        if shutil.which("bash"):
            script = fk("completion", "bash", "--fk-only", cwd=tmp).stdout   # the script makes no calls to fk
            sp = os.path.join(tmp, "fk-completion.bash")
            with open(sp, "w") as fh:
                fh.write(script)
            drive = f"source {sp}\n" + '''
t() { COMP_WORDS=("$@"); COMP_CWORD=$(( ${#COMP_WORDS[@]} - 1 )); COMP_LINE="$*"; COMP_POINT=${#COMP_LINE}
      COMPREPLY=(); _fk_complete; echo "${COMPREPLY[*]}"; }
t fk ""; t fk set ""; t fk set config --profile ""; t fk run 6 --from ""; t fk list ""
'''
            env = {k: v for k, v in os.environ.items() if k != "FK_CONFIG"}
            r = subprocess.run(["bash", "-c", drive], cwd=tmp, env=env, capture_output=True, text=True)
            lines = r.stdout.splitlines()
            check(len(lines) == 5 and lines[0].split()[:6] == ["list", "run", "set", "completion", "install", "subsession"], f"completes the subcommands ({lines[:1]})")
            check(len(lines) == 5 and lines[1] == "config", "completes `fk set` -> config")
            check(len(lines) == 5 and lines[2].split()[:3] == ["base", "exp", "best"], f"completes --profile with the profiles ({lines[2:3]})")
            check(len(lines) == 5 and "psame-mine" in lines[3].split() and "unmix" in lines[3].split(),
                  "completes --from with the plan's step names")
            check(len(lines) == 5 and lines[4].split()[:6] == ["steps", "profiles", "config", "stages", "knobs", "groups"] and "session" in lines[4].split(),
                  "completes `fk list` with its nouns + steps")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"test_profiles: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
