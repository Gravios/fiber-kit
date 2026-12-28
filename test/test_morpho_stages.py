"""The pipeline stages fiber-morpho-localize / fiber-morpho-pack and the morpho profile (0.126.0).

  * the stages are called as every stage is (<session> <group> --in <tag>) and write files named by
    the session convention: <base>.fk-cpos.<method>.<g>.<tag>, <base>.morpho-audit…tsv,
    <base>.morpho-table.<g>.npz, <base>.morpho-pack…tsv / .npz, <base>.morpho-cells…tsv,
    <base>.morpho-src.<g>.pyr.npz;
  * the positions are those of the explicit `fiber-morpho localize` with the same settings;
  * the table is kept from one run to the next and built again when the grid changed -- said with
    the reason (negative control: an unchanged grid does not rebuild);
  * knobs: an FK_MORPHO_* in $FK_CONFIG is used, the environment wins over it, a flag over both;
  * the package contract holds through the stage: the interneuron package as FK_MORPHO_PYR is
    refused before anything is simulated; FK_MORPHO_CONTRACT_MODE: off runs it (negative control);
  * fiber-morpho-pack without the localize output is refused with what to run;
  * the `morpho` profile is shipped, lists both stages on one `in:` tag, and `fk run --profile
    morpho --dry-run` plans them in order with no PCA-tree step and no other stage;
  * a cleaned recording (0.127.0): --lineage e / FK_MORPHO_LINEAGE: e runs on <session>-e, whose fits
    take that base while the table and the simulated cells stay the root session's.
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
from fiber_kit import init_config as ic, fiber_morpho_localize as fml, morpho_localize as mlz      # noqa: E402
from fiber_kit import neuro_io as nio_      # noqa: E402

fails = 0
SH = np.array([[-20.7, 162], [16.6, 142], [-16.6, 122], [12.7, 102], [-12.7, 82], [8.6, 62], [-8.6, 42], [0, 22]], float)
COLS = ["neuron_name", "archive", "species", "brain_region", "cell_type", "note", "axon_um", "dend_um", "n_sections", "n_points", "sha1", "url"]
YAML = """parameters: {version: "1.1"}
acquisitionSystem: {nChannels: 8, samplingRate: 30000, nBits: 16}
spikeDetection:
  channelGroups:
    - {channels: [0,1,2,3,4,5,6,7], nSamples: 32, peakSampleIndex: 14, nFeatures: 3}
probes:
  - {probeFile: one.probe, channelOffset: 0}
programs:
  - name: ndm_hipass
    parameters:
      - {name: highPassHz, value: 800, status: Optional}
"""


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def swc(path, k_scale=1.0):
    rows = [(1, 1, 0, 0, 0, 7.0, -1)]
    k = 2; parent = 1
    for i in range(30):
        rows.append((k, 4, 0, 10.0 * (i + 1), 0, (1.6 - 0.035 * i) * k_scale, parent)); parent = k; k += 1
    parent = 1
    for i in range(8):
        rows.append((k, 2, 0, -10.0 * (i + 1), 0, 0.4, parent)); parent = k; k += 1
    with open(path, "w") as fh:
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")


def package(d, cells):
    os.makedirs(d)
    with open(os.path.join(d, "morphologies.tsv"), "w") as fh:
        fh.write("\t".join(COLS) + "\n")
        for i, (nm, ct) in enumerate(cells):
            swc(os.path.join(d, nm + ".CNG.swc"), 1.0 + 0.05 * i)
            fh.write("\t".join([nm, "T", "rat", "hippocampus,CA1", ct, "", "80", "300", "3", "39", "0", "-"]) + "\n")


def body(path):
    with open(path) as fh:
        return [x for x in fh.read().splitlines() if not x.startswith("#")]


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        ses = os.path.join(tmp, "ses"); os.makedirs(ses)
        package(os.path.join(ses, "morph_pyr_est"), [(f"p{i}", "principal cell,pyramidal") for i in range(3)])
        package(os.path.join(ses, "morph"), [(f"i{i}", "interneuron,basket,Parvalbumin (PV)-positive") for i in range(3)])
        with open(os.path.join(ses, "one.probe"), "w") as fh:
            fh.write("probeFile:\n  sites:\n    count_per_shank: 8\n    geometry:\n" + "".join(f"    - [{x}, {y}]\n" for x, y in SH))
        with open(os.path.join(ses, "r.yaml"), "w") as fh:
            fh.write(YAML)
        mir = SH.copy(); mir[:, 1] = SH[:, 1].min() + SH[:, 1].max() - SH[:, 1]
        cell = os.path.join(ses, "morph_pyr_est", "p0.CNG.swc")
        t = mlz.build_table([cell], mir, kinds={cell: "pyramidal"}, rotations=(0.0,), depths=np.arange(20, 121, 20.0), laterals=np.arange(10, 71, 20.0))
        pick = rng.choice(len(t), 4, replace=False); wave = -np.hanning(33)[:32]
        clu = np.repeat(np.arange(2, 6), 150).astype(np.int32)
        spk = np.clip(np.stack([np.outer(wave, t.profiles[pick[c - 2]]) * 60 * t.amp[pick[c - 2]] + rng.normal(0, 3, (32, 8)) for c in clu]), -32000, 32000).astype(np.int16)
        spk.tofile(os.path.join(ses, "r.spk.standard.1"))
        np.sort(rng.integers(100, 10_000_000, len(clu))).astype(np.int64).tofile(os.path.join(ses, "r.res.1"))
        np.r_[np.int32(4), clu].astype(np.int32).tofile(os.path.join(ses, "r.clu.stderiv.1.sorted"))
        cfg = os.path.join(tmp, "cfg.yaml")
        grid = {"FK_MORPHO_STEP": 20, "FK_MORPHO_DEPTH_MIN": 20, "FK_MORPHO_DEPTH_MAX": 120, "FK_MORPHO_LAT_MIN": 10, "FK_MORPHO_LAT_MAX": 70,
                "FK_MORPHO_X_MIN": 0, "FK_MORPHO_X_MAX": 0, "FK_MORPHO_ROTATIONS": "0", "FK_MORPHO_MIN_SPIKES": 100, "FK_MORPHO_JOBS": 1,
                "FK_MORPHO_PYR_CONTRACT": "ca1-pyramidal", "FK_MORPHO_AMP_FIT": 0}

        def write_cfg(extra=None):
            with open(cfg, "w") as fh:
                for k, v in dict(grid, **(extra or {})).items():
                    fh.write(f'{k}: "{v}"\n' if isinstance(v, str) else f"{k}: {v}\n")
        write_cfg()
        env = dict(os.environ, PYTHONPATH=SRC, FK_CONFIG=cfg)
        for k in [k for k in env if k.startswith("FK_MORPHO") or k == "FIBER_PROBE_FLIP_Y"]:
            env.pop(k)

        def stage(mod, extra=(), env=env):
            return subprocess.run([sys.executable, "-m", "fiber_kit." + mod, "r", "1", "--in", "sorted"] + list(extra), cwd=ses, env=env, capture_output=True, text=True)
        # the contract of this tiny package: 3 cells, so the stage must be told (flag > config)
        r1 = stage("fiber_morpho_localize")
        check(r1.returncode != 0 and "does not meet the contract ca1-pyramidal" in (r1.stderr + r1.stdout) and "3 usable cells, the contract asks for 20" in (r1.stderr + r1.stdout),
              "the stage holds the package to its contract (3 cells where 20 are asked: refused)")
        write_cfg({"FK_MORPHO_CONTRACT_MODE": "warn"})
        r2 = stage("fiber_morpho_localize")
        nm = fml.names(os.path.join(ses, "r"), 1, "stderiv", "sorted")
        check(r2.returncode == 0 and all(os.path.exists(nm[k]) for k in ("cpos", "audit", "table")), "under FK_MORPHO_CONTRACT_MODE: warn it runs and writes its three files" + ("" if r2.returncode == 0 else ": " + r2.stderr[-400:]))
        check([os.path.basename(nm[k]) for k in ("cpos", "audit", "table", "pack", "cells", "waves", "cache")] ==
              ["r.fk-cpos.stderiv.1.sorted", "r.morpho-audit.stderiv.1.sorted.tsv", "r.morpho-table.1.npz", "r.morpho-pack.stderiv.1.sorted.tsv",
               "r.morpho-cells.stderiv.1.sorted.tsv", "r.morpho-pack.stderiv.1.sorted.npz", "r.morpho-src.1"],
              "the files are named <base>.<type>.<method>.<group>.<tag>; the table and the simulated cells carry no method and no tag")
        sp = lambda t: nio_.session_path(os.path.join(ses, "r"), "clu", 1, variant="stderiv", tag=t)  # noqa: E731
        check(r2.returncode == 0 and os.path.exists(sp("morpho")) and os.path.exists(sp("morpho-sorted"))
              and "intersection:" in r2.stdout, "FK_MORPHO_CLU: the sort by place r.clu.stderiv.1.morpho and its intersection .morpho-sorted")
        if r2.returncode == 0:
            ex = subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "localize", "--base", "r", "--group", "1", "--variant", "stderiv", "--tag", "sorted",
                                 "--apical", "tip", "--morphologies", "morph_pyr_est", "--contract", "ca1-pyramidal", "--contract-mode", "warn", "--kind", "pyramidal",
                                 "--step", "20", "--depth-min", "20", "--depth-max", "120", "--lat-min", "10", "--lat-max", "70", "--rotations", "0", "--min-spikes", "100",
                                 "--table", os.path.join(tmp, "x.npz"), "--out", os.path.join(tmp, "x.tsv")], cwd=ses, env=env, capture_output=True, text=True)
            check(ex.returncode == 0 and body(nm["cpos"]) == body(os.path.join(tmp, "x.tsv")) and len(body(nm["cpos"])) == 5, "the stage's positions are those of fiber-morpho localize with the same settings")
            check("apical dendrites point towards the probe tip" in r2.stdout and "session: r.yaml" in r2.stdout, "orientation from FK_MORPHO_APICAL (tip), the group from the session file")
            m0 = os.path.getmtime(nm["table"])
            r3 = stage("fiber_morpho_localize")
            check(r3.returncode == 0 and "built again" not in r3.stdout and os.path.getmtime(nm["table"]) == m0, "a second run keeps the table (negative control)")
            r4 = stage("fiber_morpho_localize", ["--lat-max", "50"])
            check(r4.returncode == 0 and "is built again: lateral 10:70:4 -> 10:50:3" in r4.stdout and os.path.getmtime(nm["table"]) != m0, "another grid: the table is built again, with the reason")
            r5 = stage("fiber_morpho_localize", env=dict(env, FK_MORPHO_LAT_MAX="30"))
            check("lateral 10:50:3 -> 10:30:2" in r5.stdout, "an FK_MORPHO_* in the environment wins over $FK_CONFIG")
            r6 = stage("fiber_morpho_localize", ["--lat-max", "70"], env=dict(env, FK_MORPHO_LAT_MAX="30"))
            check("lateral 10:30:2 -> 10:70:4" in r6.stdout, "and a flag wins over the environment")
        check("[fiber-morpho-localize] realign:" in r2.stdout,
              "FK_MORPHO_CLU_REALIGN: the stage says which joined clusters of .morpho it realigns (or that none joined)")
        r10 = stage("fiber_morpho_localize", ["--clu-realign", "0", "--out", "norealign"])
        check(r10.returncode == 0 and "[fiber-morpho-localize] realign:" not in r10.stdout, "--clu-realign 0: no realign (negative control)" + ("" if r10.returncode == 0 else ": " + r10.stderr[-300:]))
        r9 = stage("fiber_morpho_localize", ["--clu", "0", "--out", "noclu"])
        check(r9.returncode == 0 and os.path.exists(fml.names(os.path.join(ses, "r"), 1, "stderiv", "noclu")["cpos"])
              and not os.path.exists(nio_.session_path(os.path.join(ses, "r"), "clu", 1, variant="stderiv", tag="morpho-noclu")),
              "--clu 0: the positions, and no sort by place (negative control)")
        # --clean: a cluster measured by its clean children: cluster 2 with 60 spikes of cluster 3's cell as a child
        mixed = clu.copy()
        far = np.flatnonzero(clu == 3)[:60]
        mixed[far] = 2
        kids = np.where(np.isin(np.arange(len(clu)), far), 9, clu)
        for ext, v in (("clu", np.r_[4, mixed]), ("clc", np.r_[5, kids]), ("clp", np.r_[9, 0, 2, 3, 4, 5, 0, 0, 0, 2])):
            v.astype(np.int32).tofile(os.path.join(ses, f"r.{ext}.stderiv.1.mixed"))
        rows = {}
        for c in ("0", "1"):
            rc = stage("fiber_morpho_localize", ["--in", "mixed", "--clean", c, "--clu", "0", "--atoms", "0", "--out", "clean" + c])
            check(rc.returncode == 0 and ("clean children only:" in rc.stdout) == (c == "1"), f"--clean {c} runs" + ("" if rc.returncode == 0 else ": " + rc.stderr[-400:]))
            rows[c] = body(fml.names(os.path.join(ses, "r"), 1, "stderiv", "clean" + c)["cpos"])
        whole = {x.split("\t")[0]: x for x in body(nm["cpos"])}
        got = {c: next((x for x in rows[c] if x.split("\t")[0] == "2"), "") for c in rows}
        check(got["1"] == whole["2"], "--clean 1: a cluster with another cell's child is placed as without that child")
        check(got["0"] and got["0"] != whole["2"], "NEGATIVE CONTROL: --clean 0: that child moves or worsens the fit")
        # FK_MORPHO_MISSING: skip writes nothing and succeeds without the package; error stops
        s1 = stage("fiber_morpho_localize", ["--pyr", "no_such_package", "--missing", "skip", "--out-tag", "skipped"])
        s2 = stage("fiber_morpho_localize", ["--pyr", "no_such_package", "--missing", "error", "--out-tag", "ran"])
        s3 = stage("fiber_morpho_pack", ["--missing", "skip", "--cpos-tag", "no_such_stage"])
        check(s1.returncode == 0 and "skipped (FK_MORPHO_MISSING: skip)" in s1.stdout
              and not os.path.exists(fml.names(os.path.join(ses, "r"), 1, "stderiv", "skipped")["cpos"])
              and "(FK_MORPHO_MISSING: skip)" not in s2.stdout and s3.returncode == 0 and "skipped" in s3.stdout,
              "FK_MORPHO_MISSING: skip -> no package (or no positions for pack): nothing written, success; "
              "error -> the stage is not skipped (negative control)")
        # the wrong package
        r7 = stage("fiber_morpho_localize", ["--pyr", "morph", "--contract-mode", "strict", "--rebuild"])
        check(r7.returncode != 0 and "3 of 3 listed cells are not pyramidal cells" in (r7.stderr + r7.stdout) and "building" not in r7.stdout,
              "the interneuron package as the pyramidal one is refused before anything is simulated")
        r8 = stage("fiber_morpho_localize", ["--pyr", "morph", "--contract-mode", "off", "--out", "wrong"])
        check(r8.returncode == 0 and os.path.exists(fml.names(os.path.join(ses, "r"), 1, "stderiv", "wrong")["cpos"]),
              "with the contract off the same package runs, as pyramidal cells (negative control: what the contract prevents); --out names the files")
        # pack
        os.rename(nm["cpos"], nm["cpos"] + ".away")
        p0 = stage("fiber_morpho_pack")
        check(p0.returncode != 0 and "run fiber-morpho-localize on .sorted first" in (p0.stderr + p0.stdout), "fiber-morpho-pack without the localize output is refused, with what to run")
        os.rename(nm["cpos"] + ".away", nm["cpos"])
        write_cfg({"FK_MORPHO_CONTRACT_MODE": "warn", "FK_MORPHO_INTER": "morph", "FK_MORPHO_PACK_RADIUS": 50, "FK_MORPHO_PACK_SEEDS": 1})
        stage("fiber_morpho_localize", ["--rebuild"])
        p1 = stage("fiber_morpho_pack")
        check(p1.returncode == 0 and all(os.path.exists(nm[k]) for k in ("pack", "cells", "waves")) and os.path.exists(nm["cache"] + ".pyr.npz") and os.path.exists(nm["cache"] + ".inter.npz"),
              "fiber-morpho-pack runs seeded on the stage's fk-cpos and writes its files by the convention" + ("" if p1.returncode == 0 else ": " + p1.stderr[-400:]))
        if p1.returncode == 0:
            check("[ca1-interneurons]: 3 of 3" in p1.stdout and "high-pass 800 Hz (session file)" in p1.stdout and "seeded: 4 sorted units, 4 of them placed" in p1.stdout,
                  "both packages are checked, the filter is the session's, the four units are placed")
            check(body(nm["pack"])[0].split("\t")[:3] == ["sds", "sorted", "packed"], "the pack table is the seeded census")

        # ── a cleaned recording: the signal base <session>-<lineage> ──
        from fiber_kit import neuro_io as nio
        rb = os.path.join(ses, "r")
        check(nio.with_lineage(rb, "e") == rb + "-e" and nio.with_lineage(rb, "es1") == rb + "-es1" and nio.with_lineage(rb, "") == rb and nio.with_lineage(rb, "-e") == rb + "-e",
              "with_lineage: <session> + e -> <session>-e, + es1 -> <session>-es1; empty leaves it")
        check(nio.with_lineage(rb + "-e", "e") == rb + "-e", "a base that already is that signal base is not given the codes twice")
        for bad, why in (((rb + "-e", "es1"), "another lineage on a signal base"), ((rb, "x"), "a code that is none"), ((rb, "s0"), "round 0")):
            try:
                nio.with_lineage(*bad); ok = False
            except ValueError:
                ok = True
            check(ok, f"with_lineage refuses {why} (negative control)")
        for f in ("spk.standard.1", "res.1", "clu.stderiv.1.sorted"):
            os.symlink(os.path.join(ses, "r." + f), os.path.join(ses, "r-e." + f))
        ne = fml.names(rb + "-e", 1, "stderiv", "sorted")
        check(os.path.basename(ne["cpos"]) == "r-e.fk-cpos.stderiv.1.sorted" and ne["table"] == nm["table"] and ne["cache"] == nm["cache"],
              "a signal base's fits take its base; the table and the simulated cells are the root session's")
        m1 = os.path.getmtime(nm["table"])
        l1 = stage("fiber_morpho_localize", ["--lineage", "e"])
        check(l1.returncode == 0 and "signal base r-e (lineage -e)" in l1.stdout and os.path.exists(ne["cpos"]) and os.path.getmtime(nm["table"]) == m1 and "built again" not in l1.stdout,
              "--lineage e: the sort of r-e is fitted, on the root session's table as it is" + ("" if l1.returncode == 0 else ": " + l1.stderr[-300:]))
        check(l1.returncode == 0 and body(ne["cpos"]) == body(nm["cpos"]), "the same spikes under the two bases give the same positions")
        os.remove(ne["cpos"])
        l2 = stage("fiber_morpho_localize", env=dict(env, FK_MORPHO_LINEAGE="e"))
        check(l2.returncode == 0 and os.path.exists(ne["cpos"]), "FK_MORPHO_LINEAGE: e does the same")
        l3 = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_morpho_pack", "r-e", "1", "--in", "sorted"], cwd=ses, env=env, capture_output=True, text=True)
        check(l3.returncode == 0 and os.path.exists(ne["pack"]) and "read from" in l3.stdout, "the signal base given as the session works too, and reuses the root's simulated cells")
        l4 = stage("fiber_morpho_localize", ["--lineage", "es1"])
        check(l4.returncode != 0 and "no .clu" in (l4.stderr + l4.stdout), "a lineage without a sort stops at the missing .clu of that base (negative control)")
        l5 = stage("fiber_morpho_localize", ["--lineage", "q"])
        check(l5.returncode != 0 and "not a sequence of cleaning codes" in (l5.stderr + l5.stdout), "codes that are no lineage are refused")

        # the profile
        name, fn, txt = ic.profile_text("morpho")
        import yaml
        doc = yaml.safe_load(txt)
        pl = doc["pipeline"]
        check(fn == "fiber-kit-morpho.yaml" and [s["stage"] for s in pl] == ["fiber-morpho-localize", "fiber-morpho-pack"] and pl[0]["in"] == pl[1]["in"],
              "the morpho profile is shipped: localize then pack, on one in: tag")
        allk = set(fml.COMMON) | set(fml.KNOBS) | set(__import__("fiber_kit.fiber_morpho_pack", fromlist=["KNOBS"]).KNOBS)
        check(allk <= set(doc) and all(k in allk or not k.startswith("FK_MORPHO") for k in doc), "it lists every FK_MORPHO_* knob the two stages read, and no other")
        check(doc["FK_MORPHO_PYR_CONTRACT"] == "ca1-pyramidal" and doc["FK_MORPHO_CONTRACT_MODE"] == "strict" and doc["FK_MORPHO_INTER"] == "morph", "contracts strict, both packages named")
        with open(os.path.join(SRC, "fiber_kit", "fiber-kit-exp.yaml")) as fh:
            exp = yaml.safe_load(fh)
        check(all(exp[k] == (fml.COMMON | fml.KNOBS | __import__("fiber_kit.fiber_morpho_pack", fromlist=["KNOBS"]).KNOBS)[k][2] for k in allk),
              "fiber-kit-exp.yaml documents each knob at the stage's built-in default")
        fk = subprocess.run([sys.executable, "-c", "from fiber_kit.plan_steps import main; import sys; sys.exit(main(sys.argv[1:]))", "run", "1", "--profile", "morpho", "--dry-run"],
                            cwd=tmp, env=dict(os.environ, PYTHONPATH=SRC), capture_output=True, text=True)
        o = fk.stdout
        check(fk.returncode == 0 and "fiber-morpho-localize" in o and "fiber-morpho-pack" in o and o.index("fiber-morpho-localize") < o.index("fiber-morpho-pack")
              and "--clu-stage fc_cluster_lowmix" in o and "fiber-pcatree" not in o and not re.search(r"fiber-(session|cluster|lowmix) ", o),
              "fk run --profile morpho --dry-run: the two stages in order on the profile's tag, no PCA tree, no other stage" + ("" if fk.returncode == 0 else ": " + fk.stderr[-300:]))

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
