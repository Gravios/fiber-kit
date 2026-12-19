"""fiber-autoclean: the curator's clean-up of messy children -- artifacts out, then one core cut and
one residual-outlier strip on every child with a red quality value.

Synthetic group (the units of test_clean.py, 52 x 8 windows), clusters with a child layer:
  cluster 5   child 2 = unit A (1500 spikes) with 500 spikes of another, wider unit mixed in: MESSY
              child 3 = unit A alone (300 spikes): clean
  cluster 6   child 4 = another unit (900): clean
  cluster 7   child 5 = one unit at two sizes (160 spikes, under --cc-min): never core-cut
  cluster 1   the noise (80), cluster 0 the artifacts (60), a reserved chunk cluster (70)
  40 spikes spread over the clusters have one channel blanked to zero.
The synthetic mixture reads 0.2-0.3 on the quality value (real messy children read 0.8 and more), so
the runs here set --q-dirty 0.15; the clean children read about -0.1.

Checked:
  * the blanked spikes go to cluster 0 whatever cluster they were in, as ONE new child of cluster 0;
    no other spike changes cluster;  NEGATIVE CONTROL  --zero-run 0: the .clu is the input's;
  * a channel near zero (--zero-eps) is an artifact too;  NEGATIVE CONTROL  --zero-eps 0;
  * --flat-k: a spike with no signal goes to cluster 0 too;  NEGATIVE CONTROL  off by default;
  * the messy child is cleaned: most of the intruder leaves it, most of the unit stays, its quality
    value falls below the threshold; the pieces are new children of cluster 5;
  * NEGATIVE CONTROL  the clean children (3, 4) are not touched; nor are the noise, cluster 0's own
    spikes and the reserved cluster;
  * the hierarchy nests (every child in one cluster, the .clp says which) and the report has a row
    per unit examined;
  * --q-dirty 0 cleans every child of at least --min-n spikes;  --core-cuts 0 --strips 0 cleans none;
  * --pieces clusters: no hierarchy; the pieces are new clusters listed as doubtful (kind cut);
  * a stage without a hierarchy: each cluster is its own child and the pieces hang under it;
  * --kk-out 1: the taken-out spikes of the mixed child are sorted further (deterministic for a seed);
  * through scripts/fiber-pipeline the plan step writes the stage it names.
"""
import csv
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from fiber_kit import fiber_autoclean as fac      # noqa: E402
from fiber_kit import fiber_chunks as fch          # noqa: E402
from fiber_kit import fiber_corecut as fcc         # noqa: E402
from fiber_kit import fiber_doubtful as fdb        # noqa: E402
from fiber_kit import neuro_io as nio              # noqa: E402
import test_clean as TC                            # noqa: E402

SR, NS, NC = TC.SR, TC.NS, TC.NC
QD = "0.15"                                             # the messy threshold of these runs (see the header)
YAML = ("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
        "spikeDetection:\n  channelGroups:\n"
        "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 52\n      peakSampleIndex: 26\n      nFeatures: 3\n")


def build(td, hierarchy=True):
    rng = np.random.default_rng(0)
    TA = TC.template(60, 420)
    TB = TC.template(100, 700, 1.6)                     # another, wider unit two contacts away
    TQ = TC.template(60, 420, width=0.5)
    resv = int(fch.RESERVED_LO)
    two = np.concatenate([TC.spikes(rng, TQ, 80, amp_sd=0.0), TC.spikes(rng, 0.45 * TQ, 80, amp_sd=0.0)])
    #        waveforms                                  cluster child intruder
    parts = [(TC.spikes(rng, TA, 1500), 5, 2, 0), (TC.spikes(rng, TB, 500), 5, 2, 1),
             (TC.spikes(rng, TA, 300), 5, 3, 0), (TC.spikes(rng, TC.template(120, 380), 900), 6, 4, 0),
             (two, 7, 5, 0), (TC.spikes(rng, TA, 80), 1, 1, 0), (TC.spikes(rng, TA, 60), 0, 1, 0),
             (TC.spikes(rng, TA, 70), resv, 1, 0)]
    wav = np.concatenate([p[0] for p in parts])
    clu = np.concatenate([np.full(len(p[0]), p[1]) for p in parts])
    clc = np.concatenate([np.full(len(p[0]), p[2]) for p in parts])
    intr = np.concatenate([np.full(len(p[0]), p[3], bool) for p in parts])
    o = rng.permutation(len(clu)); wav, clu, clc, intr = wav[o], clu[o], clc[o], intr[o]
    wav = np.clip(np.rint(wav), -32768, 32767).astype(np.int16)
    wav[wav == 0] = 1                                   # no accidental zeros: the blanked ones are the only runs
    n = len(clu)
    blank = np.zeros(n, bool)
    blank[rng.choice(np.flatnonzero((clu >= 0) & (clu != 0) & (clu != resv)), 40, replace=False)] = True
    wav[blank, :, 2] = 0                                # one channel blanked over the whole window
    base = os.path.join(td, "syn")
    (np.arange(n, dtype=np.int64) * 200 + 1000).tofile(f"{base}.res.1")
    wav.tofile(f"{base}.spk.standard.1")
    nio.write_clu(base, 1, clu, variant="standard", tag="in")
    if hierarchy:
        nio.write_clu_file(nio.session_path(base, "clc", 1, variant="standard", tag="in"), clc)
        nio.write_clu_file(nio.session_path(base, "clp", 1, variant="standard", tag="in"), np.array([1, 5, 5, 6, 7]))
    with open(f"{base}.yaml", "w") as f:
        f.write(YAML)
    return base, wav, clu, clc, intr, blank, resv


def run(base, *args, out="ac"):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autoclean", base, "1", "--clu-method", "standard",
                        "--clu-stage", "in", "--out-tag", out, *(args if "--q-dirty" in args else ("--q-dirty", QD) + args)],
                       capture_output=True, text=True, env=env)
    P = lambda k: nio.session_path(base, k, 1, variant="standard", tag=out)   # noqa: E731
    rd = lambda k: np.asarray(nio.read_clu_file(P(k))[1], np.int64) if os.path.exists(P(k)) else None   # noqa: E731
    rep = P("autoclean") + ".tsv"
    rows = {int(x["unit"]): x for x in csv.DictReader(Path(rep).read_text().splitlines(), delimiter="\t")} if os.path.exists(rep) else {}
    return r, rd("clu"), rd("clc"), rd("clp"), rows


def nests(clu, clc, clp):
    return all(len(np.unique(clu[clc == k])) == 1 and clp[k - 1] == clu[clc == k][0] for k in np.unique(clc) if k > 1)


def main():
    ok = 0

    def check(name, cond, extra=""):
        nonlocal ok
        assert cond, f"{name} {extra}"
        ok += 1
        print(f"  ok  {name}")

    with tempfile.TemporaryDirectory() as td:
        base, wav, clu, clc, intr, blank, resv = build(td)
        n = len(clu)
        r, c1, k1, p1, rows = run(base)
        check("the stage exits 0 and writes .clu, .clc, .clp and the report", r.returncode == 0 and c1 is not None
              and k1 is not None and p1 is not None and rows, r.stderr[-400:])
        # artifacts
        ch = c1 != clu
        check("the 40 blanked spikes go to cluster 0 and no other spike changes cluster",
              ch.sum() == 40 and np.array_equal(ch, blank) and (c1[blank] == 0).all())
        ak = np.unique(k1[blank])
        check("... as ONE new child of cluster 0", len(ak) == 1 and ak[0] > clc.max() and p1[ak[0] - 1] == 0
              and (k1 == ak[0]).sum() == 40)
        r0, c0, k0, p0, rows0 = run(base, "--zero-run", "0", out="z0")
        check("NEGATIVE CONTROL --zero-run 0: the .clu is the input's", r0.returncode == 0 and np.array_equal(c0, clu))
        # the messy child
        m2 = (clc == 2) & ~blank
        stay = k1[m2] == 2
        out_intr = float((~stay)[intr[m2]].mean()); keep_unit = float(stay[~intr[m2]].mean())
        print(f"      child 2: {out_intr:.1%} of the intruder taken out, {keep_unit:.1%} of the unit kept; quality "
              f"{float(rows[2]['quality']):.2f} -> {float(rows[2]['quality_kept']):.2f}")
        check("child 2 is messy and cleaned", rows[2]["messy"] == "1" and int(rows[2]["n_kept"]) < int(rows[2]["n_in"]))
        check("... >= 80 % of the intruder leaves it and >= 80 % of the unit stays", out_intr >= 0.8 and keep_unit >= 0.8)
        check("... its quality value falls below the threshold",
              float(rows[2]["quality"]) >= float(QD) > float(rows[2]["quality_kept"]))
        pieces = np.unique(k1[m2][~stay])
        check("... the pieces are new children of cluster 5", len(pieces) >= 1 and (pieces > clc.max()).all()
              and all(p1[k - 1] == 5 for k in pieces))
        check("... the report names them with their kind and size",
              all(any(tok.startswith(f"{k}:") for tok in rows[2]["pieces"].split()) for k in pieces)
              and "spurious" in rows[2]["pieces"])
        # controls
        for c in (3, 4):
            mm = (clc == c) & ~blank
            check(f"NEGATIVE CONTROL: the clean child {c} is not touched", rows[c]["messy"] == "0"
                  and (k1[mm] == c).all() and int(rows[c]["n_kept"]) == int(rows[c]["n_in"]))
        keep = (clu == 1) | (clu == 0) | (clu == resv)
        check("the noise, cluster 0's own spikes and the reserved cluster keep their cluster and child",
              np.array_equal(c1[keep & ~blank], clu[keep & ~blank]) and np.array_equal(k1[keep & ~blank], clc[keep & ~blank]))
        check("the hierarchy nests and the .clp has an entry per child", nests(c1, k1, p1) and len(p1) == k1.max())
        check("the report has a row per child of at least --min-n spikes", sorted(rows) == [2, 3, 4, 5])
        print(f"      child 5: quality {float(rows[5]['quality']):.2f}, messy {rows[5]['messy']}, spurious {rows[5]['n_spurious']}, outlier {rows[5]['n_outlier']}")
        check("child 5 (160 spikes, under --cc-min): no core cut is made on it", rows[5]["n_spurious"] == "0")
        # near zero (0.110.2): 1 ADC unit on a channel for the whole window; the synthetic noise is 18
        wn = wav.copy()
        nearz = np.flatnonzero(~blank & (clu == 6))[:15]
        wn[nearz, :, 5] = np.random.default_rng(5).integers(-1, 2, (15, NS))
        zn, _ = fac.artifact_rows(wn, zero_eps=0.12)
        ze, _ = fac.artifact_rows(wn, zero_eps=0.0)
        check("a channel NEAR zero (--zero-eps) is an artifact too", zn[nearz].all() and np.array_equal(zn, blank | np.isin(np.arange(n), nearz)))
        check("NEGATIVE CONTROL --zero-eps 0: the exact zeros only", np.array_equal(ze, blank))
        # --flat-k
        os.makedirs(td + "/f")
        base2, wav2, clu2, clc2, _, blank2, _ = build(td + "/f")
        w = np.fromfile(f"{base2}.spk.standard.1", np.int16).reshape(-1, NS, NC)
        flat = np.flatnonzero((clu2 == 6) & ~blank2)[:25]
        w[flat] = np.clip(np.rint(np.random.default_rng(3).normal(0, 4.0, (25, NS, NC))), -30, 30).astype(np.int16)
        w.tofile(f"{base2}.spk.standard.1")
        rf, cf, _, _, _ = run(base2, "--flat-k", "3", out="fl")
        rn, cn, _, _, _ = run(base2, out="nf")
        check("--flat-k 3: the 25 spikes with no signal go to cluster 0", rf.returncode == 0 and (cf[flat] == 0).all()
              and (cf != clu2).sum() == 40 + 25)
        check("NEGATIVE CONTROL: off by default, they stay", rn.returncode == 0 and (cn[flat] == 6).all())
        # knobs
        ra, ca, ka, pa, rowsa = run(base, "--q-dirty", "0", out="all")
        check("--q-dirty 0: every child of at least --min-n spikes is messy", ra.returncode == 0
              and all(x["messy"] == "1" for x in rowsa.values()) and nests(ca, ka, pa))
        rz, cz, kz, pz, rowsz = run(base, "--core-cuts", "0", "--strips", "0", out="none")
        check("--core-cuts 0 --strips 0: nothing is taken out of any child", rz.returncode == 0
              and all(int(x["n_kept"]) == int(x["n_in"]) for x in rowsz.values())
              and np.array_equal(kz[~blank], clc[~blank]))
        # --pieces clusters
        rc, cc, kc, pc, rowsc = run(base, "--pieces", "clusters", out="pc")
        newc = np.unique(cc[(cc != clu) & ~blank])
        dbt = fdb.read(base, 1, "standard", "pc")
        check("--pieces clusters: no hierarchy, the pieces are new clusters", rc.returncode == 0 and kc is None
              and pc is None and len(newc) >= 1 and (newc > clu[clu < resv].max()).all())
        check("... listed as doubtful (kind cut, source the unit's cluster)",
              dbt is not None and sorted(dbt) == sorted(newc.tolist())
              and all(d["kind"] == "cut" and d["source"] == 5 for d in dbt.values()))
        check("... the same spikes leave child 2 as with --pieces children",
              np.array_equal((cc != clu) & m2, (k1 != clc) & m2))
        # no hierarchy
        os.makedirs(td + "/h", exist_ok=True)
        base3, _, clu3, _, _, blank3, _ = build(td + "/h", hierarchy=False)
        rh, chh, kh, ph, rowsh = run(base3, out="nh")
        check("a stage without a hierarchy: each cluster its own child, the pieces under it",
              rh.returncode == 0 and "no hierarchy" in rh.stderr and nests(chh, kh, ph) and sorted(rowsh) == [5, 6, 7]
              and rowsh[5]["messy"] == "1" and (kh[(clu3 == 6) & ~blank3] == 6).all())
        # --kk-out
        rk, ck, kk1, pk, rowsk = run(base, "--kk-out", "1", "--seed", "1", out="kk")
        rk2, _, kk2, _, _ = run(base, "--kk-out", "1", "--seed", "1", out="kk2")
        check("--kk-out 1: runs, nests, and the same spikes are taken out of child 2", rk.returncode == 0
              and nests(ck, kk1, pk) and np.array_equal((kk1 != clc) & m2, (k1 != clc) & m2))
        check("... deterministic for a seed", np.array_equal(kk1, kk2))
        # bad input
        rb = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autoclean", base, "1", "--clu-method", "standard",
                             "--clu-stage", "in", "--strip-k", "0"], capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": os.path.join(HERE, "..", "src")})
        check("--strip-k 0 is refused by name", rb.returncode != 0 and "--strip-k" in rb.stderr)
        # the library call agrees with the stage
        raw = lambda ix: np.asarray(wav[np.asarray(ix)], np.float32)     # noqa: E731
        zero, flat0 = fac.artifact_rows(wav)
        check("artifact_rows finds exactly the blanked spikes", np.array_equal(zero, blank) and not flat0.any())
        res = np.arange(n, dtype=np.int64) * 200 + 1000
        lc, lk, lp, lrows, _ = fac.autoclean(clu, clc, np.array([1, 5, 5, 6, 7]), raw, raw, res, SR, artifacts=zero,
                                             q_dirty=float(QD), strip_chunk=int(round(12 * 60 * SR)))
        check("autoclean() gives the stage's labels", np.array_equal(lc, c1) and np.array_equal(lk, k1)
              and np.array_equal(lp, p1))
        q = fcc.residual_variance(raw(np.flatnonzero(k1 == 2)[:1000]))
        check("the kept part of child 2 reads clean when measured again", q < float(QD))

        # through the plan runner
        pipe = os.path.join(HERE, "..", "scripts", "fiber-pipeline")
        bind = os.path.join(td, "bin"); os.makedirs(bind)
        with open(os.path.join(bind, "fiber-autoclean"), "w") as fh:
            fh.write(f"#!/bin/sh\nexec {sys.executable} -m fiber_kit.fiber_autoclean \"$@\"\n")
        os.chmod(os.path.join(bind, "fiber-autoclean"), 0o755)
        plan = os.path.join(td, "plan.yaml")
        with open(plan, "w") as fh:
            fh.write("pipeline:\n  - {stage: fiber-autoclean, name: autoclean, in: in, out: viaplan, "
                     "params: {q-dirty: " + QD + "}}\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env.update(PATH=bind + os.pathsep + env.get("PATH", ""), FK_SPK_VARIANT="standard", FK_CLU_METHOD="standard",
                   PYTHONPATH=os.path.join(HERE, "..", "src"))
        rp = subprocess.run(["bash", pipe, "1", "--session", base, "--plan", plan, "--method", "standard"], capture_output=True, text=True,
                            env=env, cwd=td)
        via = nio.session_path(base, "clc", 1, variant="standard", tag="viaplan")
        check("scripts/fiber-pipeline runs the plan step and it writes the stage it names",
              rp.returncode == 0 and os.path.exists(via)
              and np.array_equal(np.asarray(nio.read_clu_file(via)[1], np.int64), k1), (rp.stdout + rp.stderr)[-600:])
    print(f"test_autoclean: {ok} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
