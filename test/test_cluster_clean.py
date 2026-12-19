"""fiber-cluster: the artifacts taken out before the sort, and the clean-up of each band's messy
components before the joins (0.111.0).

Synthetic windows (the units of test_clean.py, 52 x 8).

Artifacts (fiber_autoclean.artifact_rows and the stage):
  * a spike with a channel at EXACTLY zero for 8 samples, and one NEAR zero (1 ADC unit, noise 18; --zero-eps 0.12),
    are artifacts;  NEGATIVE CONTROL  --zero-eps 0 finds the exact ones only; a 6-sample run is none;
    a channel that is merely quiet (noise without a spike) is none;
  * through the stage: the artifacts end in cluster 0 as ONE child of cluster 0, are in no other
    cluster, and no other spike is in cluster 0;  NEGATIVE CONTROL  --zero-run 0: cluster 0 is empty.

Clean (BandSorter.clean on components made by hand):
  * a messy component (a unit plus another, wider unit; quality value above the cut) keeps its unit;
    the spikes taken out become components of their own with leaves `clean-spurious` / `clean-outlier`
    that name the leaf they were cut from; every spike is in exactly one component after it;
  * NEGATIVE CONTROL  a clean component is not touched; a messy one under --clean-min-n is not touched;
    with clean_q above its quality value nothing is touched;
  * through the stage, --clean 0 writes no clean-* leaf; --clean 1 with the cut below every quality
    value does, and the hierarchy still nests.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from fiber_kit import fiber_autoclean as fac   # noqa: E402
from fiber_kit import fiber_cluster as fc      # noqa: E402
from fiber_kit import neuro_io as nio          # noqa: E402
import test_clean as TC                        # noqa: E402

SR, NS, NC = TC.SR, TC.NS, TC.NC
YAML = ("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
        "spikeDetection:\n  channelGroups:\n"
        "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 52\n      peakSampleIndex: 26\n      nFeatures: 3\n")
EPS = 0.12           # near zero = within 2 ADC units here (the synthetic noise is 18; the default 0.05 would be 0)
QD = 0.15            # the synthetic mixture reads 0.2-0.3 on the quality value; real messy children 0.8 and more


def main():
    ok = 0

    def check(name, cond, extra=""):
        nonlocal ok
        assert cond, f"{name} {extra}"
        ok += 1
        print(f"  ok  {name}")

    rng = np.random.default_rng(0)
    TA, TB, TD = TC.template(60, 420), TC.template(100, 700, 1.6), TC.template(120, 380)
    mixed = np.concatenate([TC.spikes(rng, TA, 1500), TC.spikes(rng, TB, 500)])
    isB = np.r_[np.zeros(1500, bool), np.ones(500, bool)]
    clean_u = TC.spikes(rng, TD, 900)
    small = np.concatenate([TC.spikes(rng, TA, 60), TC.spikes(rng, TB, 30)])
    W = np.clip(np.rint(np.concatenate([mixed, clean_u, small])), -32768, 32767).astype(np.int16)
    W[W == 0] = 1
    n = len(W)
    o = rng.permutation(n); W = W[o]
    src = np.r_[np.zeros(2000, int), np.ones(900, int), np.full(90, 2)][o]
    isBn = np.r_[isB, np.zeros(990, bool)][o]

    # ── artifacts ──
    A = W.copy()
    pick = rng.choice(n, 60, replace=False)
    exact, near, short, quiet = pick[:20], pick[20:40], pick[40:50], pick[50:]
    A[exact, 10:18, 3] = 0
    A[near, 10:18, 3] = rng.integers(-1, 2, (20, 8))          # 1 ADC unit; the edge noise here is ~18
    A[short, 10:16, 3] = 0                                     # 6 samples: under the run
    A[quiet, :, 3] = np.clip(np.rint(rng.normal(0, 40, (10, NS))), -200, 200).astype(np.int16)   # noise, no spike
    A[quiet][A[quiet] == 0] = 1
    z, _ = fac.artifact_rows(A, zero_run=8, zero_eps=EPS)
    z0, _ = fac.artifact_rows(A, zero_run=8, zero_eps=0.0)
    want = np.zeros(n, bool); want[exact] = True; want[near] = True
    check("a channel at zero or near zero for 8 samples is an artifact (20 exact + 20 near)", np.array_equal(z, want),
          f"{int(z.sum())} found, {int((z & ~want).sum())} wrong")
    we = np.zeros(n, bool); we[exact] = True
    check("NEGATIVE CONTROL --zero-eps 0: the exact zeros only", np.array_equal(z0, we))
    check("NEGATIVE CONTROL: a 6-sample run and a quiet channel are not artifacts", not z[short].any() and not z[quiet].any())

    # ── clean, on components made by hand ──
    T = np.sort(rng.choice(int(3600 * SR), n, replace=False)).astype(np.int64)
    F = fc.pca_features(W, 3, rng=np.random.default_rng(1))

    def sorter(**kw):
        return fc.BandSorter(W, F, T, SR, 26, clean_q=QD, **kw)
    comps = [np.flatnonzero(src == 0), np.flatnonzero(src == 1), np.flatnonzero(src == 2)]
    s = sorter()
    ids = [s.H.add("leaf", 1) for _ in comps]
    rec = dict(messy=0, cleaned_out=0)
    c2, i2 = s.clean(comps, ids, 1, rec)
    kept = c2[0]
    print(f"      messy component: {len(comps[0])} -> {len(kept)} kept, {rec['cleaned_out']} taken out in "
          f"{len(c2) - 3} pieces; intruder left in the kept part {isBn[kept].mean():.1%}")
    check("the messy component is cleaned: it keeps >= 80 % of its unit and <= 5 % of it is the intruder",
          rec["messy"] == 1 and (~isBn[kept]).sum() >= 0.8 * 1500 and isBn[kept].mean() <= 0.05)
    new = i2[3:]
    check("the spikes taken out are components of their own, leaves clean-* that name the leaf they were cut from",
          len(new) >= 1 and all(s.H.nodes[i]["how"] in ("clean-spurious", "clean-outlier")
                                and s.H.nodes[i]["cut_from"] == ids[0] and s.H.nodes[i]["kind"] == "leaf" for i in new)
          and s.H.nodes[ids[0]].get("cleaned") == 1 and all((s.cnode[c] == i).all() for c, i in zip(c2[3:], new)))
    allr = np.concatenate(c2)
    check("every spike is in exactly one component after the clean", len(allr) == n and len(np.unique(allr)) == n)
    check("NEGATIVE CONTROL: the clean component and the one under --clean-min-n are not touched",
          np.array_equal(c2[1], comps[1]) and np.array_equal(c2[2], comps[2]))
    s = sorter(); s.p["clean_q"] = 5.0
    ids = [s.H.add("leaf", 1) for _ in comps]
    rec = dict(messy=0, cleaned_out=0)
    c3, _ = s.clean(comps, ids, 1, rec)
    check("NEGATIVE CONTROL: with the cut above its quality value nothing is touched",
          len(c3) == 3 and rec["messy"] == 0 and all(np.array_equal(a, b) for a, b in zip(c3, comps)))

    # ── through the stage ──
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "syn")
        A2 = W.copy(); A2[exact, 10:18, 3] = 0; A2[near, 10:18, 3] = A[near, 10:18, 3]
        T.tofile(f"{base}.res.1"); A2.tofile(f"{base}.spk.standard.1")
        with open(f"{base}.yaml", "w") as f:
            f.write(YAML)
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["FK_CONFIG"] = os.devnull
        env["PYTHONPATH"] = os.path.join(HERE, "..", "src")

        def stage(tag, *args):
            r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cluster", base, "1", "--clu-method", "standard",
                                "--fet", "", "--out-tag", tag, "--clean-q", str(QD), "--zero-eps", str(EPS), *args],
                               capture_output=True, text=True, env=env)
            rd = lambda k: np.asarray(nio.read_clu_file(nio.session_path(base, k, 1, variant="standard", tag=tag))[1], np.int64)  # noqa: E731
            tree = Path(nio.session_path(base, "cluster_tree", 1, variant="standard", tag=tag) + ".tsv").read_text() \
                if r.returncode == 0 else ""
            return r, (rd("clu"), rd("clc"), rd("clp")) if r.returncode == 0 else None, tree
        r, out, tree = stage("on")
        check("the stage runs with the artifacts and the clean on (the defaults)", r.returncode == 0, r.stderr[-600:])
        clu, clc, clp = out
        check("the 40 artifacts are cluster 0 and nothing else is", np.array_equal(clu == 0, want))
        ak = np.unique(clc[want])
        check("... as ONE child of cluster 0, the last child id", len(ak) == 1 and ak[0] == clc.max() and clp[ak[0] - 1] == 0
              and (clc == ak[0]).sum() == 40)
        check("the hierarchy nests", all(len(np.unique(clu[clc == k])) == 1 and clp[k - 1] == clu[clc == k][0]
                                         for k in np.unique(clc)))
        # the mixture separates these units itself, so no component is messy at the cut; with the cut
        # below every quality value (--clean-q -1) each component of >= 100 spikes is cleaned
        r, out2, tree = stage("all", "--clean-q", "-1")
        check("--clean 1 --clean-q -1: the history has clean-* leaves, the log counts them, the hierarchy nests",
              r.returncode == 0 and ("clean-spurious" in tree or "clean-outlier" in tree) and "cleaned" in r.stderr
              and all(len(np.unique(out2[0][out2[1] == k])) == 1 for k in np.unique(out2[1])), r.stderr[-400:])
        r, out, tree0 = stage("off", "--clean", "0", "--zero-run", "0", "--clean-q", "-1")
        check("NEGATIVE CONTROL --zero-run 0: cluster 0 is empty", r.returncode == 0 and not (out[0] == 0).any(), r.stderr[-400:])
        check("NEGATIVE CONTROL --clean 0: no clean-* leaf", "clean-" not in tree0)
        r, _, _ = stage("bad", "--clean", "2")
        check("--clean 2 is refused by name", r.returncode != 0 and "--clean" in r.stderr)
    print(f"test_cluster_clean: {ok} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
