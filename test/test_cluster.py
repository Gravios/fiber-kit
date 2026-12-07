"""fiber-cluster: the energy-band sort, its merge history and the stage.

On a synthetic group of six units -- different footprints, each with a spread of amplitudes wide
enough to cross the band edges, refractory spike trains -- plus noise events:
  * band_edges: 4 bands at 0.5 overlap are the quantiles 0.6-1, 0.4-0.8, 0.2-0.6, 0-0.4, the top band
    open above and the bottom band below; a bad count or overlap is refused;
  * the stage exits 0 and writes the .clu, .clc, .clp and the tree table; every child lies in one
    cluster and the .clp says which; the tree's leaves are the .clc's children;
  * every unit has >= 90 % of its spikes in one cluster and that cluster's unit spikes are >= 95 % the
    unit; >= 75 % of the noise events end in the noise cluster;
  * at least one cluster is locked, and every locked unit is >= 97 % one unit; locked units of one cell
    (split by amplitude in the top band, both locked) are joined, the join recorded in the tree;
  * NEGATIVE CONTROL -- a unit's low-energy spikes reach its unit through the attach to a locked unit:
    with --x-locked 1.01 (nothing attaches) the same units split over more clusters;
  * the refractory veto takes the unit's spikes outside the cluster: a cluster that shares spikes with
    its unit through the band overlap is not vetoed (the bug that split every band tail), while a
    train of another unit firing inside this one's refractory periods is;
  * --dump-coh sends incoherent leaves to the noise cluster and the .clp follows (a dumped child is
    under cluster 1); the default is --dump-coh 0.6; --dump-coh 0 dumps nothing;
  * --reassign cnn (when jax is installed) only moves noise-cluster spikes, and only into clusters.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from fiber_kit import fiber_cluster as fc         # noqa: E402
from fiber_kit import neuro_io as nio             # noqa: E402

SR, NS, NC, PEAK = 32552.0, 32, 8, 12


def template(depth, amp, width=1.0):
    t = (np.arange(NS) - PEAK) / SR * 1e3
    w = -np.exp(-0.5 * (t / (0.12 * width)) ** 2) + 0.35 * np.exp(-0.5 * ((t - 0.45 * width) / (0.25 * width)) ** 2)
    foot = np.exp(-0.5 * ((np.arange(NC) * 20.0 - depth) / 25.0) ** 2) + 0.03
    return amp * w[:, None] * foot[None, :]


def train(rng, n, dur, refrac):
    """n spike times over dur samples, no two closer than refrac."""
    t = np.sort(rng.uniform(0, dur - n * refrac, n)) + np.arange(n) * refrac
    return t.astype(np.int64)


def make(rng, n_per=900, sd=14.0):
    units = [(10, 520, 1.0), (40, 470, 1.4), (70, 430, 0.8), (100, 400, 1.2), (130, 380, 1.0), (40, 300, 0.7)]
    dur = int(SR * 600)
    W, T, G = [], [], []
    for k, (depth, amp, width) in enumerate(units):
        a = np.exp(rng.normal(0.0, 0.35, n_per))                 # amplitudes spread across the bands
        W.append(template(depth, amp, width)[None] * a[:, None, None] + rng.normal(0, sd, (n_per, NS, NC)))
        T.append(train(rng, n_per, dur, int(0.003 * SR))); G.append(np.full(n_per, k + 2))
    nn = 600
    W.append(rng.normal(0, sd, (nn, NS, NC)) + template(70, 120, 1.0)[None] * rng.normal(0, 1, (nn, 1, 1)))
    T.append(rng.integers(0, dur, nn)); G.append(np.zeros(nn, np.int64))
    W = np.concatenate(W); T = np.concatenate(T); G = np.concatenate(G)
    o = np.argsort(T, kind="stable")
    return W[o].astype(np.float32), T[o], G[o]


def best_share(lab, gt):
    """Per true unit: (cluster holding most of it, its share of the unit, the unit's share of that
    cluster's unit spikes -- the noise events are counted apart)."""
    out = {}
    for u in np.unique(gt[gt >= 2]):
        c, cnt = np.unique(lab[gt == u], return_counts=True)
        j = int(np.argmax(np.where(c > 1, cnt, -1)))
        out[int(u)] = (int(c[j]), cnt[j] / (gt == u).sum(), cnt[j] / ((lab == c[j]) & (gt >= 2)).sum())
    return out


def main():
    ok = 0

    def check(name, cond):
        nonlocal ok
        assert cond, name
        ok += 1
        print(f"  ok  {name}")

    e = np.arange(1001, dtype=float)
    b = fc.band_edges(e, 4, 0.5)
    q = lambda x: float(np.quantile(e, x))            # noqa: E731
    check("band_edges: 4 bands at 0.5 are the quantiles 0.6-1, 0.4-0.8, 0.2-0.6, 0-0.4, top first",
          b[0] == (q(0.6), np.inf) and b[1] == (q(0.4), q(0.8)) and b[2] == (q(0.2), q(0.6)) and b[3] == (-np.inf, q(0.4)))
    check("band_edges: one band is everything", fc.band_edges(e, 1, 0.5) == [(-np.inf, np.inf)])
    for bad in ((0, 0.5), (4, 1.0), (4, -0.1)):
        try:
            fc.band_edges(e, *bad)
            check(f"band_edges refuses {bad}", False)
        except ValueError:
            check(f"band_edges refuses {bad}", True)

    rng = np.random.default_rng(1)
    W, T, G = make(rng)
    n = len(G)
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "syn")
        T.astype(np.int64).tofile(f"{base}.res.1")
        np.clip(np.rint(W), -32768, 32767).astype(np.int16).tofile(f"{base}.spk.standard.1")
        with open(f"{base}.yaml", "w") as f:
            f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                    "spikeDetection:\n  channelGroups:\n"
                    f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n"
                    "      nFeatures: 3\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

        def run(*args, tag):
            r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cluster", base, "1", "--clu-method", "standard",
                                "--fet", "", "--k-per", "150", "--lock-iso", "20", "--out-tag", tag, *args],
                               capture_output=True, text=True, env=env, timeout=1200)
            if r.returncode != 0:
                print((r.stdout + r.stderr)[-3000:])
            return r

        r = run("--dump-coh", "0", tag="fcl")
        check("fiber-cluster exits 0", r.returncode == 0)
        lab = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.fcl", n_spikes=n)[1], np.int64)
        clc = np.asarray(nio.read_clu_file(f"{base}.clc.standard.1.fcl", n_spikes=n)[1], np.int64)
        clp = np.asarray(nio.read_clu_file(f"{base}.clp.standard.1.fcl")[1], np.int64)
        check("the .clp names the cluster of every spike's child", bool(np.all(clp[clc - 1] == lab)))
        with open(f"{base}.cluster_tree.standard.1.fcl.tsv") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            rows = [dict(zip(hdr, ln.rstrip("\n").split("\t"))) for ln in fh]
        check("the tree table has its columns", hdr == fc.TREE_COLS)
        atoms = {int(x["atom"]) for x in rows if x["kind"] == "leaf" and int(x["n"]) > 0}
        check("the tree's leaves with spikes are the .clc's children", atoms == set(np.unique(clc[clc > 1]).tolist()))
        bs = best_share(lab, G)
        for u, (c, comp, pur) in bs.items():
            print(f"      unit {u}: {comp:.1%} in cluster {c}, which is {pur:.1%} unit {u}")
        check("every unit: >= 90 % in one cluster, and that cluster's unit spikes >= 95 % the unit",
              all(comp >= 0.90 and pur >= 0.95 for _, comp, pur in bs.values()))
        noise_ev = G == 0
        print(f"      noise events: {np.mean(lab[noise_ev] == 1):.1%} in the noise cluster")
        check("the noise events: >= 75 % in the noise cluster", np.mean(lab[noise_ev] == 1) >= 0.75)
        lk = [x for x in rows if x["kind"] == "unit" and x["locked"] == "1" and x["parent"] == "-1"]   # joined ones out
        lk_pur = []
        for x in lk:
            m = (lab == int(x["label"])) & (G >= 2)
            if m.any():
                _, cnt = np.unique(G[m], return_counts=True)
                lk_pur.append(cnt.max() / m.sum())
        print(f"      {len(lk)} locked units, purity {[round(float(p), 3) for p in lk_pur]}")
        check("at least one unit is locked, each >= 97 % one unit", len(lk) >= 1 and min(lk_pur) >= 0.97)
        joined = [x for x in rows if x["kind"] == "unit" and x["how"] == "lock-merge"]
        print(f"      {len(joined)} locked units joined into another (one cell split by amplitude)")
        check("locked units of one cell are joined, and the join is recorded under the unit it joined",
              len(joined) >= 1 and all(x["parent"] != "-1" for x in joined))

        r2 = run("--dump-coh", "0", "--x-locked", "1.01", tag="nolock")
        check("NEGATIVE CONTROL run exits 0", r2.returncode == 0)
        lab2 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.nolock", n_spikes=n)[1], np.int64)

        def spread(L):
            return sum(len(set(L[(L > 1) & np.equal(G, k)].tolist())) for k in np.unique(G[G >= 2]))
        print(f"      clusters per unit: {spread(lab)} with the attach, {spread(lab2)} without")
        check("NEGATIVE CONTROL: without the attach to locked units the units split over more clusters",
              spread(lab2) > spread(lab))

        # the veto, directly
        refrac = int(0.002 * SR)
        u = np.flatnonzero(G == 2)
        res = T.astype(np.int64)
        dur = float(res.max() - res.min())
        shared = u[: len(u) // 2]
        from fiber_kit import fiber_ccg as fcg
        other = np.setdiff1d(u, shared)
        g_old = fcg.refractory_gate(np.sort(res[shared]), np.sort(res[u]), dur, refrac, min_exp=1.0)   # a sparse
        g_new = fcg.refractory_gate(np.sort(res[shared]), np.sort(res[other]), dur, refrac, min_exp=1.0)  # train
        check("a cluster sharing spikes with its unit: vetoed against all its spikes (the old gate), not against "
              "the others", g_old["verdict"] == "veto" and g_new["verdict"] != "veto")
        intr = np.sort(res[u][::2] + refrac // 3)
        g_int = fcg.refractory_gate(intr, np.sort(res[u]), dur, refrac, min_exp=1.0)
        check("NEGATIVE CONTROL: a train inside the unit's refractory periods is vetoed", g_int["verdict"] == "veto")

        r3 = run("--dump-coh", "0.95", tag="dump")
        check("--dump-coh exits 0", r3.returncode == 0)
        lab3 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.dump", n_spikes=n)[1], np.int64)
        clc3 = np.asarray(nio.read_clu_file(f"{base}.clc.standard.1.dump", n_spikes=n)[1], np.int64)
        clp3 = np.asarray(nio.read_clu_file(f"{base}.clp.standard.1.dump")[1], np.int64)
        moved = (lab3 != lab)
        check("--dump-coh 0.95 dumps leaves, only to the noise cluster", moved.any() and bool(np.all(lab3[moved] == 1)))
        check("--dump-coh: the .clp puts the dumped children under the noise cluster",
              bool(np.all(clp3[clc3 - 1] == lab3)) and bool(np.all(clp3[np.unique(clc3[moved]) - 1] == 1)))
        r4 = run(tag="default")
        r4b = run("--dump-coh", "0.6", tag="d06")
        lab4 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.default", n_spikes=n)[1], np.int64)
        lab4b = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.d06", n_spikes=n)[1], np.int64)
        check("the default dumps at 0.6 (its labels are --dump-coh 0.6's)",
              r4.returncode == 0 and r4b.returncode == 0 and np.array_equal(lab4, lab4b))
        with open(f"{base}.cluster_tree.standard.1.fcl.tsv") as fh:
            nd0 = sum("+dumped" in ln for ln in fh)
        check("NEGATIVE CONTROL: --dump-coh 0 dumps nothing (no leaf marked dumped, only the default run's "
              "dumped spikes differ)", nd0 == 0 and bool(np.all((lab4 == lab) | (lab4 == 1))))

        try:
            import jax  # noqa: F401
            import optax  # noqa: F401
            have_jax = True
        except ImportError:
            have_jax = False
        if have_jax:
            r5 = run("--dump-coh", "0.95", "--reassign", "cnn", tag="cnn")
            check("--reassign cnn exits 0", r5.returncode == 0)
            lab5 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.cnn", n_spikes=n)[1], np.int64)
            ch = lab5 != lab3
            print(f"      reassign: {int(ch.sum())} of {int((lab3 == 1).sum())} noise-cluster spikes moved")
            check("--reassign cnn moves only noise-cluster spikes, only into clusters",
                  bool(np.all(lab3[ch] == 1)) and bool(np.all(lab5[ch] > 1)))
        else:
            print("      skip --reassign cnn: no jax/optax")
    print(f"test_cluster: PASS ({ok} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
