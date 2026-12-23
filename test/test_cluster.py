"""fiber-cluster: the energy-band sort, its merge history and the stage.

On a synthetic group of six units -- different footprints, each with a spread of amplitudes wide
enough to cross the band edges, refractory spike trains -- plus noise events:
  * band_edges: 4 bands at 0.5 overlap are the quantiles 0.6-1, 0.4-0.8, 0.2-0.6, 0-0.4, the top band
    open above and the bottom band below; a bad count or overlap is refused;
  * the stage exits 0 and writes the .clu, .clc, .clp and the tree table; every child lies in one
    cluster and the .clp says which; the tree's leaves are the .clc's children;
  * every unit has >= 90 % of its spikes in one cluster and that cluster's unit spikes are >= 95 % the
    unit; >= 75 % of the noise events end in the noise cluster;
  * at least one cluster is locked, and every locked unit is >= 97 % one unit; no cell is split over two
    locked units (a cell split by amplitude in the top band attaches to its first lock, or the two locks
    join), a join recorded in the tree;
  * NEGATIVE CONTROL -- a unit's low-energy spikes reach its unit through the attach to a locked unit:
    with --x-locked 1.01 (nothing attaches) the same units split over more clusters;
  * refractory_veto (the stage's) takes the unit's spikes outside the cluster: on trains dense enough
    for the gate to have power, a cluster sharing spikes with its unit through the band overlap is not
    vetoed (the old gate on all the unit's spikes vetoes it), another cell's train is;
  * refractory_thin: no assigned spike next to a unit spike, of two candidates in one refractory period
    the better fit; isolation_distance is finite for a cluster holding most of its pool (small when the
    rest is near), inf only with nothing else; a rising last .fet column is the time; the dump's
    small-leaf rule follows min_n; log_energy and pca_features give the same in chunks;
  * --dump-coh sends incoherent leaves to the noise cluster and the .clp follows (a dumped child is
    under cluster 1); the default is --dump-coh 0.6; --dump-coh 0 dumps nothing;
  * --reassign cnn (when jax is installed) only moves noise-cluster spikes, and only into clusters;
  * BandSorter's steps alone: merge_locked joins one cell's two locked halves and not another cell
    (NEGATIVE CONTROL: nothing at a cosine no pair reaches), the join hangs under its unit; a lock takes
    only spikes no higher band labeled (NEGATIVE CONTROL: no lock with fewer than --lock-n to take);
  * the FK_CLUSTER_* knobs set the defaults from the environment and from $FK_CONFIG (NEGATIVE CONTROL:
    a value outside the choices stops the stage with the knob's name);
  * --hierarchy 0 removes an earlier run's .clc/.clp at the tag; out-of-range options are refused before
    anything is written; the dump's cosine does not change with a per-channel offset of a window.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from fiber_kit import fiber_chunks as fch         # noqa: E402
from fiber_kit import fiber_cluster as fc         # noqa: E402
from fiber_kit import fiber_lib as fl             # noqa: E402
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

    # the stage's refractory veto, on trains dense enough for the gate to have power
    rr = np.random.default_rng(5)
    refrac = int(0.002 * SR)
    tu = train(rr, 3000, int(SR * 120), int(0.003 * SR))                 # one cell, 25 Hz
    res_v = np.sort(np.concatenate([tu, train(rr, 3000, int(SR * 120), int(0.003 * SR))]))
    unit = np.flatnonzero(np.isin(res_v, tu))
    shared = unit[: len(unit) // 2]                                       # a cluster the overlap shares
    dur = float(res_v[-1] - res_v[0])
    from fiber_kit import fiber_ccg as fcg
    old_gate = fcg.refractory_gate(np.sort(res_v[shared]), np.sort(res_v[unit]), dur, refrac)["verdict"]
    check("a cluster sharing spikes with its unit: the gate on all the unit's spikes vetoes (the old bug), "
          "fiber_cluster.refractory_veto does not", old_gate == "veto" and not fc.refractory_veto(res_v, shared, unit, dur, refrac))
    other = np.setdiff1d(np.arange(len(res_v)), unit)
    check("NEGATIVE CONTROL: another cell's train is vetoed by refractory_veto",
          fc.refractory_veto(res_v, other[:1500], unit, dur, refrac))

    # last band: refractory thinning
    keep = fc.refractory_thin([1000, 1030, 5000, 9000, 9100], [1.0, 2.0, 1.0, 5.0, 1.0], [5010], 65)
    check("refractory_thin: the better of two candidates in one refractory period, none next to a unit spike, "
          "the rest kept", keep.tolist() == [False, True, False, True, True])
    check("refractory_thin: candidates >= refrac apart all stay (NEGATIVE CONTROL)",
          fc.refractory_thin([0, 100, 200], [1, 1, 1], [], 65).all())

    # isolation distance with a dominant cluster, and the .fet time column
    Fz = np.r_[rr.normal(0, 1, (600, 3)), rr.normal(0, 1, (100, 3)) + 20.0]
    pool = np.arange(700); clus = np.arange(600)
    Fn = np.r_[rr.normal(0, 1, (600, 3)), rr.normal(0, 1, (100, 3)) + 0.5]
    di, dn = fc.isolation_distance(Fz, clus, pool), fc.isolation_distance(Fn, clus, pool)
    print(f"      isolation of a cluster holding 6/7 of its pool: {di:.0f} (far rest), {dn:.1f} (near rest)")
    check("isolation_distance: finite for a cluster holding most of its pool, large when the rest is far, "
          "small when near", np.isfinite(di) and di > 100 and dn < 20)
    check("isolation_distance: inf only when nothing else is in the pool", fc.isolation_distance(Fz, pool, pool) == np.inf)
    V = np.c_[rr.normal(0, 1, (500, 3)), np.sort(rr.integers(0, 10**7, 500))]
    check("a rising last column is the time; a feature column is not",
          fc.looks_like_time_column(V) and not fc.looks_like_time_column(V[:, :-1]))

    # the dump's small-leaf rule
    Wd = (np.ones((30, NS, NC)) * template(40, 300)[None]).astype(np.float32)
    lf = np.r_[np.zeros(10, np.int64), np.ones(20, np.int64)]
    for mn, want in ((20, [0]), (0, [])):
        H = fc.History(); H.add("leaf", 1); H.add("leaf", 1)
        lb = np.full(30, 5)
        got = fc.dump_incoherent(Wd, lb, lf, np.zeros(30, bool), H, 0.6, np.random.default_rng(0), min_n=mn)
        check(f"dump: a coherent 10-spike leaf {'goes' if want else 'stays'} with min_n {mn}", got == want)

    # the dump's cosine ignores a per-channel offset of a window
    rows = np.arange(30)
    Woff = Wd + np.random.default_rng(4).normal(0, 200, (30, 1, NC)).astype(np.float32)
    Wn = Wd + np.random.default_rng(4).normal(0, 20, Wd.shape).astype(np.float32)
    c0 = fc._centred_cosine(Wn, rows, np.random.default_rng(0))
    c1 = fc._centred_cosine(Wn + (Woff - Wd), rows, np.random.default_rng(0))
    check("the dump's cosine is the same with a per-channel offset added to each window", np.allclose(c0, c1))

    # chunked energy and features equal the whole-array result
    Wc = np.random.default_rng(3).normal(0, 1, (1000, NS, NC)).astype(np.float32)
    check("log_energy in chunks equals one pass", np.allclose(fc.log_energy(Wc, chunk=77), fc.log_energy(Wc, chunk=10**6)))
    check("pca_features in chunks equals one pass",
          np.allclose(fc.pca_features(Wc, chunk=77), fc.pca_features(Wc, chunk=10**6)))

    rng = np.random.default_rng(1)
    W, T, G = make(rng)
    n = len(G)

    # BandSorter steps, one at a time
    F = fc.pca_features(W, 3)

    def sorter():
        return fc.BandSorter(W, F, T, SR, PEAK, lock_iso=20)
    s = sorter()
    c2 = np.flatnonzero(G == 2); c3 = np.flatnonzero(G == 3)
    ua, ub, uc = s.new_unit(1, True), s.new_unit(1, True), s.new_unit(1, True)
    for u, r in ((ua, c2[::2]), (ub, c2[1::2]), (uc, c3)):
        s.lab[r] = u; s.locked[r] = True
    nj = s.merge_locked(1, 0.98)
    check("merge_locked: one cell's two locked halves join, the other cell stays apart",
          nj == 1 and len(set(s.lab[c2].tolist())) == 1 and set(s.lab[c3].tolist()) == {uc}
          and s.lab[c2][0] != uc and s.locked[c2].all())
    gone = ub if s.lab[c2][0] == ua else ua
    check("merge_locked: the joined unit hangs under the one it joined, marked lock-merge",
          s.H.nodes[s.unode[gone]]["how"] == "lock-merge" and s.H.nodes[s.unode[gone]]["parent"] == s.unode[s.lab[c2][0]]
          and gone not in s.units)
    s2 = sorter()
    for u, r in ((s2.new_unit(1, True), c2[::2]), (s2.new_unit(1, True), c2[1::2])):
        s2.lab[r] = u; s2.locked[r] = True
    check("NEGATIVE CONTROL: merge_locked at a cosine no pair reaches joins nothing", s2.merge_locked(1, 1.01) == 0)

    # one shape at three sizes: the cosine sees one cell
    big = [k * W[c2] / np.linalg.norm(W[c2], axis=(1, 2))[:, None, None] * 3000 for k in (1.0, 1.25, 2.6)]
    Wa = np.concatenate(big).astype(np.float32)
    Ta = np.sort(np.random.default_rng(9).choice(int(SR * 6000), len(Wa), replace=False))
    m_ = len(c2)
    parts = [np.arange(k * m_, (k + 1) * m_) for k in range(3)]

    def lock_two(span):
        sa = fc.BandSorter(Wa, fc.pca_features(Wa, 3), Ta, SR, PEAK, lock_iso=20, amp_span=span)
        us = [sa.new_unit(1, True) for _ in parts]
        for u, r_ in zip(us, parts):
            sa.lab[r_] = u; sa.locked[r_] = True
            sa.units[u]["span"] = fl.size_of(np.median(Wa[r_], 0))
        sa.merge_locked(1, 0.98)
        return [int(sa.lab[r_][0]) for r_ in parts]
    a_, b_, c_ = lock_two(1.75)
    check("--amp-span: locked units of one shape join within the factor, not beyond it", a_ == b_ != c_)
    check("NEGATIVE CONTROL: --amp-span 0 joins all three", len(set(lock_two(0.0))) == 1)

    def attach_to(span):
        sa = fc.BandSorter(Wa, fc.pca_features(Wa, 3), Ta, SR, PEAK, lock_iso=1e9, amp_span=span)
        u = sa.new_unit(1, True)
        sa.lab[parts[2]] = u; sa.locked[parts[2]] = True
        sa.units[u]["span"] = fl.size_of(np.median(Wa[parts[2]], 0))
        gid = sa.H.add("leaf", 2)
        g_, i_ = sa.join_open([parts[0]], [gid], 2)
        sa.attach(g_, i_, 2, np.arange(len(Wa)), sa.F, dict.fromkeys(("locked_new", "open_new", "to_locked", "to_open"), 0))
        return sa.lab[parts[0]][0] == u
    check("--amp-span: a cluster 2.6 x smaller does not attach to the locked unit", not attach_to(1.75))
    check("NEGATIVE CONTROL: --amp-span 0 attaches it", attach_to(0.0))

    s3 = sorter()
    uo = s3.new_unit(1, False)
    pre = c2[:100]
    s3.lab[pre] = uo                                   # labeled by a higher band, not locked
    leaf_id = s3.H.add("leaf", 2)
    s3.cnode[c2] = leaf_id
    rec = dict(locked_new=0, to_locked=0, to_open=0, open_new=0)
    Fz = (F - F.mean(0)) / F.std(0)
    s3.attach([c2], [leaf_id], 2, np.arange(n), Fz, rec)
    new = [u for u in s3.units if s3.units[u]["locked"]]
    check("a lock takes only the spikes no higher band labeled: those keep their open label, unlocked",
          rec["locked_new"] == 1 and len(new) == 1 and (s3.lab[pre] == uo).all() and not s3.locked[pre].any()
          and (s3.lab[c2[100:]] == new[0]).all() and s3.locked[c2[100:]].all())
    s4 = sorter()
    s4.lab[c2[:-20]] = s4.new_unit(1, False)            # all but 20 labeled above: too few left to lock
    s4.cnode[c2] = s4.H.add("leaf", 2)
    rec = dict(locked_new=0, to_locked=0, to_open=0, open_new=0)
    s4.attach([c2], [int(s4.cnode[c2[0]])], 2, np.arange(n), Fz, rec)
    check("NEGATIVE CONTROL: no lock when fewer than --lock-n of the cluster's spikes are left to take",
          rec["locked_new"] == 0)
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

        def run(*args, tag, quiet=False):
            r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cluster", base, "1", "--clu-method", "standard",
                                "--fet", "", "--k-per", "150", "--lock-iso", "20", "--out-tag", tag, *args],
                               capture_output=True, text=True, env=env, timeout=1200)
            if r.returncode != 0 and not quiet:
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
        check("the tree's leaves with spikes are the .clc's children",
              atoms == set(np.unique(clc[(clc > 1) & (lab != fch.COLLIDED)]).tolist()))
        coll = lab == fch.COLLIDED
        check("--collided (the default): spikes with a second spike are in the reserved cluster, one child of it",
              0 < coll.mean() < 0.3 and len(np.unique(clc[coll])) == 1 and "collided:" in r.stderr)
        r0 = run("--collided", "0", tag="nocoll")
        lab0 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.nocoll", n_spikes=n)[1], np.int64)
        check("NEGATIVE CONTROL: --collided 0 sets none aside", r0.returncode == 0 and not (lab0 == fch.COLLIDED).any())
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
        maj = []
        for x in lk:
            m = (lab == int(x["label"])) & (G >= 2)
            if m.any():
                maj.append(int(np.bincount(G[m]).argmax()))
        print(f"      {len(joined)} locked units joined into another; locked units per cell {np.bincount(maj).tolist()}")
        check("no cell is split over two locked units (one cell's clusters attach to its first lock or join it), "
              "and a join is recorded under the unit it joined",
              len(maj) == len(set(maj)) and all(x["parent"] != "-1" for x in joined))

        r2 = run("--dump-coh", "0", "--x-locked", "1.01", tag="nolock")
        check("NEGATIVE CONTROL run exits 0", r2.returncode == 0)
        lab2 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.nolock", n_spikes=n)[1], np.int64)

        def spread(L):
            return sum(len(set(L[(L > 1) & np.equal(G, k)].tolist())) for k in np.unique(G[G >= 2]))
        print(f"      clusters per unit: {spread(lab)} with the attach, {spread(lab2)} without")
        check("NEGATIVE CONTROL: without the attach to locked units the units split over more clusters",
              spread(lab2) > spread(lab))

        r0 = run("--dump-coh", "0", "--hierarchy", "0", tag="fcl")
        check("--hierarchy 0 over an earlier run's tag removes its .clc/.clp (they would not match the new .clu)",
              r0.returncode == 0 and not os.path.exists(f"{base}.clc.standard.1.fcl")
              and not os.path.exists(f"{base}.clp.standard.1.fcl") and "removed" in r0.stderr)
        for bad, word in ((("--reassign-core", "0"), "--reassign-core"), (("--dump-coh", "1"), "--dump-coh"),
                          (("--lock-energy-q", "1.5"), "--lock-energy-q"), (("--k-min", "9", "--k-max", "4"), "--k-min")):
            rb = run(*bad, tag="bad", quiet=True)
            check(f"refused: {' '.join(bad)}", rb.returncode != 0 and word in rb.stderr
                  and not os.path.exists(f"{base}.clu.standard.1.bad"))

        # the FK_CLUSTER_* knobs: environment, then $FK_CONFIG, then the built-in default
        saved = dict(env)
        env["FK_CLUSTER_DUMP_COH"] = "0"
        rk = run(tag="knob")
        labk = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.knob", n_spikes=n)[1], np.int64)
        check("FK_CLUSTER_DUMP_COH=0 in the environment runs as --dump-coh 0", rk.returncode == 0 and np.array_equal(labk, lab))
        env["FK_CLUSTER_LAST_BAND"] = "sideways"
        rk2 = run(tag="knob2", quiet=True)
        check("NEGATIVE CONTROL: a knob value outside the choices stops the stage with the knob's name",
              rk2.returncode != 0 and "FK_CLUSTER_LAST_BAND" in rk2.stderr)
        env.clear(); env.update(saved)
        cfg = os.path.join(td, "fk.yaml")
        with open(cfg, "w") as fh:
            fh.write("FK_CLUSTER_DUMP_COH: 0\nFK_CLUSTER_X_LOCKED: 0.98,0.98,0.97\n")
        env["FK_CONFIG"] = cfg
        rk3 = run(tag="knob3")
        labk3 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.knob3", n_spikes=n)[1], np.int64)
        check("FK_CLUSTER_* in $FK_CONFIG sets the defaults",
              rk3.returncode == 0 and np.array_equal(labk3, lab))
        env.clear(); env.update(saved)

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
