"""fiber-recluster: Klusters' Recluster Against References, in rounds, with a windowed-xcorr check.

  * the POOL: a reference is pooled whole up to the cap (max(1000, 3 x the mixed cluster)); above it, its
    spikes inside the mixed cluster's time span, evenly thinned; with too few inside, the span widened to
    the nearest outside it (Data::createFeatureFileAgainst);
  * the REFERENCES of a mixed cluster (unit E, 100 spikes of unit B, 120 of unit G) include B's clean
    cluster, not the far unit C's, and come out exactly as they went in;
  * B's spikes leave it in a new cluster that the windowed xcorr MATCHES to B's cluster (kept apart,
    reported, doubtful cut); G's spikes match no cluster and go round again; E stays (>= 95 % pure);
  * NEGATIVE CONTROL: a clean cluster (unit D alone) keeps >= 95 % of its spikes -- the pieces the sorter
    cuts off it JOIN it again by the xcorr;
  * --sorter rkk (fiber-session's fine splitter) gives the same outcome; a mixed cluster's small pieces,
    together, are judged like a piece;
  * collisions: a cluster of C + another unit at +-4 samples survives the rounds messy; its spikes are
    ranked by the residual at their centre and the top ones form the collision cluster (doubtful
    `collision`), mostly collisions; a messy real cell (D) is not taken for collisions;
  * a cluster over --max-size is not reclustered; cluster 0, the noise cluster and --keep-ids pass through;
    --jobs 2 gives the labels of --jobs 1; --pairs names references; the doubtful list on disk.
Runs with fiber-kit's own KlustaKwik (--kk python), so it needs no binary.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_doubtful as fdb       # noqa: E402
from fiber_kit import fiber_recluster as frc      # noqa: E402
from fiber_kit import neuro_io as nio             # noqa: E402

fails = 0


def check(ok, what, extra=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what + ("" if ok or not extra else f"\n        {extra}"))
    fails += not ok


SR, NS, NC = 20000.0, 32, 4


def unit(shape_ch, t0, width):
    t = np.arange(NS, dtype=float)
    w = -np.exp(-0.5 * ((t - t0) / width) ** 2) + 0.35 * np.exp(-0.5 * ((t - t0 - 6) / (2 * width)) ** 2)
    return 400.0 * w[:, None] * np.asarray(shape_ch, float)[None, :]


def session():
    rng = np.random.default_rng(3)
    U = dict(E=unit([1.0, 0.7, 0.3, 0.1], 12, 1.6), B=unit([0.4, 1.0, 0.8, 0.2], 12, 2.6),
             C=unit([0.1, 0.2, 0.6, 1.0], 12, 1.2), D=unit([0.9, 0.2, 0.9, 0.1], 12, 2.0),
             G=unit([0.2, 0.9, 0.2, 0.9], 12, 1.4), H=unit([0.6, 0.1, 0.1, 0.8], 12, 3.2),
             J=unit([0.1, 0.1, 1.0, 0.3], 12, 2.0))
    rows = []
    for _ in range(120):                       # cluster 16: collisions -- C plus E, B or G at +-0-4 samples, 0.4-1x
        t = rng.uniform(0, 60 * 60 * SR)
        w = rng.uniform(0.92, 1.08) * U["C"] + rng.uniform(0.4, 1.0) * np.roll(U[str(rng.choice(["E", "B", "G"]))],
                                                                          int(rng.integers(-4, 5)), 0)
        rows.append((t, 16, w + rng.normal(0, 12, (NS, NC)), "CE"))
    for lab, u, n, gain in ((2, "E", 300, 1), (2, "B", 100, 1), (2, "G", 120, 1), (4, "B", 500, 1), (5, "C", 500, 1),
                            (6, "D", 400, 1), (1, "E", 150, 0.3), (0, "B", 40, 0.2), (7, "C", 200, 1), (8, "J", 6100, 1),
                            (10, "C", 40, 1), (11, "C", 40, 1), (12, "C", 40, 1), (13, "C", 40, 1),
                            (14, "H", 40, 1), (15, "H", 40, 1)):
        tt = rng.uniform(0, 60 * 60 * SR, n)
        g = gain * (rng.uniform(0.6, 1.4, n) if u == "D" else rng.uniform(0.92, 1.08, n))
        W = g[:, None, None] * U[u][None] + rng.normal(0, 12, (n, NS, NC))
        rows += [(t, lab, w, u) for t, w in zip(tt, W)]
    rows.sort(key=lambda r: r[0])
    res = np.array([r[0] for r in rows], np.int64)
    clu = np.array([r[1] for r in rows], np.int64)
    W = np.stack([r[2] for r in rows]).astype(np.float32)
    truth = np.array([r[3] for r in rows])
    return res, clu, W, truth


def main():
    # the pool's reference rule
    rt = np.arange(0, 10000, 2)                                     # 5000 spikes, times 0..9998
    check(frc.reference_cap(100) == 1000 and frc.reference_cap(700) == 2100, "cap: max(1000, 3 x the mixed cluster)")
    check(np.array_equal(frc.take_reference(rt[:800], 0, 50, 1000), np.arange(800)), "a reference under the cap is pooled whole")
    t = frc.take_reference(rt, 2000, 7998, 1000)                    # 3000 inside the span
    check(len(t) == 1000 and rt[t].min() >= 2000 and rt[t].max() <= 7998 and np.all(np.diff(t) >= 2),
          "above the cap: its spikes inside the mixed cluster's span, evenly thinned")
    t = frc.take_reference(rt, 5000, 5198, 1000)                    # 100 inside
    check(len(t) == 1000 and np.all(np.diff(t) == 1) and abs((2500 - t[0]) - (t[-1] + 1 - 2600)) <= 1,
          "too few inside: the span widened to the nearest outside it, on both sides")

    import inspect
    check(frc.chunk_arg("classic") == 0.0 and frc.chunk_arg("one") == 1e6 and frc.chunk_arg("sorter") is None
          and inspect.signature(frc.recluster).parameters["chunk_min"].default == 0.0,
          "KiloKlustaKwik's classic pass (-ChunkMinutes 0) is the default; one / sorter on request")
    calls = []
    class _R:
        returncode = 1; stdout = ""; stderr = ""
    _orig = frc.subprocess.run
    frc.subprocess.run = lambda cmd, **k: (calls.append(cmd), _R())[1]
    try:
        frc.run_kk(np.zeros((5, 3)), "/x/KiloKlustaKwik_cpu", 2, 12, 20000.0, 0.0, 15, 0)
    except RuntimeError:
        pass
    frc.subprocess.run = _orig
    cmd = calls[0] if calls else []
    check("-MaxPossibleClusters" in cmd and cmd[cmd.index("-MaxPossibleClusters") + 1] == "15" and "-MaxIter" not in cmd
          and cmd[cmd.index("-ChunkMinutes") + 1] == "0",
          f"KiloKlustaKwik gets -ChunkMinutes 0 -MaxPossibleClusters 15 and no -MaxIter by default ({' '.join(cmd[3:])})")
    res, clu, W, truth = session()
    F = frc.space_features("/nonexistent/x", 1, "stderiv_C5", res, W)
    check(F.shape == (res.size, NC * 3 + 1) and np.array_equal(F[:, -1], res),
          "features without a .fet or .pca: 3 components per channel, the time column last")
    kw = dict(kk="python", seed=0, keep_ids=(7,), Wt=W, peak=13, max_size=5000)
    rgr = np.random.default_rng(1)
    r4 = frc.channel_residual_variance(W, np.flatnonzero(clu == 4), rgr)
    r2 = frc.channel_residual_variance(W, np.flatnonzero(clu == 2), rgr)
    check(r4.max() <= 1.5 < r2.max(), f"good: a pure cluster's residual variance is <= 1.5 x noise on every channel "
                                      f"(max {r4.max():.2f}), the mixed one's is not (max {r2.max():.2f})")
    m2 = clu == 2
    new, rows, dbt = frc.recluster(clu, F, res, SR, jobs=1, clusters=[2], fold=False, **kw)
    r2 = [r for r in rows if r["mixed"] == 2 and r["round"] == 1]
    refs2 = {int(x.split(":")[0]) for x in r2[0]["references"].split(",")} if r2 else set()
    check(4 in refs2 and 7 not in refs2, f"the mixed cluster's references hold B's cluster, never a --keep-ids one ({sorted(refs2)})")
    check(np.array_equal(new[~m2], clu[~m2]), "the references (and every other cluster) come out as they went in")
    pooled = {int(x.split(":")[0]): int(x.split(":")[1]) for x in r2[0]["pooled"].split(",")} if r2 else {}
    want = {r: min(int((clu == r).sum()), frc.reference_cap(int(m2.sum()))) for r in refs2}
    check(pooled == want and bool(pooled), f"each reference pooled up to Klusters' cap ({pooled} vs {want})")
    kept = m2 & (new == 2)
    pur = (truth[kept] == "E").mean()
    held = (kept & (truth == "E")).sum() / (m2 & (truth == "E")).sum()
    check(pur >= 0.95 and held >= 0.85, f"what stays is E ({pur:.1%} pure, {held:.1%} of E)")
    mB = [r for r in rows if r["action"] == "matches 4"]
    nB = sum((m2 & (truth == "B") & (new == r["piece"])).sum() for r in mB)
    check(nB >= 0.8 * (m2 & (truth == "B")).sum() and all(float(r["xcorr"]) >= 0.98 for r in mB),
          f"B's spikes leave it in a new cluster the windowed xcorr matches to B's cluster 4 ({nB} of 100)")
    gid = np.unique(new[m2 & (truth == "G")], return_counts=True)
    g_main = int(gid[0][np.argmax(gid[1])])
    g_rows = [r for r in rows if r["piece"] == g_main]
    check(g_main != 2 and gid[1].max() >= 0.8 * 120 and any(r["action"] == "unmatched" for r in g_rows)
          and any(d["cluster"] == g_main and d["kind"] == "cut" for d in dbt),
          f"G's spikes (no cluster of their own) match none and, clean, stay a cluster of their own (cluster {g_main}, doubtful cut)")
    listed = {d["cluster"]: d for d in dbt}
    madeids = set(np.unique(new[new != clu]).tolist())
    check(madeids == set(listed) and all(d["source"] == 2 and d["kind"] in ("cut", "dirty") for d in dbt),
          "every new cluster is in the doubtful list (source = the mixed cluster)")
    check(not (madeids & set(np.unique(clu).tolist())), "the new clusters take ids no input cluster had")

    pcs = []
    nf, rf, df = frc.recluster(clu, F, res, SR, jobs=1, clusters=[2], pieces_out=pcs, **kw)   # --fold, the default
    inB = (m2 & (truth == "B") & (nf == 4)).sum()
    check(inB >= 80 and any(r["action"] == "folded into 4" for r in rf) and np.array_equal(nf[~m2], clu[~m2]),
          f"--fold (default): B's spikes are folded into B's cluster 4 ({inB} of 100); every other cluster's spikes stay put")
    check(np.array_equal(nf[m2 & (truth == "G")], new[m2 & (truth == "G")]) and np.array_equal(nf[kept], new[kept]),
          "--fold changes nothing but the matched piece: E stays, G goes round again as before")
    check(not any(d["cluster"] == r["piece"] for d in df for r in rf if r["action"].startswith("folded")),
          "a folded piece is not in the doubtful list")
    child, parent = frc.hierarchy(clu, pcs[0], nf)
    lut = np.zeros(max(parent) + 1, np.int64)
    for c_, f_ in parent.items():
        lut[c_] = f_
    fold_child = np.unique(child[m2 & (nf == 4)])
    check(np.array_equal(np.where(child > 0, lut[child], 0), nf) and len(np.unique(child[clu == 4])) == 1
          and fold_child.size == 1 and fold_child[0] != child[clu == 4][0] and parent[int(fold_child[0])] == 4,
          "hierarchy: parent(child) is the .clu; the folded piece is a child of its own under B's cluster")

    p = dict(Wt=W, tcap=800, win=frc.hamming_window(NS, 13, 6), shift=4, xthr=0.98,
             refrac=frc.fcg.refrac_samples(2.0, SR))
    rng = np.random.default_rng(5)
    c6r = np.flatnonzero(clu == 6)
    part = np.sort(rng.choice(c6r, len(c6r) * 3 // 10, replace=False))
    lab = clu.copy(); lab[part] = 99
    k, sc, _ = frc.check_piece(part, lab, res, W, 99, [2, 4, 5, 6, 8], p, rng, {})
    bpart = np.flatnonzero(m2 & (truth == "B"))
    lab2 = clu.copy(); lab2[bpart] = 99
    kb, scb, _ = frc.check_piece(bpart, lab2, res, W, 99, [2, 5, 6, 8], p, rng, {})
    check(k == 6 and kb == -1, f"windowed xcorr: a random 30 % of a clean cluster matches it ({k}, {sc:.4f}); "
                               f"B's spikes match no cluster without B's ({kb}, {scb:.4f})")

    collo = []
    na, ra, da = frc.recluster(clu, F, res, SR, jobs=1, collisions_out=collo, **kw)
    ce = truth == "CE"
    cid = collo[0]["cluster"] if collo else None
    check(cid is not None and (na[ce] == cid).mean() >= 0.3 and (truth[na == cid] == "CE").mean() >= 0.6
          and any(d["cluster"] == cid and d["kind"] == "collision" for d in da),
          f"collisions: of the cluster of collisions (C + E, B or G) {(na[ce] == cid).mean():.0%} go to the collision cluster "
          f"{cid} (doubtful `collision`), which holds {int((na == cid).sum())} spikes "
          f"({(truth[na == cid] == 'CE').mean() if cid is not None and (na == cid).any() else 0:.0%} collisions)")
    rk = collo[0]["rows"] if collo else []
    check(rk and all(float(rk[i]["score"]) >= float(rk[i + 1]["score"]) for i in range(len(rk) - 1))
          and all((float(r["score"]) >= collo[0]["threshold"]) == bool(r["collision"]) for r in rk),
          "the ranking: every candidate, by score; the collision cluster is exactly those at or above the threshold")
    g4 = np.flatnonzero(clu == 4)
    Tg = [frc.template(W, np.flatnonzero(clu == k), 800, np.random.default_rng(0)) for k in (4, 5, 8)]
    nz = frc.channel_noise(W, np.flatnonzero(np.isin(clu, [4, 5, 8])), np.random.default_rng(0))
    s_clean = frc.center_scores(W[np.flatnonzero(clu == 5)], np.tile([1, 0, 2], ((clu == 5).sum(), 1)), Tg, nz, 13, 6)[0]
    s_coll = frc.center_scores(W[ce], np.tile([1, 0, 2], (ce.sum(), 1)), Tg, nz, 13, 6)[0]
    check(np.quantile(s_clean, 0.99) < np.median(s_coll),
          f"the centre residual: collisions' median {np.median(s_coll):.1f} above the clean spikes' 99th percentile "
          f"{np.quantile(s_clean, 0.99):.1f}")
    frag = np.isin(clu, [10, 11, 12, 13])
    grp = [r for r in ra if r["action"].startswith("grouped into") and r["piece"] in (10, 11, 12, 13)]
    check(len(grp) >= 3 and (na[frag] == 5).mean() >= 0.9,
          f"four messy fragments of C (40 spikes each) are grouped, reclustered and folded into C's cluster 5 "
          f"({(na[frag] == 5).mean():.0%})")
    hg = {r["mixed"] for r in ra if r["action"].startswith("grouped into") and r["piece"] in (14, 15)}
    check(not any(r["action"].startswith("grouped into") and r["piece"] in (14, 15) and r["mixed"] in (10, 11, 12, 13)
                  for r in ra) and len(np.unique(na[np.isin(clu, [14, 15])])) == 1,
          f"the two fragments of H group with each other only ({sorted(hg)})")
    c6 = clu == 6
    check((na[c6] == 6).mean() >= 0.95,
          f"NEGATIVE CONTROL: the clean cluster keeps {(na[c6] == 6).mean():.1%} of its spikes "
          f"({sum(1 for r in ra if r['mixed'] == 6 and r['action'].startswith('joined'))} pieces joined it again)")
    check(np.array_equal(na[clu == 8], clu[clu == 8]) and not any(r["mixed"] == 8 for r in ra),
          "a cluster over --max-size is not reclustered")
    check(np.array_equal(na[clu <= 1], clu[clu <= 1]) and np.array_equal(na[clu == 7], clu[clu == 7]),
          "cluster 0, the noise cluster and --keep-ids pass through")
    nr, rr_, _ = frc.recluster(clu, F, res, SR, jobs=1, sorter="rkk", W=W, **kw)
    check((truth[m2 & (nr == 2)] == "E").mean() >= 0.95 and (m2 & (truth == "B") & (nr == 4)).sum() >= 80
          and (nr[frag] == 5).mean() >= 0.9 and (nr[c6] == 6).mean() >= 0.95,
          f"--sorter rkk (fiber-session's realign loop): E stays pure, B's spikes go to 4, C's fragments to 5 "
          f"({(nr[frag] == 5).mean():.0%}), the clean cluster keeps {(nr[c6] == 6).mean():.0%}")
    nj, _, _ = frc.recluster(clu, F, res, SR, jobs=2, **kw)
    _ = g4
    check(np.array_equal(nj, na), "--jobs 2 gives the labels of --jobs 1")
    npr, rp, _ = frc.recluster(clu, F, res, SR, jobs=1, pairs={2: [5]}, rounds=1, **kw)
    check({r["mixed"] for r in rp} == {2} and all(r["references"] == "5" for r in rp)
          and np.array_equal(npr[~m2], clu[~m2]), "--pairs: the named mixed cluster against the named references only")

    # the stage end to end on disk
    with tempfile.TemporaryDirectory() as d:
        base = os.path.join(d, "rc")
        res.tofile(base + ".res.1")
        nio.write_spk(base, 1, np.rint(W).astype(np.int16), variant="stderiv_C5")
        nio.write_clu(base, 1, clu, variant="stderiv_C5", tag="X")
        fdb.write(base, 1, "stderiv_C5", "X", [dict(cluster=6, kind="dirty", source=6, n=int(c6.sum()))])
        with open(base + ".yaml", "w") as fh:
            fh.write(f"acquisitionSystem: {{nBits: 16, nChannels: {NC}, samplingRate: {int(SR)}}}\n"
                     f"spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2, 3]\n      nSamples: {NS}\n"
                     "      peakSampleIndex: 13\n")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = frc.main([base, "1", "--in", "X", "--method", "stderiv_C5", "--kk", "python", "--doubtful",
                           "--jobs", "1", "--rounds", "1"])
        out = nio.read_clu_file(nio.session_path(base, "clu", 1, variant="stderiv_C5", tag="X_recluster"),
                                n_spikes=res.size)[1]
        dl = fdb.read(base, 1, "stderiv_C5", "X_recluster") or {}
        from fiber_kit.fiber_refiberize import FiberHierarchy
        hh = FiberHierarchy.load(base, 1, variant="stderiv_C5", tag="X_recluster")
        check(not hh.validate(out) and np.array_equal(hh.refiberize(renumber=False)[0], out),
              "the stage writes .clu + .clc + .clp, nested and agreeing")
        rep = open(nio.session_path(base, "recluster", 1, variant="stderiv_C5", tag="X_recluster") + ".tsv").read()
        mixed_on_disk = {int(l.split("\t")[1]) for l in rep.split("\n")[1:] if l.strip()}
        check(rc == 0 and out.size == res.size and mixed_on_disk == {6} and 6 in dl
              and set(np.unique(out[out != clu]).tolist()) <= set(dl) and np.array_equal(out[clu != 6], clu[clu != 6]),
              "fiber-recluster --in X --doubtful: only the doubtful cluster, <in>_recluster, its report, the list carried",
              err.getvalue()[-600:])
    print("test_recluster:", "PASS" if not fails else f"{fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
