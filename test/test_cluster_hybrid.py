"""fiber-cluster: the hybrid feature space and the per-band realign (0.112.0).

Synthetic windows (the units of test_clean.py, 52 x 8); the "stderiv" windows are the raw ones'
time derivative, a stand-in with the property that matters here: another waveform of the same spikes,
on the same rows.  The two .pca are fitted on them and written as the session's.

Hybrid (fiber_cluster.Hybrid):
  * its features are the two projections side by side -- [standard of the raw windows | stderivex of
    the stderiv windows] -- and equal fiber_pca.project on each basis;
  * select keeps --hybrid-n features and prefers the informative ones: features that are pure noise
    (a channel no unit is on) are kept less often than their share;
  * NEGATIVE CONTROL  n_keep >= the number of features keeps all of them.

Realign (BandSorter.realign_band), on components with a known per-spike jitter:
  * in a band that is not the last the shifts are found in the STDERIV windows, in the last band in
    the RAW windows (rec['realign_space']); the jitter is recovered (rms of shift + jitter well under
    the jitter's own) and the raw window, the stderiv window and the features of the realigned spikes
    are replaced, the stored arrays left as they were;
  * NEGATIVE CONTROL  spikes that already have a label keep their windows and their shift (0);
    without a jitter the shifts stay small.

Post-operation realign (BandSorter.postop, --realign postop):
  * every cluster handed over is realigned whole, spikes that already have a label included, in the
    stderiv windows;  NEGATIVE CONTROL  a cluster above --realign-max-n is left as it is; in the other
    realign modes postop does nothing;
  * through the stage every band reports realigned spikes and the result nests.

Through the stage:
  * with the stderiv .spk and both .pca and --realign all: the log names the hybrid and each band's
    realign space, the last band's being raw; the result nests; --realign low realigns the last
    band only;
  * NEGATIVE CONTROL  without the .pca the stage says "hybrid OFF" and sorts as before; --hybrid 0
    says nothing of it; --realign off realigns nothing;
  * --hybrid-space standard: the standard features alone (NEGATIVE CONTROL: both).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from fiber_kit import fiber_cluster as fc      # noqa: E402
from fiber_kit import fiber_pca as fpca        # noqa: E402
from fiber_kit import fiber_polish as fpol     # noqa: E402
from fiber_kit import neuro_io as nio          # noqa: E402
import test_clean as TC                        # noqa: E402

SR, NS, NC = TC.SR, TC.NS, TC.NC
YAML = ("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
        "spikeDetection:\n  channelGroups:\n"
        "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 52\n      peakSampleIndex: 26\n      nFeatures: 3\n")
RS, D2U = 14, 25                                # the PCA window of the synthetic bases


def deriv(W):
    return np.gradient(np.asarray(W, np.float64), axis=1) * 3.0


def basis(W, ncomp):
    means, evec = fpca.fit_basis(fpca.extract_windows(W, RS, D2U), nComp=ncomp)
    return dict(means=means, evec=evec, recShift=RS, data2use=D2U, centered=0)


def main():
    ok = 0

    def check(name, cond, extra=""):
        nonlocal ok
        assert cond, f"{name} {extra}"
        ok += 1
        print(f"  ok  {name}")

    rng = np.random.default_rng(0)
    temps = [TC.template(40, 420), TC.template(100, 520, 1.3), TC.template(160, 380), TC.template(70, 300, 0.7)]
    per = 700
    clean = np.concatenate([TC.spikes(rng, t, per) for t in temps])
    unit = np.repeat(np.arange(len(temps)), per)
    n = len(clean)
    jit = rng.uniform(-2.0, 2.0, n)                                   # each spike stored `jit` samples late
    Wf = fpol.shift_windows(clean, -jit)
    W = np.clip(np.rint(Wf), -32768, 32767).astype(np.int16); W[W == 0] = 1
    Ws = np.clip(np.rint(deriv(W)), -32768, 32767).astype(np.int16)
    b_std, b_ex = basis(W, 3), basis(Ws, 4)
    T = np.sort(rng.choice(int(3600 * SR), n, replace=False)).astype(np.int64)

    # ── hybrid features ──
    hyb = fc.Hybrid(b_std, b_ex)
    F = hyb.full(W[:200], Ws[:200])
    a = fpca.project(fpca.extract_windows(W[:200], RS, D2U), b_std)
    b = fpca.project(fpca.extract_windows(Ws[:200], RS, D2U), b_ex)
    check("hybrid features = [standard of raw | stderivex of stderiv], the .pca projections (24 + 32)",
          F.shape == (200, 56) and np.allclose(F[:, :24], a) and np.allclose(F[:, 24:], b) and len(hyb.names) == 56)
    sel, score = hyb.select(W, Ws, np.arange(n), 24, seed=0, min_n=60)
    check("select keeps --hybrid-n features, sorted, and the features follow it", len(sel) == 24 and (np.diff(sel) > 0).all()
          and hyb.features(W[:50], Ws[:50]).shape == (50, 24) and np.allclose(hyb.features(W[:50], Ws[:50]), F[:50][:, sel]))
    h2 = fc.Hybrid(b_std, b_ex)
    s2, _ = h2.select(W, Ws, np.arange(n), 56, seed=0)
    check("NEGATIVE CONTROL: n_keep >= the features keeps all 56", len(s2) == 56)

    # ── realign ──
    def sorter(lab=None):
        h = fc.Hybrid(b_std, b_ex); h.sel = sel
        s = fc.BandSorter(W, h.all_features(W, Ws), T, SR, 26, Wq=Ws, hybrid=h, realign="all")   # not postop
        if lab is not None:
            s.lab[:] = lab
        return s
    comps = [np.flatnonzero(unit == u) for u in range(len(temps))]
    for raw_space, name in ((False, "stderiv"), (True, "raw")):
        s = sorter(); rec = {}
        f0 = s.F.copy()
        moved = s.realign_band(comps, 1, raw_space, rec)
        # stored `jit` late -> the aligner must move each spike back: shift + jit is constant per component
        resid = np.concatenate([(s.tshift[c] - jit[c]) - np.median(s.tshift[c] - jit[c]) for c in comps])
        print(f"      {name}: rms jitter {jit.std():.2f} -> rms residual {resid.std():.2f} samples")
        check(f"the {name} space: every spike realigned, the space recorded", moved == n and rec["realign_space"] == name
              and rec["realigned"] == n)
        check(f"... the known jitter is recovered (residual under a third of it)", resid.std() < jit.std() / 3)
        check("... raw windows, stderiv windows and features replaced; the stored arrays untouched",
              not np.array_equal(s.W, W) and not np.array_equal(s.Wq, Ws) and not np.allclose(s.F, f0)
              and s.W0 is W and s.Wq0 is Ws
              and np.allclose(s.F[:300], s.hyb.features(s.W[:300], s.Wq[:300])))
        tight = lambda X, c: float(np.mean((np.asarray(X[c], float) - np.median(np.asarray(X[c], float), 0)) ** 2))  # noqa: E731
        check("... the components are tighter about their median than as stored",
              all(tight(s.W, c) < tight(W, c) for c in comps))
    lab = np.zeros(n, np.int64); lab[comps[0]] = 7
    s = sorter(lab); rec = {}
    s.realign_band(comps, 2, False, rec)
    check("NEGATIVE CONTROL: spikes labelled in a higher band keep their windows and a zero shift",
          not s.tshift[comps[0]].any() and np.array_equal(s.W[comps[0]], W[comps[0]]) and rec["realigned"] == n - per)
    Wn = np.clip(np.rint(clean), -32768, 32767).astype(np.int16)
    s = fc.BandSorter(Wn, hyb.all_features(Wn, Ws), T, SR, 26, Wq=np.clip(np.rint(deriv(Wn)), -32768, 32767).astype(np.int16),
                      hybrid=hyb, realign="all")
    s.realign_band(comps, 1, False, {})
    check("NEGATIVE CONTROL: without a jitter the shifts stay small (rms < 0.3 samples)", s.tshift.std() < 0.3,
          f"{s.tshift.std():.2f}")

    # ── post-operation realign (--realign postop) ──
    def psorter(**kw):
        h = fc.Hybrid(b_std, b_ex); h.sel = sel
        return fc.BandSorter(W, h.all_features(W, Ws), T, SR, 26, Wq=Ws, hybrid=h, realign="postop", **kw)
    s = psorter(); rec = {}
    lab0 = np.zeros(n, np.int64); lab0[comps[0]] = 7; s.lab[:] = lab0          # a cluster that already has a label
    moved = s.postop(comps, rec)
    resid = np.concatenate([(s.tshift[c] - jit[c]) - np.median(s.tshift[c] - jit[c]) for c in comps])
    check("postop realigns every given cluster WHOLE, labelled spikes included, in the stderiv windows",
          moved == n and s.tshift[comps[0]].any() and rec["realign_space"] == "stderiv" and resid.std() < jit.std() / 3)
    check("the default has no size limit (FK_CLUSTER_REALIGN_MAX_N 0)", psorter().p["realign_max_n"] == 0)
    s = psorter(realign_max_n=per - 1); rec = {}
    check("NEGATIVE CONTROL --realign-max-n: a cluster above the limit is left as it is",
          s.postop(comps, rec) == 0 and not s.tshift.any() and np.array_equal(s.W, W))
    s = sorter(); rec = {}
    check("NEGATIVE CONTROL: postop does nothing in the other realign modes", s.postop(comps, rec) == 0 and not s.tshift.any())
    s = psorter(); s.postop(comps, {})
    Fz = s.zscore(np.arange(n))
    check("zscore gives the standardized features as they are after the realign",
          np.allclose(Fz.mean(0), 0, atol=1e-6) and np.allclose(Fz.std(0), 1, atol=1e-3)
          and np.allclose(Fz * (s.F.std(0) + 1e-9) + s.F.mean(0), s.F))

    # ── through the stage ──
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "syn")
        T.tofile(f"{base}.res.1"); W.tofile(f"{base}.spk.standard.1"); Ws.tofile(f"{base}.spk.stderiv.1")
        with open(f"{base}.yaml", "w") as f:
            f.write(YAML)
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["FK_CONFIG"] = os.devnull
        env["PYTHONPATH"] = os.path.join(HERE, "..", "src")

        def stage(tag, *args):
            r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cluster", base, "1", "--clu-method", "stderiv",
                                "--fet", "", "--out-tag", tag, "--bands", "2", "--k-min", "4", *args],
                               capture_output=True, text=True, env=env)
            rd = lambda k: np.asarray(nio.read_clu_file(nio.session_path(base, k, 1, variant="stderiv", tag=tag))[1], np.int64)  # noqa: E731
            return r, ((rd("clu"), rd("clc"), rd("clp")) if r.returncode == 0 else None)
        r, _ = stage("nopca")
        check("NEGATIVE CONTROL: without the .pca the stage says hybrid OFF and sorts as before",
              r.returncode == 0 and "hybrid OFF" in r.stderr and "| realigned " not in r.stderr, r.stderr[-500:])
        fpca.write_pcad(f"{base}.pca.standard.1", b_std["means"], b_std["evec"], RS)
        fpca.write_pcad(f"{base}.pca.stderivex.1", b_ex["means"], b_ex["evec"], RS)
        r, out = stage("hyb", "--realign", "all", "--hybrid-space", "both")
        lines = [ln for ln in r.stderr.splitlines() if "| realigned " in ln]
        check("with the stderiv .spk and both .pca, --realign all: the hybrid runs and each band is realigned",
              r.returncode == 0 and "hybrid: " in r.stderr and "hybrid OFF" not in r.stderr and len(lines) == 2,
              r.stderr[-700:])
        check("... the first band in the stderiv windows, the last in the raw windows",
              "in the stderiv windows" in lines[0] and "in the raw windows" in lines[1])
        r2, _ = stage("low", "--realign", "low", "--hybrid-space", "both")
        l2 = [ln for ln in r2.stderr.splitlines() if "| realigned " in ln]
        check("--realign low: only the last band is realigned, in the raw windows",
              r2.returncode == 0 and len(l2) == 1 and "in the raw windows" in l2[0] and "band 2" in l2[0], r2.stderr[-500:])
        clu, clc, clp = out
        check("... the result nests", all(len(np.unique(clu[clc == k])) == 1 and clp[k - 1] == clu[clc == k][0]
                                          for k in np.unique(clc)))
        r, _ = stage("h0", "--hybrid", "0")
        check("NEGATIVE CONTROL --hybrid 0: no hybrid, no realign", r.returncode == 0 and "hybrid" not in r.stderr
              and "| realigned " not in r.stderr)
        r, _ = stage("r0", "--realign", "off")
        check("NEGATIVE CONTROL --realign off: the hybrid runs, nothing is realigned",
              r.returncode == 0 and "hybrid: " in r.stderr and "| realigned " not in r.stderr)
        r, _ = stage("std", "--hybrid-space", "standard", "--realign", "all")
        check("--hybrid-space standard: the mixture runs on the 24 standard features alone, and still realigns",
              r.returncode == 0 and "24 standard + 0 " in r.stderr and "the standard features alone" in r.stderr
              and len([ln for ln in r.stderr.splitlines() if "| realigned " in ln]) == 2, r.stderr[-500:])
        check("NEGATIVE CONTROL --hybrid-space both: features of both spaces", " + 0 " not in r2.stderr and "hybrid: " in r2.stderr)
        r, outp = stage("po")                                  # the defaults: postop, the standard features
        lp = [ln for ln in r.stderr.splitlines() if "| realigned " in ln]
        check("the defaults (--realign postop, --hybrid-space standard): every band reports spikes realigned in "
              "the stderiv windows; the result nests",
              r.returncode == 0 and "after every operation" in r.stderr and "24 standard + 0 " in r.stderr and len(lp) == 2
              and all("in the stderiv windows" in ln for ln in lp)
              and all(len(np.unique(outp[0][outp[1] == k])) == 1 for k in np.unique(outp[1])), r.stderr[-600:])
        r, _ = stage("bad2", "--realign-max-n", "5")
        check("--realign-max-n 5 is refused by name", r.returncode != 0 and "--realign-max-n" in r.stderr)
        r, _ = stage("bad", "--hybrid-n", "1")
        check("--hybrid-n 1 is refused by name", r.returncode != 0 and "--hybrid-n" in r.stderr)
    print(f"test_cluster_hybrid: {ok} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
