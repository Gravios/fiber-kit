"""morpho_pack: a volume of cells around the shank (0.118.0).

  * placement: the count the density gives, inside the cylinder and the band, outside the shank,
    no two centres nearer than min_dist; a density that cannot be packed is refused and density 0
    gives no cell (negative controls);
  * background_cov is Campbell's theorem: it equals the covariance of simulated Poisson trains of
    the same waveforms; twice the rate is twice the covariance; a masked cell does not count;
  * compare_cov / fit_cov: a covariance against itself, against a scaled copy, against the cells'
    pattern plus uniform noise (recovered), and against pure uniform noise (no cell share);
  * census: an undetectable cell, two identical cells (look-alikes, error 0.5), two different ones;
  * solve_noise: detectable cells leave the background; a high floor leaves none detectable; with
    no floor and one cell nothing is left; calibrate_floor finds the floor for a count, or nan;
  * footprints: a nearer cell is larger, and the sub-command writes its three files.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_pack as mp      # noqa: E402

fails = 0
STAG = np.array([[-20.7, 0], [16.6, 20], [-16.6, 40], [12.7, 60], [-12.7, 80], [8.6, 100], [-8.6, 120], [0, 140]], float)


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def swc(path):
    rows = [(1, 1, 0, 0, 0, 7.0, -1)]
    k = 2; parent = 1
    for i in range(30):
        rows.append((k, 4, 0, 10.0 * (i + 1), 0, 1.6 - 0.035 * i, parent)); parent = k; k += 1
    parent = 1
    for i in range(8):
        rows.append((k, 2, 0, -10.0 * (i + 1), 0, 0.4, parent)); parent = k; k += 1
    with open(path, "w") as fh:
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")


def main():
    rng = np.random.default_rng(0)
    # ── placement ──
    n = mp.n_expected(272400.0, 100.0, 60.0)
    check(abs(n - 272400e-9 * np.pi * 1e4 * 60) < 1e-9 and 500 < n < 520, f"n_expected: {n:.0f} cells in r = 100 um, 60 um band")
    pos = mp.place(272400.0, 100.0, 60.0, 50.0, x_centre=19.0, min_dist=10.0, rng=rng)
    check(len(pos) == round(n), "place: the count the density gives")
    check(np.all(np.hypot(pos[:, 0] - 19.0, pos[:, 2]) <= 100.0 + 1e-9) and np.all(np.abs(pos[:, 1] - 50.0) <= 30.0 + 1e-9), "place: inside the cylinder and the band")
    check(not np.any((np.abs(pos[:, 2]) < 15.0) & (np.abs(pos[:, 0] - 19.0) < 30.0)), "place: no soma inside the shank")
    d = np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(2)); np.fill_diagonal(d, np.inf)
    check(d.min() >= 10.0, f"place: no two centres nearer than 10 um (nearest {d.min():.1f})")
    p0 = mp.place(272400.0, 100.0, 60.0, 50.0, min_dist=0.0, rng=np.random.default_rng(1))
    d0 = np.sqrt(((p0[:, None] - p0[None]) ** 2).sum(2)); np.fill_diagonal(d0, np.inf)
    check(d0.min() < 10.0, "place: without min_dist some centres ARE nearer (negative control)")
    try:
        mp.place(272400.0, 60.0, 60.0, 50.0, min_dist=40.0, rng=rng, max_tries=20); ok = False
    except ValueError:
        ok = True
    check(ok, "place: a density that cannot be packed is refused")
    check(len(mp.place(0.0, 100.0, 60.0, 50.0, rng=rng)) == 0, "place: density 0, no cell")
    r = mp.rates(20000, 0.5, 1.0, rng)
    check(abs(np.median(r) - 0.5) < 0.03 and r.min() > 0, "rates: log-normal with the given median")

    # ── Campbell ──
    nc, nt, nch, sr, T = 12, 20, 3, 1000.0, 1500.0
    V = rng.normal(0, 1, (nc, nt, nch)) * np.hanning(nt)[None, :, None]
    rate = rng.uniform(5, 40, nc)
    x = np.zeros((int(T * sr) + nt, nch))
    for i in range(nc):
        for t in rng.integers(0, int(T * sr), rng.poisson(rate[i] * T)):
            x[t:t + nt] += V[i]
    emp = np.cov(x[nt:-nt].T); C = mp.background_cov(V, rate, sr)
    err = np.abs(emp - C).max() / np.abs(C).max()
    check(err < 0.05, f"background_cov equals the covariance of simulated Poisson trains (largest deviation {100 * err:.1f} %)")
    check(np.allclose(mp.background_cov(V, 2 * rate, sr), 2 * C), "twice the rate, twice the covariance")
    m = np.ones(nc, bool); m[0] = False
    C1 = mp.background_cov(V, rate, sr, m)
    check(np.allclose(C - C1, mp.background_cov(V[:1], rate[:1], sr)), "a masked cell does not count")
    Cw = mp.background_cov(V[:, ::-1], rate, sr)
    check(np.allclose(Cw, C), "time-reversed waveforms give the same covariance (it holds no timing)")
    sh = mp.cov_by_distance(V, rate, sr, np.arange(nc) * 10.0, np.array([0, 55, np.inf]))
    check(abs(sh.sum() - 1) < 1e-9 and len(sh) == 2, "cov_by_distance: shares add to one")

    G = mp.cell_cov(V, sr)
    check(np.allclose(np.tensordot(rate, G, 1), C), "cell_cov: the background is the rate-weighted sum of the cells' own covariances")

    # ── cells on and off ──
    Gb = np.tile(np.eye(3)[None], (400, 1, 1)); rb = np.ones(400)
    m1 = mp.moments(Gb, rb, np.full(400, 1.0), 300, np.random.default_rng(0))
    m15 = mp.moments(Gb, rb, np.full(400, 0.15), 300, np.random.default_rng(0))
    check(np.allclose(m1, 1.0), "moments: cells that are always on give the same background every moment (negative control)")
    expect = np.sqrt((1 - 0.15) / (0.15 * 400))
    check(abs(m15.mean() - 1) < 0.03 and abs(m15.std() - expect) < 0.25 * expect, f"moments: 15 % on at once, the same average and a swing of {m15.std():.3f} (binomial: {expect:.3f})")
    mk = np.zeros(400, bool); mk[:40] = True
    check(mp.moments(Gb, rb, np.full(400, 0.15), 300, np.random.default_rng(0), mk).std() > 2 * m15.std(), "moments: fewer cells, larger swing")
    r_e = mp.rates(20000, 0.5, 1.0, np.random.default_rng(0), ever=0.4)
    check(abs((r_e > 0).mean() - 0.4) < 0.02 and abs(np.median(r_e[r_e > 0]) - 0.5) < 0.04, "rates: a share that never fires, the others unchanged")

    # ── comparing covariances ──
    c = mp.compare_cov(C, C)
    check(abs(c["shape_r"] - 1) < 1e-9 and abs(c["scale"] - 1) < 1e-9, "compare_cov: a covariance against itself")
    check(abs(mp.compare_cov(C, 7 * C)["scale"] - 7) < 1e-9 and abs(mp.compare_cov(C, 7 * C)["shape_r"] - 1) < 1e-9, "compare_cov: scale apart, same shape")
    A = rng.normal(0, 1, (8, 8)); M = A @ A.T; P = rng.normal(0, 1, (8, 8)); Q = P @ P.T
    check(mp.compare_cov(M, Q)["shape_r"] < 0.8, "compare_cov: an unrelated covariance is not alike (negative control)")
    f = mp.fit_cov(M, 3.0 * M + 5.0 * np.eye(8))
    check(abs(f["a"] - 3) < 1e-6 and abs(f["b"] - 5) < 1e-6 and f["r2"] > 0.999999, "fit_cov recovers the pattern's scale and the uniform noise")
    check(abs(f["cell_share"] - 3 * np.trace(M) / (3 * np.trace(M) + 40)) < 1e-6, "fit_cov: the share is the pattern's part of the variance")
    fi = mp.fit_cov(M, np.eye(8))
    check(fi["b"] > 0 and fi["cell_share"] < 0.5, f"fit_cov: uniform noise alone goes mostly to the uniform term (cell share {fi['cell_share']:.2f}; negative control)")

    # ── census ──
    w = np.zeros((32, 4)); w[:, 0] = -np.exp(-0.5 * ((np.arange(32) - 13) / 2.0) ** 2)
    w2 = np.roll(w, 2, axis=1)
    W = np.stack([10 * w, 10 * w, 10 * w2, 2 * w])
    cen = mp.census(W, 1.0, k_detect=4.0, d_min=4.0)
    check(list(cen["detectable"]) == [True, True, True, False], "census: 10 sd cells are detectable, a 2 sd cell is not")
    check(cen["nn"][0] == 1 and cen["nn_d"][0] < 1e-9 and abs(cen["nn_err"][0] - 0.5) < 1e-9 and not cen["separable"][0], "census: two identical cells are look-alikes, error 0.5")
    check(cen["separable"][2] and cen["nn_d"][2] > 10, "census: the cell on other channels is separable")
    check(np.isnan(cen["nn_d"][3]) and cen["nn"][3] == -1, "census: an undetectable cell has no neighbour")
    check(not mp.census(W, 100.0)["detectable"].any(), "census: nothing is detectable in large noise (negative control)")

    # ── the background's own level ──
    Vs = np.zeros((5, 32, 4), np.float32); amps = [40, 20, 3, 2, 1]
    for i, a in enumerate(amps):
        Vs[i] = a * np.roll(w, i % 4, axis=1)
    p = dict(pos=np.zeros((5, 3)), V=Vs, W=Vs, rate=np.full(5, 5.0))
    sd, Cb, det, hit = mp.solve_noise(p, 1000.0, thermal_sd=1.0)
    check(list(det) == [True, True, False, False, False] and not hit, "solve_noise: the large cells are detectable, the small ones are the background")
    check(np.allclose(Cb, mp.background_cov(Vs, p["rate"], 1000.0, ~det) + np.eye(4)), "solve_noise: the covariance is the undetectable cells plus the floor")
    check(not mp.solve_noise(p, 1000.0, thermal_sd=1e3)[2].any(), "solve_noise: under a high floor nothing is detectable (negative control)")
    one = dict(pos=np.zeros((1, 3)), V=Vs[:1], W=Vs[:1], rate=np.ones(1))
    check(mp.solve_noise(one, 1000.0, thermal_sd=0.0)[3], "solve_noise: one cell and no floor leaves no background, and says so")
    th = mp.calibrate_floor(Vs, Vs, p["rate"], 1000.0, n_ref=2, k_ref=10.0)
    s_at = mp.snr_all(Vs, Vs, p["rate"], 1000.0, th)[0]; s_up = mp.snr_all(Vs, Vs, p["rate"], 1000.0, th * 1.05)[0]
    check(np.isfinite(th) and (s_at >= 10).sum() >= 2 and (s_up >= 10).sum() < 2, f"calibrate_floor: the floor at which 2 cells reach 10 sds ({th:.2f})")
    check(np.isnan(mp.calibrate_floor(Vs, Vs, p["rate"], 1000.0, n_ref=6, k_ref=10.0)), "calibrate_floor: more cells than there are -> nan")

    with tempfile.TemporaryDirectory() as tmp:
        cell = os.path.join(tmp, "cell.swc"); swc(cell)
        src = mp.simulate_sources([cell])
        pos = np.array([[0.0, 60.0, 20.0], [0.0, 60.0, 60.0], [0.0, 60.0, -20.0]])
        V, W = mp.footprints(src, np.zeros(3, int), np.zeros(3), pos, STAG, lo=800.0)
        a, ch = mp.amplitude(W)
        check(a[0] > 2 * a[1] > 0, f"footprints: at 20 um the cell is larger than at 60 um ({a[0]:.0f} against {a[1]:.0f} uV)")
        check(abs(a[2] - a[0]) < 0.05 * a[0], "footprints: behind the shank is the mirror image (the shank is not modelled)")
        check(V.shape[0] == 3 and V.shape[2] == 8 and W.shape == (3, 32, 8), "footprints: whole spike and window per cell")
        pk = mp.pack(src, STAG, dict(density=100000.0, thickness=40.0, min_dist=10.0, rate_median=1.0, rate_sigma=0.5),
                     radius=60.0, layer_depth=60.0, rng=np.random.default_rng(3))
        check(len(pk["pos"]) == round(mp.n_expected(100000.0, 60.0, 40.0)) == len(pk["W"]) == len(pk["rate"]), "pack: one waveform and one rate per placed cell")
        check(np.corrcoef(pk["dist"], pk["amp"])[0, 1] < -0.3, "pack: amplitude falls with the distance from the shank")

        lay = dict(density=100000.0, thickness=40.0, min_dist=10.0, rate_median=1.0, rate_sigma=0.5)
        pe = mp.pack(src, STAG, dict(lay, ever=0.5), radius=60.0, layer_depth=60.0, rng=np.random.default_rng(3))
        check(0.3 * len(pk["pos"]) < len(pe["pos"]) < 0.7 * len(pk["pos"]) and pe["rate"].min() > 0, "pack: half the cells never fire and are left out")
        check(np.all(pk["active"] == 1.0) and np.all(mp.pack(src, STAG, dict(lay, active=0.15), radius=60.0, layer_depth=60.0, rng=np.random.default_rng(3))["active"] == 0.15), "pack: the layer's active share is carried per cell")
        q = mp.pack(src, STAG, dict(density=20000.0, thickness=80.0, min_dist=15.0, rate_median=8.0, rate_sigma=0.5), radius=60.0, layer_depth=60.0,
                    rng=np.random.default_rng(4), population="interneuron")
        j = mp.join([pk, q])
        check(len(j["pos"]) == len(pk["pos"]) + len(q["pos"]) and (j["population"] == "interneuron").sum() == len(q["pos"]) and j["G"].shape == (len(j["pos"]), 8, 8),
              "join: two populations as one")
        cache = os.path.join(tmp, "src.npz"); mp.save_sources(cache, src)
        back = mp.load_sources(cache, ["cell"], ["pyramidal"])
        check(back is not None and np.allclose(back[0]["im"], src[0]["im"], atol=1e-4) and sorted(back[0]["cmp"]) == sorted(src[0]["cmp"]), "sources survive the cache")
        check(mp.load_sources(cache, ["other"], ["pyramidal"]) is None and mp.load_sources(cache, ["cell"], ["pvbasket"]) is None, "a cache of another set or another preset is not used (negative control)")
        Vb, Wb = mp.footprints(back, np.zeros(1, int), np.zeros(1), pos[:1], STAG, lo=800.0)
        check(np.allclose(Wb[0], W[0], atol=1e-2), "a cached cell gives the same waveform")

        probe = os.path.join(tmp, "p.probe")
        with open(probe, "w") as fh:
            fh.write("probeFile:\n  sites:\n    count_per_shank: 8\n    geometry:\n" + "".join(f"    - [{x}, {y}]\n" for x, y in STAG))
        np.save(os.path.join(tmp, "cov.npy"), mp.background_cov(pk["V"], pk["rate"], 32552.0) + np.eye(8) * 0.01)
        env = dict(os.environ, PYTHONPATH=SRC); env.pop("FIBER_PROBE_FLIP_Y", None)
        base = [sys.executable, "-m", "fiber_kit.morpho_study", "pack", "--probe", probe, "--channels", "0,1,2,3,4,5,6,7",
                "--morphologies", cell, "--density", "100000", "--thickness", "40", "--radius", "60", "--layer-depth", "60",
                "--seeds", "2", "--out", os.path.join(tmp, "o")]
        r1 = subprocess.run(base + ["--match", "3@10", "--cov", os.path.join(tmp, "cov.npy")], capture_output=True, text=True, env=env)
        check(r1.returncode == 0 and all(os.path.exists(os.path.join(tmp, "o" + e)) for e in (".cells.tsv", ".npz", ".summary.tsv")),
              "the sub-command runs and writes its three files" + ("" if r1.returncode == 0 else ": " + r1.stderr[-300:]))
        if r1.returncode == 0:
            with open(os.path.join(tmp, "o.summary.tsv")) as fh:
                ln = [x.rstrip("\n").split("\t") for x in fh if not x.startswith("#")]
            rows = [dict(zip(ln[0], x)) for x in ln[1:]]
            check(len(rows) == 2 and all(int(x["n_ge_10"]) == 3 for x in rows), "--match 3@10: three cells reach 10 sds in every packing")
            check("cov_cell_share" in rows[0] and float(rows[0]["cov_shape_r"]) > 0.5, "--cov: the comparison is in the summary")
        r4 = subprocess.run(base + ["--match", "3@10", "--inter", cell, "--inter-density", "30000", "--inter-kind", "pvbasket", "--active", "0.15",
                                    "--cache", os.path.join(tmp, "c")], capture_output=True, text=True, env=env)
        check(r4.returncode == 0 and os.path.exists(os.path.join(tmp, "c.pyr.npz")) and os.path.exists(os.path.join(tmp, "c.inter.npz")),
              "with interneurons and a cache the sub-command runs" + ("" if r4.returncode == 0 else ": " + r4.stderr[-300:]))
        if r4.returncode == 0:
            with open(os.path.join(tmp, "o.summary.tsv")) as fh:
                ln = [x.rstrip("\n").split("\t") for x in fh if not x.startswith("#")]
            row = dict(zip(ln[0], ln[1]))
            check("inter_ge_4" in row and "bg_inter_share" in row and float(row["bg_swing_cv"]) > 0, "the summary has the interneurons' counts and the background's swing")
            with open(os.path.join(tmp, "o.cells.tsv")) as fh:
                txt = fh.read()
            check("\tinterneuron\t" in txt and "\tpyramidal\t" in txt, "both populations are in the cell list")
            r5 = subprocess.run(base + ["--match", "3@10", "--inter", cell, "--inter-density", "30000", "--cache", os.path.join(tmp, "c")], capture_output=True, text=True, env=env)
            check(r5.returncode == 0 and "read from" in r5.stdout, "the second run reads the cache")
        r2 = subprocess.run(base, capture_output=True, text=True, env=env)
        check("Independent cells alone do not make the background" in r2.stdout or r2.returncode == 0, "no floor: runs, or says that no background is left")
        r3 = subprocess.run(base[:-10] + ["--radius", "60"], capture_output=True, text=True, env=env)
        check(r3.returncode != 0 and "--layer-depth or --layer-from" in (r3.stderr + r3.stdout), "without a layer depth the run is refused")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
