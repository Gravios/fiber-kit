"""Localization with the amplitude (0.122.0).

  * a table records each entry's amplitude; it survives save/load; a table from before has none
    and fit_amp_many refuses it;
  * units made by the model at known places, of sizes scale x the model's: shape alone leaves the
    distance from the probe loose once the profiles are noisy, shape and size together find the
    places and the scale; the spread of real / model between units falls to ~1;
  * negative controls: amplitudes shuffled between the units (no single scale exists) leave a
    large spread, and a unit of the wrong size on purpose gets an amp_ratio far from 1 instead of
    being moved to another place when the shape is firm (amp_tol large);
  * the sub-command: --amp-fit writes amp_ratio as the last column and the scale in the header,
    without it the sidecar is the one of before; --amp-fit on an old table is refused.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_localize as mlz      # noqa: E402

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
    with tempfile.TemporaryDirectory() as tmp:
        cell = os.path.join(tmp, "cell.swc"); swc(cell)
        lat = np.arange(10, 81, 10.0); dep = np.arange(20, 121, 20.0); xs = (0.0, 20.0, 40.0)
        t = mlz.build_table([cell], STAG, kinds={cell: "pyramidal"}, rotations=(0.0,), depths=dep, laterals=lat, xs=xs)
        check(t.amp is not None and len(t.amp) == len(t) and np.all(t.amp > 0) and t.meta.get("amp") == "1", "the table records an amplitude per entry")
        near = t.amp[(t.grid[:, 2] == 10)].mean(); far = t.amp[(t.grid[:, 2] == 80)].mean()
        check(near > 3 * far, f"the amplitude falls with the distance from the probe ({near:.1f} uV at 10 um, {far:.1f} at 80)")
        pth = os.path.join(tmp, "t.npz"); t.save(pth); t2 = mlz.PositionTable.load(pth)
        check(t2.amp is not None and np.allclose(t2.amp, t.amp, rtol=1e-5), "the amplitudes survive save and load")
        old = mlz.PositionTable(t.profiles, t.grid, t.names)
        try:
            old.fit_amp_many([t.profiles[0]], [1.0], 1.0); ok = False
        except ValueError:
            ok = True
        check(ok and old.amp is None, "a table without amplitudes refuses the amplitude fit")

        # units at known places, sizes = 60 x the model's (times a cell-to-cell factor), noisy profiles
        true = rng.choice(len(t), 30, replace=False)
        cellf = np.exp(rng.normal(0, 0.1, 30))
        A = 60.0 * t.amp[true] * cellf
        P = np.clip(t.profiles[true] + rng.normal(0, 0.04, (30, 8)), 0, None); P /= P.max(1, keepdims=True)
        f0 = t.fit_many(P)
        fits, info = mlz.fit_with_amplitude(t, P, A, rmse_tol=0.04, amp_tol=1.3)
        e0 = np.array([abs(f["lateral"] - t.grid[j, 2]) for f, j in zip(f0, true)])
        e1 = np.array([abs(f["lateral"] - t.grid[j, 2]) for f, j in zip(fits, true)])
        check(e1.mean() < 0.6 * e0.mean() and e1.mean() < 8.0, f"distance from the probe: mean error {e0.mean():.1f} um by shape alone, {e1.mean():.1f} um with the size")
        check(abs(np.log(info["scale"] / 60.0)) < 0.15 and info["converged"], f"the scale is found ({info['scale']:.1f}; made with 60)")
        check(info["spread"] < 1.25 and info["spread"] < info["spread_first"], f"real / model between units: factor {info['spread_first']:.2f} by shape alone, {info['spread']:.2f} with the size")
        check(all(0.6 < f["amp_ratio"] < 1.7 for f in fits), "every unit ends near the size the model gives at its place")
        d1 = np.array([abs(f["depth"] - t.grid[j, 1]) for f, j in zip(fits, true)]); d0 = np.array([abs(f["depth"] - t.grid[j, 1]) for f, j in zip(f0, true)])
        check(d1.mean() <= d0.mean() + 5.0, f"the place along the shank is not made worse ({d0.mean():.1f} -> {d1.mean():.1f} um)")
        # exact data: nothing to gain, nothing lost
        fx, ix = mlz.fit_with_amplitude(t, t.profiles[true], 60.0 * t.amp[true])
        check(all(f["index"] == j for f, j in zip(fx, true)) and abs(ix["scale"] - 60.0) < 1e-6 and abs(ix["spread"] - 1) < 1e-9, "exact profiles and sizes: every unit at its entry, scale 60, no spread")
        # negative control 1: sizes that belong to other units
        _, ish = mlz.fit_with_amplitude(t, P, A[rng.permutation(30)], rmse_tol=0.04, amp_tol=1.3)
        _, ish_firm = mlz.fit_with_amplitude(t, P, A[rng.permutation(30)], rmse_tol=0.01, amp_tol=3.0)
        check(ish_firm["spread"] > 1.5 * info["spread"], f"sizes shuffled between units: no single scale, the spread stays ({ish_firm['spread']:.2f}; negative control)")
        # negative control 2: one unit five times too large, shape firm
        A5 = 60.0 * t.amp[true]; A5 = A5.copy(); A5[0] *= 5.0
        f5, _ = mlz.fit_with_amplitude(t, t.profiles[true], A5, rmse_tol=0.005, amp_tol=3.0)
        check(f5[0]["index"] == true[0] and f5[0]["amp_ratio"] > 4.0, f"a unit five times too large keeps its place when the shape is firm and says so (amp_ratio {f5[0]['amp_ratio']:.1f})")
        fl = mlz.split_half_floor(t, np.stack([np.outer(-np.hanning(32), t.profiles[true[0]]) * 60 * t.amp[true[0]] / 2 + rng.normal(0, 1, (32, 8)) for _ in range(200)]),
                                  amp_fit=dict(scale=60.0, rmse_tol=0.03, amp_tol=1.5))
        check(np.isfinite(fl) and fl < 15.0, f"split_half_floor with the amplitude ({fl:.1f} um)")
        check(abs(mlz.amplitude(np.outer(-np.hanning(33), [1.0, 3.0, 2.0])) - 3.0) < 1e-9, "amplitude(): peak-to-peak on the largest channel")

        # ── the sub-command ──
        ses = os.path.join(tmp, "ses"); os.makedirs(ses)
        probe = os.path.join(tmp, "p.probe")
        with open(probe, "w") as fh:
            fh.write("probeFile:\n  sites:\n    count_per_shank: 8\n    geometry:\n" + "".join(f"    - [{x}, {y}]\n" for x, y in STAG))
        tc = mlz.build_table([cell], STAG, kinds={cell: "pyramidal"}, rotations=(0.0,), depths=dep, laterals=np.arange(10, 81, 20.0), xs=xs)
        pick = rng.choice(len(tc), 5, replace=False); wave = -np.hanning(33)[:32]
        clu = np.repeat(np.arange(2, 7), 150).astype(np.int32)
        spk = np.stack([np.outer(wave, tc.profiles[pick[c - 2]]) * 60.0 * tc.amp[pick[c - 2]] + rng.normal(0, 3, (32, 8)) for c in clu])
        np.clip(spk, -32000, 32000).astype(np.int16).tofile(os.path.join(ses, "r.spk.standard.1"))
        np.sort(rng.integers(100, 10_000_000, len(clu))).astype(np.int64).tofile(os.path.join(ses, "r.res.1"))
        np.r_[np.int32(5), clu].astype(np.int32).tofile(os.path.join(ses, "r.clu.stderiv.1.t"))
        env = dict(os.environ, PYTHONPATH=SRC); env.pop("FIBER_PROBE_FLIP_Y", None)
        base = [sys.executable, "-m", "fiber_kit.morpho_study", "localize", "--base", "r", "--group", "1", "--variant", "stderiv", "--tag", "t",
                "--nsamp", "32", "--nchan", "8", "--probe", probe, "--channels", "0,1,2,3,4,5,6,7", "--min-spikes", "100",
                "--step", "20", "--depth-min", "20", "--depth-max", "120", "--lat-min", "10", "--lat-max", "80", "--rotations", "0",
                "--x-min", "0", "--x-max", "40", "--x-step", "20", "--atoms", "0", "--morphologies", cell, "--allow-unmanifested", "--kind", "pyramidal",
                "--table", os.path.join(tmp, "c.npz")]

        def rows(pp):
            with open(pp) as fh:
                txt = fh.read()
            ln = [x.split("\t") for x in txt.splitlines() if not x.startswith("#")]
            return txt, ln[0], [dict(zip(ln[0], x)) for x in ln[1:]]
        r1 = subprocess.run(base + ["--out", os.path.join(tmp, "a.tsv")], cwd=ses, env=env, capture_output=True, text=True)
        r2 = subprocess.run(base + ["--out", os.path.join(tmp, "b.tsv"), "--amp-fit", "--audit", os.path.join(tmp, "b.audit.tsv")], cwd=ses, env=env, capture_output=True, text=True)
        check(r1.returncode == 0 and r2.returncode == 0, "localize runs without and with --amp-fit" + ("" if r1.returncode == r2.returncode == 0 else ": " + (r1.stderr + r2.stderr)[-400:]))
        if r1.returncode == 0 and r2.returncode == 0:
            ta, ha, _ = rows(os.path.join(tmp, "a.tsv")); tb, hb, B = rows(os.path.join(tmp, "b.tsv"))
            check(ha[-1] == "x" and "amp_ratio" not in ha and "scale=" not in ta, "without --amp-fit the sidecar is the one of before")
            check(hb[-1] == "amp_ratio" and hb[:-1] == ha and "scale=" in tb, "--amp-fit: amp_ratio is the last column, the scale is in the header")
            check(all(0.8 < float(x["amp_ratio"]) < 1.25 for x in B) and "amplitude fit: 5 clusters" in r2.stdout, "--amp-fit: the model-made units have the model's size at their places")
            got = sorted((float(x["depth"]), float(x["lateral"]), float(x["x"])) for x in B); want = sorted((tc.grid[j, 1], tc.grid[j, 2], tc.grid[j, 3]) for j in pick)
            check(got == want, "--amp-fit: the five units are found at the places they were made at")
            with open(os.path.join(tmp, "b.audit.tsv")) as fh:
                au = [x.split("\t") for x in fh.read().splitlines() if not x.startswith("#")]
            check("amp_ratio" in au[0] and len(au) == 6, "the audit has the amp_ratio column")
        oldp = os.path.join(tmp, "old.npz"); old.meta = dict(t.meta); old.meta.pop("amp", None); old.save(oldp)
        r3 = subprocess.run(base[:-1] + [oldp, "--force-table", "--out", os.path.join(tmp, "c.tsv"), "--amp-fit"], cwd=ses, env=env, capture_output=True, text=True)
        check(r3.returncode != 0 and "built with amplitudes" in (r3.stderr + r3.stdout), "--amp-fit on a table without amplitudes is refused, with the reason")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
