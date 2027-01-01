"""fiber-morpho drift (morpho_drift, 0.135.0): the shank's movement from the units' model profiles.

Synthetic session: 10 units on 8 sites 20 um apart, each a Gaussian profile along the shank (its
"model": the profile at its place moved by d), spikes as profile x a fixed shape x an amplitude, plus
noise; the units fire at 0.3..2 Hz for 40 min.  Checks:
  * a planted drift (a 12 um ramp, a 5 um step, a 2 um oscillation of 4 min) comes back with an rms
    error under 1 um, and better than the best single timescale;
  * the noise of each scale is measured from the halves, and is smaller at longer scales;
  * the table is written and read back; shift_at gives the bin's value;
  * NEGATIVE CONTROLS: no drift -> a flat trace (sd under 0.5 um); the drifting spikes shuffled in time
    -> flat too; fewer than two windows with a fit -> DriftError;
  * the command line knows `fiber-morpho drift`.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_drift as mdr      # noqa: E402

fails = 0


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


SR = 32552.0
T = 2400.0
Y = np.arange(8) * 20.0
DGRID = np.arange(-30, 30.5, 1.0)
SHAPE = -np.exp(-0.5 * ((np.arange(32) - 13) / 2.0) ** 2) + 0.35 * np.exp(-0.5 * ((np.arange(32) - 19) / 3.5) ** 2)


def prof(c, d):
    return np.exp(-0.5 * ((Y - c - d) / 25.0) ** 2) + 0.05


def planted(t):
    t = np.asarray(t, float)
    return -6 + 12 * t / T + 5 * (t > 1300) + 2 * np.sin(2 * np.pi * t / 240.0)


def session(drift, seed=0, shuffle=False):
    rng = np.random.default_rng(seed)
    centres = np.linspace(5, 135, 10)
    rates = np.linspace(0.3, 2.0, 10)
    units, waves, cl = [], [], []
    times_all = []
    for u, (c, r) in enumerate(zip(centres, rates)):
        n = rng.poisson(r * T)
        t = np.sort(rng.uniform(0, T, n))
        d = drift(t) if drift is not None else np.zeros(n)
        P = np.stack([prof(c, x) for x in d])                          # (n, 8)
        w = 400 * SHAPE[None, :, None] * P[:, None, :] * rng.normal(1, 0.08, (n, 1, 1)) \
            + rng.normal(0, 25, (n, 32, 8))
        waves.append(w.astype(np.float32)); cl.append(np.full(n, u)); times_all.append(t)
    spk = np.concatenate(waves); clu = np.concatenate(cl); tt = np.concatenate(times_all)
    for u, c in enumerate(centres):
        M = np.stack([prof(c, x) / prof(c, x).max() for x in DGRID])
        dM = M - M[np.argmin(np.abs(DGRID))]
        rows = np.flatnonzero(clu == u)
        t = tt[rows] if not shuffle else rng.permutation(tt[rows])
        units.append(mdr.Unit(u + 2, t, rows, spk, dM))
    return units


def main():
    print("planted drift")
    units = session(planted)
    x, sd, q, cnt, noise = mdr.run(units, T, DGRID)
    tb = (np.arange(len(x)) + 0.5) * 30.0
    truth = planted(tb) - planted(tb).mean()
    err = float(np.sqrt(np.mean((x - truth) ** 2)))
    fits, _ = mdr.scale_fits(units, T, DGRID)
    single = {}
    for s in mdr.SCALES:
        d = fits[s][0]
        c = (np.arange(len(d)) + 0.5) * s
        ok = ~np.isnan(d)
        v = np.interp(tb, c[ok], d[ok]); v -= v.mean()
        single[s] = float(np.sqrt(np.mean((v - truth) ** 2)))
    check(f"recovered: rms error {err:.2f} um < 1, and below the best single scale ({min(single.values()):.2f})",
          err < 1.0 and err < min(single.values()), str(single))
    check("the noise per scale comes from the halves and falls with the scale",
          noise[30.0][0] > noise[900.0][0] and all(np.isfinite(noise[s][0]) for s in mdr.SCALES), str(noise))
    check("posterior sd is finite and positive", np.all(np.isfinite(sd)) and np.all(sd > 0))
    with tempfile.TemporaryDirectory() as d:
        p = mdr.write_table(os.path.join(d, "s.morpho-drift.stderiv.1.x.tsv"), x, sd, cnt, 30.0, ["a header"])
        tab = mdr.read_table(p)
        check("table read back", np.allclose(tab[2], x, atol=1e-3) and np.allclose(tab[3], sd, atol=1e-3)
              and tab[0][1] == 30.0)
        check("shift_at: the bin's value", abs(mdr.shift_at(tab, [45.0])[0] - x[1]) < 1e-3)
    print("controls")
    x0, *_ = mdr.run(session(None, seed=1), T, DGRID)
    check(f"NEGATIVE CONTROL: no drift -> flat (sd {np.std(x0):.2f} um < 0.5)", np.std(x0) < 0.5)
    xs, *_ = mdr.run(session(planted, seed=2, shuffle=True), T, DGRID)
    check(f"NEGATIVE CONTROL: drifting spikes shuffled in time -> flat (sd {np.std(xs):.2f} um < 0.5)", np.std(xs) < 0.5)
    try:
        mdr.run(session(planted, seed=3), T, DGRID, scales=(30.0,), min_spikes=10 ** 6)
        raised = False
    except mdr.DriftError:
        raised = True
    check("NEGATIVE CONTROL: no window with enough spikes -> DriftError", raised)
    r = subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "drift", "--help"], capture_output=True,
                       text=True, env=dict(os.environ, PYTHONPATH=SRC))
    check("fiber-morpho drift --help", r.returncode == 0 and "--min-unit-spikes" in r.stdout, r.stderr[-300:])
    with tempfile.TemporaryDirectory() as d:
        p = mdr.write_table(os.path.join(d, "t.tsv"), x, sd, cnt, 30.0, ["h", mdr.SITES_HEAD + "22.000,42.000,62.000"])
        check("read_sites: the sites line of a 0.140.0 table", np.allclose(mdr.read_sites(p), [22, 42, 62]))
        p0 = mdr.write_table(os.path.join(d, "t0.tsv"), x, sd, cnt, 30.0, ["h"])
        check("NEGATIVE CONTROL: an older table has no sites -> None", mdr.read_sites(p0) is None)
        # the plan stage: without the package or the fk-cpos file it is skipped (skip) or stops (error)
        base = os.path.join(d, "s")
        env = dict(os.environ, PYTHONPATH=SRC, FK_MORPHO_MISSING="skip")
        r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_morpho_drift", base, "1", "--in", "x"],
                           capture_output=True, text=True, env=env)
        check("fiber-morpho-drift: FK_MORPHO_MISSING skip -> skipped, nothing written",
              r.returncode == 0 and "skipped" in r.stdout and not any("morpho-drift" in f for f in os.listdir(d)),
              (r.stdout + r.stderr)[-300:])
        env["FK_MORPHO_MISSING"] = "error"
        r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_morpho_drift", base, "1", "--in", "x"],
                           capture_output=True, text=True, env=env)
        check("NEGATIVE CONTROL: error -> stops, naming fiber-morpho-localize",
              r.returncode != 0 and "fiber-morpho-localize" in (r.stdout + r.stderr), (r.stdout + r.stderr)[-300:])
        # too few placed units (a group with few cells the model fits): skip goes on without a table, error stops
        import fiber_kit.fiber_morpho_drift as fmd
        ms, nio = fmd.morpho_study, fmd.nio
        pkg = os.path.join(d, "pkg"); os.makedirs(pkg)
        open(nio.session_path(base, "fk-cpos", 1, variant="stderiv", tag="x"), "w").close()
        real, keep_env = ms.main, {k: os.environ.get(k) for k in ("FK_MORPHO_MISSING", "FK_MORPHO_PYR")}

        def few(cmd):
            raise ms.TooFewUnits("fiber-morpho drift: fewer than 4 units to fit")
        ms.main = few
        try:
            os.environ.update(FK_MORPHO_MISSING="skip", FK_MORPHO_PYR=pkg)
            rc = fmd.main([base, "1", "--in", "x"])
            check("fiber-morpho-drift: too few units and FK_MORPHO_MISSING skip -> ends well, no table",
                  rc == 0 and not any("morpho-drift" in f for f in os.listdir(d)), str(rc))
            os.environ["FK_MORPHO_MISSING"] = "error"
            try:
                fmd.main([base, "1", "--in", "x"]); stopped = False
            except SystemExit as e:
                stopped = "fewer than 4 units" in str(e)
            check("NEGATIVE CONTROL: with error the same sort stops the plan", stopped)
        finally:
            ms.main = real
            for k, v in keep_env.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    print("test_morpho_drift:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
