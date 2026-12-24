"""One fixed place per cell (morpho_places, 0.179.0): fitted to the amplitudes at all times, used by fiber-morpho-drift's
refit and by fiber-autosort's drift correction.

The "cells" are point sources beside a staggered 8-site shank (amplitude 1 / distance to a power that differs between
them), so the truth is known.  NEGATIVE CONTROLS: the shifts shuffled over the bins, the drift reversed, a moves file of
another sort, a moves file missing.
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_autosort as fa, morpho_drift as mdr, morpho_eap as me, morpho_places as mpl   # noqa: E402

fails = 0


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


XY = np.array([[0, 0], [37, 20], [4, 40], [33, 60], [8, 80], [29, 100], [12, 120], [21, 140]], float)
POWERS = (1.2, 1.6, 2.0, 2.4)
SHAPE = -np.exp(-0.5 * ((np.arange(32) - 13) / 2.0) ** 2) + 0.35 * np.exp(-0.5 * ((np.arange(32) - 19) / 3.5) ** 2)


def field(x, y, z, p):
    return (np.sqrt((XY[:, 0] - x) ** 2 + (XY[:, 1] - np.asarray(y)[..., None]) ** 2 + z ** 2) + 5) ** -p


def grid():
    dep = np.arange(-100, 241, 10.0)
    ent, A = [], []
    for s, p in enumerate(POWERS):
        for lat in mpl.LATERALS:
            for x in np.arange(-30, 68, 15.0):
                ent.append((s, 0.0, lat, float(x)))
                A.append(field(x, dep, lat, p))
    return mpl.PlaceGrid(np.log(np.array(A)).astype(np.float32), dep, ent, slice(6, 29))


def main():
    rng = np.random.default_rng(0)
    G = grid()
    print("a place from all times")
    d = np.linspace(-20, 20, 40)
    n = np.full(40, 100)
    tests = [(10.0, 52.0, 17.0, 1.8), (30.0, 95.0, 25.0, 2.1), (-5.0, 30.0, 12.0, 1.4)]
    err, ref, bad, flat = [], [], [], []
    for x, y, z, p in tests:
        true = field(x, y + d, z, p)
        amp = true * rng.normal(1, 0.015, true.shape)
        half = np.arange(40) % 2 == 0                      # every second bin is left out of the fit
        want = true / true.mean(0)

        def left_out(shift, true=true, amp=amp, half=half, want=want):
            f = mpl.fit_place(G, amp[half], n[half], shift[half])
            r = mpl.ratio_at(f.log_ratio, d)
            r /= r.mean(0)
            w = true.mean(0) / true.mean(0).max()
            return float(np.sqrt(np.mean((((r - want) * w)[~half]) ** 2)))
        err.append(left_out(d)); bad.append(np.mean([left_out(rng.permutation(d)) for _ in range(5)])); ref.append(left_out(-d))
        flat.append(float(np.sqrt(np.mean((((1 - want) * true.mean(0) / true.mean(0).max())[~half]) ** 2))))
    check("the change at times left out of the fit is predicted (under 1/3 of it is left)",
          max(e / f for e, f in zip(err, flat)) < 1 / 3, f"{err} of {flat}")
    check("NEGATIVE CONTROL: the shifts shuffled over the bins: over 2/3 is left",
          min(e / f for e, f in zip(bad, flat)) > 2 / 3, f"{bad} of {flat}")

    print("the drift from places fitted to all times")
    T = 3600.0

    def drift(t):
        t = np.asarray(t, float)
        return -14 + 28 * t / T + 4 * np.sin(2 * np.pi * t / 1500)
    dg = np.arange(-40, 41, 1.0)
    units, waves, cl, tt = [], [], [], []
    U = [(rng.uniform(-10, 45), y, rng.uniform(10, 30), rng.uniform(1.3, 2.3)) for y in np.linspace(5, 135, 10)]
    for k, (x, y, z, p) in enumerate(U):
        t = np.sort(rng.uniform(0, T, 1500))
        a = field(x, y + drift(t), z, p)
        a = 400 * a / a.mean(0).max()
        waves.append((SHAPE[None, :, None] * a[:, None] + rng.normal(0, 25, (len(t), 32, 8))).astype(np.float32))
        cl.append(np.full(len(t), k + 2)); tt.append(t)
    spk, clu, tt = np.concatenate(waves), np.concatenate(cl), np.concatenate(tt)
    for k, (x, y, z, p) in enumerate(U):                   # places that make the profile change twice as fast
        M = field(x, y + 2 * dg, z, p)
        M /= M.max(1, keepdims=True)
        rows = np.flatnonzero(clu == k + 2)
        units.append(mdr.Unit(k + 2, tt[rows], rows, spk, M - M[40]))
    tb = (np.arange(int(T / 30)) + 0.5) * 30
    tr = drift(tb) - drift(tb).mean()
    x0 = mdr.run(units, T, dg)[0]
    x1 = mdr.refit(units, G, spk, T, dg, log=lambda s: None)[0]
    (e0, g0), (e1, g1) = ((float(np.sqrt(np.mean((v - tr) ** 2))), float(np.polyfit(tr, v, 1)[0])) for v in (x0, x1))
    check(f"rms error {e1:.2f} um after the refit, {e0:.2f} from the wrong places", e1 < e0)
    r = float(np.corrcoef(tr, x1)[0, 1])
    check(f"the trace's shape: r {r:.4f}; its scale x{g1:.2f} (from the wrong places x{g0:.2f})",
          r > 0.995 and abs(np.log(g1)) < abs(np.log(g0)) and abs(g1 - 1) < 0.5, f"{r} {g1}")   # the scale is only loosely known: docs/morphology.md

    print("the spikes brought back")
    f = {}
    edges = np.append(np.arange(0, T, 300.0), T + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    for c in range(2, 12):
        r = np.flatnonzero(clu == c)
        amp, m = mpl.amplitudes(spk, r, tt[r], edges)
        f[c] = mpl.fit_place(G, amp, m, np.interp(mid, tb, x1))
    dz = np.interp(tt, tb, x1)
    with tempfile.TemporaryDirectory() as td:
        table = os.path.join(td, "s.morpho-drift.stderiv.1.x.tsv")
        p = mpl.moves_path(table)
        check("the moves file is named beside its table", p.endswith("s.morpho-moves.stderiv.1.x.npz"))
        mpl.write_moves(p, f, {c: int((clu == c).sum()) for c in f})
        at, lr = mpl.read_moves(p, clu)
        check("read back: every spike has its cluster's ratios",
              all(np.allclose(lr[at[clu == c][0]], f[c].log_ratio, atol=1e-5) for c in f))
        try:
            mpl.read_moves(p, np.where(np.arange(len(clu)) == 0, 3, clu))
            ok = False
        except ValueError:
            ok = True
        check("NEGATIVE CONTROL: the file of another sort is refused", ok)
    early, late = tt < T / 5, tt > 4 * T / 5

    def apart(view):
        out = []
        for c in f:
            a, b = (np.ptp(np.asarray(view[np.flatnonzero((clu == c) & q)]).mean(0), 0) for q in (early, late))
            out.append(np.linalg.norm(a - b) / np.linalg.norm(a + b) * 2)
        return float(np.mean(out))
    raw, back = apart(spk), apart(fa.PlaceView(spk, dz, at, lr))
    rev, sites = apart(fa.PlaceView(spk, -dz, at, lr)), apart(fa.DriftView(spk, dz, XY[:, 1]))
    check(f"first and last fifth differ by {back:.3f} instead of {raw:.3f}", back < 0.4 * raw)
    check(f"NEGATIVE CONTROL: with the drift reversed by {rev:.3f}", rev > 1.4 * raw)
    check(f"interpolating between staggered sites leaves {sites:.3f}: worse than the places", sites > 1.5 * back)
    v = fa.PlaceView(spk, dz, np.full(len(clu), -1), lr)
    check("a spike without a place is left as it is", np.allclose(v[np.arange(5)], spk[:5]))

    print("the grid from a simulated cell")
    im = np.zeros((200, 2)); im[:, 0] = -np.exp(-0.5 * ((np.arange(200) - 80) / 6.0) ** 2); im[:, 1] = -im[:, 0]
    src = [dict(label="c", kind="pyramidal", dt=0.025, im=im,
                cmp=dict(p0=np.array([[0, 0, 0], [0, 40, 0]], float), p1=np.array([[0, 10, 0], [0, 60, 0]], float),
                         mid=np.array([[0, 5, 0], [0, 50, 0]], float), L=np.array([10.0, 20.0]),
                         diam=np.array([10.0, 2.0])))]
    g = mpl.build_grid(src, XY, lo=300, hi=1e9, jobs=1)
    k = [i for i, e in enumerate(g.entries) if e[1] == 0 and e[2] == 20][3]
    dep = int(np.argmin(np.abs(g.depths - 50)))
    c = mpl.mpk._compartments(src[0])
    m = me.transfer_matrix(mpl.mg.rotate_z(c, 0.0), me.sites_3d(XY - np.array([g.entries[k][3], g.depths[dep]]), z=20.0))
    want = np.ptp(me.bandpass(im, 0.025, 300, 1e9) @ m, 0)
    check("its amplitudes are the forward model's", np.allclose(np.exp(g.log_amp[k, dep]), want, rtol=0.02),
          f"{np.exp(g.log_amp[k, dep])} {want}")
    print("test_morpho_places:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
