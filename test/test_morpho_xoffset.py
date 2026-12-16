"""The offset across the shank in morpho_localize's position table (0.117.0).

  * the default table is the table of before: the same entries in the same order as one transfer
    matrix per entry in the first site's column, with x = 0;
  * with offsets the axis entries are still there and equal, and a profile generated at x = 15 um
    is found there at RMSE 0, where the x = 0 table cannot reach it; a profile generated at x = 0
    is found at x = 0 (negative control);
  * separation() counts the offset; a three-column table from before reads as x = 0;
  * geometry: staggered sites and an axis-only grid are warned about, a grid with offsets or sites
    in a line are not (negative controls);
  * the sub-command: x is the LAST column of the sidecar, the table records its x range, and a
    cached axis-only table used with an offset range is said to be used as it was built.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_audit as mau, morpho_localize as mlz      # noqa: E402
from fiber_kit import morpho_geom as mg, morpho_cable as mc, morpho_eap as me      # noqa: E402
from fiber_kit import morpho_chan_ca1 as mca      # noqa: E402

fails = 0
STAG = np.array([[-20.7, 0], [16.6, 20], [-16.6, 40], [12.7, 60], [-12.7, 80], [8.6, 100], [-8.6, 120], [0, 140]], float)
LINE = np.c_[np.zeros(8), np.arange(8) * 20.0]


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def swc(path):
    """soma + a 300 um apical dendrite with two side branches + a short axon; traced-like radii."""
    rows = [(1, 1, 0, 0, 0, 8.0, -1)]
    k = 2; parent = 1; trunk = []
    for i in range(30):
        rows.append((k, 4, 0, 10.0 * (i + 1), 0, 1.6 - 0.035 * i, parent)); trunk.append(k); parent = k; k += 1
    for at, dx in ((trunk[8], 1.0), (trunk[18], -1.0)):
        parent = at
        for i in range(10):
            rows.append((k, 4, dx * 10.0 * (i + 1), rows[at - 1][3] + 3.0 * i, 0, 0.5, parent)); parent = k; k += 1
    parent = 1
    for i in range(8):
        rows.append((k, 2, 0, -10.0 * (i + 1), 0, 0.4, parent)); parent = k; k += 1
    with open(path, "w") as fh:
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")


def reference(path, xy, rotations, depths, laterals):
    """The table as it was built before 0.117.0: one transfer matrix per entry, on the axis."""
    c = mg.orient(mg.compartmentalize(mg.load(path), d_lambda=0.5, max_comp=550))
    im = mc.simulate(mc.Cell(c, mca.biophys("pyramidal")), dt=0.02, t_stop=9.0, stim_amp=8.0,
                     record_v=False)["im"]
    P, G = [], []
    for rot in rotations:
        cr = mg.rotate_z(c, rot)
        for dy in depths:
            for lat in laterals:
                p = np.ptp(im @ me.transfer_matrix(cr, me.sites_3d(xy - np.array([0.0, dy]), z=lat)), 0)
                P.append(p / p.max()); G.append((rot, dy, lat))
    return np.array(P), np.array(G)


def run(args, cwd):
    env = dict(os.environ, PYTHONPATH=SRC); env.pop("FIBER_PROBE_FLIP_Y", None)
    return subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "localize"] + args,
                          cwd=cwd, env=env, capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        cell = os.path.join(tmp, "cell.swc"); swc(cell)
        rot, dep, lat = (0.0, 90.0), np.arange(0, 121, 20.0), np.array([15.0, 30.0, 50.0])
        kinds = {cell: "pyramidal"}
        t0 = mlz.build_table([cell], STAG, kinds=kinds, rotations=rot, depths=dep, laterals=lat)
        Pr, Gr = reference(cell, STAG - STAG[0], rot, dep, lat)
        check(t0.grid.shape == (len(Pr), 4) and np.array_equal(t0.grid[:, :3], Gr) and not t0.grid[:, 3].any(),
              "default table: the entries of before, in their order, x = 0")
        check(np.allclose(t0.profiles, Pr, atol=1e-6), f"default table: the profiles of one transfer matrix per entry (max diff {np.abs(t0.profiles - Pr).max():.1e})")
        xs = (-30.0, -15.0, 0.0, 15.0, 30.0)
        tx = mlz.build_table([cell], STAG, kinds=kinds, rotations=rot, depths=dep, laterals=lat, xs=xs)
        check(len(tx) == 5 * len(t0) and sorted(set(tx.grid[:, 3])) == list(xs), "with offsets: one copy of the grid per offset")
        ax = tx.grid[:, 3] == 0
        check(np.array_equal(tx.grid[ax][:, :3], t0.grid[:, :3]) and np.allclose(tx.profiles[ax], t0.profiles, atol=1e-6),
              "the axis entries of the offset table equal the default table")
        # a "unit" beside the axis
        j = int(np.flatnonzero((tx.grid[:, 0] == 0) & (tx.grid[:, 1] == 60) & (tx.grid[:, 2] == 15) & (tx.grid[:, 3] == 15))[0])
        f = tx.fit(tx.profiles[j]); f0 = t0.fit(tx.profiles[j])
        check(f["x"] == 15.0 and f["depth"] == 60.0 and f["lateral"] == 15.0 and f["rmse"] < 1e-12, "a profile from 15 um beside the axis is found there")
        check(f0["x"] == 0.0 and f0["rmse"] > 0.02, f"the axis-only table cannot reach it (RMSE {f0['rmse']:.3f})")
        j0 = int(np.flatnonzero((tx.grid[:, 0] == 0) & (tx.grid[:, 1] == 60) & (tx.grid[:, 2] == 15) & (tx.grid[:, 3] == 0))[0])
        check(tx.fit(tx.profiles[j0])["x"] == 0.0, "a profile from the axis is found on the axis (negative control)")
        left, right = STAG[:, 0] < 0, STAG[:, 0] > 0
        side = lambda p: float(p[right].mean() - p[left].mean())      # noqa: E731 - right sites minus left sites
        sel = lambda x: (tx.grid[:, 0] == 0) & (tx.grid[:, 2] == 15) & (tx.grid[:, 3] == x)      # noqa: E731
        s_l = np.mean([side(p) for p in tx.profiles[sel(-30)]]); s_r = np.mean([side(p) for p in tx.profiles[sel(30)]])
        s_0 = np.mean([side(p) for p in tx.profiles[sel(0)]])
        # x is measured from the first site, which here is the left-most one
        check(s_l < s_0 < s_r and s_r - s_l > 0.2, f"the further right the cell, the larger the right-hand sites against the left-hand ones ({s_l:+.2f}, {s_0:+.2f}, {s_r:+.2f})")

        check(abs(mlz.separation(dict(depth=0, lateral=0, x=0), dict(depth=3, lateral=4, x=12)) - 13.0) < 1e-9, "separation counts the offset (3-4-12 -> 13)")
        check(abs(mlz.separation(dict(depth=0, lateral=0), dict(depth=3, lateral=4)) - 5.0) < 1e-9, "separation of fits without x is as before")
        old = mlz.PositionTable(t0.profiles, t0.grid[:, :3], t0.names)
        fo = old.fit(t0.profiles[5]); d = mau.fit_detail(old, t0.profiles[5])
        check(fo["x"] == 0.0 and d["x"] == 0.0 and d["x_edge"] == 0 and fo["index"] == 5, "a three-column table from before reads as x = 0")
        d = mau.fit_detail(tx, tx.profiles[int(np.flatnonzero(tx.grid[:, 3] == 30)[0])])
        check(d["x"] == 30.0 and d["x_edge"] == 1, "fit_detail: the x edge is flagged")
        check(mau.fit_detail(tx, tx.profiles[j])["x_edge"] == 0, "fit_detail: an interior offset is not (negative control)")

        # ── geometry ──
        dz = np.arange(0, 201, 5.0)
        g = mau.geometry_report(STAG, dz, xs=[0.0])
        check(abs(g["stagger"] - 18.65) < 1e-9 and abs(g["x_centre"] - 18.65) < 1e-9 and any("FIRST site" in w for w in g["warnings"]), "staggered sites, axis-only grid: warned")
        check(not any("FIRST site" in w for w in mau.geometry_report(STAG, dz, xs=[-40, 0, 40])["warnings"]), "staggered sites, grid with offsets: not warned (negative control)")
        check(not mau.geometry_report(LINE, dz, xs=[0.0])["warnings"], "sites in a line, axis-only grid: nothing to say (negative control)")
        check(not any("FIRST site" in w for w in mau.geometry_report(STAG, dz)["warnings"]), "without xs the function says nothing about the offset")
        m = mau.table_meta(STAG, rot, dep, lat, kinds, xs=xs)
        check(m["x"] == "-30:30:5" and mau.grid_differences(m, rot, dep, lat, xs) == [], "table_meta records the x range; the same grid has no differences")
        dd = mau.grid_differences(mau.table_meta(STAG, rot, dep, lat, kinds), rot, dep, lat, xs)
        check(len(dd) == 1 and dd[0].startswith("x: table 0:0:1"), "grid_differences names an axis-only table asked for offsets")
        check(mau.grid_differences({"n_morph": "1"}, rot, dep, lat, xs) == [], "a table without any record: nothing can be said")

        # ── the sub-command ──
        ses = os.path.join(tmp, "ses"); os.makedirs(ses)
        probe = os.path.join(tmp, "p.probe")
        with open(probe, "w") as fh:
            fh.write("probeFile:\n  sites:\n    count_per_shank: 8\n    geometry:\n" + "".join(f"    - [{x}, {y}]\n" for x, y in STAG))
        rng = np.random.default_rng(0)
        ns, nc = 32, 8
        wave = -np.exp(-0.5 * ((np.arange(ns) - 13) / 2.5) ** 2)
        clu = np.repeat([2, 3], 200).astype(np.int32)
        prof = {2: tx.profiles[j], 3: tx.profiles[j0]}
        spk = np.stack([np.outer(wave, prof[c]) * 4000 + rng.normal(0, 5, (ns, nc)) for c in clu]).astype(np.int16)
        spk.tofile(os.path.join(ses, "r.spk.standard.1"))
        np.sort(rng.integers(100, 10_000_000, len(clu))).astype(np.int64).tofile(os.path.join(ses, "r.res.1"))
        np.r_[np.int32(4), clu].astype(np.int32).tofile(os.path.join(ses, "r.clu.stderiv.1.t"))
        base = ["--base", "r", "--group", "1", "--variant", "stderiv", "--tag", "t", "--nsamp", str(ns), "--nchan", str(nc),
                "--probe", probe, "--channels", "0,1,2,3,4,5,6,7", "--min-spikes", "100", "--step", "20", "--depth-max", "120",
                "--lat-min", "15", "--lat-max", "55", "--rotations", "0,90", "--atoms", "0",
                "--morphologies", cell, "--allow-unmanifested", "--kind", "pyramidal"]
        ta, tb = os.path.join(tmp, "a.npz"), os.path.join(tmp, "b.npz")
        r1 = run(base + ["--table", ta, "--out", os.path.join(tmp, "a.tsv")], ses)
        r2 = run(base + ["--table", tb, "--out", os.path.join(tmp, "b.tsv"), "--x-min", "-30", "--x-max", "30", "--x-step", "15"], ses)
        check(r1.returncode == 0 and r2.returncode == 0, "localize runs on the axis and with offsets" + ("" if r1.returncode == r2.returncode == 0 else ": " + (r1.stderr + r2.stderr)[-300:]))
        if r1.returncode == 0 and r2.returncode == 0:
            def rows(p):
                with open(p) as fh:
                    ln = [x.rstrip("\n").split("\t") for x in fh if not x.startswith("#")]
                return ln[0], {int(x[0]): dict(zip(ln[0], x)) for x in ln[1:]}
            ha, A = rows(os.path.join(tmp, "a.tsv")); hb, B = rows(os.path.join(tmp, "b.tsv"))
            check(ha[-1] == "x" and ha[:10] == ["cluster", "atom", "chunk", "n", "morphology", "rot", "depth", "lateral", "rmse", "floor"],
                  "the sidecar keeps its ten columns and has x last")
            check(float(A[2]["x"]) == 0.0 and float(A[3]["x"]) == 0.0, "axis-only run: x = 0 for every cluster")
            check(float(B[2]["x"]) == 15.0 and float(B[2]["rmse"]) < 0.01 and float(A[2]["rmse"]) > 2 * float(B[2]["rmse"]),
                  f"the cluster made 15 um beside the axis: found there (RMSE {float(B[2]['rmse']):.4f}; axis-only {float(A[2]['rmse']):.4f})")
            check(float(B[3]["x"]) == 0.0 and float(B[3]["rmse"]) < 0.01, "the cluster made on the axis stays on the axis (negative control)")
            check("FIRST site" in r1.stdout and "FIRST site" not in r2.stdout, "the axis-only run on staggered sites is warned, the offset run is not")
            check(mlz.PositionTable.load(tb).meta.get("x") == "-30:30:5" and mlz.PositionTable.load(ta).meta.get("x") == "0:0:1", "the tables record their x range")
            r3 = run(base + ["--table", ta, "--out", os.path.join(tmp, "c.tsv"), "--x-min", "-30", "--x-max", "30", "--x-step", "15"], ses)
            check(r3.returncode == 0 and "used as it was built" in r3.stdout and "x: table 0:0:1" in r3.stdout,
                  "a cached axis-only table asked for offsets: used, and said to be used as built")
        r4 = run(base + ["--table", os.path.join(tmp, "d.npz"), "--out", os.path.join(tmp, "d.tsv"), "--x-min", "10", "--x-max", "-10"], ses)
        check(r4.returncode != 0 and "--x-max is below --x-min" in (r4.stderr + r4.stdout), "an inverted x range is refused")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
