"""morpho_audit: is a `fiber-morpho localize` run trustworthy.

  * geometry: a shank that runs to -y from the first site (height above the tip, top site first)
    cannot hold a soma between two sites on a grid of depths >= 0 and is said so; the same shank
    mirrored, or a negative depth range, is not (negative controls);
  * the table's record: the geometry signature ignores where the group sits on the probe and
    changes when the shank is mirrored; a table without a record is "unknown", not "ok";
  * the fit: edge flags at both ends of the grid and not inside it, the runner-up is another
    morphology, a one-morphology table has no margin;
  * the cells: a reconstruction with one placeholder dendrite radius and a 5.6 um soma is flagged,
    one with traced diameters and an axon is not; a "spike" above the sodium reversal, or one whose
    field ends with the pulse, is flagged, a spike after the pulse is not;
  * the sub-command: the sidecar is the same file with and without the audit, the report has one
    row per sidecar row, a cached table from another geometry is refused unless forced.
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

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


TOP_FIRST = np.array([[-20.7, 162], [16.6, 142], [-16.6, 122], [12.7, 102],
                      [-12.7, 82], [8.6, 62], [-8.6, 42], [0, 22]], float)


def swc(path, soma_r, dend_r, axon=True, n=30):
    """soma (3 points) + one straight apical dendrite of n points (+ a short axon)."""
    rows = [(1, 1, 0, 0, 0, soma_r, -1), (2, 1, 0, soma_r, 0, soma_r, 1), (3, 1, 0, -soma_r, 0, soma_r, 1)]
    k = 4; parent = 1
    for i in range(n):
        r = dend_r[i] if hasattr(dend_r, "__len__") else dend_r
        rows.append((k, 4, 0, soma_r + 10.0 * (i + 1), 0, r, parent)); parent = k; k += 1
    if axon:
        parent = 1
        for i in range(8):
            rows.append((k, 2, 0, -soma_r - 10.0 * (i + 1), 0, 0.4, parent)); parent = k; k += 1
    with open(path, "w") as fh:
        fh.write("# test cell\n")
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")


def read_lines(path):
    with open(path) as fh:
        return fh.read().splitlines()


def run(args, cwd):
    env = dict(os.environ, PYTHONPATH=SRC)
    env.pop("FIBER_PROBE_FLIP_Y", None)
    return subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "localize"] + args,
                          cwd=cwd, env=env, capture_output=True, text=True)


def main():
    # ── geometry ──
    d0 = np.arange(0, 201, 5.0)
    g = mau.geometry_report(TOP_FIRST, d0)
    check(g["direction"] == -1 and not g["soma_inside"] and len(g["warnings"]) == 1
          and "between two sites" in g["warnings"][0], "top-first heights, depths 0..200: the soma can never lie between two sites")
    flipped = TOP_FIRST.copy(); flipped[:, 1] = TOP_FIRST[::-1, 1]
    g = mau.geometry_report(flipped, d0)
    check(g["direction"] == 1 and g["soma_inside"] and not g["warnings"], "the same shank mirrored: nothing to say (negative control)")
    g = mau.geometry_report(TOP_FIRST, np.arange(-150, 51, 5.0))
    check(g["soma_inside"] and len(g["warnings"]) == 1 and "FIRST site" in g["warnings"][0],
          "top-first heights with a negative depth range: reachable, the apical axis is named")
    check(mau.geometry_report(TOP_FIRST[:1], d0)["direction"] == 0, "one site: no direction, no crash")

    # ── the table's record ──
    s1 = mau.geometry_signature(TOP_FIRST); s2 = mau.geometry_signature(TOP_FIRST + [1200.0, 0.0])
    check(s1 == s2, "signature ignores where the group sits on the probe")
    check(mau.geometry_signature(flipped) != s1, "signature changes when the shank is mirrored")
    meta = mau.table_meta(TOP_FIRST, [0, 90], d0, np.arange(5, 71, 5.0), {"a": "pyramidal", "b": "pvbasket"}, version="x")
    check(mau.check_table(meta, TOP_FIRST)[0] == "ok", "check_table: same geometry is ok")
    check(mau.check_table(meta, flipped)[0] == "mismatch", "check_table: mirrored geometry is a mismatch")
    check(mau.check_table({"n_morph": "3"}, TOP_FIRST)[0] == "unknown", "check_table: a table without a record is unknown, not ok")
    check(meta["kinds"] == "pvbasket,pyramidal" and meta["depth"] == "0:200:41", "table_meta records the presets and the grid")

    # ── the fit ──
    rng = np.random.default_rng(0)
    grid = np.array([(0, dy, la) for dy in (0, 5, 10) for la in (5, 10, 15)], float)
    PA = rng.uniform(0.1, 1.0, (9, 8)); PB = PA + rng.normal(0, 0.05, (9, 8))
    tab = mlz.PositionTable(np.vstack([PA, PB]), np.vstack([grid, grid]), ["A"] * 9 + ["B"] * 9)
    d = mau.fit_detail(tab, PA[4])                       # depth 5, lateral 10: inside
    check(d["morphology"] == "A" and d["depth_edge"] == 0 and d["lateral_edge"] == 0 and d["rmse"] < 1e-12,
          "fit_detail: an interior entry has no edge flag (negative control)")
    check(d["runner_up"] == "B" and d["margin"] > 0, "fit_detail: the runner-up is the other morphology")
    d = mau.fit_detail(tab, PA[0])
    check(d["depth_edge"] == -1 and d["lateral_edge"] == -1, "fit_detail: low end of both axes")
    d = mau.fit_detail(tab, PB[8])
    check(d["morphology"] == "B" and d["depth_edge"] == 1 and d["lateral_edge"] == 1, "fit_detail: high end of both axes")
    one = mlz.PositionTable(PA, grid, ["A"] * 9)
    d = mau.fit_detail(one, PA[4])
    check(d["runner_up"] == "" and d["margin"] == 0.0, "fit_detail: one morphology, no margin")
    same = tab.fit(PA[4])
    check(all(same[k] == mau.fit_detail(tab, PA[4])[k] for k in ("morphology", "rot", "depth", "lateral", "index")),
          "fit_detail agrees with PositionTable.fit")
    pr = mau.point_source_rmse(1.0 / np.hypot(30.0, TOP_FIRST[:, 1] - 100.0) * 30.0, TOP_FIRST)
    check(np.isfinite(pr) and pr < 0.02, f"point_source_rmse: a point source's own profile fits ({pr:.4f})")

    with tempfile.TemporaryDirectory() as tmp:
        # ── the cells ──
        bad = os.path.join(tmp, "placeholder.swc"); good = os.path.join(tmp, "traced.swc")
        swc(bad, 2.8, 0.125, axon=False)
        swc(good, 8.0, np.linspace(1.6, 0.4, 30), axon=True)
        mb = mau.morphology_metrics(bad); mg_ = mau.morphology_metrics(good)
        fb = mau.flags(mb); fg = mau.flags(mg_)
        check(mb["dend_diam_distinct"] == 1 and abs(mb["dend_diam_um"] - 0.25) < 1e-9, "swc_diameters: one placeholder dendrite diameter read")
        check({"diam-placeholder", "soma-small", "no-axon"} <= set(fb), f"placeholder reconstruction flagged ({','.join(fb)})")
        check(not ({"diam-placeholder", "soma-small", "no-axon"} & set(fg)), "traced reconstruction with an axon not flagged (negative control)")
        check(mau.flags(mb, reduced=True) == [], "a reduced template is exempt from the size flags")

        t = np.arange(0, 9.0, 0.02)
        v_ok = -65 + 100 * np.exp(-0.5 * ((t - 3.6) / 0.35) ** 2)
        e_ok = -np.exp(-0.5 * ((t - 3.6) / 0.2) ** 2)[:, None]
        m = mau.spike_metrics(t, v_ok, e_ok, [1.0], 2.0, 1.0, 55.0)
        check(mau.flags(m) == [] and not m["peak_in_pulse"] and m["post_pulse_share"] > 0.9
              and abs(m["amp_mV"] - 100) < 1 and 0.6 < m["half_width_ms"] < 1.0,
              "a 100 mV spike after the pulse: no flag (negative control)")
        v_bad = -65 + 255 * np.exp(-0.5 * ((t - 2.9) / 0.35) ** 2)
        e_bad = -np.exp(-0.5 * ((t - 2.5) / 0.15) ** 2)[:, None]
        m = mau.spike_metrics(t, v_bad, e_bad, [1.0], 2.0, 1.0, 55.0)
        fl = mau.flags(m)
        check({"above-ENa", "amplitude", "pulse-dominated"} <= set(fl) and m["peak_in_pulse"],
              f"+190 mV inside the pulse: above-ENa, amplitude, pulse-dominated ({','.join(fl)})")
        m = mau.spike_metrics(t, np.full_like(t, -65.0) + 20 * (t > 2) * (t < 3), e_ok, [1.0], 2.0, 1.0, 55.0)
        check("no-spike" in mau.flags(m), "a soma that never crosses 0 mV: no-spike")

        cb = mau.audit_cell(bad, "pyramidal"); cg = mau.audit_cell(good, "pyramidal")
        check("diam-placeholder" in cb["flags"] and "above-ENa" in cb["flags"] and cb["area_um2"] < 2000,
              f"audit_cell, placeholder: {cb['area_um2']:.0f} um2, peak {cb['v_peak_mV']:.0f} mV, flagged")
        check("diam-placeholder" not in cg["flags"] and cg["area_um2"] > cb["area_um2"] and cg["axon_um"] > 0,
              f"audit_cell, traced: {cg['area_um2']:.0f} um2, peak {cg['v_peak_mV']:.0f} mV, no size flag")
        rows = mau.audit_cells([bad, os.path.join(tmp, "missing.swc")], {}, default_kind="pyramidal")
        check(rows[1]["flags"] and rows[1]["flags"][0].startswith("failed"), "audit_cells: a cell that does not load is reported, not fatal")
        cnt, lines = mau.summarize_cells(rows)
        check(cnt.get("failed") == 1 and any("[warn]" in ln for ln in lines), "summarize_cells counts and warns")
        cpath = os.path.join(tmp, "cells.tsv"); mau.write_cells(cpath, rows)
        body = [ln for ln in read_lines(cpath) if not ln.startswith("#")]
        check(len(body) == 3 and body[0].split("\t")[0] == "morphology", "write_cells: header and one row per cell")

        # ── the sub-command ──
        ses = os.path.join(tmp, "ses"); os.makedirs(ses)
        probe = os.path.join(tmp, "p.probe")
        with open(probe, "w") as fh:
            fh.write("probeFile:\n  sites:\n    count_per_shank: 8\n    geometry:\n"
                     + "".join(f"    - [{x}, {y}]\n" for x, y in TOP_FIRST))
        nspk, ns, nc = 600, 32, 8
        clu = np.repeat([2, 3, 4], nspk // 3).astype(np.int32)
        prof = {2: np.array([.2, .5, 1, .6, .3, .2, .1, .05]), 3: np.array([.05, .1, .2, .4, .8, 1, .5, .2]),
                4: np.array([1, .7, .4, .2, .1, .05, .03, .02])}
        wave = -np.exp(-0.5 * ((np.arange(ns) - 13) / 2.5) ** 2)
        spk = np.stack([np.outer(wave, prof[c]) * 800 + rng.normal(0, 30, (ns, nc)) for c in clu]).astype(np.int16)
        spk.tofile(os.path.join(ses, "r.spk.standard.1"))
        np.sort(rng.integers(100, 10_000_000, nspk)).astype(np.int64).tofile(os.path.join(ses, "r.res.1"))
        np.r_[np.int32(5), clu].astype(np.int32).tofile(os.path.join(ses, "r.clu.stderiv.1.t"))
        base = ["--base", "r", "--group", "1", "--variant", "stderiv", "--tag", "t", "--nsamp", str(ns), "--nchan", str(nc),
                "--probe", probe, "--channels", "0,1,2,3,4,5,6,7", "--min-spikes", "100", "--step", "20",
                "--depth-max", "100", "--lat-min", "20", "--lat-max", "60", "--rotations", "0", "--atoms", "0"]
        tab_p = os.path.join(tmp, "t.npz")
        r1 = run(base + ["--morphologies", good + "," + bad, "--allow-unmanifested", "--kind", "pyramidal",
                         "--table", tab_p, "--out", os.path.join(tmp, "a.tsv")], ses)
        check(r1.returncode == 0 and os.path.exists(tab_p), "localize builds a table and writes the sidecar" + ("" if r1.returncode == 0 else ": " + r1.stderr[-300:]))
        check("between two sites" in r1.stdout and "away from the tip (first channel" in r1.stdout,
              "the run names the geometry and warns that the grid cannot hold a soma between the sites")
        check(mlz.PositionTable.load(tab_p).meta.get("geometry") == mau.geometry_signature(TOP_FIRST), "the table records its site geometry")
        r2 = run(base + ["--table", tab_p, "--morphologies", good + "," + bad, "--allow-unmanifested", "--kind", "pyramidal",
                         "--out", os.path.join(tmp, "b.tsv"), "--audit", os.path.join(tmp, "b.audit.tsv"),
                         "--audit-cells", os.path.join(tmp, "b.cells.tsv")], ses)
        check(r2.returncode == 0, "localize with --audit and --audit-cells on the cached table" + ("" if r2.returncode == 0 else ": " + r2.stderr[-300:]))
        if r1.returncode == 0 and r2.returncode == 0:
            a = read_lines(os.path.join(tmp, "a.tsv")); b = read_lines(os.path.join(tmp, "b.tsv"))
            check(a == b and len(a) > 4, "the sidecar is the same file with and without the audit")
            nrow = sum(1 for ln in a if ln and not ln.startswith("#")) - 1
            rep = [ln for ln in read_lines(os.path.join(tmp, "b.audit.tsv")) if not ln.startswith("#")]
            check(len(rep) - 1 == nrow == 3 and rep[0].split("\t")[:4] == ["cluster", "atom", "n", "rmse"],
                  "the audit has one row per sidecar row")
            cells = [ln.split("\t") for ln in read_lines(os.path.join(tmp, "b.cells.tsv")) if not ln.startswith("#")][1:]
            fl = {c[0]: c[2] for c in cells}
            check("diam-placeholder" in fl.get("placeholder", "") and "diam-placeholder" not in fl.get("traced", "x"),
                  "the cells file flags the placeholder reconstruction and not the traced one")
            check("cached table matches the site geometry" in r2.stdout, "a cached table of the same geometry is accepted and said so")
        r3 = run(base + ["--table", tab_p, "--flip-y", "0", "--out", os.path.join(tmp, "c.tsv")], ses)
        check(r3.returncode != 0 and "another site geometry" in (r3.stderr + r3.stdout) and not os.path.exists(os.path.join(tmp, "c.tsv")),
              "a cached table from the unmirrored shank is refused under --flip-y")
        r4 = run(base + ["--table", tab_p, "--flip-y", "0", "--force-table", "--out", os.path.join(tmp, "c.tsv")], ses)
        check(r4.returncode == 0 and os.path.exists(os.path.join(tmp, "c.tsv")), "--force-table fits against it anyway")
        r5 = run(base + ["--flip-y", "0", "--morphologies", good, "--allow-unmanifested", "--kind", "pyramidal",
                         "--table", os.path.join(tmp, "f.npz"), "--out", os.path.join(tmp, "f.tsv")], ses)
        check(r5.returncode == 0 and "between two sites" not in r5.stdout and "towards the probe tip (last channel" in r5.stdout,
              "mirrored shank: no geometry warning (negative control)")
        old = mlz.PositionTable.load(tab_p); old.meta = {"n_morph": "2"}; old_p = os.path.join(tmp, "old.npz"); old.save(old_p)
        r6 = run(base + ["--table", old_p, "--out", os.path.join(tmp, "o.tsv")], ses)
        check(r6.returncode == 0 and "records no site geometry" in r6.stdout, "a table from before the record: used, with a warning")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
