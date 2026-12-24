"""The alignment's baseline as a setting (0.185.0): fiber_autosort.shifted(baseline=), and its way through fiber_tight,
fiber_spread, fiber-cluster's options and fiber-autosort's spawned workers.

NEGATIVE CONTROLS: with the default baseline the window at zero shift is not the input; the band of a clean cell is
wider than the noise and a limit it passes without the baseline cuts it; one cell at two sizes costs one median more,
and fiber-overlap-merge refuses it at a limit it passes without the baseline.
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_autosort as fa, fiber_cluster as fc, fiber_overlap_merge as om, \
    fiber_spread as fsp, fiber_tight as ft                                                                  # noqa: E402

fails = 0
T = np.arange(32)
P = np.array([0.3, 0.6, 1.0, 0.8, 0.5, 0.3, 0.2, 0.1])
SD = 50.0


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def spikes(rng, size, early=0.0, jitter=0.3, prof=P):
    """One cell: a trough at sample 14, and `early` of it as a bump in the window's first samples (a wide spike's start)."""
    size = np.asarray(size, float)
    s = rng.normal(0, jitter, len(size))[:, None]
    w = -np.exp(-0.5 * ((T - 14 - s) / 2.0) ** 2) + 0.35 * np.exp(-0.5 * ((T - 20 - s) / 3.5) ** 2) \
        + early * np.exp(-0.5 * ((T - 1 - s) / 3.0) ** 2)
    return (size[:, None, None] * w[:, :, None] * prof + rng.normal(0, SD, (len(size), 32, 8))).astype(np.float32)


def main():
    rng = np.random.default_rng(5)
    noise = np.full(8, SD ** 2)

    print("shifted(baseline=)")
    W = rng.normal(0, SD, (40, 32, 8))
    z0, z3, zd = (fa.shifted(W, [0.0], 14, 6, baseline=b)[0] for b in (0, 3, None))
    check("baseline 0: the window at zero shift is the input", np.allclose(z0, W[:, 8:21], atol=1e-6))
    check("NEGATIVE CONTROL: the default (3) is not, and is the input less the mean of its first 3 samples",
          not np.allclose(z3, W[:, 8:21], atol=1.0) and np.allclose(z3, (W - W[:, :3].mean(1, keepdims=True))[:, 8:21], atol=1e-6)
          and np.array_equal(z3, zd) and fa.BASELINE == 3)

    print("the band of one clean cell (fiber_tight)")
    A = spikes(rng, np.full(600, 900.0))
    rows = np.arange(len(A))
    b0 = ft.band_width(ft.about_median(A, rows, 14, baseline=0)[0], noise).max()
    b3 = ft.band_width(ft.about_median(A, rows, 14)[0], noise).max()
    check(f"without the baseline the band is the noise's ({b0:.2f}); with it the noise of 3 samples is on every sample ({b3:.2f})",
          b0 < 1.3 and b3 > b0 + 0.2)
    t0 = ft.tighten(A, [rows], 14, 1.35, noise, baseline=0)
    t3 = ft.tighten(A, [rows], 14, 1.35, noise)
    check(f"tighten at 1.35 leaves the cell whole without the baseline; NEGATIVE CONTROL: with it the cell is cut ({len(t3)} pieces)",
          len(t0) == 1 and len(t3) > 1)

    print("one median for both (fiber_spread.joint_residual)")
    B = np.concatenate([spikes(rng, np.full(400, 900.0), early=0.3), spikes(rng, np.full(400, 760.0), early=0.3)])
    big, small = np.arange(400), np.arange(400, 800)
    j0 = fsp.joint_residual(B, big, small, 14, noise, baseline=0).max()
    j3 = fsp.joint_residual(B, big, small, 14, noise).max()
    check(f"one cell at two sizes, its start inside the first 3 samples: the baseline adds its size to every sample "
          f"({j3:.2f} with, {j0:.2f} without)", j3 > j0 + 0.05)
    h0 = fsp.joint_residual(B, big[::2], big[1::2], 14, noise, baseline=0).max()
    check(f"NEGATIVE CONTROL: two halves of one size cost nothing either way ({h0:.2f})", abs(h0) < 0.05)
    s0 = fsp.stretch_residual(B, np.arange(800) * 100, big, small, 14, 10 ** 6, noise, baseline=0)
    check("stretch_residual passes the setting on", np.isclose(s0, j0))

    print("the aligned interquartile limit (fiber_spread.union_spread, too_wide) and fiber-overlap-merge")
    o = rng.permutation(800)
    Bo, lab, t = B[o], np.repeat([2, 3], 400)[o], np.sort(rng.integers(0, 32552 * 600, 800))
    rows = {c: np.flatnonzero(lab == c) for c in (2, 3)}
    u0, u3 = (fsp.union_spread(Bo, rows[2], rows[3], 14, aligned=True, baseline=b) for b in (0, None))
    check(f"the same cell at two sizes is wider with the baseline ({u3:.2f}) than without ({u0:.2f})", u3 > u0 + 0.1)
    lim = (u0 + u3) / 2
    check("too_wide passes the setting on: a limit between the two refuses the pair only with the baseline",
          not fsp.too_wide([(Bo, lim)], rows[2], rows[3], 14, aligned=True, baseline=0)
          and fsp.too_wide([(Bo, lim)], rows[2], rows[3], 14, aligned=True))
    tm = {c: np.median(Bo[r], 0) for c, r in rows.items()}
    kw = dict(wx=(14, 10, 6), spread=lim, spread_aligned=True)
    inside = lambda b: len(om.join_chunk([2, 3], rows, tm, Bo, t, float(t.max()), 65, baseline=b, **kw)[0])     # noqa: E731
    pc = [dict(chunk=k, members=[c], rows=rows[c], T=tm[c]) for k, c in enumerate((2, 3))]
    whole = [(0, int(t.max()) + 1, 0, 1)] * 2                    # both pieces in the shared minutes
    across = lambda b: len(om.link_chunks(pc, whole, t, 65, W=Bo, baseline=b, **kw)[0])                         # noqa: E731
    check("fiber-overlap-merge --baseline 0 joins the cell at that limit, inside a chunk and across two",
          inside(0) == 1 and across(0) == 1, f"{inside(0)}, {across(0)}")
    check("NEGATIVE CONTROL: with the default baseline both passes refuse it", inside(None) == 2 and across(None) == 2,
          f"{inside(None)}, {across(None)}")

    print("fiber-cluster and fiber-autosort")
    check("fiber-cluster: --baseline is a sort setting, 3 by default (FK_CLUSTER_BASELINE)",
          fc.DEFAULTS["baseline"] == 3 and "baseline" in fc.SORT_KEYS)
    cells = [spikes(rng, np.full(60, 600.0 + 60 * k), prof=np.roll(P, k)) for k in range(8)]
    spk = np.concatenate(cells).astype(np.int16)
    tasks = [(k + 2, np.arange(60 * k, 60 * (k + 1))) for k in range(8)]
    sh = np.arange(-2.0, 2.0 + 1e-9, 0.25)
    one = fa._first_pass(tasks, spk, 1, sh, 14, 8, (0.8, 1.25), 3.0, np, lambda m: None, baseline=0)
    ref = fa._first_pass(tasks, spk, 1, sh, 14, 8, (0.8, 1.25), 3.0, np, lambda m: None)
    with tempfile.TemporaryDirectory() as td:
        fn = os.path.join(td, "w.spk")
        spk.tofile(fn)
        mm = np.memmap(fn, np.int16, "r", shape=spk.shape)
        two = fa._first_pass(tasks, mm, 2, sh, 14, 8, (0.8, 1.25), 3.0, np, lambda m: None, baseline=0)
        same = all(np.array_equal(one[c][0], two[c][0]) and np.allclose(one[c][1], two[c][1]) for c in one)
        check("the spawned workers realign with the setting they are handed (the same as one process)", same)
        del mm
    differs = any(one[c][1].shape != ref[c][1].shape or not np.allclose(one[c][1], ref[c][1]) for c in one)
    check("NEGATIVE CONTROL: the default baseline gives other aligned spikes", differs)
    clu = np.repeat(np.arange(2, 10), 60)
    g0 = fa.autosort(clu, spk, baseline=0)
    check("fiber-autosort --baseline 0 runs and keeps the eight cells apart", len(g0["groups"]) == 8, str(g0["groups"]))

    print("test_baseline:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
