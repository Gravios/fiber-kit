"""fiber_tight (0.183.0): the first components cut until their bands about the median are tight on every channel.

NEGATIVE CONTROLS: a tight component is left whole; the limit off changes nothing; a random cut leaves the band wide.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_cluster as fc, fiber_spread as fsp, fiber_tight as ft   # noqa: E402

fails = 0
T = np.arange(32)


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def spikes(rng, size, prof, jitter=0.3):
    size = np.asarray(size, float)
    s = rng.normal(0, jitter, len(size))[:, None]
    w = -np.exp(-0.5 * ((T - 14 - s) / 2.0) ** 2) + 0.35 * np.exp(-0.5 * ((T - 20 - s) / 3.5) ** 2)
    return (size[:, None, None] * w[:, :, None] * prof + rng.normal(0, 50, (len(size), 32, 8))).astype(np.float32)


def main():
    rng = np.random.default_rng(3)
    P = np.array([0.3, 0.6, 1.0, 0.8, 0.5, 0.3, 0.2, 0.1])
    Q = P.copy(); Q[6] = 0.7                                        # differs on one weak channel only
    W = np.concatenate([spikes(rng, rng.normal(600, 15, 400), P), spikes(rng, rng.normal(600, 15, 300), Q),
                        spikes(rng, rng.uniform(300, 1200, 600), P), spikes(rng, rng.normal(900, 15, 400), P)])
    a, b = np.arange(700), np.arange(700, 1300)
    c = np.arange(1300, 1700)
    nz = fsp.edge_noise(W)

    def worst(r):
        return ft.band_width(ft.about_median(W, r, 14)[0], nz)
    check("a component of one cell and one size: every channel near the noise", worst(c).max() < 1.6, str(worst(c).round(2)))
    check("two cells that differ on one channel: that channel's band is wide", int(worst(a).argmax()) == 6 and worst(a).max() > 2,
          str(worst(a).round(2)))
    out = ft.tighten(W, [a, b, c], 14, 1.6, nz)
    check("every spike in one piece, none lost", np.array_equal(np.sort(np.concatenate(out)), np.arange(1700)))
    big = [r for r in out if len(r) >= ft.MIN_N]
    check("no piece that could be cut is wider than the limit", max(worst(r).max() for r in big) <= 1.6)
    mix = sum(min((r < 400).sum(), ((r >= 400) & (r < 700)).sum()) for r in out)
    check(f"the two cells are apart ({mix} of 700 spikes with the other)", mix <= 14)
    nb = sum(1 for r in out if len(r) and r.min() >= 700 and r.max() < 1300)
    check(f"one cell over a fourfold range of size: several levels ({nb})", nb >= 3)
    check("NEGATIVE CONTROL: the tight component is left whole", any(np.array_equal(r, c) for r in out))
    p = rng.permutation(b)
    check("NEGATIVE CONTROL: a cut at random leaves the band wide", worst(np.sort(p[:300])).max() > 0.8 * worst(b).max())

    print("a limit that grows with the size")
    big, small = (spikes(rng, rng.normal(a, 0.1 * a, 400), P) for a in (2400, 300))     # both vary by 10 % of their size
    V = np.concatenate([big, small, spikes(rng, rng.normal(2400, 240, 100), Q)])
    lv, sm, mixed = np.arange(400), np.arange(400, 800), np.r_[np.arange(300), np.arange(800, 900)]
    n0, n1 = (len(ft.tighten(V, [lv], 14, 1.6, nz, grow=g)) for g in (0.0, 0.12))
    check(f"a large cell that varies by a tenth of its size: {n0} levels at one limit, {n1} with --band-grow 0.12", n0 > 2 and n1 == 1)
    check("a small one is whole either way", all(len(ft.tighten(V, [sm], 14, 1.6, nz, grow=g)) == 1 for g in (0.0, 0.12)))
    got = ft.tighten(V, [mixed], 14, 1.6, nz, grow=0.12)
    kept = sum(min((r < 800).sum(), (r >= 800).sum()) for r in got)
    check(f"NEGATIVE CONTROL: another cell in it is still cut out ({kept} of 400 with the other)", len(got) > 1 and kept <= 20)

    print("in fiber-cluster")
    F = np.stack([W[:, 14 - 2:14 + 3, ch].mean(1) for ch in range(8)], 1)
    res = np.sort(rng.integers(0, 32552 * 600, len(W)))
    kw = dict(bands=1, overlap=0.0, k_per=400, k_min=2, k_max=4)

    def split(lim):
        s = fc.BandSorter(W, F, res, 32552.0, 14, band_width=lim, **kw)
        comps, ids, _ = s.split(np.arange(len(W)), 1)
        return comps, ids, s
    c1, ids, s = split(1.6)
    c0, _, _ = split(0.0)
    check(f"--band-width: {len(c0)} components become {len(c1)}, each a leaf of the tree",
          len(c1) > len(c0) and len(ids) == len(c1) and all(np.all(s.cnode[r] == i) for r, i in zip(c1, ids)))
    ref, _, _ = split(0.0)
    check("NEGATIVE CONTROL: 0 leaves the mixture as it is", len(ref) <= 4)
    print("test_tight:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
