"""fiber_bands: the band distance of two sets of spikes and the timing of burst spikes; the two joins that ask them.

Two cells here differ on three channels only (0.4 of the size), one is a tenth of the other: their medians have a cosine
above 0.97 and their spikes together are no wider than the large cell's own.  Each check has its NEGATIVE CONTROL.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from fiber_kit import fiber_bands as fb             # noqa: E402
from fiber_kit import fiber_cluster as fc           # noqa: E402
from fiber_kit import fiber_lib as fl               # noqa: E402
from fiber_kit import fiber_overlap_merge as om     # noqa: E402
from fiber_kit import fiber_spread as fsp           # noqa: E402

SR, NS, NC, PEAK = 32552, 32, 8, 14
fails = 0


def check(name, cond):
    global fails
    print(("  ok    " if cond else "  FAIL  ") + name)
    fails += not cond


s = np.arange(NS) - PEAK
SHAPE = -np.exp(-0.5 * (s / 1.8) ** 2) + 0.35 * np.exp(-0.5 * ((s - 6) / 3.0) ** 2)
SITES = np.array([0.7, 1.0, 0.9, 0.8, 0.5, 0.45, 0.4, 0.35])
OTHER = SITES * np.array([1, 1, 1, 1, 1, 0.4, 0.4, 0.4])
NOISE = 60.0


def spikes(rng, n, sites, amp=1000.0, jitter=0.4, cv=0.08):
    a = amp * np.exp(rng.normal(0, cv, n))
    t = rng.normal(0, jitter, n)
    x = np.stack([np.interp(s - d, s, SHAPE) for d in t])
    return (a[:, None, None] * x[:, :, None] * sites + rng.normal(0, NOISE, (n, NS, NC))).astype(np.int16)


def the_distance(rng):
    print("the distance")
    W = np.concatenate([spikes(rng, 900, SITES), spikes(rng, 100, OTHER), spikes(rng, 200, SITES, amp=700),
                        np.roll(spikes(rng, 200, SITES), 2, axis=1)])
    big, small, burst, late = np.arange(900), np.arange(900, 1000), np.arange(1000, 1200), np.arange(1200, 1400)
    S = {k: [fb.shape_of(W, r, PEAK)] for k, r in dict(a=big[::2], b=big[1::2], small=small, burst=burst, late=late).items()}
    same, two = fb.distance(S["a"], S["b"]), fb.distance(S["a"], S["small"])
    Tm = np.stack([np.median(W[r], 0) for r in (big, small)])
    cos = fl.wcos_matrix(Tm, PEAK, 10, 6)[0, 1]
    wide = fsp.union_spread(W, big, np.concatenate([big[:180], small[:20]]), PEAK)
    print(f"        halves of a cell {same:.2f}, the other cell {two:.2f}; cosine {cos:.4f}; width of the two together {wide:.2f}")
    check("two halves of a cell lie within half a band, the other cell more than 1.5 bands away", same < 0.5 and two > 1.5)
    check("NEGATIVE CONTROL: the cosine of the two cells is above 0.97 and the width of the two together says nothing",
          cos > 0.97 and wide < 1.25)
    check("the same whichever way round, within a tenth", abs(two - fb.distance(S["small"], S["a"])) < 0.1 * two)
    check("a shift of two samples between two sets is not a distance", fb.distance(S["a"], S["late"]) < 0.5)
    real, free = fb.distance(S["a"], S["burst"]), fb.distance(S["a"], S["burst"], free=True)
    check("spikes 0.7 of the size are out of the band, and in it with the size free", real > 1.5 and free < 0.5)
    check("NEGATIVE CONTROL: the other cell stays out of it with the size free", fb.distance(S["a"], S["small"], free=True) > 1.0)
    check("a group's distance is the mean over its members, not its nearest one's",
          real > fb.distance(S["a"] + S["burst"], S["burst"]) > fb.distance(S["burst"], S["burst"]) + 0.3)
    check("under 25 spikes there is no shape, and nothing is refused",
          fb.shape_of(W, big[:24], PEAK) is None and not fb.out_of_band(1.0, [None], S["a"]))
    check("the limit: 0 asks nothing", fb.out_of_band(1.2, S["a"], S["small"]) and not fb.out_of_band(0, S["a"], S["small"]))


def the_growth(rng):
    print("the band grows with the amplitude")
    # one cell's bursts, a fifth smaller, on a small and on a large cell; and another cell (OTHER) beside the large one
    W = np.concatenate([spikes(rng, 300, SITES, amp=a) for a in (400, 320, 2400, 1920)] + [spikes(rng, 300, OTHER, amp=2400)])
    P = [np.arange(300 * i, 300 * (i + 1)) for i in range(5)]
    S0, S1 = ([fb.shape_of(W, r, PEAK, grow=g) for r in P] for g in (0.0, 0.15))
    d0, d1 = (lambda i, j: fb.distance([S0[i]], [S0[j]])), (lambda i, j: fb.distance([S1[i]], [S1[j]]))      # noqa: E731
    print(f"        a fifth smaller: small cell {d0(0, 1):.2f}, large {d0(2, 3):.2f}; with grow {d1(0, 1):.2f}, {d1(2, 3):.2f}; another cell {d1(2, 4):.2f}")
    check("in noise alone the same share of size lies further apart on a large cell", d0(2, 3) > 1.4 * d0(0, 1))
    check("with grow 0.15 the large cell's is nearer by a fifth and more, the small one's by less than a tenth",
          d1(2, 3) < 0.8 * d0(2, 3) and d1(0, 1) > 0.9 * d0(0, 1))
    check("NEGATIVE CONTROL: another cell still lies further than the cell's own smaller spikes", d1(2, 4) > 1.3 * d1(2, 3))
    check("NEGATIVE CONTROL: grow 0 is the band as it was", all((x["w2"] == x["s2"]).all() for x in S0))
    f0, f1 = (fb.distance([S[2]], [S[3]], free=True) for S in (S0, S1))
    check("with the size free nothing grows", f0 == f1)


def trains(rng, dur=1800.0):
    """A cell's spikes, the later spikes of its bursts, and another cell that fires at the same rate."""
    first = np.sort(rng.uniform(1, dur, 1500))
    first = first[np.r_[True, np.diff(first) > 0.05]]
    late = first[::2] + rng.uniform(0.004, 0.02, len(first[::2]))
    return [np.rint(x * SR).astype(np.int64) for x in (first, late, np.sort(rng.uniform(1, dur, len(late))))]


def the_timing(rng):
    print("the timing")
    a, late, other = trains(rng)
    ok, got = fb.follows(a, late, SR)
    check("later spikes of a cell's bursts follow it", ok and got > 0.9)
    check("NEGATIVE CONTROL: another cell of that rate does not", not fb.follows(a, other, SR)[0] and abs(fb.follows(a, other, SR)[1]) < 0.1)
    check("NEGATIVE CONTROL: the cell does not follow its later spikes", not fb.follows(late, a, SR)[0])
    fast = np.sort(rng.choice(int(1800 * SR), 90000, replace=False))
    got = fb.follows(fast, other, SR)
    check("NEGATIVE CONTROL: a 50 Hz neighbour, a spike of which comes before nearly every spike, is no owner",
          not got[0] and abs(got[1]) < 0.2)
    near = np.concatenate([late, a[1::2] + int(0.001 * SR)])
    check("NEGATIVE CONTROL: spikes inside the refractory period are not a burst's", not fb.follows(a, near, SR)[0])


def the_sort(rng):
    print("fiber-cluster")
    W = np.concatenate([spikes(rng, 400, SITES), spikes(rng, 400, SITES), spikes(rng, 200, OTHER)])
    parts = [np.arange(0, 400), np.arange(400, 800), np.arange(800, 1000)]
    T = np.sort(rng.choice(int(SR * 6000), len(W), replace=False))[rng.permutation(len(W))]
    F = fc.pca_features(W, 3)

    def joined(limit):
        x = fc.BandSorter(W, F, T, SR, PEAK, join_band=limit)
        g, _ = x.join_open(parts, [x.H.add("leaf", 1) for _ in parts], 1)
        return sorted(len(v) for v in g), x.apart
    check("--join-band 1.2: the open joins keep the other cell out", joined(1.2) == ([200, 800], 1))
    check("NEGATIVE CONTROL: --join-band 0 joins the three", joined(0.0) == ([1000], 0))

    def attached(limit):
        x = fc.BandSorter(W, F, T, SR, PEAK, lock_iso=1e9, x_locked=(0.97,), join_band=limit)
        u = x.new_unit(1, True)
        x.lab[parts[0]] = u; x.locked[parts[0]] = True
        x.units[u]["shapes"] = x.shape(parts[0])
        gids = [x.H.add("leaf", 2) for _ in range(2)]
        g, i = [list(v) for v in zip(*[(x.join_open([parts[k]], [gids[k - 1]], 2)[0][0], gids[k - 1]) for k in (1, 2)])]
        x.gshape = {}
        x.attach(g, i, 2, np.arange(len(W)), x.F, dict.fromkeys(("locked_new", "open_new", "to_locked", "to_open"), 0))
        return [bool(x.lab[parts[k]][0] == u) for k in (1, 2)]
    check("--join-band 1.2: the cell's other half attaches to its locked unit, the other cell does not", attached(1.2) == [True, False])
    check("NEGATIVE CONTROL: --join-band 0 attaches both", attached(0.0) == [True, True])

    def locks(limit):
        x = fc.BandSorter(W, F, T, SR, PEAK, join_band=limit)
        us = [x.new_unit(1, True) for _ in parts]
        for u, r in zip(us, parts):
            x.lab[r] = u; x.locked[r] = True
            x.units[u]["shapes"] = x.shape(r)
        x.merge_locked(1, 0.97)
        return len({int(x.lab[r[0]]) for r in parts})
    check("--join-band 1.2: locked units of one cell join, the other cell's does not", locks(1.2) == 2)
    check("NEGATIVE CONTROL: --join-band 0 joins the three", locks(0.0) == 1)


def the_chunks(rng):
    print("fiber-overlap-merge")
    n = 300
    W = np.concatenate([spikes(rng, n, SITES), spikes(rng, n, OTHER), spikes(rng, n, SITES), spikes(rng, n, OTHER)])
    clu = np.repeat([2, 3, 12, 13], n)
    span = int(600 * SR)
    res = np.concatenate([np.sort(rng.choice(span, n, replace=False)) for _ in range(2)]
                         + [span + np.sort(rng.choice(span, n, replace=False)) for _ in range(2)]).astype(np.int64)
    o = np.argsort(res, kind="stable")
    W, clu, res = W[o], clu[o], res[o]
    spans = [(0, span, 0, span), (span, 2 * span, span, 2 * span)]

    def groups(**kw):
        g, rep = om.merge_chunks(clu, W, res, SR, PEAK, spans, [], [], [], raw=W, refrac_min_exp=1e12, **kw)
        return [x for x in g if x[0] > 1], rep
    g, rep = groups(join_band=1.2)
    check("--join-band 1.2: each cell is one over the two chunks, never both", g == [[2, 12], [3, 13]])
    check("the report names what the band refused", any(r["result"] == "band" for r in rep))
    check("NEGATIVE CONTROL: --join-band 0 joins the two cells", groups()[0] == [[2, 3, 12, 13]])

    a, late, other = trains(rng)
    n = len(late)
    W = np.concatenate([spikes(rng, len(a), SITES), spikes(rng, n, SITES, amp=650)])

    def small(t, share):
        clu, res = np.repeat([2, 3], [len(a), n]), np.concatenate([a, t])
        o = np.argsort(res, kind="stable")
        spans = [(0, int(res.max()) + 1, 0, int(res.max()) + 1)]
        g, rep = om.merge_chunks(clu[o], W[o], res[o], SR, PEAK, spans, [], [], [], raw=W[o], refrac_min_exp=1e12,
                                 join_band=1.2, bursts=share)
        return [x for x in g if x[0] > 1], [(r["a"], r["b"]) for r in rep if r["step"] == "burst"]
    check("--bursts 0.35: a cell's smaller spikes that follow it go to it, and the report says so",
          small(late, 0.35) == ([[2, 3]], [(2, 3)]))
    check("NEGATIVE CONTROL: spikes of the same shape and size that do not follow it stay", small(other, 0.35) == ([[2], [3]], []))
    check("NEGATIVE CONTROL: --bursts 0 leaves the cell's own apart too", small(late, 0.0) == ([[2], [3]], []))


def the_proportions(rng):
    print("the proportions of the channels")
    rows = np.arange(250)
    sh = {k: fb.shape_of(spikes(rng, 250, sites, amp=amp) / NOISE, rows, PEAK)
          for k, sites, amp in (("cell", SITES, 1000), ("small", SITES, 700), ("other", SITES * np.array([1.2, 0.8] * 4), 1000), ("faint", SITES, 150))}
    gap = {k: float(fb.size_gap(sh["cell"]["m"], sh[k]["m"], 1.57 * (sh["cell"]["s2"] + sh[k]["s2"]) / 250)) for k in ("small", "other")}
    check("a cell's smaller spikes keep the proportions of its channels", gap["small"] < 2)
    check("NEGATIVE CONTROL: a cell a fifth larger on one side of the shank and smaller on the other does not", gap["other"] > 4)
    many = fb.size_gap(sh["cell"]["m"], np.stack([sh["small"]["m"], sh["other"]["m"]]), np.stack([1.57 * (sh["cell"]["s2"] + sh[k]["s2"]) / 250 for k in ("small", "other")]))
    check("one shape against several at once", np.allclose(many, [gap["small"], gap["other"]]))
    check("channels under 4 noise SD are not asked", float(fb.size_gap(sh["faint"]["m"], sh["faint"]["m"][:, ::-1], sh["faint"]["s2"] / 80)) == 0)


rng = np.random.default_rng(5)
the_distance(rng)
the_proportions(np.random.default_rng(8))
the_growth(np.random.default_rng(6))
the_timing(rng)
the_sort(rng)
the_chunks(rng)
print(f"test_bands: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
