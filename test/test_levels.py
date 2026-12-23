"""fiber_levels (0.180.0): a cluster of two energy levels taken apart; and the spread limit on aligned spikes, in the raw
windows as well as the method's (fiber_spread aligned, fiber-autosort --spread-raw).

NEGATIVE CONTROLS: one level is left whole; a cell that drifts, not brought back, looks like two; the children of the
hierarchy as they were would lie under two clusters; without --spread-raw the pair the derivative cannot tell apart merges.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_autosort as fa, fiber_chunks as fch, fiber_cluster as fc, fiber_levels as flv, \
    fiber_overlap_merge as om, fiber_spread as fsp                                                      # noqa: E402

fails = 0
T = np.arange(32)


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def wave(shift=0.0, width=2.0):
    s = np.asarray(shift, float)[..., None]
    return -np.exp(-0.5 * ((T - 14 - s) / width) ** 2) + 0.35 * np.exp(-0.5 * ((T - 20 - s) / 3.5) ** 2)


P = np.array([0.3, 0.6, 1.0, 0.8, 0.5, 0.3, 0.2, 0.1])


def spikes(rng, n, size, prof=P, jitter=0.0):
    return (size * rng.normal(1, 0.06, (n, 1, 1)) * wave(rng.normal(0, jitter, n) if jitter else np.zeros(n))[:, :, None]
            * prof + rng.normal(0, 25, (n, 32, 8))).astype(np.float32)


def main():
    rng = np.random.default_rng(1)
    print("two levels")
    W = np.concatenate([spikes(rng, 900, 600), spikes(rng, 400, 950), spikes(rng, 1200, 700), spikes(rng, 500, 600)])
    who = np.repeat([0, 1, 2, 3], [900, 400, 1200, 500])
    clu = np.repeat([5, 5, 7, fch.COLLIDED], [900, 400, 1200, 500])
    p = rng.permutation(len(clu)); W, who, clu = W[p], who[p], clu[p]
    out, parts = flv.split_levels(clu, W, 14)
    a = np.bincount(out[who == 0]).argmax(); b = np.bincount(out[who == 1]).argmax()
    right = np.mean(np.concatenate([out[who == 0] == a, out[who == 1] == b]))
    check(f"split once, {right:.1%} of the spikes on the right side", len(parts) == 1 and a != b and right > 0.98, str(parts))
    check("NEGATIVE CONTROL: a cluster of one level is left whole", np.all(out[who == 2] == 7))
    check("the reserved cluster is not touched, no reserved id given",
          np.all(out[who == 3] == fch.COLLIDED) and out[who < 3].max() == 8)
    o2, p2 = flv.split_levels(clu, W, 14, usable=~((clu == 5) & (np.arange(len(clu)) == np.flatnonzero(clu == 5)[0])))
    check("a cluster with a spike that was not brought back is not tried", not p2 and np.array_equal(o2, clu))
    size = 600 * np.where(rng.random(1500) < 0.5, 1.0, 1.5)             # one cell at two places of the shank
    D = (size[:, None, None] * wave(0.0)[None, :, None] * P + rng.normal(0, 25, (1500, 32, 8))).astype(np.float32)
    _, raw = flv.split_levels(np.full(1500, 3), D, 14)
    _, back = flv.split_levels(np.full(1500, 3), (D * (600 / size)[:, None, None]).astype(np.float32), 14)
    check("NEGATIVE CONTROL: a cell at two places is cut as recorded, not when brought back", len(raw) and not back, f"{raw} {back}")

    print("the hierarchy")
    clc = np.where(clu == 5, 30 + (np.arange(len(clu)) % 2), np.where(clu == 7, 40, 41))
    kids = flv.split_children(clc, clu, out)
    c, q = fa.hierarchy(out, out, kids)
    check("every child under one cluster", len(q) == kids.max() and np.all(q[c - 1] == out))
    check("the other clusters' children as they were", np.array_equal(kids[clu != 5], clc[clu != 5]))
    try:
        fa.hierarchy(out, out, clc); ok = False
    except ValueError:
        ok = True
    check("NEGATIVE CONTROL: the children as they were are under two", ok)

    print("the spread of aligned spikes")
    n = 200
    ja, jb = spikes(rng, n, 900, jitter=0.8), spikes(rng, n, 900, prof=P * np.array([1, 1, 1, 0.75, 1, 1, 1, 1]), jitter=0.8)
    same = spikes(rng, n, 900, jitter=0.8)
    U = lambda x, y, al: fsp.union_spread(np.concatenate([x, y]), np.arange(n), np.arange(n, 2 * n), 14, aligned=al)   # noqa: E731
    r0, r1, s1 = U(ja, jb, False), U(ja, jb, True), U(ja, same, True)
    check(f"two cells under 0.8 samples of jitter: {r1:.2f} aligned, {r0:.2f} as they are", r1 > r0 + 0.1)
    check(f"NEGATIVE CONTROL: two halves of one cell stay near 1 ({s1:.2f})", s1 < 1.25)
    sh = np.concatenate([np.roll(same, 2, axis=1)])
    check(f"a whole-sample offset between the two is taken out ({U(ja, sh, True):.2f})", U(ja, sh, True) < 1.3)

    print("both spaces in fiber-autosort")
    n = 600
    A, B = spikes(rng, n, 900), spikes(rng, n, 900, prof=P * np.array([1, 1, 1, 1, 1.25, 1.3, 1, 1]))
    R = np.concatenate([A, B]); cl = np.repeat([2, 3], n)
    t = np.sort(rng.integers(0, 32552 * 600, 2 * n)); o = rng.permutation(2 * n); R, cl = R[o], cl[o]
    der = np.concatenate([spikes(rng, n, 900), spikes(rng, n, 900)])[o]          # the same in the method's windows
    kw = dict(times=t, spread_spk=der, peak=14, stretch=32552 * 1200, spread=1.4, spread_aligned=True, veto_k=0, top_ch=3)
    g1 = fa.autosort(cl, R, spread_raw=1.4, **kw)
    g0 = fa.autosort(cl, R, spread_raw=0.0, **kw)
    check("--spread-raw refuses two cells alike in the method's windows", len(g1["groups"]) == 2 and len(g1["wider"]) == 1)
    check("NEGATIVE CONTROL: without it they merge", len(g0["groups"]) == 1)
    print("the residual around one median waveform")
    nz = fsp.edge_noise(R)
    check("edge_noise: the noise that was put in (25)", np.allclose(np.sqrt(nz), 25, rtol=0.1), str(np.sqrt(nz)))
    x, y = np.flatnonzero(cl == 2), np.flatnonzero(cl == 3)
    d2, d1 = fsp.joint_residual(R, x, y, 14, nz), fsp.joint_residual(R, x[::2], x[1::2], 14, nz)
    check(f"two cells: worst on the channel where they differ most ({d2.round(2)})", int(d2.argmax()) in (4, 5) and d2.max() > 1)
    check(f"NEGATIVE CONTROL: two halves of one cell gain nothing from two medians ({d1.max():.2f})", d1.max() < 0.25)
    kr = dict(times=t, peak=14, stretch=32552 * 1200, veto_k=0, top_ch=3)
    check("--residual refuses them; NEGATIVE CONTROL: without it they merge",
          len(fa.autosort(cl, R, residual=1.0, **kr)["groups"]) == 2 and len(fa.autosort(cl, R, **kr)["groups"]) == 1)

    print("fiber-overlap-merge: both spaces, inside a chunk and across two")
    rows = {2: np.flatnonzero(cl == 2), 3: np.flatnonzero(cl == 3)}
    tm = {c: np.median(der[r], 0) for c, r in rows.items()}
    kw = dict(wx=(14, 10, 6), spread=1.4, raw=R, spread_aligned=True)
    inside = lambda lim: len(om.join_chunk([2, 3], rows, tm, der, t, float(t.max()), 65, spread_raw=lim, **kw)[0])   # noqa: E731
    pc = [dict(chunk=k, members=[c], rows=rows[c], T=tm[c]) for k, c in enumerate((2, 3))]
    whole = [(0, int(t.max()) + 1, 0, 1)] * 2                    # both pieces in the shared minutes
    across = lambda lim: len(om.link_chunks(pc, whole, t, 65, W=der, spread_raw=lim, **kw)[0])                       # noqa: E731
    check("--spread-raw refuses the pair in both passes", inside(1.4) == 2 and across(1.4) == 2)
    check("NEGATIVE CONTROL: without it both join them", inside(0.0) == 1 and across(0.0) == 1)

    print("fiber-cluster --levels: the split units and the tree")
    W = np.concatenate([spikes(rng, 700, 600), spikes(rng, 400, 950), spikes(rng, 600, 700)])
    lab = np.repeat([2, 2, 3], [700, 400, 600]); H = fc.History()
    un = {u: H.add("unit", 0, label=u) for u in (2, 3)}
    lf = [H.add("leaf", 0, parent=un[2]), H.add("leaf", 0, parent=un[2]), H.add("leaf", 0, parent=un[3])]
    leaf = np.where(lab == 3, lf[2], np.where(np.arange(len(lab)) % 2, lf[0], lf[1]))
    out = dict(lab=lab.copy(), leaf=leaf.copy(), history=H, units={2: dict(locked=True), 3: dict(locked=False)}, unode=dict(un))
    parts = fc.split_units(W, out, 14, 0.1)
    clc, clp = fc.hierarchy(out["lab"], out["leaf"])             # raises when a child lies in two clusters
    check("the unit of two levels is two units, the other as it was", len(parts) == 1 and np.all(out["lab"][lab == 3] == 3)
          and set(out["units"]) == {2, 3, 4} and np.array_equal(clp[clc - 1], out["lab"]))
    nn, before = len(H.nodes), out["lab"].copy()
    check("a chunk with nothing to split is left as it is", fc.split_units(W, out, 14, 0.1) == []
          and np.array_equal(out["lab"], before) and len(H.nodes) == nn)
    tr = {r["id"]: r for r in fc.tree_rows(H, out["lab"], out["leaf"])}
    check("its leaves hang under it in the tree, every spike counted once",
          tr[out["unode"][4]]["n"] == int((out["lab"] == 4).sum()) and sum(r["n"] for r in tr.values() if r["kind"] == "unit") == len(lab))
    print("test_levels:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
