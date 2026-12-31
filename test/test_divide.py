"""fiber-divide: the look-alike units inside one parent taken apart, then the children moved by their links.

Synthetic group (32 samples x 8 channels, two hours, the shank moving 16 um).  Parent 2 holds two cells that differ in their channels'
proportions and lie within a join's band limit, their spikes mixed over its children; parent 3 is one cell whose burst spikes
shrink; parent 4 another cell.  Some spikes have a second spike on them.  Five hours more: two cells of one parent that share one of them
(--stretch-min), and a cell that one parent leaves and another takes up (--carry-on).
NEGATIVE CONTROLS: one cell is not divided, neither is one whose two shapes change inside its bursts, nor one
whose two shapes are two places it had one after the other; without the proportions the two
cells of parent 2 lie in one band; one cell is not divided by stretches either, and look-alikes, or two that fire inside each other's
refractory period, are not joined; a child that keeps its parent's refractory period does not move.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import fiber_bands as fbn, fiber_cells as fce, fiber_decollide as fdc, fiber_divide as fdv      # noqa: E402
from fiber_kit import neuro_io as nio      # noqa: E402

NS, NC, PEAK, SR, DUR = 32, 8, 14, 32552, 7200.0
fails = 0


def check(cond, name, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


S, T = np.arange(NS) - PEAK, np.arange(-60, 61)
WAVE = -np.exp(-0.5 * (T / 1.8) ** 2) + 0.35 * np.exp(-0.5 * ((T - 6) / 3.0) ** 2)
NOISE, AMP, Y = 40.0, 480.0, np.arange(NC) * 20.0
SIDE = np.where(np.arange(NC) % 2 == 0, 1.0, -1.0)                     # the two columns of sites
#         along the shank, width (um), to one side
PLACE = {"A": (62.0, 30.0, 0.17), "B": (62.0, 30.0, -0.17), "C": (110.0, 26.0, 0.0), "D": (20.0, 26.0, 0.0)}


def drift(t):
    return 8 * np.sin(np.pi * (np.asarray(t) / DUR - 0.5))


def spikes(rng, cell, t, size=None, lag=0.0, where=drift):
    c, w, side = PLACE[cell]
    site = np.exp(-0.5 * ((Y - c - where(t)[:, None]) / w) ** 2) * (1 + side * SIDE)
    a = AMP * np.exp(rng.normal(0, 0.06, len(t))) * (1 if size is None else size)
    x = np.stack([np.interp(S - d, T, WAVE) for d in rng.normal(0, 0.25, len(t)) + lag])
    return a[:, None, None] * x[:, :, None] * site[:, None, :]


def train(rng, n):
    """(times, size): single spikes and bursts of up to three, each smaller than the last; no interval under 3 ms."""
    t = np.sort(rng.uniform(0, DUR, n))
    two = rng.random(n) < 0.35
    three = two & (rng.random(n) < 0.5)
    b = t + rng.uniform(0.004, 0.008, n)
    c = b + rng.uniform(0.004, 0.008, n)
    t, s = np.r_[t, b[two], c[three]], np.r_[np.ones(n), np.full(two.sum(), 0.88), np.full(three.sum(), 0.78)]
    o = np.argsort(t)
    t, s = t[o], s[o]
    k = np.r_[True, np.diff(t) > 0.003]
    return t[k], s[k]


def noise(rng, W):
    return np.clip(np.rint(W + rng.normal(0, NOISE, W.shape)), -32768, 32767).astype(np.int16)


def session(seed=0, second=0.12):
    """-> windows, those less the second spike, samples, clu, clc, cell, has a second spike."""
    rng = np.random.default_rng(seed)
    W, t, clu, clc, cell = [], [], [], [], []
    for c, n, u, first in (("A", 2200, 2, 10), ("B", 1800, 2, 10), ("C", 2500, 3, 30), ("D", 2500, 4, 50)):
        x, s = train(rng, n)
        W.append(spikes(rng, c, x, s)); t.append(x); clu.append(np.full(len(x), u))
        clc.append(first + (x // 1200).astype(int) * 2 + (rng.random(len(x)) < 0.5))       # two children per 20 min; A and B share them
        cell.append(np.full(len(x), "ABCD".index(c)))
    W, t, clu, clc, cell = (np.concatenate(x) for x in (W, t, clu, clc, cell))
    o = np.argsort(t)
    W, t, clu, clc, cell = W[o], t[o], clu[o], clc[o], cell[o]
    hit = rng.random(len(t)) < second
    P = np.zeros_like(W)
    j = np.flatnonzero(hit)
    for lag in (-6, 5, 9):
        q = j[rng.integers(0, 3, len(j)) == 0]
        P[q] = spikes(rng, "D", t[q], None, lag)
        j = np.setdiff1d(j, q)
    hit[j] = False
    raw = noise(rng, W + P)
    left = np.clip(np.rint(raw - 0.92 * np.roll(P, 0, 1)), -32768, 32767).astype(np.int16)  # the second spike taken off, not quite
    return raw, left, np.rint(t * SR).astype(np.int64), clu, clc, cell, hit


def split(clu, cell, a=0, b=1):
    """The share of the spikes of cells a and b on the side of their own cell, the best way round."""
    x, y = clu[cell == a], clu[cell == b]
    u, v = (np.bincount(q).argmax() for q in (x, y))
    return 0.0 if u == v else ((x == u).sum() + (y == v).sum()) / (len(x) + len(y))


print("the proportions of the channels")
rng = np.random.default_rng(1)
t0 = np.full(250, 0.0)
sh = {c: fbn.shape_of(noise(rng, spikes(rng, c[0], t0, 0.8 if len(c) > 1 else 1.0)) / NOISE, np.arange(250), PEAK) for c in ("A", "B", "A-")}
gap = {c: float(fbn.size_gap(sh["A"]["m"], sh[c]["m"], 1.57 * 2 * sh["A"]["s2"] / 250)) for c in ("B", "A-")}
d = fbn.distance([sh["A"]], [sh["B"]])
check(d < 1.8, "NEGATIVE CONTROL: the two look-alikes lie within the band limit of a join", d)
check(gap["B"] > fce.UNLIKE > 2 * gap["A-"], "their channels do not keep one proportion; those of one cell's smaller spikes do", gap)

print("one parent")
W, L, res, clu, clc, cell, hit = session()
kw = dict(sr=SR, clean=~hit, shift=drift(res / SR), min_piece=20)
r = fdv.run(res, clu, clc, W, PEAK, spkc=dict(ok=True, nSpikes=len(W), rows=np.flatnonzero(hit), waves=L[hit]), do_migrate=False, **kw)
q = np.isin(cell, (0, 1))
check(r["new"] == 1 and set(np.unique(r["clu"])) == {2, 3, 4, 5}, "the parent of two cells is parted in two, the others stay whole", np.unique(r["clu"], return_counts=True))
check(split(r["clu"], cell) > 0.97, "each cell's spikes are together", split(r["clu"], cell))
check((r["clu"][clu == 3] == 3).all() and (r["clc"][clu == 3] == clc[clu == 3]).all(), "NEGATIVE CONTROL: a cell whose burst spikes shrink is not divided")
check(all(len(np.unique(r["clu"][r["clc"] == c])) == 1 for c in np.unique(r["clc"])), "every child is in one parent")
check(np.bincount(r["clu"][q & (cell == 0)]).argmax() == 2, "the larger part keeps the number")
h = hit & q
own = np.where(cell == 0, np.bincount(r["clu"][cell == 0]).argmax(), np.bincount(r["clu"][cell == 1]).argmax())
r0 = fdv.run(res, clu, clc, W, PEAK, do_migrate=False, **kw)
own0 = np.where(cell == 0, np.bincount(r0["clu"][cell == 0]).argmax(), np.bincount(r0["clu"][cell == 1]).argmax())
a, b = (r["clu"] == own)[h].mean(), (r0["clu"] == own0)[h].mean()
check(a > 0.9 > b + 0.1, "spikes with a second one go to their unit less that one (NEGATIVE CONTROL: without the .spkc they follow their child)", (a, b))

old = np.roll(L[hit], 1, 1)                                             # as after a realignment: the records a sample off their raw spikes
said = []
r5 = fdv.run(res, clu, clc, W, PEAK, spkc=dict(ok=True, nSpikes=len(W), rows=np.flatnonzero(hit), waves=old), do_migrate=False, log=said.append, **kw)
check(fdv.in_step(W, np.flatnonzero(hit), L[hit]).mean() > 0.9 and fdv.in_step(W, np.flatnonzero(hit), old).mean() < 0.2
      and (r5["clu"] == r0["clu"]).all() and any("not used" in x for x in said), "NEGATIVE CONTROL: cleaned records that lie a sample off their raw spikes are not used, and it says so", said)

print("two shapes of one cell")
x, s = train(rng, 4000)
coin = rng.random(len(x)) < 0.5                                       # the shape changes from spike to spike, inside bursts too
W1 = noise(rng, np.where(coin[:, None, None], spikes(rng, "A", x, s), spikes(rng, "B", x, s)))
c1, k1, res1 = np.full(len(x), 2), 10 + (x // 1200).astype(int), np.rint(x * SR).astype(np.int64)
r1 = fdv.run(res1, c1, k1, W1, PEAK, sr=SR, do_migrate=False)
check(r1["new"] == 0 and r1["asked"][0]["dip"] > 0.3 and r1["asked"][0]["flips"] > 0.8, "NEGATIVE CONTROL: two heaps whose spikes change sides inside a burst are one cell", r1["asked"])
f, n = fdv.flips(x, coin)
check(0.85 < f < 1.15 and n > 500, "a coin's flips count 1", (f, n))

print("a cell that drifts fast")
W2 = noise(rng, spikes(rng, "C", x, s, where=lambda t: 12 * np.sign(np.sin(2 * np.pi * np.asarray(t) / 2400.0))))
r4 = fdv.run(res1, c1, k1, W2, PEAK, sr=SR, do_migrate=False)
z = max(r4["asked"], key=lambda q: q["dip"])
check(r4["new"] == 0 and z["dip"] > 0.3 and z["flips"] < 0.3 and z["turns"] < 0.3, "NEGATIVE CONTROL: two places of one cell, 20 minutes at each: its bursts keep to one, "
      "but the two do not take turns", r4["asked"])

print("two units that share a part of the recording")
LONG = 5 * 3600.0
rng = np.random.default_rng(11)


def long_train(n, lo, hi):
    x, s = train(rng, n)
    x = lo + x / DUR * (hi - lo)                                       # the bursts stretch with the time: put back to their length
    first = np.r_[True, np.diff(x) > 0.02 * (hi - lo) / DUR]
    head = np.maximum.accumulate(np.where(first, np.arange(len(x)), 0))
    x = x[head] + (x - x[head]) * DUR / (hi - lo)
    o = np.argsort(x)
    return x[o], s[o]


slow = lambda t: 8 * np.sin(np.pi * (np.asarray(t) / LONG - 0.5))      # noqa: E731
xa, sa = long_train(7000, 0, 0.55 * LONG)                              # A for the first 165 min, B from 105: an hour together
xb, sb = long_train(1300, 0.35 * LONG, LONG)
xt, cl = np.r_[xa, xb], np.r_[np.zeros(len(xa), int), np.ones(len(xb), int)]
Wt = noise(rng, np.concatenate([spikes(rng, "A", xa, sa, where=slow), spikes(rng, "B", xb, sb, where=slow)]))
o = np.argsort(xt)
xt, cl, Wt = xt[o], cl[o], Wt[o]
ck, kk, rt = np.full(len(xt), 2), 10 + (xt // 1200).astype(int) * 2 + cl, np.rint(xt * SR).astype(np.int64)
mix = rng.random(len(xt)) < 0.1                                        # and one spike in ten under a child of the other
kk = np.where(mix & (np.abs(xt / LONG - 0.45) < 0.1), kk ^ 1, kk)
r6 = fdv.run(rt, ck, kk, Wt, PEAK, sr=SR, do_migrate=False)
r7 = fdv.run(rt, ck, kk, Wt, PEAK, sr=SR, do_migrate=False, stretch=0)
got = [x for x in r6["asked"] if x["ok"]]
check(r6["new"] == 1 and split(r6["clu"], cl) > 0.97 and got[0]["minutes"] is not None, "two units that share an hour of five are parted, before and after it too", (r6["new"], split(r6["clu"], cl), r6["asked"]))
print(f"       (over the whole of it alone: {r7['new']} parted)")
y, s = long_train(7000, 0, LONG)
W7 = noise(rng, spikes(rng, "A", y, s, where=slow))
r8 = [fdv.run(np.rint(y * SR).astype(np.int64), np.full(len(y), 2), 10 + (y // 1200).astype(int), W7, PEAK, sr=SR, do_migrate=False, seed=k) for k in (0, 1)]
check(not any(x["new"] for x in r8), "NEGATIVE CONTROL: one cell that drifts through the five hours is not, asked by stretches", [x["asked"] for x in r8])
x, s = long_train(7000, 0, LONG)
coin = rng.random(len(x)) < 0.5
W8 = noise(rng, np.where(coin[:, None, None], spikes(rng, "A", x, s, where=slow), spikes(rng, "B", x, s, where=slow)))
r9 = fdv.run(np.rint(x * SR).astype(np.int64), np.full(len(x), 2), 10 + (x // 1200).astype(int), W8, PEAK, sr=SR, do_migrate=False)
check(r9["new"] == 0, "NEGATIVE CONTROL: nor one whose two shapes change inside its bursts", r9["asked"])

x = np.sort(rng.uniform(0, 5400, 700))
one = turned = x > 2700                                                # one place after the other, five minutes of both
mid = np.abs(x - 2700) < 150
one = np.where(mid, rng.random(len(x)) < 0.5, turned)
check(fdv.turns_here(x[:0], one[:0]) == 0 and fdv.turns_here(x[:1], one[:1]) == 0 and fdv.turns_here(x, rng.random(len(x)) < 0.3) > 0.8,
      "a parting that leaves no spike with a share is answered, not an error (NEGATIVE CONTROL: with spikes the turns are still counted)")
check(fdv.turns_here(x, one) == 0 and fdv.turns_here(x, rng.random(len(x)) < 0.3) > 0.8, "NEGATIVE CONTROL: two shapes a few minutes side by side are not two units that take turns",
      (fdv.turns_here(x, one), fdv.turns_here(x, rng.random(len(x)) < 0.3)))

print("one cell in two parents")
both = (xa > 0.2 * LONG) & (xa < 0.4 * LONG)                           # A's later part under another parent, an hour of it under either
ta, ca = xa, np.where(both, np.where(rng.random(len(xa)) < 0.5, 3, 2), np.where(xa > 0.3 * LONG, 3, 2))
xd, sd_ = long_train(2500, 0, LONG)
xb2, sb2 = long_train(2500, 0, LONG)                                   # its look-alike B all along
tt = np.r_[ta, xb2, xd]
cc = np.r_[ca, np.full(len(xb2), 5), np.full(len(xd), 4)]
W9 = noise(rng, np.concatenate([spikes(rng, "A", ta, sa, where=slow), spikes(rng, "B", xb2, sb2, where=slow), spikes(rng, "D", xd, sd_, where=slow)]))
o = np.argsort(tt)
tt, cc, W9 = tt[o], cc[o], W9[o]
kc = cc * 100 + (tt // 1200).astype(int)
kw9 = dict(sr=SR, shift=slow(tt), min_piece=20, only=set())
g = fdv.run(np.rint(tt * SR).astype(np.int64), cc, kc, W9, PEAK, **kw9)
check(len(g["carried"]) == 1 and set(g["carried"][0][:2]) == {2, 3} and len(np.unique(g["clu"])) == 3, "a cell that one parent leaves and another takes up is one parent", (g["carried"], np.unique(g["clu"])))
check(5 in g["clu"] and (g["clu"][cc == 5] == 5).all(), "NEGATIVE CONTROL: its look-alike stays apart")
g = fdv.run(np.rint(tt * SR).astype(np.int64), cc, kc, W9, PEAK, carry=0.0, **kw9)
check(not g["carried"] and len(np.unique(g["clu"])) == 4, "NEGATIVE CONTROL: --carry-on 0 joins none")
one = np.isin(cc, (2, 3))                                              # the later part fires a millisecond after the first's spikes: two cells
t2 = tt.copy()
z2, z3 = np.flatnonzero(cc == 2), np.flatnonzero(cc == 3)
z = z2[(tt[z2] > 0.2 * LONG)]
m = min(len(z), len(z3))
t2[z3[:m]] = tt[rng.permutation(z)[:m]] + 0.0015
o = np.argsort(t2)
g = fdv.run(np.rint(t2[o] * SR).astype(np.int64), cc[o], cc[o] * 100 + (t2[o] // 1200).astype(int), W9[o], PEAK, sr=SR, shift=slow(t2[o]), min_piece=20, only=set(), move_within=1e-6)
keep, fce.refused = fce.refused, lambda close, e: np.zeros(np.shape(close), bool)
g0 = fdv.run(np.rint(t2[o] * SR).astype(np.int64), cc[o], cc[o] * 100 + (t2[o] // 1200).astype(int), W9[o], PEAK, sr=SR, shift=slow(t2[o]), min_piece=20, only=set(), move_within=1e-6)
fce.refused = keep
check(not g["carried"] and len(g0["carried"]) == 1, "NEGATIVE CONTROL: two that look the same but fire inside each other's refractory period stay two, for that alone", (g["carried"], g0["carried"]))

print("the migration")
truth = np.where(cell == 0, 2, np.where(cell == 1, 5, clu))
kids = np.where(cell == 1, clc + 100, clc)
wrong = truth.copy()
wrong[np.isin(kids, (13, 114))] = [5 if k == 13 else 2 for k in kids[np.isin(kids, (13, 114))]]
wrong[kids == 32] = 4
r2 = fdv.run(res, wrong, kids, W, PEAK, only=set(), **kw)
check((r2["clu"] == truth).all() and r2["moved"] == 3, "three children under a wrong parent go back to their own", (r2["moved"], (r2["clu"] != truth).sum()))
r3 = fdv.run(res, truth, kids, W, PEAK, only=set(), **kw)
check(r3["moved"] == 0 and (r3["clu"] == truth).all(), "NEGATIVE CONTROL: where all are right none moves", r3["moved"])
D = np.array([[np.inf, 0.5, 5, 0.1, 0.1], [0.5, np.inf, 5, 5, 5], [5, 5, np.inf, 5, 5], [0.1, 5, 5, np.inf, 0.2], [0.1, 5, 5, 0.2, np.inf]])
g, size = np.array([1, 1, 1, 2, 2]), np.array([50, 500, 500, 900, 900])
none = [np.zeros((5, 5), np.float32) for _ in range(3)]
g1, m1 = fdv.migrate(D, g, none, size)
far = np.zeros((5, 5), np.float32)
far[0, 1] = far[1, 0] = 600                                           # child 0 meets its parent often, and never inside the refractory period
g2, m2 = fdv.migrate(D, g, [none[0], none[1], far], size)
check(m1 == 1 and g1[0] == 2 and m2 == 0, "a child linked to another parent moves (NEGATIVE CONTROL: not when it keeps its own one's refractory period)", (m1, m2))

print("bursts")
ones = lambda v: np.array([float(v)])                                 # noqa: E731
check(fce.apart(ones(10), ones(600), ones(200), ones(500), ones(200), ones(500), 0.5)[0], "two that burst alone, not with each other, are apart")
check(not fce.apart(ones(120), ones(600), ones(200), ones(500), ones(200), ones(500), 0.5)[0]
      and not fce.apart(ones(10), ones(600), ones(60), ones(500), ones(60), ones(500), 0.5)[0], "NEGATIVE CONTROL: not when they burst together, nor when neither bursts")

print("the stage")
with tempfile.TemporaryDirectory() as d:
    b = os.path.join(d, "s")
    res.tofile(b + ".res.1")
    W.tofile(b + ".spk.standard.1")
    with open(b + ".yaml", "w") as f:
        f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\nspikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n      nFeatures: 3\n")
    path = lambda k, tag: nio.session_path(b, k, 1, variant="stderiv", tag=tag)          # noqa: E731
    clp = np.zeros(clc.max(), int)
    clp[clc - 1] = clu
    for k, v in (("clu", clu), ("clc", clc), ("clp", clp)):
        nio.write_clu_file(path(k, "in"), v)
    rows, j = np.flatnonzero(~hit), np.flatnonzero(hit & (clu != 4))
    fdc.write_eap_membership(b, 1, parent_tag="in", n_spikes=len(clu), fresh=True, own=(rows, clu[rows]),
                             manifest=[dict(source_idx=int(i), k1=int(clu[i]), tau1=0, k2=4, tau2=5) for i in j])
    nio.write_spkc(b, 1, j, L[j], len(clu), variant="standard", tag="placed")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = SRC

    def run(*a, **e):
        return subprocess.run([sys.executable, "-m", "fiber_kit.fiber_divide", b, "1", "--in", "in", *a], capture_output=True, text=True, env=dict(env, **e))
    p = run("--out", "out", "--spkc-from", "placed")
    check(p.returncode == 0, "fiber-divide runs", p.stderr[-800:])
    out, kc, kp = (np.asarray(nio.read_clu_file(path(k, "out"))[1]) for k in ("clu", "clc", "clp"))
    check(split(out, cell) > 0.95 and len(np.unique(out)) == 4, "the two cells are apart on disk", split(out, cell))
    check(len(kp) == kc.max() and all((out[kc == c] == kp[c - 1]).all() for c in np.unique(kc)), "the .clp names the parent of every child")
    from fiber_kit import fiber_collide as fco
    many, pairs, _ = fco.known_cells(b, 1, "out", len(clu))
    check(set(pairs) == set(j.tolist()) and all(int(out[i]) in {x[0] for x in pairs[i]} for i in pairs), "the .eap names the parents by their new numbers", list(pairs.items())[:2])
    with open(path("divide", "out") + ".tsv", encoding="utf-8") as fh:
        tab = [ln.rstrip("\n").split("\t") for ln in fh if not ln.startswith("#")]
    check(tab[0][:3] == ["parent", "spikes", "dip"] and tab[1][0] == "2" and tab[1][6] == "1" and {len(x) for x in tab} == {10} and tab[1][9] == "all", "the table names the parent that was divided", tab[:2])
    p = run("--out", "o2", FK_DIVIDE_SPKC="placed")
    check(p.returncode == 0 and (np.asarray(nio.read_clu_file(path("clu", "o2"))[1]) == out).all(), "the settings do what the flags do", p.stderr[-300:])
    p = run("--out", "o3")
    check(p.returncode == 0 and "follow their child" in p.stderr, "no .spkc: said, and the collided spikes follow their child", p.stderr[-300:])
    p = run("--out", "o6", "--stretch-min", "10")
    check(p.returncode != 0 and "--stretch-min" in p.stderr, "NEGATIVE CONTROL: stretches too short for a shape are refused")
    p = run("--out", "o4", "--flips", "0")
    check(p.returncode != 0 and "--flips" in p.stderr, "NEGATIVE CONTROL: a limit of 0 is refused")
    os.remove(path("clc", "in"))
    p = run("--out", "o5")
    check(p.returncode != 0 and "children" in p.stderr, "NEGATIVE CONTROL: a sort without children is refused")
print(f"test_divide: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
