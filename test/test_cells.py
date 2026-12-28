"""fiber-cells: the cells built from the children, the pure ones first.

Synthetic group (32 samples x 8 channels, two hours, the shank moving 16 um): cells A and B (alike, 2-3 bands apart), C, and D that is
silent for 40 minutes, each in children of 20 minutes.  The sort read has the faults the stage is for: A in two clusters, B's children in
one of A's, D in two clusters that no stretch holds together, C whole; a child that is half A, half C; a few small children in a
cluster of their own.  Every cell keeps a refractory period of 3 ms and fires in bursts.
NEGATIVE CONTROLS: two cells of the SAME shape that fire into each other's refractory period stay two (and one cell cut the same way is
joined); no drift table: D stays in two; no limit across clusters: nothing is joined; children of one shape hold no two.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import fiber_bands as fbn, fiber_cells as fcl, fiber_collide as fco, fiber_decollide as fdc      # noqa: E402
from fiber_kit import morpho_drift as mdr, neuro_io as nio, plan_steps      # noqa: E402

NS, NC, PEAK, SR, DUR = 32, 8, 14, 32552, 7200.0
fails = 0


def check(cond, name, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


S, T = np.arange(NS) - PEAK, np.arange(-60, 61)
WAVE = -np.exp(-0.5 * (T / 1.8) ** 2) + 0.35 * np.exp(-0.5 * ((T - 6) / 3.0) ** 2)
NOISE, AMP, Y = 40.0, 600.0, np.arange(NC) * 20.0
PLACE = {"A": (30.0, 28.0), "B": (57.0, 28.0), "C": (132.0, 24.0), "D": (96.0, 24.0)}      # along the shank, width (um)


def drift(t):
    """There and back in each hour."""
    return 8 * np.sin(2 * np.pi * np.asarray(t) / 3600.0)


def spikes(rng, cell, t, where=drift):
    c, w = PLACE[cell]
    site = np.exp(-0.5 * ((Y - c - where(t)[:, None]) / w) ** 2)
    a = AMP * np.exp(rng.normal(0, 0.06, len(t)))
    x = np.stack([np.interp(S - d, T, WAVE) for d in rng.normal(0, 0.25, len(t))])
    return a[:, None, None] * x[:, :, None] * site[:, None, :]


def train(rng, n, lo=0.0, hi=DUR, off=()):
    """Single spikes and bursts (4-9 ms), no interval under 3 ms."""
    t = np.sort(rng.uniform(lo, hi, n))
    more = t[rng.random(n) < 0.3]
    t = np.sort(np.r_[t, more + rng.uniform(0.004, 0.009, len(more))])
    t = t[np.r_[True, np.diff(t) > 0.003]]
    for a, b in off:
        t = t[(t < a) | (t > b)]
    return t


def pack(rng, parts):
    """parts: (cell, times, cluster, child) -> windows, samples, clu, clc, cell, in time order."""
    W = np.concatenate([spikes(rng, c, t) for c, t, _, _ in parts])
    W = np.clip(np.rint(W + rng.normal(0, NOISE, W.shape)), -32768, 32767).astype(np.int16)
    t = np.concatenate([p[1] for p in parts])
    lab = [np.concatenate([np.full(len(p[1]), p[i]) for p in parts]) for i in (2, 3, 0)]
    o = np.argsort(t, kind="stable")
    return W[o], np.rint(t[o] * SR).astype(np.int64), lab[0][o], lab[1][o], lab[2][o]


def session(seed=0):
    rng = np.random.default_rng(seed)
    parts, kid = [], 10
    #      cell: the cluster of its children, by stretch of 20 min
    home = {"A": [2, 2, 2, 3, 3, 3], "B": [2, 4, 4, 4, 2, 4], "C": [5] * 6, "D": [6, 0, 0, 7, 0, 0]}
    of = {}
    for c, h in home.items():
        t = train(rng, 2600, off=[(1200, 3600), (4800, DUR)] if c == "D" else [])
        for k, u in enumerate(h):
            q = t[(t >= 1200 * k) & (t < 1200 * (k + 1))]
            if u and len(q):
                parts.append((c, q, u, kid)); of[kid] = c; kid += 1
    mix = kid
    parts += [("A", train(rng, 70, 1300, 2300), 2, mix), ("C", train(rng, 70, 1300, 2300), 2, mix)]
    for i in range(3):                                                          # too few to compare
        parts.append(("C", train(rng, 8, 3000, 4000), 8, mix + 1 + i))
    return *pack(rng, parts), of, mix


def groups(clu, clc, of):
    """{cell: the clusters its children are in}"""
    out = {}
    for k, c in of.items():
        out.setdefault(c, set()).update(np.unique(clu[clc == k]).tolist())
    return out


print("two shapes in one child")
rng = np.random.default_rng(1)
t0 = np.zeros(200)
one = np.rint(spikes(rng, "A", t0) + rng.normal(0, NOISE, (200, NS, NC)))
two = one.copy()
two[:40] = np.rint(spikes(rng, "B", t0[:40]) + rng.normal(0, NOISE, (40, NS, NC)))
s1, s2 = (fbn.split_of(x, np.arange(200), PEAK) for x in (one, two))
w1, w2 = (float(np.sqrt(fbn.shape_of(x, np.arange(200), PEAK)["s2"].mean())) for x in (one, two))
check(s1 < fbn.split_limit(200) < s2, "a fifth of a look-alike's spikes: the halves lie further apart than one cell's do", (s1, fbn.split_limit(200), s2))
check(w2 / w1 < 1.2, "NEGATIVE CONTROL: the width of the band hardly tells", (w1, w2))
small = one * np.where(np.arange(200) < 60, 0.75, 1.0)[:, None, None]
check(fbn.split_of(small, np.arange(200), PEAK) < 1.3 * fbn.split_limit(200), "smaller spikes of one cell (a burst's) are no second shape")
check(fbn.split_of(one, np.arange(10), PEAK) == 0, "too few to cut: 0")

a, b = (fbn.shape_of(np.rint(spikes(rng, c, t0) + rng.normal(0, NOISE, (200, NS, NC))), np.arange(200), PEAK) for c in "AB")
print(f"        A and B lie {fbn.distance([a], [b]):.1f} bands apart")

print("the cells")
W, res, clu, clc, cell, of, mix = session()
sh = drift(res / SR)
kw = dict(sr=SR, min_cell=60)
r = fcl.cells(res, clu, clc, W, PEAK, shift=sh, **kw)
g = groups(r["clu"], clc, of)
check(all(len(v) == 1 for v in g.values()) and len(set.union(*g.values())) == 4, "four cells, each whole and apart from the others", g)
check(g["C"] == {5} and all(next(iter(g[c])) in (2, 3, 4, 6, 7) for c in "ABD"), "a cell keeps the number of the cluster most of its spikes come from", g)
check(all(len(np.unique(r["clu"][clc == k])) == 1 for k in np.unique(clc)), "no child is in two clusters")
i = int(np.flatnonzero(r["child"] == mix)[0])
check(not r["core"][i] and r["split"][i] > 1 and r["look"][i] == "holds two shapes", "the child of two cells is no core, and named", (r["split"][i], r["look"][i]))
pure = np.isin(r["child"], list(of))
check(r["core"][pure].mean() > 0.9, "NEGATIVE CONTROL: the children of one cell are cores", r["core"][pure].mean())
tiny = r["child"] > mix
check(not r["seen"][tiny].any() and len(np.unique(r["unit"][tiny])) == 1, "children too small to compare stay together")
r1 = fcl.cells(res, clu, clc, W, PEAK, **kw)
g1 = groups(r1["clu"], clc, of)
check(len(g1["D"]) == 2, "NEGATIVE CONTROL: without the drift table the two stretches of a cell silent between them are not compared", g1)
r2 = fcl.cells(res, clu, clc, W, PEAK, shift=sh, **dict(kw, join_at=0.01, review=False))
g2 = groups(r2["clu"], clc, of)
check(len(g2["A"]) == 2 and not g2["A"] & g2["B"], "NEGATIVE CONTROL: with no joins across clusters A stays in two, B's children still leave it", g2)
clean = np.ones(len(res), bool)
clean[clc == 22] = False                                                       # C's first child: all collisions
r3 = fcl.cells(res, clu, clc, W, PEAK, shift=sh, clean=clean, **kw)
check(not r3["core"][12] and not r3["seen"][12] and r3["unit"][12] == r3["unit"][13] == 5, "a child of known collisions is no core and follows its cluster",
      (r3["unit"][12:15], r3["seen"][12:15]))

print("the timing")


def halves(seed, same):
    """Two clusters of one shape: one cell's spikes dealt out to both, or two cells'."""
    rng = np.random.default_rng(seed)
    if same:
        t = train(rng, 16000)
        k = rng.random(len(t)) < 0.5
        a, b = t[k], t[~k]
    else:
        a, b = train(rng, 8000), train(rng, 8000)
    cut = lambda t, u, k0: [("A", t[(t >= 1200 * k) & (t < 1200 * (k + 1))], u, k0 + k) for k in range(6)]      # noqa: E731
    return pack(rng, cut(a, 2, 10) + cut(b, 3, 20))


for same, want in ((True, 1), (False, 2)):
    W4, res4, clu4, clc4, _ = halves(5, same)
    r4 = fcl.cells(res4, clu4, clc4, W4, PEAK, shift=drift(res4 / SR), **kw)
    n4 = len(np.unique(r4["clu"]))
    check(n4 == want, "one cell in two clusters is joined" if same else
          "NEGATIVE CONTROL: two cells of one shape that fire into each other's refractory period stay two", n4)

sure = fcl.one_train(np.array([0, 0, 1, 1, 3]), np.array([22.0, 80.0, 22.0, 35.0, 14.6]))
check(sure.tolist() == [False, True, False, True, False], "a join is eased only where the close pairs surely are too few for two cells", sure)

print("children too small to compare")
# clusters 2 and 3 are two cells of one shape.  Each has one child that can be compared, too few spikes to show it, and many small ones.
rng = np.random.default_rng(7)
ta, tb = train(rng, 5000, hi=1200.0), train(rng, 5000, hi=1200.0)


def dust(t, u, first):
    """One child of 60 spikes and the rest in children of 20."""
    k = rng.permutation(len(t))
    return [("A", np.sort(t[k[:60]]), u, first)] + [("A", np.sort(t[k[a:a + 20]]), u, first + 1 + i) for i, a in enumerate(range(60, len(k), 20))]


W5, res5, clu5, clc5, _ = pack(rng, dust(ta, 2, 100) + dust(tb, 3, 1000))
r5 = fcl.cells(res5, clu5, clc5, W5, PEAK, **kw)
check(int(r5["seen"].sum()) == 2, "one child of each cluster can be compared", int(r5["seen"].sum()))
check(len(np.unique(r5["clu"])) == 2, "the spikes of the children that follow count in the refusal: the two cells stay apart", np.unique(r5["clu"]))
one = np.isin(clc5, (100, 1000))
r6 = fcl.cells(res5[one], clu5[one], clc5[one], W5[one], PEAK, **kw)
check(len(np.unique(r6["clu"])) == 1, "NEGATIVE CONTROL: the two compared children alone show nothing and are joined", np.unique(r6["clu"]))
r7 = fcl.cells(res, clu, clc, W, PEAK, shift=sh, grow=0.15, **dict(kw, join_at=1.8))
g7 = groups(r7["clu"], clc, of)
check(all(len(v) == 1 for v in g7.values()) and len(set.union(*g7.values())) == 4, "--grow 0.15: the same four cells", g7)

r8 = fcl.cells(res, clu, clc, W, PEAK, shift=sh, coburst=0.5, **kw)
g8 = groups(r8["clu"], clc, of)
check(all(len(v) == 1 for v in g8.values()) and len(set.union(*g8.values())) == 4, "--coburst 0.5: the same four cells", g8)
r9 = fcl.cells(res, clu, clc, W, PEAK, shift=sh, sizes=0.07, **kw)
g9 = groups(r9["clu"], clc, of)
check(not any(g9[a] & g9[b] for a, b in ("AB", "AC", "AD", "BC", "BD", "CD")) and sum(map(len, g9.values())) >= 4, "--sizes 0.07: no two cells together; a shank "
      "that moves 16 um within half an hour changes the proportions too, and may leave a cell in pieces", g9)
near = [np.array([[0, 0.5], [0.5, 0]], np.float32), np.array([[0, 0.5], [0.5, 0]], np.float32), np.array([[0, 1], [1, 0]], np.float32)]
two = lambda own, both: np.array([[own, both], [both, own]], np.float32)                 # noqa: E731
for co, both, want, name in ((0.5, 40, 2, "two that burst alone and not with each other are not joined"), (0.0, 40, 1, "NEGATIVE CONTROL: with --coburst 0 they are"),
                             (0.5, 290, 1, "NEGATIVE CONTROL: two that burst with each other are")):
    pr = [two(0, 0), two(300, both), two(700, 700)]
    check(len(np.unique(fcl.join(np.arange(2), near, None, pr, 1.0, co))) == want, name, want)

print("the stage")
with tempfile.TemporaryDirectory() as d:
    b = os.path.join(d, "s")
    res.tofile(b + ".res.1")
    W.tofile(b + ".spk.standard.1")
    with open(b + ".yaml", "w") as f:
        f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\nspikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n      nFeatures: 3\n")
    path = lambda k, tag: nio.session_path(b, k, 1, variant="stderiv", tag=tag)          # noqa: E731
    nio.write_clu(b, 1, clu, variant="stderiv", tag="in")
    clp = np.zeros(clc.max(), int)
    clp[clc - 1] = clu
    nio.write_clu_file(path("clc", "in"), clc)
    nio.write_clu_file(path("clp", "in"), clp)
    hit = np.flatnonzero(clc == 14)[:30]                                                 # 30 of A's with a spike of cluster 6 (D) on them
    rows = np.setdiff1d(np.arange(len(clu)), hit)
    fdc.write_eap_membership(b, 1, parent_tag="in", n_spikes=len(clu), fresh=True, own=(rows, clu[rows]),
                             manifest=[dict(source_idx=int(i), k1=int(clu[i]), tau1=0, k2=6, tau2=5) for i in hit])
    t = np.arange(0, DUR, 30.0)
    mdr.write_table(path("morpho-drift", "in") + ".tsv", drift(t + 15), np.ones(len(t)), np.full(len(t), 9), 30.0)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = SRC

    def run(*a, **e):
        return subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cells", b, "1", "--in", "in", *a], capture_output=True, text=True, env=dict(env, **e))
    p = run("--out", "out", "--drift", "in", "--min-cell", "60")
    check(p.returncode == 0, "fiber-cells runs", p.stderr[-800:])
    out, kc, kp = (np.asarray(nio.read_clu_file(path(k, "out"))[1]) for k in ("clu", "clc", "clp"))
    g = groups(out, clc, of)
    check((kc == clc).all() and all(len(v) == 1 for v in g.values()) and len(set.union(*g.values())) == 4, "four cells on disk, the children as they were", g)
    check(all((out[kc == c] == kp[c - 1]).all() for c in np.unique(kc)), "the .clp names the cell of every child")
    many, pairs, single = fco.known_cells(b, 1, "out", len(clu))
    D = next(iter(g["D"]))
    check(set(pairs) == set(hit.tolist()) and all({x[0] for x in pairs[i]} == {int(out[i]), D} for i in pairs), "the .eap names the cells by their new numbers",
          list(pairs.items())[:2])
    check((out[single[0]] == single[1]).all() and len(single[0]) == len(rows), "... and every other spike its own")
    with open(path("cells", "out") + ".tsv", encoding="utf-8") as fh:
        tab = [ln.rstrip("\n").split("\t") for ln in fh if not ln.startswith("#")]
    check(tab[0][:3] == ["child", "from", "cell"] and len(tab) - 1 == len(np.unique(clc)) and {len(x) for x in tab} == {len(tab[0])},
          "the table has a row per child")
    p = run("--out", "o2", FK_CELLS_DRIFT="in", FK_CELLS_MIN_CELL="60")
    same = p.returncode == 0 and (np.asarray(nio.read_clu_file(path("clu", "o2"))[1]) == out).all()
    check(same, "the settings do what the flags do", p.stderr[-300:])
    p = run("--out", "o3", "--drift", "nowhere")
    check(p.returncode == 0 and "by time alone" in p.stderr, "no drift table: it says so and goes by time alone", p.stderr[-300:])
    p = run("--out", "o4", "--drift", "nowhere", "--drift-missing", "error")
    check(p.returncode != 0 and "no drift table" in p.stderr, "NEGATIVE CONTROL: --drift-missing error stops")
    p = run("--out", "o5", "--join", "0")
    check(p.returncode != 0 and "--join" in p.stderr, "NEGATIVE CONTROL: a value out of range stops the stage with the flag's name")
    os.remove(path("clc", "in"))
    p = run("--out", "o6")
    check(p.returncode != 0 and "children" in p.stderr, "NEGATIVE CONTROL: a sort without children is refused")
    check("FK_CELLS_DRIFT" in plan_steps.TAG_KNOBS, "a run prefix reaches the drift table's name")
print(f"test_cells: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
