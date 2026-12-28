"""fiber-sift: the noisy spikes of the units sorted one by one, and the children tidied.

Synthetic group (32 samples x 8 channels): two look-alike cells A and B (B smaller on three channels), a third cell C whose
spikes lie on some of theirs.  A and B fire in turns, so that the minutes around a spike tell something.  The sort read:
units 2 (A), 3 (B), 4 (C), each in clean children; collided spikes of A and B named with C as fiber-place-collided does, a third of
them in the wrong one of the two units; a small child of A's unit that is B's; one that fits nothing.
NEGATIVE CONTROLS: the second spike left in; the history left out; no look-alikes asked; no clean spike moves.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import fiber_decollide as fdc, fiber_sift as fs, neuro_io as nio      # noqa: E402

NS, NC, PEAK, SR = 32, 8, 14, 32552
fails = 0


def check(cond, name, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


S = np.arange(NS) - PEAK
T = np.arange(-60, 61)
WAVE = -np.exp(-0.5 * (T / 1.8) ** 2) + 0.35 * np.exp(-0.5 * ((T - 6) / 3.0) ** 2)
SITES = {2: np.array([0.7, 1.0, 0.9, 0.8, 0.5, 0.45, 0.4, 0.35]), 4: np.array([0.05, 0.1, 0.1, 0.2, 0.5, 0.9, 1.0, 0.8])}
SITES[3] = SITES[2] * np.array([1, 1, 1, 0.9, 0.75, 0.4, 0.4, 0.4])
NOISE, AMP = 60.0, 600.0


def spikes(rng, u, n, lag=0.0, cv=0.08, amp=AMP):
    a = amp * np.exp(rng.normal(0, cv, n))
    x = np.stack([np.interp(S - lag - d, T, WAVE) for d in rng.normal(0, 0.25, n)])
    return a[:, None, None] * x[:, :, None] * SITES[u]


def session(seed=0, dur=3600.0):
    """(spk, res, clu, clc, cell, named, small, odd)."""
    rng = np.random.default_rng(seed)
    turn = lambda t: (t // 40).astype(int) % 2                                 # noqa: E731  A and B in turns of 40 s

    def train(u, n):
        t = rng.uniform(1, dur - 1, 6 * n)
        t = t[turn(t) == (0 if u == 2 else 1)] if u != 4 else t
        return t[:n]
    W, t, clu, clc, cell, named = [], [], [], [], [], []
    kid = 20
    for u, n in ((2, 2400), (3, 1200), (4, 1500)):                             # the clean children, 300 spikes each
        W.append(spikes(rng, u, n)); t.append(train(u, n))
        clu += [u] * n; cell += [u] * n; named += [None] * n
        clc += list(kid + np.arange(n) // 300); kid += n // 300
    for u, n in ((2, 400), (3, 400)):                                          # a spike of C on it
        lag = rng.choice(np.r_[-9:-2, 3:10], n)
        W.append(np.concatenate([spikes(rng, u, 1) + spikes(rng, 4, 1, lag=float(d)) for d in lag])); t.append(train(u, n))
        at = np.where(rng.random(n) < 1 / 3, 5 - u, u)
        clu += at.tolist(); cell += [u] * n; clc += (50 + at).tolist()
        named += [[(int(a), 0), (4, int(d))] for a, d in zip(at, lag)]
    W.append(spikes(rng, 3, 20)); t.append(train(3, 20)); clu += [2] * 20; cell += [3] * 20; clc += [60] * 20; named += [None] * 20
    odd = 900 * rng.normal(0, 1, (25, 1, NC)) * np.sin(S / 2.2)[None, :, None]
    W.append(odd); t.append(train(2, 25)); clu += [2] * 25; cell += [9] * 25; clc += [61] * 25; named += [None] * 25
    W = np.concatenate(W)
    W = np.clip(np.rint(W + rng.normal(0, NOISE, W.shape)), -32768, 32767).astype(np.int16)
    t = np.concatenate(t)
    o = np.argsort(t)
    clu, clc, cell = (np.asarray(v)[o] for v in (clu, clc, cell))
    return W[o], np.rint(t[o] * SR).astype(np.int64), clu, clc, cell, {i: named[j] for i, j in enumerate(o) if named[j]}


print("the sort")
W, res, clu, clc, cell, named = session()
times = res / SR
kw = dict(clc=clc, named=named, sr=SR, min_unit=100)
r = fs.sift(times, clu, W, PEAK, **kw)
new = clu.copy()
new[r["rows"]] = r["unit"]
coll = np.isin(np.arange(len(clu)), list(named))
wrong, right = coll & (clu != cell), coll & (clu == cell)


def share(v, m):
    return float(np.mean(v[m] == cell[m]))


print(f"        {int(wrong.sum())} collided spikes in the wrong look-alike: {100 * share(new, wrong):.0f} % put right; "
      f"{int(right.sum())} in the right one: {100 * share(new, right):.0f} % stay; weights {r['weights'][0]:.1f}, {r['weights'][1]:.2f}")
check(share(new, wrong) > 0.7 and share(new, right) > 0.98, "most collided spikes in the wrong look-alike go to their cell, those in the right one stay")
sure = r["kind"] < 2
check(np.mean(r["unit"][sure] == cell[r["rows"][sure]]) > 0.95, "what is called sure is right (19 in 20 and more)")
sift_of = {int(i): j for j, i in enumerate(r["rows"])}
i60, i61 = (np.array([sift_of[int(i)] for i in np.flatnonzero(clc == c)]) for c in (60, 61))
check(np.mean(r["unit"][i60] == 3) > 0.5 and (r["kind"][i60][r["unit"][i60] == 2] == 2).all(),
      "a small child of the other cell's spikes: most go to that cell, the others are unclear", r["unit"][i60])
check(np.mean(r["kind"][i61] == fs.KINDS.index("misfit")) > 0.8 and (r["unit"][i61] == 2).mean() > 0.8,
      "spikes that fit no cell are misfits and stay in their unit", np.bincount(r["kind"][i61]))
q = np.array([sift_of[i] for i in named])
lag = np.array([named[i][1][1] for i in named])
found = r["partner"][q] == 4
check(found.mean() > 0.9 and np.mean(np.abs(r["lag"][q][found] - lag[found]) <= 1) > 0.9, "the second spike taken off is the one that lies there, at its lag")
check(not (set(r["rows"].tolist()) & set(np.flatnonzero((clc < 50) & ~coll).tolist())) and (new[(clc < 50) & ~coll] == clu[(clc < 50) & ~coll]).all(),
      "NEGATIVE CONTROL: the clean children are references: none of their spikes is sifted or moved")
r1 = fs.sift(times, clu, W, PEAK, **dict(kw, min_score=99.0))
n1 = clu.copy(); n1[r1["rows"]] = r1["unit"]
check(share(n1, wrong) < share(new, wrong) - 0.2, "NEGATIVE CONTROL: with the second spike left in far fewer are put right",
      (share(n1, wrong), share(new, wrong)))
r2 = fs.sift(times, clu, W, PEAK, history_on=False, **kw)
check((r2["kind"] == 2).sum() > (r["kind"] == 2).sum() and r2["weights"][1] == 0 and r["weights"][1] > 0,
      "NEGATIVE CONTROL: without the history more spikes stay unclear", ((r2["kind"] == 2).sum(), (r["kind"] == 2).sum()))
r3 = fs.sift(times, clu, W, PEAK, rivals=0, **kw)
check((r3["unit"] == r3["source"]).all() and not (r3["kind"] == 2).any(), "NEGATIVE CONTROL: --rivals 0: no spike changes its unit, none is unclear")

print("a child that holds two shapes")
SITES[5] = SITES[2] * np.array([1.4, 1.1, 1, 0.5, 0.2, 0, 0, 0])                 # a cell about 2 bands from A
clean0 = np.flatnonzero(clc == 21)                                             # a clean child of A, a fifth of it made that cell's
put = np.sort(np.random.default_rng(8).choice(clean0, 60, False))
WX = W.copy()
WX[put] = np.clip(np.rint(spikes(np.random.default_rng(9), 5, 60) + np.random.default_rng(10).normal(0, NOISE, (60, NS, NC))), -32768, 32767)
free0 = ~coll
nk = dict(within=900.0, min_child=30)
on, off, no = (fs.noisy_children(times, clu, clc, x, PEAK, [2, 3, 4], free0, child_split=v, **nk) for x, v in ((WX, 1.2), (WX, 0.0), (W, 1.2)))
check(on[clean0].all(), "--child-split: a child of A with a fifth of another cell's spikes is noisy")
check(not off[clean0].any(), "NEGATIVE CONTROL: its median and the width of its band do not tell")
kids0 = [c for c in range(20, 37) if (clc == c).any()]
check(np.mean([no[(clc == c) & free0].any() for c in kids0]) < 0.12, "NEGATIVE CONTROL: the children of one cell hold no two shapes",
      [c for c in kids0 if no[(clc == c) & free0].any()])
ok = fs.clean_spikes(times, clu, clc, WX, PEAK, free0)
check(not ok[clean0].any() and not ok[coll].any() and ok[(clc == 20) & free0].all(), "clean_spikes: neither that child nor a known collision, but the clean children")
few = clu.copy()
few[clc == 61] = 9                                                             # a cluster of 25 spikes, one odd child
check(fs.clean_spikes(times, few, clc, WX, PEAK, free0)[few == 9].all(), "clean_spikes: a cluster with hardly any clean spikes is taken whole")

print("the children")
c1, p1, joined = fs.tidy(times, clu, new, clc, W, PEAK, r, stretch_min=60.0, join=1.0)
kids = lambda c, u: np.unique(c[new == u])                                     # noqa: E731
free = ~np.isin(np.arange(len(clu)), r["rows"])
check(all(len(np.unique(c1[(new == u) & free])) == 1 for u in (2, 3, 4)) and joined == 8 + 4 + 5 - 3,
      "the clean children of a unit in one band are one child", (joined, [len(np.unique(c1[(new == u) & free])) for u in (2, 3, 4)]))
check(all((p1[c - 1] == np.unique(new[c1 == c])).all() for c in np.unique(c1)), "every child has one parent, and the .clp names it")
key = {(int(u), int(k)) for u, k in zip(r["unit"], r["kind"])}
check(len(np.unique(c1[r["rows"]])) == len(key), "the sifted spikes are one child per unit and kind in a stretch")
c2, _, j2 = fs.tidy(times, clu, new, clc, W, PEAK, r, stretch_min=60.0, join=0.0)
check(j2 == 0 and (c2[free] == clc[free]).all(), "NEGATIVE CONTROL: --join-children 0 leaves the clean children as they were")
small = spikes(np.random.default_rng(3), 2, 300, amp=0.7 * AMP)                # a child like a cell's burst spikes
W2, clc2 = W.copy(), clc.copy()
m = np.flatnonzero(clc == 20)
W2[m] = np.clip(np.rint(small[:len(m)] + np.random.default_rng(4).normal(0, NOISE, (len(m), NS, NC))), -32768, 32767)
c3, _, j3 = fs.tidy(times, clu, new, clc2, W2, PEAK, r, stretch_min=60.0, join=1.0)
check(len(np.unique(c3[(new == 2) & free])) == 2, "a child of smaller spikes (a cell's bursts) is not joined to the others")

print("the stage")
with tempfile.TemporaryDirectory() as d:
    b = os.path.join(d, "s")
    res.tofile(b + ".res.1")
    W.tofile(b + ".spk.standard.1")
    with open(b + ".yaml", "w") as f:
        f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\nspikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n      nFeatures: 3\n")
    nio.write_clu(b, 1, clu, variant="stderiv", tag="fc_cluster_placed")
    clp = np.zeros(clc.max(), int)
    clp[clc - 1] = clu
    for k, v in (("clc", clc), ("clp", clp)):
        nio.write_clu_file(nio.session_path(b, k, 1, variant="stderiv", tag="fc_cluster_placed"), v)
    rows = np.flatnonzero(~coll)
    fdc.write_eap_membership(b, 1, parent_tag="fc_cluster_placed", n_spikes=len(clu), fresh=True, own=(rows, clu[rows]),
                             manifest=[dict(source_idx=i, k1=c[0][0], tau1=0, k2=c[1][0], tau2=c[1][1]) for i, c in named.items()])
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = SRC
    p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_sift", b, "1", "--out", "sifted"], capture_output=True, text=True, env=env)
    check(p.returncode == 0, "fiber-sift runs", p.stderr[-800:])
    path = lambda k: nio.session_path(b, k, 1, variant="stderiv", tag="sifted")          # noqa: E731
    out, kc, kp = (np.asarray(nio.read_clu_file(path(k))[1]) for k in ("clu", "clc", "clp"))
    check((out == new).all(), "the .clu is the sort of the function")
    check(all((out[kc == c] == kp[c - 1]).all() for c in np.unique(kc)), "the .clp names the unit of every child")
    from fiber_kit import fiber_collide as fco
    many, pairs, single = fco.known_cells(b, 1, "sifted", len(clu))
    m = [i for i in named if new[i] != clu[i]]
    check(len(m) > 50 and all(pairs[i][0][0] in (new[i], 4) and {x[0] for x in pairs[i]} == {int(new[i]), 4} for i in m if i in pairs)
          and np.mean([i in pairs for i in m]) > 0.9, "the .eap names a moved spike's new unit and the second spike on it")
    check(all(4 in {x[0] for x in pairs.get(i, ())} for i in named if r["partner"][sift_of[i]] < 0) and
          (np.bincount(single[0], minlength=len(clu)) <= 1).all(), "a second spike that was named and not taken off stays named; no row twice")
    check(os.path.exists(b + ".spkc.standard.1.sifted"), "the .spkc is written")
    with open(path("sift") + ".tsv", encoding="utf-8") as fh:
        tab = [ln.split("\t") for ln in fh if not ln.startswith("#")]
    check(tab[0][:5] == ["row", "time_s", "from", "unit", "kind"] and len(tab) - 1 == len(r["rows"]), "the table has a row per sifted spike")
    q = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_sift", b, "1", "--out", "x", "--sure", "0.3"], capture_output=True, text=True, env=env)
    check(q.returncode != 0 and "--sure" in q.stderr, "NEGATIVE CONTROL: a value out of range stops the stage with the flag's name")
print(f"test_sift: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
