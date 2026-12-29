"""fiber-collide (0.136.0; the fit 0.187.0): second spikes inside kept clusters, fitted with the units' shapes near in time.

Synthetic session (32 samples x 8 channels, 1 group): units A (high rate), B, C at different depths,
spikes as template x amplitude jitter + noise; A's template changes slowly over time (so a global
template would leave a residual).  300 of A's rows hold B at a known lag (-8..+8); 100 of C's rows
hold A.  Checks:
  * collide(): >= 85 % of the planted collisions found with the right partner, the lag within 1
    sample; <= 1 % of the clean rows accepted;
  * local templates: a global template (one block) finds no more and accepts more clean rows;
  * pair_counts: found vs independent expectation; --cap keeps at most cap x expectation;
  * a unit with two shapes (children): with the children's medians the large and the small one are both fitted;
  * a partner that is no unit: unnamed, not one of the others;  * lag 0;
  * a cluster that is two units firing together is named, is nobody's partner, and its spikes go to the larger unit with the
    smaller one as the partner; the .clc/.clp follow; a pair that named that cluster names its two cells;  * swapped labels are listed;
  * such a cluster whose median other spikes blur, with a different partner from child to child, is named by its clean children and the
    larger cell's silence; what is no such pair is left over and names nothing;
  * the reserved cluster of collided spikes: two units' go to the larger with the partner, one unit's back to it, a strange shape and noise stay;
  * the command: stage <out> .clu copied, .eap with the partner's class at the lag in planted rows and
    only the own class in clean rows, .spkc rows = the accepted rows, the tables; what the input stage's .eap names stays;
  * NEGATIVE CONTROLS: a cell of a shape of its own is not two cells, nor is a piece of one cell, nor are such spikes when no cell is silent; clean spikes are neither unnamed nor listed;
    no planted collision -> <= 1 % accepted; partners outside --lag not found; a
    partner amplitude outside --b-min..--b-max is not accepted; --out-tag equal to --clu-stage refused.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import fiber_collide as fc, neuro_io as nio      # noqa: E402

NS, NC, PEAK, SR = 32, 8, 13, 32552.0
fails = 0


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def templ(depth, amp, width=1.0, tilt=0.0):
    s = np.arange(NS)[:, None]; c = np.arange(NC)[None, :]
    w = -np.exp(-0.5 * ((s - PEAK) / (1.6 * width)) ** 2) + 0.35 * np.exp(-0.5 * ((s - PEAK - 5 * width) / (2.5 * width)) ** 2)
    return (amp * w * (np.exp(-0.5 * ((c * 20.0 - depth - tilt) / 28.0) ** 2) + 0.05)).astype(np.float32)


def shift(w, s):
    o = np.zeros_like(w)
    if s >= 0:
        o[s:] = w[:NS - s]
    else:
        o[:s] = w[-s:]
    return o


def session(rng, plant=True, b_amp=1.0, lag_max=8):
    T = 1800.0
    n = {"A": 12000, "B": 2500, "C": 2500}
    times, clu, W, truth = [], [], [], []
    for u, depth, amp, cid in (("A", 40, 420, 2), ("B", 110, 380, 3), ("C", 75, 360, 4)):
        t = np.sort(rng.uniform(0, T, n[u]))
        for tt in t:
            tilt = 18.0 * tt / T if u == "A" else 0.0                     # A's profile drifts slowly
            w = templ(depth, amp, tilt=tilt) * rng.normal(1, 0.05) + rng.normal(0, 14, (NS, NC))
            times.append(tt); clu.append(cid); W.append(w); truth.append((-1, 0))
    times = np.array(times); clu = np.array(clu); W = np.array(W, np.float32)
    truth = np.array(truth)
    if plant:
        a_rows = rng.choice(np.flatnonzero(clu == 2), 300, replace=False)
        lags = rng.integers(-lag_max, lag_max + 1, 300)
        for r, L in zip(a_rows, lags):
            W[r] += b_amp * shift(templ(110, 380), int(L)); truth[r] = (3, L)
        c_rows = rng.choice(np.flatnonzero(clu == 4), 100, replace=False)
        lc = rng.integers(-6, 7, 100)
        for r, L in zip(c_rows, lc):
            tilt = 18.0 * times[r] / T
            W[r] += shift(templ(40, 420, tilt=tilt), int(L)); truth[r] = (2, L)
    o = np.argsort(times)
    return times[o], clu[o], np.clip(W[o], -32000, 32000).astype(np.int16), truth[o]


def score(r, truth):
    planted = truth[:, 0] >= 0
    acc = np.zeros(len(truth), bool); par = np.full(len(truth), -1); lag = np.zeros(len(truth), int)
    acc[r["rows"]] = r["accepted"]; par[r["rows"]] = r["partner"]; lag[r["rows"]] = r["lag"]
    hit = acc & planted & (par == truth[:, 0]) & (np.abs(lag - truth[:, 1]) <= 1)
    return hit.sum() / max(planted.sum(), 1), (acc & ~planted).sum() / max((~planted).sum(), 1)


CELLS = {2: (40, 420, 1.0), 3: (110, 380, 1.0), 4: (75, 360, 1.7), 5: (5, 300, 1.4), 6: (145, 330, 2.0)}


def cell(u, size=1.0):
    d, a, w = CELLS[u]
    return size * templ(d, a, w)


def rows_of(rng, u, n, wave, T=900.0, noise=14.0):
    """n spikes of a cluster: (times, cluster ids, windows)."""
    W = np.stack([wave() * rng.normal(1, 0.05) + rng.normal(0, noise, (NS, NC)) for _ in range(n)])
    return np.sort(rng.uniform(0, T, n)), np.full(n, u), W


def joined(parts):
    t, c, W = (np.concatenate(x) for x in zip(*parts))
    o = np.argsort(t, kind="stable")
    return t[o], c[o], np.clip(W[o], -32000, 32000).astype(np.int16), o


def fit_checks():
    """The parts of the 0.187.0 fit, each on a session of its own."""
    rng = np.random.default_rng(8)
    n = 1500
    base = [rows_of(rng, u, n, lambda u=u: cell(u)) for u in CELLS]
    t, c, W, _ = joined(base)
    clean = fc.collide(t, c, W, sr=SR)
    check(f"NEGATIVE CONTROL: clean spikes: {100 * clean['accepted'].mean():.2f} % named, {100 * clean['unnamed'].mean():.2f} % "
          f"unnamed, {100 * clean['mislabeled'].mean():.2f} % listed for another unit (each <= 1 %); no cluster is two cells",
          max(clean["accepted"].mean(), clean["unnamed"].mean(), clean["mislabeled"].mean()) <= 0.01 and not clean["two_cell"],
          str(clean["two_cell"]))
    # lag 0, and a partner that is no unit
    W0 = W.copy()
    at = rng.choice(np.flatnonzero(c == 2), 60, replace=False)
    W0[at] += np.round(cell(4)).astype(np.int16)
    r = fc.collide(t, c, W0, sr=SR)
    k = np.searchsorted(r["rows"], at)
    hit = r["accepted"][k] & (r["partner"][k] == 4) & (np.abs(r["lag"][k]) <= 1)
    check(f"a partner at a lag of 0 is found and named ({100 * hit.mean():.0f} %, >= 85 %)", hit.mean() >= 0.85)
    m = c != 4
    r = fc.collide(t[m], c[m], W0[m], sr=SR)
    k = np.searchsorted(r["rows"], np.flatnonzero(np.isin(np.flatnonzero(m), at)))
    check(f"the same partner, not in the sort: {100 * r['unnamed'][k].mean():.0f} % unnamed (>= 70 %), "
          f"{100 * r['accepted'][k].mean():.0f} % given another unit's name (<= 20 %)",
          r["unnamed"][k].mean() >= 0.7 and r["accepted"][k].mean() <= 0.2)
    r = fc.collide(t[m], c[m], W0[m], sr=SR, any_cell=False)
    check("NEGATIVE CONTROL: --any-cell 0 leaves nothing unnamed", not r["unnamed"].any())
    # two shapes of one unit
    kids = np.zeros(len(c), int) + c * 10
    half = rng.permutation(np.flatnonzero(c == 6))[:450]
    W2 = W.copy()
    W2[half] = np.clip(np.stack([templ(145, 210, 3.0) * rng.normal(1, 0.05) + rng.normal(0, 14, (NS, NC)) for _ in half]), -32000, 32000)
    kids[half] += 1
    a = fc.collide(t, c, W2, clc=kids, sr=SR)
    b = fc.collide(t, c, W2, clc=None, sr=SR)
    k = np.searchsorted(a["rows"], half)
    check(f"the children are the unit's shapes: a second shape leaves {np.median(a['rest'][k]):.2f} noise variances with them, "
          f"{np.median(b['rest'][k]):.2f} with the unit's median alone", np.median(a["rest"][k]) < 0.75 * np.median(b["rest"][k]))
    # a cluster of 2 and 3 firing together
    both = lambda: cell(2) + shift(cell(3), 1)                          # noqa: E731
    t3, c3, W3, _ = joined(base + [rows_of(rng, 9, 260, both)])
    r = fc.collide(t3, c3, W3, sr=SR)
    check(f"a cluster of two units firing together is named ({[q[:3] for q in r['two_cell']]})", [q[:3] for q in r["two_cell"]] == [(9, 2, 3)])
    check("... and is nobody's partner", 9 not in r["partner"][r["accepted"]])
    q = r["source"] == 9
    good = (r["own"][q] == 2) & (r["partner"][q] == 3) & r["accepted"][q] & (np.abs(r["lag"][q] - r["own_shift"][q] - 1) <= 1)
    check(f"... and its spikes go to the larger unit, the smaller one their partner at its lag ({100 * good.mean():.0f} %, >= 95 %)",
          q.sum() + len(r["leftover"]) == 260 and good.sum() >= 247)
    check("no spike of another cluster is moved", (r["own"][~q] == r["source"][~q]).all())
    # ... but not a spike of it that is neither
    W3b = W3.copy()
    odd = np.flatnonzero(c3 == 9)[:12]
    W3b[odd] = np.clip(np.stack([templ(25, 700, 0.7) + rng.normal(0, 14, (NS, NC)) for _ in odd]), -32000, 32000)
    r = fc.collide(t3, c3, W3b, sr=SR)
    check(f"NEGATIVE CONTROL: spikes in it that are not its two cells go to neither ({int(np.isin(odd, r['leftover']).sum())} of 12 left over)",
          [x[:3] for x in r["two_cell"]] == [(9, 2, 3)] and np.isin(odd, r["leftover"]).mean() >= 0.9
          and (r["own"][r["source"] == 9] == 2).sum() >= 235 and not np.isin(r["leftover"], r["rows"]).any())
    half = lambda: 0.35 * cell(2) + shift(cell(3), 1)                       # noqa: E731
    W3c = W3.copy()
    W3c[odd] = np.clip(np.stack([half() + rng.normal(0, 14, (NS, NC)) for _ in odd]), -32000, 32000)
    r = fc.collide(t3, c3, W3c, sr=SR)
    check("NEGATIVE CONTROL: spikes in it that hold a third of the larger cell are not given to it",
          [x[:3] for x in r["two_cell"]] == [(9, 2, 3)] and np.isin(odd, r["leftover"]).mean() >= 0.9)
    r = fc.collide(t3, c3, W3, sr=SR, move_two=False)
    check("NEGATIVE CONTROL: --move-two-cells 0 names it and moves nothing", [x[:3] for x in r["two_cell"]] == [(9, 2, 3)]
          and (r["own"] == r["source"]).all())
    t4, c4, W4, _ = joined(base + [rows_of(rng, 9, 260, lambda: templ(60, 500, 0.7))])
    check("NEGATIVE CONTROL: a small cluster of a shape of its own is not two cells", not fc.collide(t4, c4, W4, sr=SR)["two_cell"])
    # swapped labels
    c5 = c.copy()
    sw = rng.choice(np.flatnonzero(c == 4), 60, replace=False)
    c5[sw] = 3
    r = fc.collide(t, c5, W, sr=SR)
    k = np.searchsorted(r["rows"], sw)
    ok = r["mislabeled"][k] & (r["other"][k] == 4)
    check(f"spikes under another unit's label are listed with the unit they fit ({100 * ok.mean():.0f} %, >= 85 %), not as "
          f"collisions ({100 * r['accepted'][k].mean():.0f} %)", ok.mean() >= 0.85 and r["accepted"][k].mean() <= 0.1)
    check("NEGATIVE CONTROL: --mislabeled 0 lists none", not fc.collide(t, c5, W, sr=SR, mislabeled=0)["mislabeled"].any())


def heard_checks():
    """Moved spikes are borne out by the timing of the cells they go to."""
    rng = np.random.default_rng(5)
    t = np.r_[np.sort(rng.uniform(0, 1000, 1000)), rng.uniform(0, 1000, 1000)]       # the moved spikes: the first 1,000 rows and the rest
    other = np.sort(rng.uniform(0, 1000, 40000))
    at = np.searchsorted(t[:1000], other)
    gap = np.minimum(np.abs(other - t[np.clip(at, 0, 999)]), np.abs(other - t[np.clip(at - 1, 0, 999)]))
    quiet = {2: other[gap > 0.003], 3: other}                             # unit 2 keeps away from the first 1,000, unit 3 from none
    mv = [dict(row=i, source=9, own=2, partner=-1) for i in range(2000)]
    keep = fc.heard([dict(q, own=2 if q["row"] < 1000 else 3) for q in mv], t, quiet)
    rows = {q["row"] for q in keep}
    check(f"moved spikes stay with a cell that is silent around them ({len([r for r in rows if r < 1000])} of 1000), NEGATIVE CONTROL: not with "
          f"one that is not ({len([r for r in rows if r >= 1000])} of 1000)", rows == set(range(1000)))
    few = fc.heard([dict(q, own=3) for q in mv[1000:1010]], t, quiet)
    check("... and too few to tell are left as the shapes say", len(few) == 10)


def aside_checks():
    """The reserved cluster of the collided spikes: what goes back to a unit, and what stays."""
    rng = np.random.default_rng(21)
    gone = 16777215
    odd = lambda: 330 * np.roll(templ(75, 1.0, 1.0), 9, 0)[:, ::2].repeat(2, 1) - 200 * templ(20, 1.0, 3.0)        # noqa: E731  no cell of the sort
    kinds = [("one", 120, lambda: cell(2, 0.95)), ("two", 160, None), ("odd", 120, odd), ("noise", 120, lambda: np.zeros((NS, NC)))]
    lags = rng.integers(3, 9, 160) * rng.choice([-1, 1], 160)
    parts = [rows_of(rng, u, 1200, lambda u=u: cell(u)) for u in CELLS]
    for name, n, wave in kinds:
        if name == "two":
            W = np.stack([cell(2) + shift(cell(3), int(d)) + rng.normal(0, 14, (NS, NC)) for d in lags])
            parts.append((np.sort(rng.uniform(0, 900, n)), np.full(n, gone), W))
        else:
            parts.append(rows_of(rng, gone, n, wave))
    t, c, W, o = joined(parts)
    kind = np.concatenate([[""] * 1200 * len(CELLS)] + [[k] * n for k, n, _ in kinds])[o]
    d = np.zeros(len(c), int)
    d[np.flatnonzero(kind == "two")] = lags                               # times are sorted within the part
    r = fc.collide(t, c, W, sr=SR)
    row = {int(x): i for i, x in enumerate(r["rows"])}
    two, one = np.flatnonzero(kind == "two"), np.flatnonzero(kind == "one")
    ok = [x for x in two if x in row and r["own"][row[x]] == 2 and r["partner"][row[x]] == 3 and abs(r["lag"][row[x]] - d[x]) <= 1]
    check(f"spikes of two units without one go to the larger, the smaller their partner at its lag ({len(ok)} of 160, >= 130)", len(ok) >= 130)
    ok = [x for x in one if x in row and r["own"][row[x]] == 2 and r["partner"][row[x]] < 0]
    check(f"spikes of one unit go back to it alone ({len(ok)} of 120, >= 100)", len(ok) >= 100)
    n = {k: int(np.isin(np.flatnonzero(kind == k), r["back"]).sum()) for k in ("odd", "noise")}
    check(f"NEGATIVE CONTROL: a shape of no unit ({n['odd']} of 120) and noise ({n['noise']}) stay (<= 3)", max(n.values()) <= 3)
    check("the log line counts them", f"{len(r['aside']):,} collided spikes" in fc.back_line(r) and fc.back_line(r).endswith(f"stay in {gone}"))
    off = fc.collide(t, c, W, sr=SR, give_back=False)
    check("NEGATIVE CONTROL: --give-back 0 gives none back", not len(off["back"]) and not np.isin(np.flatnonzero(c == gone), off["rows"]).any())
    few = fc.collide(t[kind == ""], c[kind == ""], W[kind == ""], sr=SR)
    check("a sort without that cluster has no such line", fc.back_line(few) is None)
    # the timing: 40 kinds of pairs, too few of each to tell; unit 2 is in none of them, unit 3 in all
    t = np.sort(rng.uniform(0, 1000, 2000))
    busy = np.sort(np.r_[rng.uniform(0, 1000, 30000)])
    at = np.searchsorted(t, busy)
    gap = np.minimum(np.abs(busy - t[np.clip(at, 0, 1999)]), np.abs(busy - t[np.clip(at - 1, 0, 1999)]))
    trains = {2: busy, 3: busy[gap > 0.003]}
    m = len(t)
    fit = dict(left=np.full(m, 3.0), left2=np.full(m, 1.0), turned=np.full(m, 2.0), next=np.full(m, 3.1), usual=np.full(m, 1.2), usual2=np.full(m, 1.2),
               unit=np.full(m, 3), at=np.zeros(m), size=np.ones(m), at_big=np.zeros(m), at_small=np.ones(m), size_big=np.ones(m), size_small=np.ones(m),
               big=np.where(np.arange(m) % 2, 2, 3), small=100 + np.arange(m) % 40)
    got = {q["row"] for q in fc.given_back(np.arange(m), fit, np.full(m, gone), t, trains)}
    check("the timing is asked of all that name a unit, whatever the partner: a unit silent around them keeps them, NEGATIVE CONTROL: one that "
          "fires there loses them", got == set(range(0, m, 2)), str(len(got)))


def record_checks():
    """The move in the files: the hierarchy, and the pairs the input stage's .eap named."""
    clu = np.array([2, 2, 3, 9, 9, 9, 9, 4, 4, 9])
    new = np.array([2, 2, 3, 2, 2, 2, 9, 4, 4, 2])
    clc, clp = fc.moved_children(clu, new, np.array([1, 1, 2, 3, 3, 4, 4, 5, 5, 4]), np.array([2, 3, 9, 9, 4]))
    check("a child that moves whole keeps its id, the moved spikes of a split child are a new child of the unit",
          clc.tolist() == [1, 1, 2, 3, 3, 6, 4, 5, 5, 6] and clp.tolist() == [2, 3, 2, 9, 4, 2] and (clp[clc - 1] == new).all())
    # rows 3-5, 9 moved from 9 (= 2 at 0 and 3 at +2) to 2; row 5 also held a third unit, 4 at -8; row 7 (unit 4) had 9 as its
    # partner at +10, row 8 had 9 at -6 and names 3 already
    n = 5
    res = dict(rows=np.array([3, 4, 5, 6, 9]), own=np.array([2, 2, 2, 9, 2]), source=np.full(n, 9), own_shift=np.array([0, 1, 0, 0, 0]),
               partner=np.array([3, 3, 3, -1, -1]), lag=np.array([2, 3, 2, 0, 0]), accepted=np.array([True, True, True, False, False]),
               third={5: [(4, -8)]}, two_cell=[(9, 2, 3, 0.0, 2.0, 0.01, 0.1)], spelled={9: [(2, 0.0), (3, 2.0)]}, leftover=np.zeros(0, int))
    pairs = {5: [(9, 0), (4, -8)], 7: [(4, 0), (9, 10)], 8: [(4, 0), (3, 5), (9, -6)]}
    single = (np.array([0, 1, 2, 3]), np.array([2, 2, 3, 9]), np.zeros(4, int))
    own, man = fc.membership(new, res, pairs, single)
    got = {}
    for q in man:
        got.setdefault(q["source_idx"], set()).update((u, d) for u, d in ((q["k1"], q["tau1"]), (q["k2"], q["tau2"])) if u >= 0)
    check("the record: a moved spike names the two cells, a third unit it held too; the larger alone where there is no second",
          got[3] == {(2, 0), (3, 2)} and got[4] == {(2, 1), (3, 3)} and got[5] == {(2, 0), (3, 2), (4, -8)} and got[9] == {(2, 0)})
    check("a pair that named the cluster names its two cells where they are in it, none twice",
          got[7] == {(4, 0), (2, 10), (3, 12)} and got[8] == {(4, 0), (3, 5), (2, -6)}, str(got[8]))
    check("the rest names one unit as before", sorted(zip(own[0].tolist(), own[1].tolist())) == [(0, 2), (1, 2), (2, 3), (6, 9)])
    left = {q: v[[0, 1, 2, 4]] for q, v in res.items() if isinstance(v, np.ndarray) and len(v) == n}
    left = dict(res, **left, leftover=np.array([6]))
    own, man = fc.membership(np.where(np.arange(10) == 6, 16777215, new), left, {**pairs, 6: [(9, 0), (4, 3)]},
                             (np.r_[single[0], 6], np.r_[single[1], 9], np.zeros(5, int)))
    check("the leftover of a two-cell cluster names nothing, though the input named it", 6 not in own[0] and all(q["source_idx"] != 6 for q in man))
    one = dict(res, spelled={9: [(2, 0.0)]})
    got = {(q["source_idx"], q["k2"], q["tau2"]) for q in fc.membership(new, one, pairs, single)[1]}
    check("a cluster of several pairs is spelled as the one cell most of its spikes hold", (7, 2, 10) in got and (7, 3, 12) not in got)
    kept = dict(res, own=np.full(n, 9), partner=np.full(n, -1), accepted=np.zeros(n, bool), third={})
    got = {(q["source_idx"], q["k2"]) for q in fc.membership(clu, kept, pairs, single)[1]}
    check("NEGATIVE CONTROL: nothing moved, the pairs name the cluster as before", got == {(5, 4), (7, 9), (8, 3), (8, 9)} or
          got == {(7, 9), (8, 3), (8, 9)}, str(got))


def children_checks():
    """A two-cell cluster whose median other spikes blur: found by its clean children and the timing."""
    rng = np.random.default_rng(21)
    T, n = 900.0, 12000                                                 # cell 2 fires at 13 Hz: its silence can be seen
    big = np.sort(rng.uniform(0, T, 3 * n))
    big = big[np.r_[True, np.diff(big) > 0.003]][:n]                     # a refractory period of 3 ms
    big = np.sort(rng.permutation(big))
    hit = np.sort(rng.choice(len(big), 700, replace=False))              # these are the collisions: cluster 9
    alone = np.setdiff1d(np.arange(len(big)), hit)
    wave = lambda w, m: np.stack([w * rng.normal(1, 0.05) + rng.normal(0, 14, (NS, NC)) for _ in range(m)])     # noqa: E731
    base = [rows_of(rng, u, 1500, lambda u=u: cell(u)) for u in (3, 4, 5, 6)]
    part = np.repeat([0, 1, 2], [300, 200, 200])                          # 2 + 3, 2 + 4, and spikes of 2 with a part of a cell nobody knows
    W9 = np.concatenate([wave(cell(2) + shift(cell(3), 1), 300), wave(cell(2) + shift(cell(4), 3), 200),
                         np.stack([cell(2) + templ(rng.uniform(-10, 190), rng.uniform(250, 700), rng.uniform(0.6, 2.4))
                                   + rng.normal(0, 14, (NS, NC)) for _ in range(200)])])
    o9 = rng.permutation(700)
    parts = [(big[alone], np.full(len(alone), 2), wave(cell(2), len(alone))), *base, (big[hit], np.full(700, 9), W9[o9])]
    t, c, W, o = joined(parts)
    kid = np.concatenate([p[1] * 10 for p in parts])
    kid[len(kid) - 700:] = 90 + part[o9]
    kid = kid[o]
    odd = kid == 92
    r = fc.collide(t, c, W, clc=kid, sr=SR, unsure=odd)
    def share(r, k, pair):
        w = np.flatnonzero(kid == k)
        j = np.flatnonzero(np.isin(r["rows"], w))
        return sum({int(r["own"][i]), int(r["partner"][i])} == pair for i in j) / len(w)
    to = share(r, 90, {2, 3}), share(r, 91, {2, 4})
    check(f"a cluster of one cell with different others is named ({[x[:3] for x in r['two_cell']]}), and each spike goes to the pair it is "
          f"({100 * to[0]:.0f} and {100 * to[1]:.0f} %, >= 90 %)", [x[0] for x in r["two_cell"]] == [9] and min(to) >= 0.9)
    check(f"... what is no such pair is left over ({np.isin(r['leftover'], np.flatnonzero(odd)).mean():.2f} of the leftover are planted so)",
          len(r["leftover"]) > 50 and np.isin(r["leftover"], np.flatnonzero(odd)).mean() >= 0.8)
    check("... and the cluster is nobody's partner", 9 not in r["partner"][r["accepted"]])
    keep, fc.two_cell_clusters = fc.two_cell_clusters, lambda *a, **k: []
    try:
        r1 = fc.collide(t, c, W, clc=kid, sr=SR, unsure=odd)
        r0 = fc.collide(t, c, W, clc=None, sr=SR, unsure=odd)
    finally:
        fc.two_cell_clusters = keep
    to = share(r1, 90, {2, 3}), share(r1, 91, {2, 4})
    check(f"the same by its children and the timing alone, the median not asked ({100 * to[0]:.0f} and {100 * to[1]:.0f} %); NEGATIVE CONTROL: "
          "without children it is not found", [x[0] for x in r1["two_cell"]] == [9] and min(to) >= 0.9 and not r0["two_cell"])
    # the same shapes at any time: no silence, no two-cell cluster by the children
    t2 = t.copy()
    t2[c == 9] = np.sort(rng.uniform(0, T, 700))
    s = np.argsort(t2, kind="stable")
    fc.two_cell_clusters = lambda *a, **k: []
    try:
        r2 = fc.collide(t2[s], c[s], W[s], clc=kid[s], sr=SR, unsure=odd[s])
    finally:
        fc.two_cell_clusters = keep
    check("NEGATIVE CONTROL: the same spikes at times when the larger cell is not silent are left alone", not r2["two_cell"] and not len(r2["leftover"]))
    # a piece of cell 2, silent around the rest of it: one cell, not two
    c3, k3 = c.copy(), kid.copy()
    m = c != 9
    piece = rng.choice(np.flatnonzero(c == 2), 700, replace=False)
    c3[piece], k3[piece] = 9, 90
    r3 = fc.collide(t[m], c3[m], W[m], clc=k3[m], sr=SR)
    check("NEGATIVE CONTROL: a piece of one cell, silent around the rest of it, is not two cells", not r3["two_cell"] and not len(r3["leftover"]))


def unsure_checks():
    """fiber-sift's unclear and misfit spikes are fitted and are no unit's shape."""
    rng = np.random.default_rng(12)
    t, c, W, _ = session(rng, plant=False)
    row = rng.choice(np.flatnonzero(c == 2), 240, replace=False)
    W[row] += np.round(shift(templ(110, 380), 5)).astype(W.dtype)
    kid = c.copy(); kid[row] = 9
    uns = np.zeros(len(c), bool); uns[row] = True
    hit = [float(np.isin(row, q["rows"][q["accepted"] & (q["partner"] == 3)]).mean()) for q in
           (fc.collide(t, c, W, clc=kid, sr=SR, unsure=u) for u in (uns, None))]
    check(f"unclear spikes make no template: collisions in a child of their own are found ({100 * hit[0]:.0f} %; NEGATIVE CONTROL: "
          f"with that child as a shape {100 * hit[1]:.0f} %)", hit[0] > 0.8 and hit[1] < 0.3, hit)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.tsv")
        with open(p, "w") as fh:
            fh.write("# x\nrow\ttime_s\tfrom\tunit\tkind\n0\t0\t2\t2\talone\n2\t0\t2\t3\tunclear\n3\t0\t3\t3\tmisfit\n")
        check("the table's unclear and misfit rows are read; NEGATIVE CONTROLS: a table of another sort, and none, are not used",
              np.array_equal(fc.unsure_rows(p, np.array([2, 2, 3, 3])), [False, False, True, True])
              and fc.unsure_rows(p, np.array([2, 2, 2, 3])) is None and fc.unsure_rows(p + "x", np.array([2])) is None)


def main():
    rng = np.random.default_rng(3)
    times, clu, spk, truth = session(rng)
    r = fc.collide(times, clu, spk, sr=SR, bucket_s=300.0, local_n=300)
    rec, fp = score(r, truth)
    check(f"planted collisions found: {100 * rec:.0f} % with partner and lag (>= 85 %); clean rows accepted "
          f"{100 * fp:.2f} % (<= 1 %)", rec >= 0.85 and fp <= 0.01)
    rg = fc.collide(times, clu, spk, sr=SR, bucket_s=1e9, local_n=12000)
    rec_g, fp_g = score(rg, truth)
    check(f"local templates beat one global template: recall {100 * rec:.0f} vs {100 * rec_g:.0f} %, clean "
          f"accepted {100 * fp:.2f} vs {100 * fp_g:.2f} %", rec >= rec_g - 0.02 and fp <= fp_g + 1e-9)
    pairs = fc.pair_counts(r, times, clu, 10)
    d = {(u, p): (n, e) for u, p, n, e, _ in pairs}
    check("pair_counts: A+B found ~300, its independent expectation far below",
          (2, 3) in d and d[(2, 3)][0] >= 250 and d[(2, 3)][1] < 50, str(d))
    import copy
    rc = copy.deepcopy(r)
    pc = fc.pair_counts(rc, times, clu, 10, cap=2.0)
    check("--cap 2 keeps at most 2 x the expectation of a pair (rounded up)",
          all(k <= max(np.ceil(2 * e), 0) + 1e-9 or n <= 2 * e for u, p, n, e, k in pc)
          and rc["accepted"].sum() < r["accepted"].sum())
    print("negative controls")
    t0, c0, s0, tr0 = session(np.random.default_rng(4), plant=False)
    r0 = fc.collide(t0, c0, s0, sr=SR)
    check(f"NEGATIVE CONTROL: nothing planted -> {100 * r0['accepted'].mean():.2f} % accepted (<= 1 %)",
          r0["accepted"].mean() <= 0.01)
    t1, c1, s1, tr1 = session(np.random.default_rng(5), b_amp=0.3)
    r1 = fc.collide(t1, c1, s1, sr=SR)
    rec1, _ = score(r1, np.where(tr1[:, :1] == 3, tr1, [[-1, 0]]))
    check(f"NEGATIVE CONTROL: a partner at 0.3 of its amplitude (below --b-min) is not taken as B ({100 * rec1:.0f} %)",
          rec1 < 0.05)
    r2 = fc.collide(times, clu, spk, sr=SR, lag=3)
    big = np.abs(truth[:, 1]) >= 6
    acc2 = np.zeros(len(truth), bool); par2 = np.full(len(truth), -1)
    acc2[r2["rows"]] = r2["accepted"]; par2[r2["rows"]] = r2["partner"]
    check("NEGATIVE CONTROL: --lag 3 does not find the partner at lags of 6 or more",
          (acc2 & big & (par2 == truth[:, 0])).sum() <= 0.1 * (big & (truth[:, 0] >= 0)).sum())
    fit_checks()
    children_checks()
    heard_checks()
    aside_checks()
    record_checks()
    unsure_checks()
    print("the command")
    with tempfile.TemporaryDirectory() as td:
        b = os.path.join(td, "s")
        with open(b + ".yaml", "w") as fh:
            fh.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                     "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2, 3, 4, 5, 6, 7]\n"
                     f"      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n")
        nio.write_res_file(nio.session_path(b, "res", 1, variant="stderiv"), np.round(times * SR).astype(np.int64))
        np.r_[clu.max() + 1, clu].astype(np.int32).tofile(nio.session_path(b, "clu", 1, variant="stderiv", tag="cur"))
        spk.tofile(nio.session_path(b, "spk", 1, variant="standard"))
        env = dict(os.environ, PYTHONPATH=SRC)
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_collide", b, "1", "--clu-stage", "cur"],
                           capture_output=True, text=True, env=env)
        check("fiber-collide runs", p.returncode == 0, p.stderr[-800:])
        out_clu = nio.session_path(b, "clu", 1, variant="stderiv", tag="cur_coll")
        check("stage cur_coll: its .clu is the sort's", os.path.exists(out_clu)
              and np.array_equal(np.fromfile(out_clu, np.int32)[1:], clu))
        e = nio.read_eap(b, 1, tag="cur_coll")
        tcl = nio.read_tcl(b, 1)
        col = {int(x["provenance_clu"]): int(x["col"]) for x in tcl["entries"] if x.get("status") == "active"}
        tab = fc.read_table(nio.session_path(b, "collide", 1, variant="stderiv", tag="cur_coll") + ".tsv")
        rows = np.sort(tab["row"][tab["partner"] >= 0])
        ok_e = e["ok"] and e["nSpikes"] == len(clu) and len(rows) > 300
        if ok_e:
            cells = e["cells"]
            pres = cells != nio.EAP_ABSENT
            ok_e = bool(np.all(pres[rows].sum(1) == 2)) and bool(np.all(pres[np.setdiff1d(np.arange(len(clu)), rows)].sum(1) <= 1))
            pl = rows[truth[rows, 0] == 3]
            ok_e = ok_e and np.mean(np.abs(cells[pl, col[3]].astype(int) - truth[pl, 1]) <= 1) >= 0.95
        check(".eap: the accepted rows hold their unit and the partner, at the planted lag; the others one class", ok_e)
        sc = nio.read_spkc(b, 1, variant="standard", tag="cur_coll")
        check(".spkc: rows are the accepted collisions", sc["ok"] and set(sc["rows"].tolist()) <= set(rows.tolist())
              and len(sc["rows"]) >= 0.9 * len(rows))
        ml = nio.session_path(b, "mislabeled", 1, variant="stderiv", tag="cur_coll") + ".tsv"
        check("the list of spikes another unit fits better is written", os.path.exists(ml))
        # a second run, on the stage: what its .eap names is kept, cell for cell, and is not fitted again
        p3 = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_collide", b, "1", "--in", "cur_coll", "--out", "again"],
                            capture_output=True, text=True, env=env)
        e3 = nio.read_eap(b, 1, tag="again")
        t3 = nio.session_path(b, "collide", 1, variant="stderiv", tag="again") + ".tsv"
        again = fc.read_table(t3) if os.path.exists(t3) else dict(row=rows)
        w = min(e3["cells"].shape[1], e["cells"].shape[1]) if e3["ok"] else 0
        check(f"collisions the input stage's .eap names are kept as they are and not fitted again ({len(rows)} kept)",
              p3.returncode == 0 and e3["ok"] and np.array_equal(e3["cells"][rows][:, :w], e["cells"][rows][:, :w])
              and not np.isin(again["row"], rows).any(), p3.stderr[-600:])
        p2 = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_collide", b, "1", "--clu-stage", "cur",
                             "--out-tag", "cur"], capture_output=True, text=True, env=env)
        check("NEGATIVE CONTROL: --out-tag equal to --clu-stage is refused", p2.returncode != 0 and "must differ" in p2.stderr)
    print("test_collide:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
