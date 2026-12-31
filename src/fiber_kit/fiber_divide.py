#!/usr/bin/env python3
"""fiber-divide -- the look-alike units inside each parent taken apart, then the children moved to the parent they follow.

    fiber-divide <session> <group> --clu-stage <tag> [--clu-method stderiv] [--drift <tag>] [--spkc-from <tag>] [--out-tag <tag>_divided]

A parent isolates a small part of the space.  Two cells that look alike in the whole session's features stand apart in features made
from that parent alone, so each parent is asked by itself, along the drift:

  1. TWO SHAPES.  Its spikes, sizes free, less what the parent looks like at that time, are parted along the directions they differ in
     most, and towards each of its children that differs from it.  Each part gets its shape in moving windows (--window-min), so the
     drift moves the shapes and not the spikes.  The shapes are made from one half of the spikes and judge the other, so that no
     spike judges itself.
  2. TWO UNITS?  All must hold: the spikes lie in two heaps, the count between them falling by --dip of the smaller heap or more;
     and inside a burst the spikes stay on their side (--flips): a cell's burst shows its own shape, whereas sides that are only noise
     change as often as a coin.  And the two must take turns within the minute: a cell that drifts faster than the windows
     follow also has two shapes that its bursts keep to, but one after the other.  The refractory period of the parent as a whole does not show it: 2 pairs of 22.6 expected in a
     parent of two units (g6 0312 -e, cluster 20).
  3. BY STRETCHES (--stretch-min).  Two units may share only a part of the recording, and the one that fires alone the rest of the time then leads
     the search.  A parent that stays whole is asked again of overlapping stretches, under a stricter limit for the bursts (STRICT), since many
     are asked.  The best that passes and those that overlap it and agree tell the two apart; from there both shapes are carried
     along the drift, each window's children going to the nearer one.
     AGAIN in each part, until nothing parts.
     SPIKES WITH A SECOND SPIKE (the input stage's .eap) shape nothing.  Where its .spkc holds them less the second spike they are judged all the
     same, the second one fitted together with the two shapes: what is left of it on its channels and samples then speaks for neither.  g6 0312
     -e, planted on clean spikes of eight look-alike pairs, the wrong unit: raw 16.5 %, second spike taken off 2.5 %, its channels and
     samples weighted down 2.4 %, fitted together 1.7 %; without a second spike 0.8 %.  The others follow their child.
  4. THE CHILDREN.  A child goes with the side most of its spikes are on.  A clean spike surely on another side goes to the child of
     that side which holds most spikes in the same minutes; where that side has none yet, those spikes are a new child.
  5. THE MIGRATION (--migrate).  All children are linked to all others, whatever their parent: how far apart they lie in the same minutes
     and the next, or, where they never fire together, where the shank stood at the same place (fiber_cells.links, with the drift table).
     A child goes to the parent whose nearest children it is linked to clearly better than to those of its own, in rounds until none does.
     Its links and not the parent's average: of children put under the most similar wrong parent, 93 of 100 come back by their links, 76 by
     the average (g6 0312 -e).
  6. ONE CELL IN TWO PARENTS (--carry-on).  Two parents are put together where they meet: in the same minutes the children of each lie as near the
     other's nearest as those of one cell do, and the children that link them keep one refractory period.  g6 0312 -e: three pairs lie within 0.58
     bands; the nearest of 204 pairs whose timing says two cells at 0.87, the parts of a divided parent at 0.83.
     With --join above 0 parents of one cell are then joined, up to that many bands; 0 leaves that to
     fiber-cells: at 1.8 it put three of the divided parents together again.  Neither puts two together that fire inside each other's refractory period, or that
     burst alone but not with each other (--coburst); channels that do not keep their proportions count as distance (--sizes,
     fiber_bands.size_gap): the two units of such a parent lie 1.1-1.6 bands apart, within any join's limit.

Writes the stage <out>: .clu/.clc/.clp, the input stage's .eap in the new numbers, and <base>.divide.<method>.<g>.<out>.tsv, a row per
parent asked.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from . import config as cfgmod, cores, fiber_cells as fce, fiber_chunks as fch, fiber_collide as fco
    from . import fiber_decollide as fdc, morpho_drift as mdr, neuro_io as nio
except ImportError:                                       # pragma: no cover - script use
    import config as cfgmod
    import cores
    import fiber_cells as fce
    import fiber_chunks as fch
    import fiber_collide as fco
    import fiber_decollide as fdc
    import morpho_drift as mdr
    import neuro_io as nio

try:
    from . import stage_rows as srw
except ImportError:                                       # pragma: no cover - script use
    import stage_rows as srw

PROG = "fiber-divide"
_KNOBS = {
    "FK_DIVIDE_DRIFT": ("drift", str), "FK_DIVIDE_DRIFT_MISSING": ("drift_missing", str), "FK_DIVIDE_SPKC": ("spkc_from", str),
    "FK_DIVIDE_WINDOW_MIN": ("window_min", float), "FK_DIVIDE_DIP": ("dip", float), "FK_DIVIDE_FLIPS": ("flips", float),
    "FK_DIVIDE_MIN_UNIT": ("min_unit", int), "FK_DIVIDE_MIGRATE": ("migrate", int), "FK_DIVIDE_MOVE_RATIO": ("move_ratio", float),
    "FK_DIVIDE_MOVE_WITHIN": ("move_within", float), "FK_DIVIDE_JOIN": ("join", float), "FK_DIVIDE_STRETCH_MIN": ("stretch_min", float), "FK_DIVIDE_CARRY_ON": ("carry_on", float), "FK_DIVIDE_GROW": ("grow", float),
    "FK_DIVIDE_SIZES": ("sizes", float), "FK_DIVIDE_COBURST": ("coburst", float), "FK_DIVIDE_JOBS": ("jobs", int),
}
BEFORE, AFTER = 8, 11                                     # samples about the peak
STEP = 1.0 / 3.5                                          # the windows move by this share of their length
FIT = 16000                                               # most spikes the shapes are made from
SURE = 0.15                                               # past the cut by this much: surely on that side
BURST = (0.003, 0.020)                                    # s
VOTES = 5                                                 # nearest children of a parent that speak for it
KIN = dict(need=3.0, p=0.05)                              # so few close pairs with its parent, of this many or more: a child stays
SOON, TURNS = (1.0, 60.0), 0.6                            # s; two units take turns within the minute this often at least, over a coin
ASK, NEAR = 3, 0.6                                        # a stretch is asked with this many halves of its spikes, where the first is so near passing
MEET = 3                                                  # carry_on(): nearest children of the other parent
TOGETHER = 60.0                                           # fewest changes of side expected for turns_here() to tell (g6 0312 -e: two units 122 or more,
                                                          # one cell that drifts fast, its two places a few minutes side by side, 31)
FEW = 25                                                  # fewest spikes of a side in a window for a shape
PAIRS, STRICT = 20, 2.0 / 3.0                             # in a stretch of the recording: fewest burst pairs that part two units, and the share
                                                          # of --flips they may change sides at (many stretches are asked, so chance has more tries)


# ── one parent ───────────────────────────────────────────────────────────────────────────────────────
class Shapes:
    """The windows about the peak in noise SD, whitened: distances between them count in the noise's own terms."""

    def __init__(self, W, peak):
        L = W.shape[1]
        self.W, self.at = W, slice(max(2, int(peak) - BEFORE), min(L - 2, int(peak) + AFTER + 1))
        self.white = None

    def cut(self, rows, ref=None, partner=False):
        """(n, d) float32: each spike at the whole-sample shift (+-2) where it fits its like best; not whitened.  partner: also what was taken
        off each as its second spike, and that one's change per sample, at the same shift."""
        X = self.W[rows]
        at = self.at
        if ref is None:
            ref = np.median(X[np.linspace(0, len(X) - 1, min(2000, len(X))).astype(int)], 0)
        R = ref[at]
        err = np.stack([((X[:, at.start + s:at.stop + s] - R) ** 2).sum((1, 2)) for s in range(-2, 3)], 1)
        idx = np.arange(at.start, at.stop)[None] + (err.argmin(1) - 2)[:, None]
        k = np.arange(len(X))[:, None]
        if partner:
            Q = self.W.partner(rows)
            return tuple(Z[k, idx].reshape(len(X), -1) for Z in (X, Q, np.gradient(Q, axis=1)))
        return X[k, idx].reshape(len(X), -1)

    def learn(self, groups, seed=0, per=600, block=60):
        """The noise between samples and channels, from what is left of each group's spikes about the median of `block` neighbours in time."""
        rng, out = np.random.default_rng(seed), []
        for rows in groups:
            if len(rows) < block:
                continue
            for s in rng.integers(0, len(rows) - block + 1, min(per // block, len(rows) // block)):
                Y = self.cut(rows[s:s + block])
                m = np.median(Y, 0)
                Y = Y - ((Y @ m) / max(float(m @ m), 1e-9))[:, None] * m
                q = (Y * Y).sum(1)
                out.append(Y[q <= np.percentile(q, 75)])
        d = (self.at.stop - self.at.start) * self.W.shape[2]
        Y = np.concatenate(out) if out else np.zeros((0, d))
        C = np.cov(Y.T.astype(np.float64)) if len(Y) > 4 * d else np.eye(d)
        C = C + np.eye(d) * np.trace(C) / d * 0.02
        self.white = np.linalg.cholesky(np.linalg.inv(C)).astype(np.float32)
        return len(Y)

    def __call__(self, rows, ref=None, partner=False):
        X = self.cut(rows, ref, partner)
        return tuple(Z @ self.white for Z in X) if partner else X @ self.white


def _off(X, v):
    """What a shape leaves of each spike, its size free, squared."""
    return (X * X).sum(1) - (X @ v) ** 2 / max(float(v @ v), 1e-9)


class Windows:
    """Moving windows over a parent's minutes: window k judges the spikes of one step, and is made from a longer stretch about it."""

    def __init__(self, t, length):
        self.step = length * STEP
        self.k = (t // self.step).astype(np.int64)
        self.n = int(self.k.max(initial=0)) + 1
        self.make = [np.flatnonzero(np.abs(t - (k + 0.5) * self.step) < length / 2) for k in range(self.n)]
        self.judge = [np.flatnonzero(self.k == k) for k in range(self.n)]


def _shapes(X, w, side, use):
    """(windows, 2, d): the mean of each side's spikes in each window, nan under FEW."""
    T = np.full((w.n, 2, X.shape[1]), np.nan, np.float32)
    for k, q in enumerate(w.make):
        q = q[use[q]]
        for g in (0, 1):
            z = q[side[q] == g]
            if len(z) >= FEW:
                T[k, g] = X[z].mean(0)
    return T


def _judge(X, w, T):
    """(n,) the share of the second shape in each spike, (n, 2) what each shape alone leaves of it; nan where a shape is missing."""
    s, R = np.full(len(X), np.nan), np.full((len(X), 2), np.nan)
    for k, q in enumerate(w.judge):
        a, b = T[k]
        if not len(q) or np.isnan(a[0]) or np.isnan(b[0]):
            continue
        z = X[q] @ np.linalg.pinv(np.stack([a, b], 1)).T
        t = z.sum(1)
        s[q] = z[:, 1] / np.where(np.abs(t) < 1e-3, 1e-3, t)
        R[q, 0], R[q, 1] = _off(X[q], a), _off(X[q], b)
    return s, R


def _judge_pairs(X, Q, dQ, w, T):
    """(n,) as _judge's share, for spikes with a second one: that one (Q, and dQ for its time) is fitted together with the two shapes, so that
    what is left of it on its channels and samples speaks for neither."""
    s = np.full(len(X), np.nan)
    for k, q in enumerate(w.judge):
        a, b = T[k]
        if not len(q) or np.isnan(a[0]) or np.isnan(b[0]):
            continue
        A = np.stack([np.broadcast_to(a, X[q].shape), np.broadcast_to(b, X[q].shape), Q[q], dQ[q]], 2).astype(np.float64)
        M = np.einsum("nij,nik->njk", A, A)
        M += 1e-3 * np.eye(4)
        z = np.linalg.solve(M, np.einsum("nij,ni->nj", A, X[q])[..., None])[..., 0]
        t = z[:, 0] + z[:, 1]
        s[q] = z[:, 1] / np.where(np.abs(t) < 1e-3, 1e-3, t)
    return s


def heaps(s):
    """(dip, cut): how far the count falls between the two heaps of the shares s, over the smaller heap, and where."""
    from scipy.ndimage import gaussian_filter1d
    x = s[np.isfinite(s) & (np.abs(np.nan_to_num(s) - 0.5) < 1.5)]
    if len(x) < 100:
        return 0.0, 0.5
    edge = np.arange(-1, 2.001, 0.025)
    h, c = gaussian_filter1d(np.histogram(x, edge)[0].astype(float), 3), edge[:-1] + 0.0125
    best = (0.0, 0.5)
    for v in np.flatnonzero((c > 0.15) & (c < 0.85)):
        d = 1 - h[v] / max(min(h[:v].max(), h[v + 1:].max()), 1e-9)
        if d > best[0]:
            best = (float(d), float(c[v]))
    return best


def flips(times, side, within=None):
    """(how often two successive spikes of a burst (or `within` s, from-to, of each other) lie on different sides, over what a coin of the sides'
    shares gives; such pairs)."""
    lo, hi = within or BURST
    o = np.argsort(times, kind="stable")
    d, l = np.diff(times[o]), side[o]
    q = (d >= lo) & (d < hi)
    p = l.mean() if len(l) else 0.0
    n = int(q.sum())
    return (float((l[1:] != l[:-1])[q].mean() / max(2 * p * (1 - p), 1e-9)) if n else np.nan), n


def turns_here(times, side, step=600.0):
    """flips() for spikes SOON after each other, over a coin of the shares in the same `step` seconds: units that are there together a part of
    the time only are asked in that part.  0 where they hardly meet (fewer than TOGETHER changes expected): one after the other."""
    if len(times) < 2:                                                 # no pair to ask (no spike has a share): they do not meet
        return 0.0
    o = np.argsort(times, kind="stable")
    d, l, b = np.diff(times[o]), side[o].astype(float), ((times[o] - times.min()) // step).astype(np.int64)
    p = np.bincount(b, l) / np.maximum(np.bincount(b), 1)
    q = (d >= SOON[0]) & (d < SOON[1]) & (b[1:] == b[:-1])
    want = float((2 * p * (1 - p))[b[1:][q]].sum())
    return float((l[1:] != l[:-1])[q].sum()) / want if want >= TOGETHER else 0.0


def two_shapes(X, t, sec, clean, kids, *, length=70.0, dip=0.3, max_flips=0.45, min_unit=100, seed=0, rounds=12, seeds=6, here=False):
    """Part one parent's spikes (X whitened, t minutes, sec seconds) in two.  -> dict(share, cut, dip, flips, pairs, ok) of the best
    parting that passes, or of the best that does not; share nan where only one of the two shapes is there.  here: the turns by turns_here()."""
    n = len(X)
    if clean.sum() < 2 * min_unit:                                     # too few spikes outside a collision to shape two units
        return None
    w = Windows(t, length)
    D, off = np.zeros_like(X), np.zeros(n)
    for k, q in enumerate(w.judge):                                    # less the parent as it looks then, sizes free
        if len(q):
            z = w.make[k][clean[w.make[k]]]
            z = z if len(z) >= FEW else w.make[k]
            m = np.median(X[z], 0)
            g = (X[q] @ m) / max(float(m @ m), 1e-9)
            D[q] = X[q] / np.maximum(g, 0.3)[:, None] - m
            off[q] = _off(X[q], m)
    use = clean & (off <= np.percentile(off[clean], 85))
    if use.sum() < 2 * min_unit:
        return None
    rng = np.random.default_rng(seed)
    pick = np.flatnonzero(use)
    pick = pick if len(pick) <= 6000 else rng.choice(pick, 6000, replace=False)
    _, V = np.linalg.eigh(D[pick].T @ D[pick])
    starts = [(D @ V[:, -1 - j] > 0).astype(np.int8) for j in range(3)]
    far = []                                                           # towards the children that differ from the parent
    for c in np.unique(kids[use]):
        z = use & (kids == c)
        if z.sum() >= FEW:
            m = D[z].mean(0)
            far.append((float(m @ m) - X.shape[1] / z.sum() * 0.5, m))
    for _, m in sorted(far, key=lambda x: -x[0])[:seeds]:
        starts.append((D @ m > 0.5 * float(m @ m)).astype(np.int8))
    half = rng.random(n) < 0.5
    best = None
    for s0 in starts:
        got = []
        for h in (half, ~half):
            side, make = s0.copy(), use & h
            for _ in range(rounds):
                T = _shapes(X, w, side, make)
                s, R = _judge(X, w, T)
                ok = np.isfinite(R[:, 0])
                new = side.copy()
                new[ok] = R[ok].argmin(1)
                if (new != side)[make].mean() < 0.002:
                    break
                side = new
            got.append((T, s))
        ok = np.isfinite(got[0][0][:, :, 0]).all(1) & np.isfinite(got[1][0][:, :, 0]).all(1)
        if not ok.any():
            continue
        unit = lambda T: (T / np.linalg.norm(T, axis=2, keepdims=True))            # noqa: E731
        d = [unit(T[ok]) for T, _ in got]
        d = [x[:, 1] - x[:, 0] for x in d]
        ms = [x.mean(0) for x in d]
        r = float(ms[0] @ ms[1] / max(np.linalg.norm(ms[0]) * np.linalg.norm(ms[1]), 1e-9))
        if abs(r) < 0.6:                                               # the two halves do not part alike
            continue
        a, b = got[0][1], got[1][1] if r > 0 else 1 - got[1][1]
        share = np.where(half, b, a)
        d = (d[0] + np.sign(r) * d[1]) / 2                              # windows where the two differ otherwise hold one unit
        size = np.array([len(w.judge[k]) for k in np.flatnonzero(ok)], float) + 1
        good = np.ones(len(d), bool)
        for _ in range(3):
            m = np.average(d[good], 0, weights=size[good])
            g = d @ m / np.maximum(np.linalg.norm(d, axis=1) * np.linalg.norm(m), 1e-9) > 0.6
            if not g.any():
                break
            good = g
        there = np.zeros(w.n, bool)
        there[np.flatnonzero(ok)[good]] = True
        share[~there[w.k]] = np.nan
        q = np.isfinite(share) & clean
        dp, cut = heaps(share[q])
        side = share[q] > cut
        f, pairs = flips(sec[q], side)
        turns = turns_here(sec[q], side) if here else flips(sec[q], side, SOON)[0]
        small = min(side.sum(), len(side) - side.sum())
        passes = small >= min_unit and dp >= (dip if pairs >= 40 else max(dip, 0.5)) and (pairs < 10 or f <= max_flips) and not turns < TURNS
        x = dict(share=share, cut=cut, dip=dp, flips=f, pairs=pairs, turns=turns, ok=bool(passes))
        if best is None or (x["ok"], x["dip"]) > (best["ok"], best["dip"]):
            best = x
    return best


def carry(X, w, side, known, kids, clean):
    """(n,) side of every spike when the two shapes were told apart in some minutes only (`side` where `known`).  From there both are carried
    outwards window by window: each child's spikes of a window go, together, to the nearer shape, and a shape with FEW such spikes or more is
    made anew from them, so that it follows the drift; one that has none there stays as it was last seen."""
    side, n = side.copy(), w.n
    T = np.full((n, 2, X.shape[1]), np.nan, np.float32)
    have = np.zeros(n, bool)
    for k, q in enumerate(w.judge):
        for g in (0, 1):
            z = q[known[q] & clean[q] & (side[q] == g)]
            if len(z) >= FEW:
                T[k, g] = X[z].mean(0)
        have[k] = np.isfinite(T[k, :, 0]).all()
    if not have.any():                                                 # few spikes a step: the shapes of the longer windows
        T = _shapes(X, w, side, clean & known)
        have = np.isfinite(T[:, :, 0]).all(1)
    at = np.flatnonzero(have)
    if not len(at):
        return side
    done = known.copy()
    for order, first in ((range(int(at[0]), -1, -1), at[0]), (range(int(at[0]), n), at[0])):
        last = T[first].copy()
        for k in order:
            q = w.judge[k]
            z = q[~done[q]]
            if len(z):
                d = _off(X[z], last[0]) - _off(X[z], last[1])
                for c in np.unique(kids[z]):
                    m = kids[z] == c
                    side[z[m]] = np.median(d[m]) > 0
                done[z] = True
            for g in (0, 1):
                m = q[clean[q] & (side[q] == g)]
                if len(m) >= FEW:
                    last[g] = X[m].mean(0)
    return side


def _parts(X, w, share, cut, kids, clean):
    """_whole for a share that only some of the minutes gave (by_stretch)."""
    q = np.isfinite(share)
    return carry(X, w, np.where(q, share > cut, False).astype(np.int8), q, kids, clean)


def asked_thrice(X, t, sec, clean, kids, *, dip, max_flips, seed, **kw):
    """two_shapes with ASK different halves of the spikes, where the first comes near passing: two units when most pass, each spike's share
    (the cut at 0.5) the median of those that do.  One half alone tips a parent at the limit either way.  -> as two_shapes, or None."""
    def ask(k):
        return two_shapes(X, t, sec, clean, kids, dip=dip, max_flips=max_flips, seed=seed + k, here=True, **kw)
    passes = lambda r: r is not None and r["ok"] and r["pairs"] >= PAIRS                    # noqa: E731
    first = ask(0)
    if not passes(first) and (first is None or first["dip"] < NEAR * dip or first["pairs"] < PAIRS or first["flips"] > max_flips / NEAR):
        return None
    got = [r for r in [first] + [ask(k) for k in range(1, ASK)] if passes(r)]
    if len(got) <= ASK // 2:
        return None
    shares = [got[0]["share"] - got[0]["cut"] + 0.5]
    for r in got[1:]:
        y = r["share"] - r["cut"] + 0.5
        q = np.isfinite(y) & np.isfinite(shares[0])
        shares.append(y if q.any() and np.mean((y[q] > 0.5) == (shares[0][q] > 0.5)) >= 0.5 else 1 - y)
    Z = np.stack(shares)
    known = np.isfinite(Z).any(0)
    share = np.full(len(X), np.nan)
    share[known] = np.nanmedian(Z[:, known], 0)
    mid = sorted(got, key=lambda r: r["dip"])[(len(got) - 1) // 2]
    return dict(mid, share=share, cut=0.5)


def by_stretch(X, t, sec, clean, kids, *, stretch=90.0, length=70.0, dip=0.3, max_flips=0.45, min_unit=100, seed=0):
    """two_shapes asked of overlapping stretches (`stretch` minutes, every half of it), for units that share a part of the recording only:
    over the whole of it the one that fires alone most of the time leads the search.  The best stretch that passes, and those that overlap it and part
    their common spikes alike, tell the two units apart; elsewhere the share is nan.  -> as two_shapes, with `minutes` (from, to); or None."""
    got, last = [], float(t.max(initial=0))
    if last <= 1.25 * stretch:
        return None
    for a in np.arange(0.0, last - 0.25 * stretch, stretch / 2):
        q = np.flatnonzero((t >= a) & (t < a + stretch))
        if clean[q].sum() < 2 * min_unit:
            continue
        r = asked_thrice(X[q], t[q] - a, sec[q], clean[q], kids[q], length=min(length, stretch), dip=dip, max_flips=STRICT * max_flips,
                         min_unit=min_unit, seed=seed)
        if r is not None:
            got.append((r["dip"], a, q, r))
    if not got:
        return None
    got.sort(key=lambda x: -x[0])
    _, a, q, r = got.pop(0)
    share = np.full(len(X), np.nan)
    share[q] = r["share"] - r["cut"] + 0.5
    lo, hi, grew = a, a + stretch, True
    while grew:
        grew = False
        for j, (_, b, q, x) in enumerate(got):
            y = x["share"] - x["cut"] + 0.5
            both = np.isfinite(y) & np.isfinite(share[q])
            if both.sum() < 2 * FEW:
                continue
            u, v = share[q[both]] > 0.5, y[both] > 0.5
            alike = [float(np.mean(u == z)) if min(np.mean(u), 1 - np.mean(u)) > 0.02 else 0.0 for z in (v, ~v)]
            if max(alike) < 0.9:
                continue
            y = y if alike[0] >= alike[1] else 1 - y
            z = ~np.isfinite(share[q])
            share[q[z]] = y[z]
            lo, hi = min(lo, b), max(hi, b + stretch)
            got.pop(j)
            grew = True
            break
    return dict(r, share=share, cut=0.5, minutes=(lo, min(hi, last)))


def _whole(X, w, share, cut, kids, clean):
    """(n,) side of every spike: by its share where both shapes are there, else child by child in each window by the nearest shapes."""
    side = np.where(np.isfinite(share), share > cut, False).astype(np.int8)
    miss = ~np.isfinite(share)
    if miss.any():
        T = _shapes(X, w, side, clean & ~miss)
        ok = np.flatnonzero(np.isfinite(T[:, :, 0]).all(1))
        for k, q in enumerate(w.judge):
            q = q[miss[q]]
            if len(q) and len(ok):
                a, b = T[ok[np.abs(ok - k).argmin()]]
                d = _off(X[q], a) - _off(X[q], b)
                for c in np.unique(kids[q]):
                    z = kids[q] == c
                    side[q[z]] = np.median(d[z]) > 0
    return side


def divide(S, rows, minutes, sec, clean, kids, *, length=70.0, stretch=0.0, dip=0.3, max_flips=0.45, min_unit=100, seed=0, most=8):
    """Part a parent's spikes `rows` until nothing parts.  -> (n,) the unit of each (0 .. the largest first), (n,) bool: surely in it,
    and a list of what was asked: dict(n, sizes, dip, flips, pairs, ok, minutes).  stretch > 0: a part that stays whole is asked by stretches
    of so many minutes too (by_stretch)."""
    n = len(rows)
    unit, sure, asked = np.zeros(n, np.int64), np.ones(n, bool), []
    todo, count = [np.arange(n)], 1
    while todo and count < most:
        at = todo.pop()
        c = clean[rows[at]]
        if c.sum() < 2 * min_unit:
            continue
        rng = np.random.default_rng([seed, len(at)])
        z = at if len(at) <= FIT else np.sort(rng.choice(at, FIT, replace=False))
        ref = np.median(S.W[rows[z[np.linspace(0, len(z) - 1, min(2000, len(z))).astype(int)]]], 0)
        r0 = rows[z]
        t0 = minutes[rows[at]].min()
        X = S(r0, ref)
        few = min_unit if len(z) == len(at) else max(FEW, int(min_unit * len(z) / len(at)))
        r = two_shapes(X, minutes[r0] - t0, sec[r0], clean[r0], kids[r0], length=length, dip=dip, max_flips=max_flips, min_unit=few, seed=seed)
        if r is not None:
            asked.append(dict(n=len(at), dip=r["dip"], flips=r["flips"], pairs=r["pairs"], turns=r["turns"], ok=r["ok"], sizes=(), minutes=None))
        part_of = stretch > 0 and (r is None or not r["ok"])
        if part_of:
            r = by_stretch(X, minutes[r0] - t0, sec[r0], clean[r0], kids[r0], stretch=stretch, length=length, dip=dip, max_flips=max_flips,
                           min_unit=few, seed=seed)
            if r is not None:
                asked.append(dict(n=len(at), dip=r["dip"], flips=r["flips"], pairs=r["pairs"], turns=r["turns"], ok=True, sizes=(),
                                  minutes=tuple(float(v + t0) for v in r["minutes"])))
        if r is None or not r["ok"]:
            continue
        row = asked[-1]
        w = Windows(minutes[r0] - t0, length)
        rest = _parts if part_of else _whole                           # the spikes no share tells
        if len(z) < len(at):                                          # the rest by the shapes of those taken
            side0 = rest(X, w, r["share"], r["cut"], kids[r0], clean[r0])
            T = _shapes(X, w, side0, clean[r0] & np.isfinite(r["share"]))
            share = np.full(len(at), np.nan)
            for a in range(0, len(at), 50000):
                q = at[a:a + 50000]
                part = Windows(minutes[rows[q]] - t0, length)
                TT = np.full((max(part.n, w.n), 2, T.shape[2]), np.nan, np.float32)
                TT[:w.n] = T
                share[a:a + 50000] = _judge(S(rows[q], ref), part, TT)[0]
            X = S(rows[at], ref)
            side = rest(X, Windows(minutes[rows[at]] - t0, length), share, r["cut"], kids[rows[at]], c)
        else:
            share, side = r["share"], rest(X, w, r["share"], r["cut"], kids[r0], c)
        full = Windows(minutes[rows[at]] - t0, length)
        q = np.flatnonzero(S.W.off(rows[at]) & np.isfinite(share))      # with a second spike: fitted with it
        if len(q):
            T = _shapes(X, full, side, c & np.isfinite(share))
            for a in range(0, len(q), 20000):
                j = q[a:a + 20000]
                part = Windows(minutes[rows[at[j]]] - t0, length)
                TT = np.full((max(part.n, full.n), 2, T.shape[2]), np.nan, np.float32)
                TT[:full.n] = T
                x = _judge_pairs(*S(rows[at[j]], ref, partner=True), part, TT)
                share[j] = np.where(np.isfinite(x), x, share[j])
            side[q] = share[q] > r["cut"]
        if min((side[c] == 0).sum(), (side[c] == 1).sum()) < min_unit:
            row["ok"] = False
            continue
        sure[at] &= ~(np.abs(np.nan_to_num(share, nan=r["cut"] if part_of else 9.0) - r["cut"]) < SURE)
        row["sizes"] = (int((side == 0).sum()), int((side == 1).sum()))
        unit[at[side == 1]] = count
        count += 1
        todo += [at[side == 0], at[side == 1]]
    order = np.argsort(-np.bincount(unit, minlength=count), kind="stable")
    name = np.empty(count, np.int64)
    name[order] = np.arange(count)
    return name[unit], sure, asked


def settle(kids, unit, sure, clean, minutes, first, *, stretch=20.0, few=10):
    """The children after a parent was divided: each with the unit most of its spikes are in; a clean spike surely in another unit in
    that unit's child with most spikes of the same stretch (of any, without one there), or in a new child (numbers from `first`).
    -> (n,) children, (n,) units, spikes moved, next free number."""
    ids, k = np.unique(kids, return_inverse=True)
    m = int(unit.max()) + 1
    A = np.zeros((len(ids), m))
    np.add.at(A, (k, unit), 1)
    home = A.argmax(1)
    out, where = kids.copy(), home[k]
    b = ((minutes - minutes.min()) // stretch).astype(np.int64)
    go = (unit != where) & sure & clean
    H = np.zeros((len(ids), int(b.max()) + 1))
    np.add.at(H, (k[~go], b[~go]), 1)
    moved = 0
    for u in range(m):
        z = np.flatnonzero(go & (unit == u))
        if not len(z):
            continue
        mine = np.flatnonzero(home == u)
        if len(mine):
            h = H[mine] + 1e-6 * H[mine].sum(1, keepdims=True)
            out[z] = ids[mine[h[:, b[z]].argmax(0)]]
        elif len(z) >= few:
            out[z], first = first, first + 1
        else:
            continue
        where[z] = u
        moved += len(z)
    return out, where, moved, first


# ── between the parents ──────────────────────────────────────────────────────────────────────────────
def linkage(near, gap):
    """(n, n) the distance between any two children, in bands: in the same minutes and the next (fiber_cells.links), or, where they never meet,
    where the shank stood at the same place, at GAP times; inf where neither."""
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(near[2] > 0, near[0] / near[2], np.inf)
        if gap is not None:
            d = np.where((near[2] <= 0) & (gap[2] > 0), fce.GAP * gap[0] / gap[2], d)
    d = d.astype(np.float32)
    np.fill_diagonal(d, np.inf)
    return d


def vote(d, group, names, k=VOTES, least=2):
    """(n, len(names)) the mean distance of each child to its k nearest children in each parent, itself never among them; inf where fewer than
    `least` are linked to it (one is enough in a parent of two children)."""
    out = np.full((len(d), len(names)), np.inf)
    for j, c in enumerate(names):
        q = np.flatnonzero(group == c)
        x = d[:, q]
        x = np.sort(np.partition(x, k - 1, 1)[:, :k], 1) if len(q) > k else x
        ok = np.isfinite(x)
        m = ok.sum(1)
        few = m < min(least, max(1, len(q) - 1))
        out[:, j] = np.where(few, np.inf, np.where(ok, x, 0).sum(1) / np.maximum(m, 1))
    return out


def migrate(d, group, pairs, size, *, ratio=0.6, most=1.2, coburst=0.0, rounds=8, log=lambda m: None):
    """The children moved, in rounds, to the parent whose children they are linked to: the k nearest there lie within `most` bands and under
    `ratio` of the distance to those of its own parent.  A child that keeps its parent's refractory period stays (KIN), as does the half of a
    parent; none goes where the timing refuses it.  -> (groups, moves)."""
    from scipy.stats import poisson
    group, moved = group.copy(), 0
    was, r = {group.tobytes()}, np.arange(len(group))
    for k in range(rounds):
        names = np.unique(group)
        if len(names) < 2:
            break
        S, at = vote(d, group, names), np.searchsorted(names, group)
        close, e = fce.timing(pairs, group, names)
        no = fce.refused(close, e)
        if coburst > 0:
            G = (group[:, None] == names[None]).astype(np.float32)
            own_b, own_f = (np.diag(A)[:, None] for A in pairs[1:])
            no = no | fce.apart(pairs[1] @ G - own_b * G, pairs[2] @ G - own_f * G, own_b, own_f, fce.within(pairs[1], G), fce.within(pairs[2], G), coburst)
        own = S[r, at]
        S[no] = np.inf
        S[r, at] = np.inf
        to = S.argmin(1)
        kin = (e[r, at] >= KIN["need"]) & (poisson.cdf(close[r, at], np.maximum(e[r, at], 1e-9)) < KIN["p"])
        go = (S[r, to] < ratio * own) & (S[r, to] < most) & ~kin & (size < 0.5 * np.bincount(at, size)[at])
        if not go.any():
            break
        group[go] = names[to[go]]
        moved += int(go.sum())
        log(f"[divide] migration, round {k + 1}: {int(go.sum()):,} children ({size[go].sum():,} spikes) to the parent whose children they are linked to")
        if group.tobytes() in was:
            break
        was.add(group.tobytes())
    return group, moved


def carry_on(near, group, pairs, size, limit, least=100, log=lambda m: None):
    """The parents that are one cell put together: where they meet (the same minutes and the next), each one's children lie within `limit` bands of
    their nearest MEET children in the other, on average over their spikes, both ways round, with `least` spikes or more linked on either
    side.  The average over all children, which --join takes, does not show it: a cell that one parent leaves and another takes
    up shares an hour with it and has drifted elsewhere.  Only the children that link the two are asked for the timing (`pairs`: of the spikes in
    no known collision), since a parent may hold others too.  The closest first.  -> (groups, [(kept, joined, bands, close pairs, expected)])."""
    group, out = group.copy(), []
    d = linkage(near, None)
    while True:
        names = np.unique(group)
        V, best = vote(d, group, names, k=MEET), None
        for i in range(len(names)):
            for j in range(i):
                A, B = np.flatnonzero(group == names[i]), np.flatnonzero(group == names[j])
                va, vb = V[A, j], V[B, i]
                a, b = np.isfinite(va), np.isfinite(vb)
                if min(size[A[a]].sum(), size[B[b]].sum()) < least:
                    continue
                far = max(np.average(va[a], weights=size[A[a]]), np.average(vb[b], weights=size[B[b]]))
                if far > limit or (best is not None and far >= best[0]):
                    continue
                q = np.ix_(A[va < 2 * limit], B[vb < 2 * limit])
                close, burst, chance = (float(M[q].sum()) for M in pairs)
                e = float(fce.expected_close(burst, chance))
                if not fce.refused(np.array([close]), np.array([e]))[0]:
                    best = (far, i, j, close, e)
        if best is None:
            return group, out
        far, i, j, close, e = best
        i, j = (i, j) if size[group == names[i]].sum() >= size[group == names[j]].sum() else (j, i)
        group[group == names[j]] = names[i]
        out.append((int(names[i]), int(names[j]), float(far), int(close), e))
        log(f"[divide] {names[j]} carries on {names[i]}: {far:.2f} bands apart where they meet, {close:.0f} close pairs of {e:.1f} expected: one parent")


def in_step(spk, rows, waves, block=20000):
    """(n,) bool: the cleaned records that lie on their raw ones, and not better a sample or two to the side.  A realignment moves the raw windows and
    leaves an older .spkc behind."""
    out = np.zeros(len(rows), bool)
    L = spk.shape[1]
    for a in range(0, len(rows), block):
        X, Y = (np.asarray(v, np.float32) for v in (spk[rows[a:a + block]], waves[a:a + block]))
        e = [np.median(np.abs(X[:, 2 + s:L - 2 + s] - Y[:, 2:L - 2]).reshape(len(X), -1), 1) for s in (0, -2, -1, 1, 2)]
        out[a:a + block] = e[0] <= np.min(e[1:], 0)
    return out


class Cleaned:
    """The windows in noise SD; those of a known collision less the second spike, where the stage's .spkc has them."""

    def __init__(self, spk, sd, spkc=None):
        self.spk, self.sd, self.shape = spk, sd, spk.shape
        self.at, self.waves, self.stale = np.full(len(spk), -1, np.int64), None, 0
        if spkc is not None and spkc.get("ok") and spkc["nSpikes"] == len(spk) and spkc["waves"].shape[1:] == spk.shape[1:]:
            ok = in_step(spk, spkc["rows"], spkc["waves"])
            self.stale = int((~ok).sum())
            if ok.mean() >= 0.5:
                self.at[spkc["rows"][ok]] = np.flatnonzero(ok)
                self.waves = spkc["waves"]

    def off(self, rows):
        """(n,) bool: a second spike was taken off."""
        return self.at[rows] >= 0

    def partner(self, rows):
        return np.asarray(self.spk[rows], np.float32) / self.sd - self[rows]

    def __getitem__(self, rows):
        X = np.asarray(self.spk[rows], np.float32)
        if self.waves is not None:
            k = self.at[rows]
            q = np.flatnonzero(k >= 0)
            X[q] = self.waves[k[q]]
        return X / self.sd


def run(samples, clu, clc, spk, peak, *, sr=32552.0, clean=None, spkc=None, shift=None, length=70.0, stretch=90.0, dip=0.3, max_flips=0.45, min_unit=100,
        do_migrate=True, move_ratio=0.6, move_within=1.2, carry=0.65, join_at=0.0, grow=0.15, sizes=0.07, coburst=0.5, window_min=20.0, min_piece=25, seed=0, jobs=1,
        skip=(0, 1), only=None, log=None):
    """The sort with its parents divided and its children moved (module docstring).  clean (N,) bool: the spikes in no known collision.
    -> dict: clu, clc (N,), asked (a row per parent and round), moved (children), joined (parents), carried (carry_on's list)."""
    log = log or (lambda m: None)
    samples, clu, clc = np.asarray(samples, np.int64), np.asarray(clu, np.int64), np.asarray(clc, np.int64)
    N = len(clu)
    clean = np.ones(N, bool) if clean is None else np.asarray(clean, bool)
    inside = ~np.isin(clu, skip) & ~np.asarray(fch.is_reserved(clu), bool) & (clc > 0)
    sec = samples / sr
    minutes = (sec - (sec.min() if N else 0)) / 60.0
    sd = fco.noise_sd(spk, np.random.default_rng(seed))
    W = Cleaned(spk, sd, spkc)
    if W.stale:
        log(f"[divide] {W.stale:,} of {len(spkc['rows']):,} records of the .spkc do not lie on their raw spikes (realigned since?)"
            + ("; those spikes follow their child" if W.waves is not None else ": it is not used, the collided spikes follow their child"))
    judged = clean | W.off(np.arange(N))                                        # a collided spike less its partner may still move
    o = np.flatnonzero(inside)
    o = o[np.argsort(clu[o], kind="stable")]
    ids, at = np.unique(clu[o], return_index=True)
    rows = dict(zip(ids.tolist(), np.split(o, at[1:])))
    S = Shapes(W, peak)
    learnt = S.learn([r[clean[r]] for r in rows.values()], seed=seed)
    big = [c for c in ids.tolist() if clean[rows[c]].sum() >= 2 * min_unit and (only is None or c in only)]
    log(f"[divide] {len(ids)} parents, {len(big)} large enough to ask; the noise from {learnt:,} spikes; "
        f"{int((inside & ~clean).sum()):,} spikes in known collisions shape nothing, {int((inside & ~clean & (W.at >= 0)).sum()):,} of them are judged less the second spike")

    def one(c):
        return divide(S, rows[c], minutes, sec, clean, clc, length=length, stretch=stretch, dip=dip, max_flips=max_flips, min_unit=min_unit, seed=seed)
    with cores.one_blas_thread(), ThreadPoolExecutor(max(1, jobs)) as ex:
        got = dict(zip(big, ex.map(one, big)))
    new, kid, asked = clu.copy(), clc.copy(), []
    free_c, free_k = int(clu[inside].max(initial=1)) + 1, int(clc.max(initial=0)) + 1
    spikes = 0
    for c in big:
        unit, sure, rep = got[c]
        r = rows[c]
        names = [c]
        if unit.max(initial=0) > 0:
            kids, where, k, free_k = settle(clc[r], unit, sure, judged[r], minutes[r], free_k, stretch=window_min)
            names += list(range(free_c, free_c + int(unit.max())))
            free_c += int(unit.max())
            kid[r], new[r] = kids, np.asarray(names)[where]
            spikes += k
        asked += [dict(x, parent=c, units=names) for x in rep]
    parts = sum(len(set(x["units"])) - 1 for x in {x["parent"]: x for x in asked}.values())
    log(f"[divide] {len({x['parent'] for x in asked if x['ok']})} parents held more than one unit: {parts} new parents, {spikes:,} spikes changed child")
    out = dict(clu=new, clc=kid, asked=asked, moved=0, joined=0, carried=[], spikes=spikes, new=parts)
    if do_migrate:
        child, inv = np.unique(kid[inside], return_inverse=True)
        n = len(child)
        k = np.full(N, -1, np.int64)
        k[inside] = inv
        size = np.bincount(inv, minlength=n)
        home = np.zeros(n, np.int64)
        home[inv] = new[inside]
        drift = shift is not None
        q = np.flatnonzero(inside & clean)
        P = fce.Pieces(fce.Scaled(spk, sd), q, k[q], minutes, np.zeros(N) if shift is None else shift, peak, window=window_min,
                       min_n=min_piece, jobs=jobs, split=False, grow=grow)
        seen = np.zeros(n, bool)
        seen[P.child] = True
        at = np.flatnonzero(seen)
        num = np.full(n + 1, -1, np.int64)
        num[at] = np.arange(len(at))
        P.child = num[P.child]
        carry_to = fce._carrier(home, seen, size)                          # a child not compared goes where its parent's largest goes
        pairs = fce.pair_counts(samples, num[np.where(k < 0, -1, carry_to[k])], len(at), sr)
        near = fce.links(P, len(at), sizes=sizes, jobs=jobs)
        gap = fce.links(P, len(at), near=False, sizes=sizes, jobs=jobs) if drift else None
        d = linkage(near, gap)
        group, moved = migrate(d, home[at], pairs, size[at], ratio=move_ratio, most=move_within, coburst=coburst, log=log)
        if carry > 0:
            quiet = fce.pair_counts(samples, num[np.where((k < 0) | ~clean, -1, carry_to[k])], len(at), sr)
            group, out["carried"] = carry_on(near, group, quiet, size[at], carry, log=log)
            if out["carried"]:
                group, more = migrate(d, group, pairs, size[at], ratio=move_ratio, most=move_within, coburst=coburst, log=log)
                moved += more
        if join_at > 0:
            before = len(np.unique(group))
            group = fce.join(group, near, gap, pairs, join_at, coburst)
            out["joined"] = before - len(np.unique(group))
            log(f"[divide] {out['joined']} parents joined another")
            if out["joined"]:
                group, more = migrate(d, group, pairs, size[at], ratio=move_ratio, most=move_within, coburst=coburst, log=log)
                moved += more
        del near, gap, d
        G = home.copy()
        G[at] = group
        q = ~seen & (carry_to >= 0)
        G[q] = G[carry_to[q]]
        number = fce._numbers(G, home, size)
        out["clu"] = new.copy()
        out["clu"][inside] = number[inv]
        out["moved"] = moved
    return out


# ── files ────────────────────────────────────────────────────────────────────────────────────────────
def write_table(path, r):
    """A row per question asked."""
    with nio.atomic_write(path, "w") as fh:
        fh.write("# fiber-divide: a row per parent, or part of one, that was asked whether it holds two units.  dip = how far the count falls between the two "
                 "heaps of its spikes (0 = one heap, 1 = an empty gap); flips = how often two spikes of a burst lie on different sides, over what a coin "
                 "gives (one cell: about 1), from `pairs` such pairs; turns = the same for spikes 1-60 s apart (one cell drifting: low); divided 1 = parted there, into the two sizes; units = the parents it became, before the children moved; minutes = the stretch of the recording that told "
                 "the two apart, all = the whole\n")
        for a, b, far, close, e in r["carried"]:
            fh.write(f"# {b} carries on {a}: one parent; {far:.2f} bands apart where they meet, {close} close pairs of {e:.1f} expected\n")
        fh.write("parent\tspikes\tdip\tflips\tpairs\tturns\tdivided\tsizes\tunits\tminutes\n")
        for x in sorted(r["asked"], key=lambda x: (-x["ok"], -x["dip"])):
            f = f"{x['flips']:.2f}" if np.isfinite(x["flips"]) else "-"
            fh.write(f"{x['parent']}\t{x['n']}\t{x['dip']:.2f}\t{f}\t{x['pairs']}\t{x['turns']:.2f}\t{int(x['ok'])}\t{'+'.join(map(str, x['sizes'])) or '-'}\t"
                     f"{','.join(map(str, x['units']))}\t{'%.0f-%.0f' % x['minutes'] if x['minutes'] else 'all'}\n")
    return path


def build_parser(gcfg=None):
    ap = argparse.ArgumentParser(prog=PROG, description="Take the look-alike units inside each parent apart, by features made from that parent alone "
                                 "along the drift, then move the children to the parent whose children they are linked to.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", default="fc_cluster_cells", help="the sort: <base>.clu.<method>.<g>.<stage>, with its .clc")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_divided)")
    ap.add_argument("--drift", default="", help="fiber-morpho-drift's table, for the links between children: a file, or the tag of the sort it was "
                    "measured on; '' = by time alone")
    ap.add_argument("--drift-missing", default="skip", choices=("skip", "error"), help="no table: go by time alone, or stop")
    ap.add_argument("--spkc-from", default="", help="the stage whose .spkc holds the collided spikes less their second spike ('' = the input's)")
    ap.add_argument("--window-min", type=float, default=70.0, help="length of the moving window a unit's shape is made in, min")
    ap.add_argument("--stretch-min", type=float, default=90.0, dest="stretch_min", help="a parent that stays whole is asked again by overlapping "
                    "stretches of this many minutes, for units that share a part of the recording only (0 = not)")
    ap.add_argument("--dip", type=float, default=0.3, help="two units: the count falls by this share of the smaller heap between the two, or more")
    ap.add_argument("--flips", type=float, default=0.45, help="two units: successive spikes of a burst lie on different sides at most this often, "
                    "over what a coin gives")
    ap.add_argument("--min-unit", type=int, default=100, help="smallest unit parted from a parent, clean spikes")
    ap.add_argument("--migrate", type=int, default=1, help="1 = the children then move to the parent whose children they are linked to; 0 = not")
    ap.add_argument("--move-ratio", type=float, default=0.6, help="a child moves when the other parent's nearest children lie at this share of the "
                    "distance to its own parent's, or less ...")
    ap.add_argument("--move-within", type=float, default=1.2, help="... and within this many bands")
    ap.add_argument("--carry-on", type=float, default=0.65, dest="carry_on", help="parents whose children lie within this many bands of the other's "
                    "nearest where the two meet, and that keep one refractory period, are one cell: put together (0 = not)")
    ap.add_argument("--join", type=float, default=0.0, help="above 0: parents are joined up to this many bands apart after that")
    ap.add_argument("--grow", type=float, default=0.15, help="the band grows with the amplitude, by this share of it (fiber_bands)")
    ap.add_argument("--sizes", type=float, default=0.07, help="channels that do not keep their proportions within this share count as distance "
                    "too (fiber_bands.size_gap; 0 = the band alone)")
    ap.add_argument("--coburst", type=float, default=0.5, help="children that burst alone but surely not with a parent, under this share of what one "
                    "cell gives, never go to it (0 = not asked)")
    ap.add_argument("--jobs", type=int, default=0, help="threads (0 = every CPU)")
    ap.add_argument("--seed", type=int, default=0)
    gcfg = cfgmod.load_global_config() if gcfg is None else gcfg
    for name, (dest, typ) in _KNOBS.items():
        act = next(x for x in ap._actions if x.dest == dest)
        act.default = cfgmod.knob_value(name, typ, act.default, gcfg)
        act.help = f"{act.help} [{name}; default {act.default!r}]"
    return ap


def main(argv=None):
    ap = build_parser()
    try:
        from . import stages as _stages, session_yaml as sy
    except ImportError:                                   # pragma: no cover
        import stages as _stages
        import session_yaml as sy
    _stages.add_io_aliases(ap, PROG)
    a = ap.parse_args(argv)
    log = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    bad = [m for ok, m in ((a.window_min > 0 and a.min_unit >= FEW, f"--window-min above 0, --min-unit >= {FEW}"),
                           (0 < a.dip <= 1 and 0 < a.flips <= 1, "--dip and --flips above 0, at most 1"),
                           (0 < a.move_ratio <= 1 and a.move_within > 0 and a.join >= 0, "--move-ratio above 0, at most 1, --move-within above 0, --join 0 or more"),
                           (a.grow >= 0 and a.sizes >= 0 and 0 <= a.coburst < 1, "--grow and --sizes 0 or more, --coburst from 0 to under 1"),
                           (a.drift_missing in ("skip", "error"), "--drift-missing skip or error"),
                           (a.stretch_min == 0 or a.stretch_min >= 40, "--stretch-min 0, or 40 or more"), (a.carry_on >= 0, "--carry-on 0 or more"),
                           (a.migrate in (0, 1), "--migrate 0 or 1")) if not ok]
    if bad:
        raise SystemExit(f"{PROG}: " + "; ".join(bad))
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or f"{tag}_divided"
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    p = {k: nio.session_path(a.base, k, a.elec, variant=m, tag=tag) for k in ("clu", "clc", "clp")}
    for k, why in (("clu", ""), ("clc", ": without children there is nothing to move"), ("clp", "")):
        if not os.path.exists(p[k]):
            raise SystemExit(f"{PROG}: no {p[k]}{why}")
    clu, clc = (np.asarray(nio.read_clu_file(p[k])[1], np.int64) for k in ("clu", "clc"))
    info = sy.resolve_session_params(a.base, a.elec, verbose=False)
    base, sr, nsamp, nchan, peak = info["base"], float(info["sr"]), int(info["nsamp"]), int(info["nchan"]), int(info["peak"])
    rr = nio.resolve_any(base, "res", a.elec, preferred=m)
    if rr is None or not getattr(rr, "found", False):
        raise SystemExit(f"{PROG}: no .res for group {a.elec}")
    res = np.fromfile(rr.path, np.int64)
    rs = nio.resolve_input(base, "spk", a.elec, nio.prefer_standard())
    if not rs.found:
        raise SystemExit(f"{PROG}: no raw .spk for group {a.elec}")
    spk = nio.open_spk_file(rs.path, nsamp, nchan)
    res, spk = srw.times(res, rr.path, base, a.elec, tag), srw.waves(spk, rs.path, tag)    # a stage with added rows
    if not len(spk) == len(clu) == len(clc) == len(res):
        raise SystemExit(f"{PROG}: .res {len(res):,}, .clu {len(clu):,}, .clc {len(clc):,}, .spk {len(spk):,} rows: not one sort")
    shift = None
    if a.drift:
        dp = a.drift if (os.sep in a.drift or a.drift.endswith(".tsv")) else \
            nio.session_path(a.base, "morpho-drift", a.elec, variant=m, tag=a.drift) + ".tsv"
        if os.path.exists(dp):
            try:
                shift = mdr.shift_at(mdr.read_table(dp), res / sr)
            except (ValueError, mdr.DriftError) as e:
                raise SystemExit(f"{PROG}: {dp}: {e}") from None
            log(f"[divide] drift {os.path.basename(dp)}: {shift.min():+.1f}..{shift.max():+.1f} um")
        elif a.drift_missing == "error":
            raise SystemExit(f"{PROG}: no drift table {dp} (fiber-morpho-drift writes it; --drift-missing skip goes by time alone)")
    taken, pairs, single = fco.known_cells(a.base, a.elec, tag, len(clu))
    sp = nio.session_path(a.base, "spkc", a.elec, variant="standard", tag=a.spkc_from or tag)
    spkc = nio.read_spkc_file(sp) if os.path.exists(sp) else None
    if a.spkc_from and a.spkc_from != tag and not (spkc is not None and spkc["ok"] and spkc["nSpikes"] == len(clu)):
        own_sp = nio.session_path(a.base, "spkc", a.elec, variant="standard", tag=tag)     # a sort of other rows (a second pass
        if os.path.exists(own_sp):                                                          #   after rows were added): its own
            log(f"[divide] {os.path.basename(sp)} is not of these {len(clu):,} rows: reading {os.path.basename(own_sp)}")
            sp, spkc = own_sp, nio.read_spkc_file(own_sp)
    if spkc is not None and not (spkc["ok"] and spkc["nSpikes"] == len(clu) and spkc["waves"].shape[1:] == (nsamp, nchan)):
        log(f"[divide] {os.path.basename(sp)} is not this sort's: the collided spikes follow their child")
        spkc = None
    elif spkc is None and taken.any():
        log(f"[divide] no {os.path.basename(sp)}: the collided spikes follow their child")
    r = run(res, clu, clc, spk, peak, sr=sr, clean=~taken, spkc=spkc, shift=shift, length=a.window_min, stretch=a.stretch_min, dip=a.dip, max_flips=a.flips,
            min_unit=a.min_unit, do_migrate=bool(a.migrate), move_ratio=a.move_ratio, move_within=a.move_within, carry=a.carry_on, join_at=a.join, grow=a.grow,
            sizes=a.sizes, coburst=a.coburst, seed=a.seed, jobs=cores.workers(a.jobs), log=log)
    new, kid = r["clu"], r["clc"]
    clp = np.zeros(int(kid.max(initial=0)), np.int64)
    ids, at = np.unique(kid[kid > 0], return_index=True)
    clp[ids - 1] = new[kid > 0][at]
    path = nio.write_clu(a.base, a.elec, new, variant=m, tag=out)
    srw.carry(base, a.elec, tag, out)                             # the added rows of the input stage are this stage's
    nio.write_clu_file(nio.session_path(a.base, "clc", a.elec, variant=m, tag=out), kid)
    nio.write_clu_file(nio.session_path(a.base, "clp", a.elec, variant=m, tag=out), clp)
    if pairs or len(single[0]) or os.path.exists(nio.session_path(a.base, "eap", a.elec, variant="", tag=out)):
        own, manifest = fce.renamed(clu, new, res / sr, pairs, single)
        fdc.write_eap_membership(a.base, a.elec, parent_tag=out, n_spikes=len(clu), manifest=manifest, own=own, fresh=True)
    rep = write_table(nio.session_path(a.base, "divide", a.elec, variant=m, tag=out) + ".tsv", r)
    log(f"[divide] {r['new']} new parents, {r['spikes']:,} spikes and {r['moved']:,} children moved, {len(r['carried'])} parents joined to the one they carry on -> {path}, {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
