#!/usr/bin/env python3
"""fiber-cells -- build the cells from the children: the pure ones first, across parents, then the rest.

    fiber-cells <session> <group> --clu-stage <tag> [--clu-method stderiv] [--drift <tag>] [--out-tag <tag>_cells]

The children of a sort (.clc) are clean; which parent they are under is the weak part.  This stage takes the parents apart where
their children disagree and puts whole children together.  No child is cut and no spike leaves its child.

A child is compared as PIECES: its median and band (fiber_bands) in each stretch of --window-min minutes, from the spikes in no
known collision (the stage's .eap), --min-piece of them or more.

  1. THE CORES.  A child is a core when it holds one shape: cut in two along what its spikes differ in most, its halves lie no
     further apart than those of one cell do (fiber_bands.split_of, --core-split x split_limit), most of it is no collision, and it
     does not fire inside its own refractory period.
  2. INSIDE EACH CLUSTER (--agree).  Its cores are put together by average linkage, the closest two first, by the band distance of
     their pieces of the same stretch and the next.  Cores that stay apart there are another cell the cluster had swallowed.  A
     part that nothing compares with the rest (it fired at other hours) stays: the run had its reasons.
  3. THE REST (--place, --place-ratio).  What each cell looks like at a child's own drift position and time is predicted from the
     cell's pieces near there, and the child goes to the cell that fits when it fits clearly better than the next.
  4. ACROSS (--join).  Cells, and the children still left, are joined the same way, whatever cluster they come from.  Pieces that no
     stretch holds together (a cell silent for an hour) are compared where the shank stood at the same place, at 1/GAP of the limit.
     In 2 and 4 two groups that fire too close to each other never join (MAYBE_REFUSED); two that fire in each other's bursts, yet
     never inside the refractory period, join more easily (BURSTS): a burst's later spikes are smaller and out of the band.
  5. THE REVIEW (--review 1).  Every child against every cell, as in 3, itself left out; one that fits another cell clearly better
     goes there, unless its spikes keep the refractory period of the cell it is in.
  6. SMALL ONES.  Children with too few clean spikes to compare go where the largest compared child of their old cluster goes, and their
     spikes count in every check of the timing from the start.  Clusters under --min-cell
     spikes go to the cell nearest to them; what is near none is gathered in one cluster (--gather 1), its children as they were.

A cell keeps the number of the cluster most of its spikes come from.  What is left mixed is for fiber-sift, spike by spike.

THE DRIFT is fiber-morpho-drift's table (--drift <tag of the sort it was measured on>).  A child hidden from its cell goes back
to it more often when the cell's pieces from the same place of the shank are asked, not those nearest in time (g6 0312 -e, wrong
cell: 4.4 % against 6.6 %, and 10.8 % with all pieces).  Without a table only the time counts.

Writes the stage <out>: .clu/.clc/.clp (the .clc as it was); the input stage's .eap with the cells' numbers when it has one (its
.spkc with --spkc 1); and <base>.cells.<method>.<g>.<out>.tsv, a row per child: where it was, where it is, how it fits, its split
and what to look at.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import poisson

try:
    from . import config as cfgmod, cores, fiber_bands as fbn, fiber_chunks as fch, fiber_collide as fco
    from . import fiber_decollide as fdc, morpho_drift as mdr, neuro_io as nio
except ImportError:                                       # pragma: no cover - script use
    import config as cfgmod
    import cores
    import fiber_bands as fbn
    import fiber_chunks as fch
    import fiber_collide as fco
    import fiber_decollide as fdc
    import morpho_drift as mdr
    import neuro_io as nio

try:
    from . import stage_rows as srw
except ImportError:                                       # pragma: no cover - script use
    import stage_rows as srw

PROG = "fiber-cells"
_KNOBS = {
    "FK_CELLS_DRIFT": ("drift", str), "FK_CELLS_DRIFT_MISSING": ("drift_missing", str), "FK_CELLS_WINDOW_MIN": ("window_min", float),
    "FK_CELLS_MIN_PIECE": ("min_piece", int), "FK_CELLS_CORE_SPLIT": ("core_split", float), "FK_CELLS_AGREE": ("agree", float),
    "FK_CELLS_PLACE": ("place", float), "FK_CELLS_PLACE_RATIO": ("place_ratio", float), "FK_CELLS_JOIN": ("join", float), "FK_CELLS_GROW": ("grow", float),
    "FK_CELLS_SIZES": ("sizes", float), "FK_CELLS_COBURST": ("coburst", float),
    "FK_CELLS_REVIEW": ("review", int), "FK_CELLS_MIN_CELL": ("min_cell", int), "FK_CELLS_GATHER": ("gather", int),
    "FK_CELLS_DRIFT_UM": ("drift_um", float), "FK_CELLS_SPKC": ("spkc", int), "FK_CELLS_JOBS": ("jobs", int),
}
CLOSE, BURST, FAR = (0.8, 2.5), (3.0, 15.0), (50.0, 150.0)       # ms: refractory (past the detector's own dead time), in a burst, by chance
MAYBE_REFUSED = dict(need=5.0, share=0.2)    # refused: this many close pairs expected, and more than this share of them there
BURSTS = dict(share=0.2, p=0.01, free=3.0, ease=0.6)  # eased: so few that the true share is surely (p) under this, the size-free distance under free
ALONE = dict(ratio=1.8, pairs=20, need=5.0)   # apart(): each bursts this many times over chance, both counted on this many pairs; pairs the limit must stand for
KIN = dict(need=10.0, p=1e-3)                 # a child that keeps its cell's refractory period this surely stays in the review
UNLIKE = 4.0                                  # fiber_bands.size_gap() from which a child is not that cell's
GAP = 1.4                                     # a gap in time: the distance at the same place of the shank counts this much more
NEXT = 0.5                                    # weight of a pair of pieces of neighbouring stretches
REVIEW = dict(ratio=0.7, most=2.0)            # moved: under this share of its own cell's distance, and under this many bands
TIME_MIN = 200.0                              # the prediction: how fast pieces lose weight with time
RIDGE = 0.3
LOW = 0.15                                    # least weight of pieces near a child for a cell to be asked


# ── pieces ───────────────────────────────────────────────────────────────────────────────────────────
class Scaled:
    """The windows in noise SD."""

    def __init__(self, spk, sd):
        self.spk, self.sd, self.shape = spk, sd, spk.shape

    def __getitem__(self, rows):
        return np.asarray(self.spk[rows], np.float32) / self.sd


class Pieces:
    """The children's shapes by stretch: child (index), stretch, t (min), s (drift, um), n (clean spikes), the split relative
    to its limit, and as arrays the medians M (p, L, C), at every shift H (p, K, L, C), the bands' squares V (p, C) and,
    with `grow`, the widths' Vw (fiber_bands)."""

    def __init__(self, W, rows, kid, minutes, shift, peak, *, window=20.0, min_n=25, jobs=1, split=True, grow=0.0):
        """rows: the clean spikes; kid (len(rows),) their child's index."""
        o = np.lexsort((minutes[rows], kid))
        rows, kid = rows[o], kid[o]
        w = (minutes[rows] // window).astype(np.int64)
        cut = np.flatnonzero(np.r_[True, (np.diff(kid) != 0) | (np.diff(w) != 0), True]) if len(rows) else np.zeros(0, int)
        ab = [(a, b) for a, b in zip(cut[:-1], cut[1:]) if b - a >= min_n]

        def one(x):
            r = np.sort(rows[x[0]:x[1]])
            return fbn.shape_of(W, r, peak, min_n=min_n, grow=grow), (fbn.split_of(W, r, peak) / fbn.split_limit(len(r)) if split else 0.0)
        with cores.one_blas_thread(), ThreadPoolExecutor(max(1, jobs)) as ex:
            got = list(ex.map(one, ab))
        self.child = np.array([kid[a] for a, _ in ab], np.int64)
        self.w = np.array([w[a] for a, _ in ab], np.int64)
        self.t = np.array([minutes[rows[a:b]].mean() for a, b in ab])
        self.s = np.array([shift[rows[a:b]].mean() for a, b in ab])
        self.n = np.array([b - a for a, b in ab], float)
        self.split = np.array([x[1] for x in got])
        if got:
            S = [x[0] for x in got]
            self.M, self.H = np.stack([x["m"] for x in S]).astype(np.float32), np.stack([x["sh"] for x in S]).astype(np.float32)
            self.V, self.used = np.stack([x["s2"] for x in S]), np.array([x["n"] for x in S], float)
            self.Vw = np.stack([x["w2"] for x in S])                                 # ... with what grows with the size
            self.e = (self.H.astype(float) ** 2).sum((2, 3))
            self._shifts()

    def _shifts(self, batch=64):
        """The shift at which piece j fits piece i best, at its own size (at[i, j]) and with the size free (at_free[i, j])."""
        p, K = self.e.shape
        flat, e = self.H.reshape(p * K, -1), self.e.astype(np.float32)
        low = np.maximum(e, 1e-9)
        self.at, self.at_free = np.zeros((p, p), np.uint8), np.zeros((p, p), np.uint8)
        for a in range(0, p, batch):
            c = (flat @ self.M[a:a + batch].reshape(-1, flat.shape[1]).T).reshape(p, K, -1)
            self.at[a:a + batch] = (e[:, :, None] - 2 * c).argmin(1).T
            g = np.clip(c / low[:, :, None], 0.4, 2.5)
            self.at_free[a:a + batch] = (g * (g * e[:, :, None] - 2 * c)).argmin(1).T

    def __len__(self):
        return len(self.child)


def links(P, n, *, near=True, um=3.0, least=0.1, sizes=0.0, jobs=1):
    """Between all children: (distance, distance with the size free, weight), the first two summed with the weights.
    near: pieces of the same stretch (weight 1) and the next (NEXT).  Else by the drift position alone, whatever the time.
    sizes: above 0, channels that do not keep their proportions within it count as distance too (fiber_bands.size_gap)."""
    D, F, C = (np.zeros((n, n), np.float32) for _ in range(3))

    def one(i):
        js = np.arange(i + 1, len(P))
        if near:
            w = np.where(P.w[js] == P.w[i], 1.0, np.where(np.abs(P.w[js] - P.w[i]) == 1, NEXT, 0.0))
        else:
            w = np.exp(-0.5 * ((P.s[js] - P.s[i]) / um) ** 2)
            w[w < least] = 0.0
        k = (w > 0) & (P.child[js] != P.child[i])
        js, w = js[k], w[k]
        if not len(js):
            return None
        a, m = P.H[js, P.at_free[i, js]].reshape(len(js), -1), P.M[i].ravel()     # at the shift that fits best, the size free
        g = np.clip(a @ m / np.maximum((a * a).sum(1), 1e-9), 0.4, 2.5)[:, None]
        wide = (P.Vw[js] + P.Vw[i]) / 2, (P.V[js] + P.V[i]) / 2                      # at the real size; the size free
        noise = 1.57 * (P.V[i] / P.used[i] + P.V[js] / P.used[js][:, None])          # of two medians
        d = [np.minimum(np.sqrt((np.maximum(((m - x) ** 2).reshape((-1,) + P.M.shape[1:]).mean(1) - noise, 0) / v).max(1)), fbn.FAR)
             for x, v in zip((a, g * a), wide)]
        if sizes > 0:
            d[0] = np.maximum(d[0], np.minimum(fbn.size_gap(P.M[i], a.reshape((-1,) + P.M.shape[1:]), noise, sizes) / fbn.GAP_BAND, fbn.FAR))
        return P.child[js], w * np.sqrt(P.used[i] * P.used[js]), d
    with cores.one_blas_thread(), ThreadPoolExecutor(max(1, jobs)) as ex:
        for i, x in enumerate(ex.map(one, range(len(P)))):
            if x is not None:
                for A, v in ((D, x[2][0]), (F, x[2][1]), (C, 1.0)):
                    np.add.at(A, (P.child[i], x[0]), x[1] * v)
    for A in (D, F, C):
        A += A.T.copy()
    return D, F, C


def pair_counts(samples, kid, n, sr):
    """(close, burst, far): the pairs of spikes of children i and j that far apart, both ways summed (n, n); the diagonal holds a
    child's own.  kid -1: a spike of no child."""
    o = np.argsort(samples, kind="stable")
    s, c = np.asarray(samples, np.int64)[o], np.asarray(kid, np.int64)[o]
    s, c = s[c >= 0], c[c >= 0]
    ms = sr / 1000.0
    out = [np.zeros(n * n, np.int32) for _ in range(3)]
    at, k = np.arange(len(s)), 1
    while True:
        at = at[at + k < len(s)]
        at = at[s[at + k] - s[at] <= FAR[1] * ms]
        if not len(at):
            break
        d = s[at + k] - s[at]
        code = c[at] * n + c[at + k]
        for A, (lo, hi) in zip(out, (CLOSE, BURST, FAR)):
            q = code[(d >= lo * ms) & (d <= hi * ms)]
            if len(q) * 20 > len(A):
                A += np.bincount(q, minlength=len(A)).astype(np.int32)
            else:
                np.add.at(A, q, 1)
        k += 1
    out = [A.reshape(n, n).astype(np.float32) for A in out]
    for A in out:
        d = np.diag(A).copy()
        A += A.T.copy()
        np.fill_diagonal(A, d)
    return out


def expected_close(burst, far):
    """Close pairs two different cells would have, fired as those two are: from the pairs in a burst's reach and from those by
    chance, whichever says more."""
    width = CLOSE[1] - CLOSE[0]
    return np.maximum(burst / (BURST[1] - BURST[0]), far / (FAR[1] - FAR[0])) * width


def one_train(close, e):
    """True where two surely keep one refractory period: so few close pairs that a share of BURSTS' would hardly give them (0 of
    24 expected, 1 of 34, 3 of 51)."""
    return poisson.cdf(close, BURSTS["share"] * np.maximum(e, 0)) < BURSTS["p"]


def apart(burst_ab, far_ab, burst_a, far_a, burst_b, far_b, share):
    """True where two groups burst alone but surely not with each other: fewer pairs 3-15 ms apart than `share` of what one cell gives, by how
    much each of the two bursts alone.  Groups that do not burst, or meet too seldom, cannot tell (False)."""
    k = (BURST[1] - BURST[0]) / (FAR[1] - FAR[0])
    ra, rb = burst_a / np.maximum(k * far_a, 1e-9), burst_b / np.maximum(k * far_b, 1e-9)
    e = np.asarray(share * np.sqrt(np.maximum(ra, 0) * np.maximum(rb, 0)) * k * far_ab)
    ok = np.asarray((np.minimum(ra, rb) > ALONE["ratio"]) & (np.minimum(burst_a, burst_b) >= ALONE["pairs"])
                    & (np.minimum(far_a, far_b) >= ALONE["pairs"]) & (e >= ALONE["need"]))
    return ok & (poisson.cdf(burst_ab, np.maximum(e, 1e-9)) < 0.01)


def within(A, G):
    """(m,) the pairs inside each group, once each; A = one of pair_counts()'s, G (n, m) float: the children in each group."""
    d = np.diag(A) @ G
    return (np.einsum("ij,ij->j", G, A @ G) - d) / 2 + d


# ── joining ──────────────────────────────────────────────────────────────────────────────────────────
def join(group, near, gap, pairs, limit, coburst=0.0):
    """Average linkage from the groups `group` (n,) (-1 = not in it): the closest two first, up to `limit` bands.
    near, gap = links(); gap None: groups that no stretch holds together never join.  coburst: above 0, groups that burst alone but not with
    each other never join (apart).  -> the new groups, each named as its first."""
    use = np.flatnonzero(group >= 0)
    ids, at = np.unique(group[use], return_inverse=True)
    m = len(ids)
    if m < 2:
        return group.copy()
    G = np.zeros((len(use), m), np.float32)
    G[np.arange(len(use)), at] = 1

    def fold(A):
        return G.T @ (A[np.ix_(use, use)] @ G)
    D, F, C = (fold(A) for A in near)
    if gap is not None:
        d, f, c = (fold(A) for A in gap)
        no = C <= 0
        D, F, C = np.where(no, d * GAP, D), np.where(no, f * GAP, F), np.where(no, c, C)
    close, burst, far = (fold(A) for A in pairs)
    own_b, own_f = (within(A[np.ix_(use, use)], G) for A in pairs[1:])
    for A in (D, F, C, close, burst, far):
        np.fill_diagonal(A, 0)

    def cost(i):
        ok = C[i] > 0
        d = np.where(ok, D[i] / np.maximum(C[i], 1e-9), np.inf)
        f = np.where(ok, F[i] / np.maximum(C[i], 1e-9), np.inf)
        e = expected_close(burst[i], far[i])
        eased = one_train(close[i], e) & (f < BURSTS["free"])
        d = np.where(eased, d * BURSTS["ease"], d)
        no = refused(close[i], e)
        if coburst > 0:
            no = no | apart(burst[i], far[i], own_b[i], own_f[i], own_b, own_f, coburst)
        return np.where(no, np.inf, d)
    K = np.stack([cost(i) for i in range(m)])
    np.fill_diagonal(K, np.inf)
    lab = np.arange(m)
    best, arg = K.min(1), K.argmin(1)
    while True:
        i = int(best.argmin())
        if not best[i] < limit:
            break
        i, j = sorted((i, int(arg[i])))
        own_b[i] += own_b[j] + burst[i, j]
        own_f[i] += own_f[j] + far[i, j]
        for A in (D, F, C, close, burst, far):
            A[i] += A[j]
            A[:, i] += A[:, j]
            A[j], A[:, j] = 0, 0
            A[i, i] = 0
        lab[lab == j] = i
        K[j], K[:, j] = np.inf, np.inf
        r = cost(i)
        r[i] = np.inf
        K[i], K[:, i] = r, r
        redo = np.flatnonzero((arg == i) | (arg == j))
        better = r < best
        best[better], arg[better] = r[better], i
        for q in np.union1d(redo, [i, j]):
            best[q], arg[q] = K[q].min(), K[q].argmin()
    out = group.copy()
    out[use] = ids[lab][at]
    return out


def refused(close, e):
    """True where two fire too close to each other to be one cell."""
    out = np.asarray((e >= MAYBE_REFUSED["need"]) & (close > MAYBE_REFUSED["share"] * e))
    if out.any():
        out[out] = poisson.sf(close[out] - 1, 0.1 * e[out]) < 1e-2
    return out


# ── a child and the cells ────────────────────────────────────────────────────────────────────────────
def fits(P, n, group, cells, *, um=4.0, drift=True, who=None, sizes=0.0, jobs=1):
    """(n, len(cells)) band distance, inf where a cell has nothing near: each child against what each cell looks like at the child's own drift position
    and time -- a weighted straight line through the cell's pieces near there, the child's own left out.  who (n,) bool: the
    children asked.  sizes: above 0, a cell not the child's own whose channels do not keep the child's proportions (fiber_bands.size_gap over
    UNLIKE) is inf too."""
    cells = np.asarray(cells)
    home = np.searchsorted(cells, group)
    home = np.where(np.isin(group, cells), np.minimum(home, len(cells) - 1), -1)[P.child]
    num, den, wt, off = (np.zeros((n, len(cells))) for _ in range(4))
    base = np.sqrt(np.minimum(P.n, 300)) / np.sqrt(300)
    asked = np.arange(len(P)) if who is None else np.flatnonzero(who[P.child])

    order = np.argsort(home, kind="stable")
    order = order[home[order] >= 0]
    Ps, Pt, Pc, Ph, Pb = P.s[order], P.t[order], P.child[order], home[order], base[order]
    L, C = P.M.shape[1:]

    def one(i):
        x = Ps - P.s[i]
        w = Pb * np.exp(-np.abs(Pt - P.t[i]) / TIME_MIN) * (np.exp(-0.5 * (x / um) ** 2) if drift else 1.0)
        q = np.flatnonzero((w > 1e-3) & (Pc != P.child[i]))
        if not len(q):
            return None
        js, w, x, h = order[q], w[q], x[q], Ph[q]
        a = np.flatnonzero(np.r_[True, np.diff(h) != 0])                            # where each cell's pieces begin
        k = np.repeat(np.arange(len(a)), np.diff(np.r_[a, len(h)]))
        add = lambda v: np.add.reduceat(v, a)                                       # noqa: E731
        total = add(w)
        W = w / total[k]
        if drift:                                                                   # tilted to the child's drift position
            mx = add(W * x)
            tilt = 1 - (mx / (add(W * (x - mx[k]) ** 2) + RIDGE * um ** 2))[k] * (x - mx[k])
            W1 = np.where((add(np.ones(len(x))) >= 3)[k], W * tilt, W)
        else:
            W1 = W
        m = add(W1[:, None] * P.H[js, P.at[i, js]].reshape(len(js), -1)).reshape(-1, L, C)
        v = add(W[:, None] * P.V[js])
        noise = 1.57 * (P.V[i] / P.used[i] + add(W1 ** 2 / P.used[js])[:, None] * v)
        gap = fbn.size_gap(P.M[i], m, noise, sizes) if sizes > 0 else np.zeros(len(a))
        d = ((P.M[i] - m) ** 2).mean(1) - noise
        d = np.sqrt((np.maximum(d, 0) / ((P.Vw[i] + add(W[:, None] * P.Vw[js])) / 2)).max(1))
        ok = total >= 0.05
        return h[a][ok], d[ok], total[ok], gap[ok]
    with cores.one_blas_thread(), ThreadPoolExecutor(max(1, jobs)) as ex:
        for i, x in zip(asked, ex.map(one, asked)):
            if x is not None:
                k = np.sqrt(P.n[i]) * np.minimum(x[2], 1.0)
                for A, v in ((num, k * x[1]), (den, k), (wt, x[2]), (off, k * x[3])):
                    A[P.child[i], x[0]] += v
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (den > 0) & (wt >= LOW)
        d = np.where(ok, num / den, np.inf)
        if sizes > 0:                                                    # a veto on another cell, never a reason to leave its own
            own = np.asarray(group)[:, None] == cells[None]
            d[ok & (off > UNLIKE * den) & ~own] = np.inf
        return d


def timing(pairs, group, cells):
    """(close, expected) (n, len(cells)): each child's close pairs with each cell, its own spikes left out."""
    G = np.asarray(group)[:, None] == np.asarray(cells)[None]
    G = G.astype(np.float32)
    close, burst, far = (A @ G - np.diag(A)[:, None] * G for A in pairs)
    return close, expected_close(burst, far)


def cells(samples, clu, clc, spk, peak, *, sr=32552.0, clean=None, shift=None, window_min=20.0, min_piece=25, core_split=1.0,
          agree=1.8, place=1.3, place_ratio=0.75, join_at=2.0, grow=0.0, sizes=0.0, coburst=0.0, review=True, min_cell=100, gather=True, drift_um=4.0, seed=0, jobs=1,
          skip=(0, 1), log=None):
    """The cells of the children (module docstring).  clean (N,) bool: the spikes in no known collision; shift (N,) um, or None.
    -> dict: clu (N,) the new clusters, and per child (index in `child`) the arrays the table is written from."""
    log = log or (lambda m: None)
    samples, clu, clc = np.asarray(samples, np.int64), np.asarray(clu, np.int64), np.asarray(clc, np.int64)
    N = len(clu)
    clean = np.ones(N, bool) if clean is None else np.asarray(clean, bool)
    inside = ~np.isin(clu, skip) & ~np.asarray(fch.is_reserved(clu), bool) & (clc > 0)
    minutes = samples / sr / 60.0
    minutes = minutes - (minutes.min() if N else 0)
    drift = shift is not None
    shift = np.zeros(N) if shift is None else np.asarray(shift, float)
    W = Scaled(spk, fco.noise_sd(spk, np.random.default_rng(seed)))
    child, inv = np.unique(clc[inside], return_inverse=True)
    n = len(child)
    kid = np.full(N, -1, np.int64)
    kid[inside] = inv
    size = np.bincount(inv, minlength=n)
    old = np.zeros(n, np.int64)
    old[inv] = clu[inside]
    q = np.flatnonzero(inside & clean)
    free = np.bincount(kid[q], minlength=n)
    P = Pieces(W, q, kid[q], minutes, shift, peak, window=window_min, min_n=min_piece, jobs=jobs, grow=grow)
    seen = np.zeros(n, bool)
    seen[P.child] = True
    log(f"[cells] {n:,} children, {int(seen.sum()):,} with {min_piece} clean spikes in a stretch of {window_min:g} min "
        f"({size[seen].sum():,} of {size.sum():,} spikes), {len(P):,} pieces" + ("" if drift else "; no drift table: by time alone"))
    # from here on the children compared, by their number among them (nk of them): i -> at[i]
    at = np.flatnonzero(seen)
    nk = len(at)
    num = np.full(n + 1, -1, np.int64)                                  # the last one: a spike of no child
    num[at] = np.arange(nk)
    P.child = num[P.child]
    sz = size[at]
    split = np.bincount(P.child, P.split * P.n, nk) / np.maximum(np.bincount(P.child, P.n, nk), 1)
    core, group, names = np.zeros(nk, bool), np.arange(nk), np.zeros(0, np.int64)
    dist, more = np.full((nk, 0), np.inf), {}
    with_it = _carrier(old, seen, size)
    if nk > 1:
        pairs = pair_counts(samples, num[kid], nk, sr)
        own, own_e = np.diag(pairs[0]).copy(), expected_close(np.diag(pairs[1]), np.diag(pairs[2]))
        # A child that is not compared goes where its old cluster's largest compared one goes, and its spikes count there from the start:
        # else a cluster joins on the timing of the few children that could be compared.
        pairs = pair_counts(samples, num[np.where(kid < 0, -1, with_it[kid])], nk, sr)
        core = (split <= core_split) & (free[at] > 0.4 * sz) & ~((own_e >= 3) & (own > MAYBE_REFUSED["share"] * own_e))
        near = links(P, nk, sizes=sizes, jobs=jobs)
        gap = links(P, nk, near=False, sizes=sizes, jobs=jobs) if drift else None
        home = old[at]
        group = _inside(np.where(core, group, -1), home, sz, near, gap, pairs, agree, coburst)
        names = _big(group, sz, min_cell)
        freed = sum(max(0, len(_big(np.where(home == c, group, -1), sz, min_cell)) - 1) for c in np.unique(home[core]))
        log(f"[cells] {int(core.sum()):,} cores ({sz[core].sum():,} spikes) make {len(names)} groups of {min_cell} spikes or more inside "
            f"their clusters, {freed} of them beside a larger one that they do not agree with")
        if len(names):                                                  # the rest, to the cells
            rest = ~np.isin(group, names)
            dist = fits(P, nk, group, names, um=drift_um, drift=drift, who=rest, sizes=sizes, jobs=jobs)
            d = np.where(refused(*timing(pairs, group, names)), np.inf, dist)
            k = d.argmin(1)
            b = d[np.arange(nk), k]
            nxt = np.partition(np.c_[d, np.full(nk, np.inf)], 1, 1)[:, 1]
            go = rest & (b < place) & (b < place_ratio * nxt)
            group[go] = names[k[go]]
            log(f"[cells] {int(go.sum()):,} of {int(rest.sum()):,} other children go to a cell ({sz[go].sum():,} spikes)")
        group = np.where(group < 0, np.arange(nk), group)
        group = join(group, near, gap, pairs, join_at, coburst)
        del near, gap
        names = _big(group, sz, min_cell)
        log(f"[cells] joined across the clusters: {len(names)} cells of {min_cell} spikes or more")
        dist = fits(P, nk, group, names, um=drift_um, drift=drift, sizes=sizes, jobs=jobs)
        if review and len(names) > 1:
            go, to = _review(dist, group, names, pairs, sz, coburst)
            if go.any():
                group[go] = to[go]
                names = _big(group, sz, min_cell)
                dist = fits(P, nk, group, names, um=drift_um, drift=drift, sizes=sizes, jobs=jobs)
            log(f"[cells] review: {int(go.sum()):,} children to another cell ({sz[go].sum():,} spikes)")
        more = _verdicts(dist, group, names, pairs, sz, split, core_split)
        del pairs
    # what is in no cell: compared and near one, to it; never compared, after the spikes of its old cluster
    here = np.where(np.isin(group, names), group, -1)
    if len(names):
        k = dist.argmin(1)
        close = (here < 0) & (dist[np.arange(nk), k] < REVIEW["most"])
        here[close] = names[k[close]]
    G = np.full(n, -1, np.int64)
    G[at] = here
    G = np.where(~seen, np.where(with_it >= 0, G[with_it], -1), G)
    G = np.where((G < 0) & ~seen, _follow(old, G, size), G)
    left = np.flatnonzero(G < 0)
    gathered = np.zeros(n, bool)
    for c in np.unique(old[left]):                                      # by old cluster: of a cluster never compared, all of it
        m = left[old[left] == c]
        small = size[m].sum() < min_cell
        to = _nearest_cell(W, np.flatnonzero(np.isin(kid, m) & clean), P, group, names, minutes, peak, window_min, grow=grow) \
            if small and len(names) else None
        if to is None and small and gather:
            gathered[m] = True
            continue
        G[m] = names[to] if to is not None else nk + int(m[0])
    number = _numbers(G, old, size)
    out = clu.copy()
    ok = kid >= 0
    out[ok] = number[kid[ok]]
    res = dict(child=child, size=size, clean=free, old=old, seen=seen, clu=out, unit=number, gathered=gathered,
               cells=np.unique(number[~gathered]), split=np.full(n, np.nan), core=np.zeros(n, bool), next_cell=np.full(n, -1))
    res["split"][at], res["core"][at] = split, core
    if "other" in more:
        name_of = {int(g): int(number[at[group == g][0]]) for g in names}
        res["next_cell"][at] = [name_of[int(names[k])] if len(names) else -1 for k in more.pop("other")]
    for k, v in more.items():
        res[k] = np.full(n, "" if v.dtype == object else np.nan, dtype=v.dtype)
        res[k][at] = v
    return res


def _inside(group, home, size, near, gap, pairs, limit, coburst=0.0):
    """The groups of each cluster `home` joined up to `limit`; those that no piece compares with its largest one stay with it."""
    out = group.copy()
    for c in np.unique(home[group >= 0]):
        m = np.flatnonzero((home == c) & (group >= 0))
        if len(m) < 2:
            continue
        w = np.ix_(m, m)
        g = join(np.arange(len(m)), [A[w] for A in near], None if gap is None else [A[w] for A in gap], [A[w] for A in pairs], limit, coburst)
        ids, k = np.unique(g, return_inverse=True)
        if len(ids) > 1:
            big = g == ids[np.bincount(k, size[m]).argmax()]
            seen = near[2][w][:, big].sum(1) + (0 if gap is None else gap[2][w][:, big].sum(1))
            for u in ids:
                if not big[g == u].any() and seen[g == u].sum() <= 0:
                    g[g == u] = g[big][0]
        out[m] = m[g]
    return out


def _big(group, size, least):
    m = group >= 0
    ids, at = np.unique(group[m], return_inverse=True)
    return ids[np.bincount(at, size[m], len(ids)) >= least] if len(ids) else ids


def _review(dist, group, names, pairs, size, coburst=0.0):
    """(go, to): the children that fit another cell clearly better than their own, and that cell."""
    n = len(group)
    at = np.where(np.isin(group, names), np.searchsorted(names, group), -1)
    close, e = timing(pairs, group, names)
    r = np.arange(n)
    has = at >= 0
    own = np.where(has, dist[r, at], np.inf)
    no = refused(close, e)
    if coburst > 0:
        G = (group[:, None] == names[None]).astype(np.float32)
        own_b, own_f = (np.diag(A)[:, None] for A in pairs[1:])
        no = no | apart(pairs[1] @ G - own_b * G, pairs[2] @ G - own_f * G, own_b, own_f, within(pairs[1], G), within(pairs[2], G), coburst)
    d = np.where(no, np.inf, dist)
    d[r[has], at[has]] = np.inf
    k = d.argmin(1)
    b = d[r, k]
    total = np.bincount(at[has], size[has], len(names))
    kin = has & (e[r, at] >= KIN["need"]) & (close[r, at] <= MAYBE_REFUSED["share"] * e[r, at]) & \
        (poisson.cdf(close[r, at], np.maximum(e[r, at], 1e-9)) < KIN["p"])
    go = has & np.isfinite(own) & (b < REVIEW["ratio"] * own) & (b < REVIEW["most"]) & ~kin & (total[k] > size) & \
        (size < 0.5 * total[at])
    return go, names[k]


def _verdicts(dist, group, names, pairs, size, split, core_split):
    n = len(group)
    r, at = np.arange(n), np.where(np.isin(group, names), np.searchsorted(names, group), -1)
    if not len(names):
        return dict(own=np.full(n, np.inf), other=np.full(n, -1), other_d=np.full(n, np.inf), close=np.zeros(n), expected=np.zeros(n),
                    look=np.full(n, ""))
    close, e = timing(pairs, group, names)
    has = at >= 0
    own = np.where(has, dist[r, at], np.inf)
    d = dist.copy()
    d[r[has], at[has]] = np.inf
    k = d.argmin(1)
    b = d[r, k]
    c, x = np.where(has, close[r, at], 0), np.where(has, e[r, at], 0)
    look = np.full(n, "", dtype=object)
    look[np.isfinite(own) & (own > 1.5)] = "fits its cell poorly"
    look[np.isfinite(own) & (b < own) & (b < REVIEW["most"])] = "another cell fits better"
    look[has & refused(c, x)] = "fires too close to its cell"
    look[np.nan_to_num(split) > core_split] = "holds two shapes"
    return dict(own=own, other=k, other_d=b, close=c, expected=x, look=look)


def _carrier(old, seen, size):
    """(n,) for each child itself when it is compared, else the largest compared child of its old cluster; -1 = none there."""
    out = np.where(seen, np.arange(len(old)), -1)
    at = np.flatnonzero(seen)
    at = at[np.argsort(size[at], kind="stable")]
    big = dict(zip(old[at].tolist(), at.tolist()))                      # the last one written is the largest
    q = np.flatnonzero(~seen)
    out[q] = [big.get(int(c), -1) for c in old[q]]
    return out


def _follow(old, G, size):
    """For each child the group that holds most of its old parent's spikes, or -1."""
    m = G >= 0
    out = np.full(len(G), -1, np.int64)
    if not m.any():
        return out
    key, at = np.unique(np.stack([old[m], G[m]], 1), axis=0, return_inverse=True)
    cnt = np.bincount(np.ravel(at), size[m])
    o = np.argsort(cnt, kind="stable")
    best = dict(zip(key[o, 0].tolist(), key[o, 1].tolist()))
    return np.array([best.get(int(c), -1) for c in old], np.int64)


def _nearest_cell(W, rows, P, group, names, minutes, peak, window, most=2.0, few=10, grow=0.0):
    """The index in `names` of the cell nearest to the spikes `rows` in the stretches they lie in, or None past `most` bands."""
    s = fbn.shape_of(W, rows, peak, min_n=few, grow=grow) if len(rows) >= few else None
    if s is None:
        return None
    w, cnt = np.unique((minutes[rows] // window).astype(np.int64), return_counts=True)
    home = group[P.child]
    num, den = np.zeros(len(names)), np.zeros(len(names))
    for a, c in zip(w, cnt):
        js = np.flatnonzero((P.w == a) & np.isin(home, names))
        if len(js):
            d = fbn._pairs(s, [dict(sh=P.H[j], e=P.e[j], s2=P.V[j], w2=P.Vw[j], n=P.used[j]) for j in js], False)
            u = np.searchsorted(names, home[js])
            k = np.sqrt(P.used[js])
            x = np.bincount(u, k * d, len(names)) / np.maximum(np.bincount(u, k, len(names)), 1e-9)
            q = np.bincount(u, k, len(names)) > 0
            num[q] += c * x[q]
            den[q] += c
    d = np.where(den >= 0.5 * cnt.sum(), num / np.maximum(den, 1e-9), np.inf)
    return int(d.argmin()) if d.min() < most else None


def _numbers(G, old, size):
    """The cluster number of each child: a cell's is that of the cluster most of its spikes come from; when two cells want one
    number the one with more of its spikes has it, the other a new one.  G -1: gathered, under one number."""
    out = np.zeros(len(G), np.int64)
    ids = np.unique(G)
    want = []
    for g in ids[ids >= 0]:
        m = g == G
        c = np.bincount(np.unique(old[m], return_inverse=True)[1], size[m])
        want.append((float(c.max()), int(np.unique(old[m])[c.argmax()]), int(g)))
    used, new = set(), int(old.max(initial=1)) + 1
    for _, c, g in sorted(want, reverse=True):
        if c in used:
            c, new = new, new + 1
        used.add(c)
        out[g == G] = c
    if (G < 0).any():
        c = np.unique(old[G < 0], return_inverse=True)
        c = int(c[0][np.bincount(c[1], size[G < 0]).argmax()])
        out[G < 0] = new if c in used else c
    return out


# ── files ────────────────────────────────────────────────────────────────────────────────────────────
def renamed(clu, new, times, pairs, single, stretch=1200.0):
    """The input stage's .eap in the new numbers, as fiber_decollide.write_eap_membership takes it: (own, manifest).  A second
    spike's old cluster is the cell that most of that cluster's spikes of the same stretch went to."""
    b = ((times - (times.min() if len(times) else 0)) // stretch).astype(np.int64)
    tab = {}
    for key, k in ((np.stack([clu, b, new], 1), 2), (np.stack([clu, np.full(len(clu), -1), new], 1), 2)):
        ids, cnt = np.unique(key, axis=0, return_counts=True)
        o = np.argsort(cnt, kind="stable")
        tab.update({(int(u), int(s)): int(v) for u, s, v in ids[o][:, [0, 1, k]]})

    def cell(u, row):
        return tab.get((int(u), int(b[row])), tab.get((int(u), -1), int(u)))
    manifest, alone = [], []
    for row, c in pairs.items():
        me = [x for x in c if x[0] == int(clu[row])][:1] or c[:1]
        here = int(new[row]) if me[0][0] == int(clu[row]) else cell(me[0][0], row)
        others = [(cell(u, row), d) for u, d in c if u != me[0][0]]
        others = [x for x in others if x[0] != here]
        manifest += [dict(source_idx=int(row), k1=here, tau1=me[0][1], k2=v, tau2=d) for v, d in others]
        if not others:
            alone.append((row, here))
    r, u = np.asarray(single[0], np.int64), np.asarray(single[1], np.int64)
    v = np.where(u == clu[r], new[r], [cell(x, y) for x, y in zip(u, r)]) if len(r) else u
    return (np.r_[r, np.array([a for a, _ in alone], np.int64)].astype(np.int64),
            np.r_[v, np.array([x for _, x in alone], np.int64)].astype(np.int64)), manifest


def write_table(path, r, samples, clc, sr, shift):
    """A row per child."""
    kid = np.searchsorted(r["child"], clc)
    ok = (kid < len(r["child"])) & (r["child"][np.minimum(kid, len(r["child"]) - 1)] == clc)
    t = samples[ok] / sr / 60.0
    n = len(r["child"])
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, kid[ok], t)
    np.maximum.at(hi, kid[ok], t)
    s = np.bincount(kid[ok], shift[ok], n) / np.maximum(np.bincount(kid[ok], minlength=n), 1) if shift is not None else np.zeros(n)
    f = lambda v: f"{v:.2f}" if np.isfinite(v) else "-"                 # noqa: E731
    with nio.atomic_write(path, "w") as fh:
        fh.write("# fiber-cells: a row per child.  from = its cluster in the input sort, cell = its cluster now; split = how far apart its two halves lie, "
                 "over what one cell's do (above 1: two shapes); distance = bands between it and its cell without it, at its own drift position and time; "
                 "next_cell, next_distance = the best other cell; close / expected = pairs of spikes 0.8-2.5 ms apart with its cell, and as many as another cell "
                 "firing like this would have; look = what to look at; - = too few clean spikes to compare\n")
        fh.write("child\tfrom\tcell\tspikes\tclean\tfrom_min\tto_min\tdrift_um\tcore\tsplit\tdistance\tnext_cell\tnext_distance\tclose\texpected\tlook\n")
        for i in range(n):
            has = "own" in r and r["seen"][i]
            fh.write(f"{r['child'][i]}\t{r['old'][i]}\t{r['unit'][i]}\t{r['size'][i]}\t{r['clean'][i]}\t{lo[i]:.1f}\t{hi[i]:.1f}\t{s[i]:.1f}\t"
                     f"{int(r['core'][i])}\t{f(r['split'][i])}\t")
            fh.write(f"{f(r['own'][i])}\t{r['next_cell'][i] if np.isfinite(r['other_d'][i]) else '-'}\t{f(r['other_d'][i])}\t{int(r['close'][i])}\t"
                     f"{r['expected'][i]:.1f}\t{r['look'][i] or '-'}\n" if has else "-\t-\t-\t-\t-\t-\n")
    return path


def build_parser(gcfg=None):
    ap = argparse.ArgumentParser(prog=PROG, description="Build the cells anew from the children of a sort: the pure ones first, then "
                                 "the rest, by shape at the same time and drift position and by the spike timing.  Whole children only.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", default="fc_cluster_placed", help="the sort: <base>.clu.<method>.<g>.<stage>, with its .clc")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_cells)")
    ap.add_argument("--drift", default="", help="fiber-morpho-drift's table: a file, or the tag of the sort it was measured on; '' = by time alone")
    ap.add_argument("--drift-missing", default="skip", choices=("skip", "error"), help="no table: go by time alone, or stop")
    ap.add_argument("--window-min", type=float, default=20.0, help="stretch in which children are compared, min")
    ap.add_argument("--min-piece", type=int, default=25, help="fewest clean spikes of a child in a stretch to be compared there")
    ap.add_argument("--core-split", type=float, default=1.0,
                    help="a child is a core when its two halves lie at most this many times as far apart as one cell's do")
    ap.add_argument("--agree", type=float, default=1.8, help="cores of one cluster stay together up to this many bands apart")
    ap.add_argument("--place", type=float, default=1.3, help="another child goes to a cell it lies within this many bands of ...")
    ap.add_argument("--place-ratio", type=float, default=0.75, help="... and at most this share of the distance to the next cell")
    ap.add_argument("--join", type=float, default=2.0, help="cells of any cluster are joined up to this many bands apart")
    ap.add_argument("--grow", type=float, default=0.0, help="the band that --agree, --place and --join are counted in grows with the "
                    "amplitude, by this share of it (fiber_bands; 0 = in noise alone)")
    ap.add_argument("--sizes", type=float, default=0.0, help="above 0: channels that do not keep their proportions within this share count as "
                    "distance too, the size of the whole free (fiber_bands.size_gap; 0.07 is one cell's; 0 = the band alone)")
    ap.add_argument("--coburst", type=float, default=0.0, help="above 0: children that burst alone but surely not with each other, under this "
                    "share of what one cell gives, are never put together (0 = not asked)")
    ap.add_argument("--review", type=int, default=1, help="1 = every child is asked again among the finished cells; 0 = not")
    ap.add_argument("--min-cell", type=int, default=100, help="smallest cell, spikes; smaller ones go to the nearest cell")
    ap.add_argument("--gather", type=int, default=1, help="1 = small clusters near no cell become one cluster; 0 = they stay clusters")
    ap.add_argument("--drift-um", type=float, default=4.0, help="how far in drift position a cell's pieces still tell of a child, um")
    ap.add_argument("--spkc", type=int, default=0, help="1 = write the stage's .spkc too (fiber-sift writes its own)")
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
    bad = [m for ok, m in ((a.window_min > 0 and a.min_piece >= fbn.MIN_N, f"--window-min above 0, --min-piece >= {fbn.MIN_N}"),
                           (a.core_split > 0 and a.agree > 0 and a.join > 0 and a.place >= 0 and 0 < a.place_ratio <= 1 and a.grow >= 0 and a.sizes >= 0 and 0 <= a.coburst < 1,
                            "--core-split, --agree and --join above 0, --grow and --sizes 0 or more, --coburst from 0 to under 1, --place 0 or more, --place-ratio between 0 and 1"),
                           (a.min_cell >= 1 and a.drift_um > 0, "--min-cell >= 1, --drift-um above 0"),
                           (a.drift_missing in ("skip", "error"), "--drift-missing skip or error"),
                           (all(v in (0, 1) for v in (a.review, a.gather, a.spkc)), "--review, --gather and --spkc 0 or 1")) if not ok]
    if bad:
        raise SystemExit(f"{PROG}: " + "; ".join(bad))
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or f"{tag}_cells"
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    p = {k: nio.session_path(a.base, k, a.elec, variant=m, tag=tag) for k in ("clu", "clc")}
    p["clp"] = nio.session_path(a.base, "clp", a.elec, variant=m, tag=tag)
    for k, why in (("clu", ""), ("clc", ": without children there is nothing to put together"), ("clp", "")):
        if not os.path.exists(p[k]):
            raise SystemExit(f"{PROG}: no {p[k]}{why}")
    clu, clc, clp = (np.asarray(nio.read_clu_file(p[k])[1], np.int64) for k in ("clu", "clc", "clp"))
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
            log(f"[cells] drift {os.path.basename(dp)}: {shift.min():+.1f}..{shift.max():+.1f} um")
        elif a.drift_missing == "error":
            raise SystemExit(f"{PROG}: no drift table {dp} (fiber-morpho-drift writes it; --drift-missing skip goes by time alone)")
    taken, pairs, single = fco.known_cells(a.base, a.elec, tag, len(clu))
    r = cells(res, clu, clc, spk, peak, sr=sr, clean=~taken, shift=shift, window_min=a.window_min, min_piece=a.min_piece,
              core_split=a.core_split, agree=a.agree, place=a.place, place_ratio=a.place_ratio, join_at=a.join, grow=a.grow, sizes=a.sizes, coburst=a.coburst,
              review=bool(a.review), min_cell=a.min_cell, gather=bool(a.gather), drift_um=a.drift_um, seed=a.seed,
              jobs=cores.workers(a.jobs), log=log)
    new = r["clu"]
    clp = np.r_[clp, np.zeros(max(0, int(r["child"].max(initial=0)) - len(clp)), np.int64)]
    clp[r["child"] - 1] = r["unit"]
    path = nio.write_clu(a.base, a.elec, new, variant=m, tag=out)
    srw.carry(base, a.elec, tag, out)                             # the added rows of the input stage are this stage's
    nio.write_clu_file(nio.session_path(a.base, "clc", a.elec, variant=m, tag=out), clc)
    nio.write_clu_file(nio.session_path(a.base, "clp", a.elec, variant=m, tag=out), clp)
    if pairs or len(single[0]) or os.path.exists(nio.session_path(a.base, "eap", a.elec, variant="", tag=out)):
        own, manifest = renamed(clu, new, res / sr, pairs, single)
        em = fdc.write_eap_membership(a.base, a.elec, parent_tag=out, n_spikes=len(clu), manifest=manifest, own=own, fresh=True)
        if em and a.spkc:
            try:
                from . import fiber_unmix as fum
            except ImportError:                           # pragma: no cover
                import fiber_unmix as fum
            fum._write_spkc(a.base, a.elec, new, out, m, nsamp, nchan, lambda s: log(s.replace("[unmix]", "[cells]", 1)))
    rep = write_table(nio.session_path(a.base, "cells", a.elec, variant=m, tag=out) + ".tsv", r, res, clc, sr, shift)
    sizes = np.unique(new[np.isin(new, r["cells"])], return_counts=True)[1]
    was = np.unique(clu[(clu > 1) & ~np.asarray(fch.is_reserved(clu), bool)], return_counts=True)[1]
    log(f"[cells] {len(was)} clusters ({int((was >= 300).sum())} of 300 spikes or more) -> {len(sizes)} cells ({int((sizes >= 300).sum())})"
        + (f" and one cluster of {int(r['gathered'].sum())} left-over children ({r['size'][r['gathered']].sum():,} spikes)" if r["gathered"].any() else ""))
    log(f"[cells] wrote {os.path.basename(path)} (+ .clc/.clp) and {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
