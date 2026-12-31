#!/usr/bin/env python3
"""fiber-sift -- sort the noisy children of the units, spike by spike, and tidy the children.

    fiber-sift <session> <group> --clu-stage <tag> [--clu-method stderiv] [--out-tag <tag>_sifted]

A finished unit holds clean children and noisy ones: the collided spikes fiber-place-collided gave back, small pieces,
children wider than the unit or off its shape, children that hold two shapes (--child-split).  A clustering cannot sort those: their spikes differ by what lies on them, not
by their cell.  The unit's clean children can.  In stretches of --block-min minutes, every noisy spike of a unit is asked
which cell it is, its own unit or one of the --rivals units most like it there (fiber_bands, within --near-band):

  1. THE FIT.  The spike as a cell's shape (the median of the cell's spikes nearest in time and those of its clean children
     there, fiber_collide.unit_shapes), alone and with a second spike of any other unit at a lag up to --lag samples.  Where the
     second spike explains enough (--min-score, its size --b-min..--b-max) it is TAKEN OFF.  It is what misleads a vote: g6 0312 -e,
     spikes of two look-alike cells with another unit's spike added, right cell 83 % as they are, 95 % with it off.
  2. THE NEIGHBOURS.  The mean distance to the --k nearest clean spikes of each cell, from the same minutes, in principal
     components of those minutes.
  3. THE HISTORY.  When each cell fired last and next, and how often in the 0.1 to 120 s around: one classifier for the group,
     learnt on the clean spikes (own cell against its look-alikes).  It helps where the shape is unclear, and only there.
  2 and 3 are weighed by a logistic rule learnt on clean spikes, half of them with a second spike added and taken off again.

A spike goes to another unit when that is at least --sure likely and no clean spike of that unit lies inside the refractory
period; else it stays.  Nothing leaves the units, no clean spike moves.

THE CHILDREN (--children 1).  The noisy spikes of a unit become new children by time stretch (--stretch-min) and kind:
  alone / with a second spike     sure of their cell
  unclear                         no cell is --sure likely
  misfit                          left over above what the cell's clean spikes leave (--misfit x their 99 % quantile)
A unit with no look-alike has no unclear ones.  Clean children of one unit and stretch whose medians lie within --join-children
bands of each other at the real size are joined, the nearest first; a cell's burst spikes are out of that band and stay a child
of their own, and so does what the cell was in another stretch.

Clusters that are two units firing together (fiber_collide.two_cell_clusters) are left as they are, for fiber-collide.

Writes the stage <out>: .clu/.clc/.clp; its collision record made anew (.eap, and with --spkc the .spkc of each waveform space): a
sifted spike names its unit and the second spike that was taken off, the others what the input stage's .eap says; and
<base>.sift.<method>.<g>.<out>.tsv, a row per sifted spike.
"""
import argparse
import os
import sys

import numpy as np

try:
    from . import config as cfgmod, fiber_autosort as fas, fiber_bands as fbn, fiber_chunks as fch, fiber_collide as fco
    from . import fiber_decollide as fdc, neuro_io as nio
except ImportError:                                       # pragma: no cover - script use
    import config as cfgmod
    import fiber_autosort as fas
    import fiber_bands as fbn
    import fiber_chunks as fch
    import fiber_collide as fco
    import fiber_decollide as fdc
    import neuro_io as nio

try:
    from . import stage_rows as srw
except ImportError:                                       # pragma: no cover - script use
    import stage_rows as srw

PROG = "fiber-sift"
_KNOBS = {
    "FK_SIFT_MIN_UNIT": ("min_unit", int), "FK_SIFT_SURE": ("sure", float), "FK_SIFT_RIVALS": ("rivals", int),
    "FK_SIFT_NEAR_BAND": ("near_band", float), "FK_SIFT_MIN_SCORE": ("min_score", float), "FK_SIFT_HISTORY": ("history", int),
    "FK_SIFT_MIN_CHILD": ("min_child", int), "FK_SIFT_CHILD_BAND": ("child_band", float),
    "FK_SIFT_CHILD_WIDTH": ("child_width", float), "FK_SIFT_CHILD_SPLIT": ("child_split", float), "FK_SIFT_CHILDREN": ("children", int),
    "FK_SIFT_JOIN_CHILDREN": ("join_children", float), "FK_SIFT_JOIN_GROW": ("join_grow", float), "FK_SIFT_STRETCH_MIN": ("stretch_min", float),
    "FK_SIFT_SPKC": ("spkc", int),
}
KINDS = ("alone", "second", "unclear", "misfit")
COUNTS = (0.1, 1.0, 10.0, 120.0)     # s: the history's counts, each side
REFS, PCS = 400, 3                   # clean spikes of a cell a stretch compares with; components per channel
LEARN = 40                           # clean spikes per unit and stretch the weights are learnt on
MIN_REF = 20                         # ... and the fewest a cell must have there
BATCH = 4096
REFRAC = 0.001                       # s


# ── which spikes ─────────────────────────────────────────────────────────────────────────────────────
def noisy_children(times, clu, clc, spk, peak, units, free, *, min_child=30, child_band=1.5, child_width=1.3, child_split=0.0,
                   within=900.0):
    """(N,) bool: the spikes of the units' children that are no reference: under min_child clean spikes; or their median, its
    size free, more than child_band bands from the unit's other spikes near in time; or their band child_width times as wide;
    or two shapes (child_split > 0): cut in two, the halves lie further apart than child_split x fiber_bands.split_limit.
    A child that is more than half of its unit is never noisy.  free (N,) bool: the spikes in no known collision."""
    out = np.zeros(len(clu), bool)
    for u in units:
        r = np.flatnonzero((clu == u) & free)
        r = r[np.argsort(times[r], kind="stable")]
        t = times[r]
        ids, inv, cnt = np.unique(clc[r], return_inverse=True, return_counts=True)
        for k, n in enumerate(cnt):
            if n > len(r) / 2:
                continue
            m = np.flatnonzero(inv == k)
            if n < min_child:
                out[r[m]] = True
                continue
            tc = float(np.median(t[m]))
            if child_split > 0:                                          # its spikes nearest in time: a drift is no second shape
                q = m[np.abs(t[m] - tc) <= within]
                q = q[np.argsort(np.abs(t[q] - tc), kind="stable")[:400]]
                if len(q) >= MIN_REF and fbn.split_of(spk, np.sort(r[q]), peak) > child_split * fbn.split_limit(len(q)):
                    out[r[m]] = True
                    continue
            a, b = np.searchsorted(t, [tc - within, tc + within])
            near = np.arange(a, b)
            near = near[inv[near] != k]
            if len(near) < fbn.MIN_N:
                continue
            near = near[np.argsort(np.abs(t[near] - tc), kind="stable")[:fbn.CAP]]
            x, y = fbn.shape_of(spk, np.sort(r[m]), peak), fbn.shape_of(spk, np.sort(r[near]), peak)
            wide = float(np.sqrt((x["s2"] / y["s2"]).mean()))
            out[r[m]] = wide > child_width or fbn.distance([y], [x], free=True) > child_band
    return out


def clean_spikes(times, clu, clc, spk, peak, free, *, min_n=100, child_split=1.2, skip=(0, 1), **kw):
    """(N,) bool: the spikes that stand for their cluster: in no known collision and in a clean child.  A cluster that has under
    min_n of them is taken whole."""
    clu, free = np.asarray(clu, np.int64), np.asarray(free, bool)
    ids, cnt = np.unique(clu[free], return_counts=True)
    units = [int(u) for u, n in zip(ids, cnt) if int(u) not in skip and not fch.is_reserved(u) and n >= min_n]
    ok = free & ~noisy_children(np.asarray(times, float), clu, np.asarray(clc, np.int64), spk, peak, units, free,
                                child_split=child_split, **kw)
    ids, at = np.unique(clu, return_inverse=True)
    return ok | (np.bincount(at, ok, len(ids)) < min_n)[at]


# ── the parts of the score ───────────────────────────────────────────────────────────────────────────
def take_off(X, cands, shapes, bank, own_shifts, lags, *, min_score=0.4, b_min=0.6, b_max=1.5):
    """Each window of X (n, nsamp, nchan; noise SD) as one of the cells `cands` alone and with one spike of the bank's units.
    bank = fiber_collide._bank's (P, pp, unit, inside).  -> dict: X the windows less the second spike where it is taken off,
    off (n,) bool, rest (left, noise variances per point), partner, lag, b, score, shift (its cell's)."""
    P, pp, pu, inside = bank
    n, D, k = len(X), X[0].size, 1.0 / fco.SIZE_SD ** 2
    x = X.reshape(n, -1)
    x2 = (x * x).sum(1)
    px = x @ P.T
    e1, e2 = np.full(n, np.inf), np.full(n, np.inf)
    out = dict(partner=np.full(n, -1), lag=np.zeros(n), b=np.zeros(n), shift=np.zeros(n))
    col = np.zeros(n, int)
    for u in cands:
        H = [fco.moved(T, own_shifts) for T in shapes[u]]
        E = [fco.fit_own(x, x2, h, k)[:2] for h in H]
        best = np.argmin([e for e, _ in E], 0)                       # the cell's shape that is closest to the spike
        ok = inside & (pu != u)
        for i, h in enumerate(H):
            m = np.flatnonzero(best == i)
            if not len(m):
                continue
            e, js = E[i][0][m], E[i][1][m]
            o = e < e1[m]
            e1[m[o]] = e[o]
            alone = m[o]
            if ok.any():
                c, cj, _, gb = fco.fit_pair(x[m], x2[m], h, js, P, pp, px[m], ok, k)
                o = c < e2[m]
                q = m[o]
                e2[q], col[q], out["b"][q] = c[o], cj[o], gb[o]
                out["shift"][q] = own_shifts[js[o]]
            else:
                out["shift"][alone] = own_shifts[E[i][1][alone]]
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(np.isfinite(e2), np.log(np.maximum(e1, 1e-9) / np.maximum(e2, 1e-9)), 0.0) * np.clip(out["b"], 0, 1)
    off = (score >= min_score) & (out["b"] >= b_min) & (out["b"] <= b_max)
    Y = X.copy()
    if off.any():
        Y[off] -= (out["b"][off, None] * P[col[off]]).reshape((-1,) + X.shape[1:]).astype(np.float32)
        out["partner"][off], out["lag"][off] = pu[col[off]], lags[col[off] % len(lags)]
    out.update(X=Y, off=off, score=score, rest=np.where(off, e2, e1) / D)
    return out


class Minutes:
    """The clean spikes of some cells in one stretch, in the principal components of all of them (PCS per channel, each
    component in its own SD): neighbours(windows, k) gives each cell's mean distance to the k nearest."""

    def __init__(self, rows, get):
        """rows {unit: rows}; get(rows) -> windows."""
        self.rows = rows
        W = {u: get(r) for u, r in rows.items()}
        A = np.concatenate(list(W.values()))
        self.mu = A.mean(0)
        A = A - self.mu
        self.V = np.stack([np.linalg.eigh(A[:, :, c].T @ A[:, :, c])[1][:, ::-1][:, :PCS] for c in range(A.shape[2])])
        self.sd = np.ones(A.shape[2] * PCS)
        F = self.features(A + self.mu)
        self.sd = np.maximum(F.std(0), 1e-9)
        self.F = {u: self.features(w) for u, w in W.items()}

    def features(self, W):
        f = np.einsum("ntc,ctk->nck", W - self.mu, self.V, optimize=True).reshape(len(W), -1)
        return (f / self.sd).astype(np.float32)

    def neighbours(self, W, units, k, me=None):
        """(n, len(units)) log mean distance.  me: the windows' own rows, never their own neighbours."""
        q = self.features(W)
        q2 = (q * q).sum(1)
        out = np.zeros((len(q), len(units)))
        for j, u in enumerate(units):
            f = self.F[u]
            d = np.maximum(q2[:, None] + (f * f).sum(1)[None] - 2 * q @ f.T, 0)
            if me is not None:
                d[me[:, None] == self.rows[u][None]] = np.inf
            d = np.sqrt(np.partition(d, min(k, d.shape[1] - 2), 1)[:, :k])
            out[:, j] = np.log(np.maximum(np.where(np.isfinite(d), d, 0).sum(1) / np.maximum(np.isfinite(d).sum(1), 1), 1e-6))
        return out


def history(t, train, rate_s=600.0):
    """(n, 7) for spikes at t (s) and one cell's train (sorted, s): log time since its last and to its next spike, log counts
    in COUNTS s each side, log of its rate over rate_s.  A spike of the train itself is left out of its own history."""
    a, b = np.searchsorted(train, t - 1e-6), np.searchsorted(train, t + 1e-6)
    P = np.r_[-1e9, train, 1e9]
    f = [np.log10(np.clip(t - P[a], 1e-3, 600)), np.log10(np.clip(P[b + 1] - t, 1e-3, 600))]
    for h in COUNTS + (rate_s,):
        f.append(np.log10(1.0 + np.searchsorted(train, t + h) - np.searchsorted(train, t - h) - (b - a)))
    return np.stack(f, 1)


# ── the sort ─────────────────────────────────────────────────────────────────────────────────────────
def sift(times, clu, spk, peak, *, clc=None, named=None, sr=32552.0, min_unit=100, min_child=30, child_band=1.5, child_width=1.3,
         child_split=0.0, block_min=20.0, within_min=15.0, rivals=3, near_band=4.0, lag=20, min_score=0.4, b_min=0.6, b_max=1.5, k=10,
         history_on=True, sure=0.95, misfit=1.5, skip=(0, 1), seed=0, log=None):
    """Every noisy spike's cell (module docstring).  named {row: [(unit, lag), ...]}: the known collisions, all of them noisy.
    -> dict: units, two_cell, noisy (N,) bool, weights, and per sifted row (`rows`): source, unit, kind (index in KINDS), p,
    partner (-1), lag, shift, b, score, rest."""
    log = log or (lambda m: None)
    times, clu = np.asarray(times, float), np.asarray(clu, np.int64)
    clc = clu if clc is None else np.asarray(clc, np.int64)
    free = np.ones(len(clu), bool)
    if named:
        free[np.fromiter(named, np.int64, len(named))] = False
    ids, cnt = np.unique(clu[free], return_counts=True)
    units = [int(u) for u, n in zip(ids, cnt) if int(u) not in set(skip) and not fch.is_reserved(u) and n >= min_unit]
    keys = ("source", "unit", "kind", "partner")
    none = dict(units=units, two_cell=[], noisy=np.zeros(len(clu), bool), weights=None, rows=np.zeros(0, np.int64),
                **{q: np.zeros(0, int) for q in keys}, **{q: np.zeros(0) for q in ("p", "lag", "shift", "b", "score", "rest")})
    if not units:
        return none
    rng = np.random.default_rng(seed)
    sd = fco.noise_sd(spk, rng)
    get = lambda r: np.asarray(spk[r], np.float32) / sd                 # noqa: E731
    noisy = noisy_children(times, clu, clc, spk, peak, units, free, min_child=min_child, child_band=child_band,
                           child_width=child_width, child_split=child_split, within=within_min * 60)
    inside = np.isin(clu, units)
    noisy = (noisy | ~free) & inside
    ref = inside & ~noisy
    of, train = {}, {}
    for u in units:
        r = np.flatnonzero(ref & (clu == u))
        of[u] = r[np.argsort(times[r], kind="stable")]
        train[u] = times[of[u]]
    units = [u for u in units if len(of[u]) >= MIN_REF]
    lags, own_shifts = np.arange(-lag, lag + 1e-9, fco.STEP), np.arange(-2, 2 + 1e-9, fco.STEP)
    t0 = float(times.min())
    nb = max(1, int(round((float(times.max()) - t0) / (block_min * 60))))
    L = (float(times.max()) - t0) / nb + 1e-6
    blk = np.minimum(((times - t0) / L).astype(int), nb - 1)
    shape_kw = dict(within=within_min * 60, max_children=3, min_child=min_child)
    # clusters that are two units firing together: no cell, no second spike, and not sifted
    pick = np.unique(np.linspace(0, nb - 1, min(nb, 6)).round().astype(int))
    two = []
    if len(units) > 2:
        S = [{u: [np.median(get(np.sort(_nearest(of[u], train[u], t0 + (b + .5) * L, 300))), 0)] for u in units} for b in pick]
        two = fco.two_cell_clusters(S, units, {u: len(of[u]) for u in units}, train, lags, own_shifts)
    pairs2 = {q[0] for q in two}
    cells = [u for u in units if u not in pairs2]
    noisy &= np.isin(clu, cells)
    rows_all = np.flatnonzero(noisy)
    log(f"[sift] {len(cells)} units, {int(ref.sum()):,} clean spikes, {len(rows_all):,} noisy ones ({int((~free & noisy).sum()):,} of them "
        f"known collisions) in {nb} stretches of {L / 60:.0f} min" + (f"; {len(two)} clusters of two units are left as they are" if two else ""))
    if not len(rows_all):
        return dict(none, units=units, two_cell=two, noisy=noisy)
    done, learn = [], []
    for b in range(nb):
        tc = t0 + (b + .5) * L
        rb = rows_all[blk[rows_all] == b]
        near = {}
        for u in cells:
            i, j = np.searchsorted(train[u], [tc - within_min * 60 - L / 2, tc + within_min * 60 + L / 2])
            if j - i >= MIN_REF:
                near[u] = of[u][i:j]
        own = np.unique(clu[rb]) if len(rb) else np.zeros(0, int)
        for u in own.tolist():                                          # noisy spikes where the cell has no clean ones
            if u not in near:
                near[u] = _nearest(of[u], train[u], tc, 100)
        if not near:
            continue
        fires = sorted(near)
        shapes = {u: fco.unit_shapes(near[u], times, clc, get, tc, **shape_kw) for u in fires}
        bank = fco._bank(shapes, fires, lags)
        band = {u: fbn.shape_of(spk, np.sort(_nearest(near[u], times[near[u]], tc, fbn.CAP)), peak, min_n=MIN_REF) for u in fires}
        refs = {u: near[u] if len(near[u]) <= REFS else np.sort(rng.choice(near[u], REFS, False)) for u in fires}
        for u in fires:
            d = {v: fbn.distance([band[u]], [band[v]]) for v in fires if v != u}
            like = [v for v in sorted(d, key=d.get) if d[v] <= near_band][:rivals]
            cand = [u] + like
            M = Minutes({v: refs[v] for v in cand}, get)
            teach = refs[u] if len(refs[u]) <= LEARN else np.sort(rng.choice(refs[u], LEARN, False))
            X = get(teach)
            half = np.arange(len(teach)) % 2 == 1                       # half of them with a second spike, as a noisy one has
            ok = np.flatnonzero(bank[3] & ~np.isin(bank[2], cand) & (np.abs(np.tile(lags, len(fires))) >= 2))
            if len(ok):
                c = rng.choice(ok, int(half.sum()))
                X[half] += (rng.uniform(b_min, 1.2, len(c))[:, None] * bank[0][c]).reshape((-1,) + X.shape[1:]).astype(np.float32)
            f = take_off(X, cand, shapes, bank, own_shifts, lags, min_score=min_score, b_min=b_min, b_max=b_max)
            clean_rest = f["rest"]
            if like:
                learn.append((teach, cand, M.neighbours(f["X"], cand, k, me=teach)))
            limit = misfit * float(np.quantile(clean_rest, 0.99))
            r = rb[clu[rb] == u]
            for a in range(0, len(r), BATCH):
                q = r[a:a + BATCH]
                f = take_off(get(q), cand, shapes, bank, own_shifts, lags, min_score=min_score, b_min=b_min, b_max=b_max)
                s = M.neighbours(f.pop("X"), cand, k) if like else np.zeros((len(q), 1))
                done.append((q, cand, s, f["rest"] > limit, f))
        log(f"[sift] stretch {b + 1}/{nb}: {len(rb):,} noisy spikes, {len(fires)} units") if nb < 4 or b % 5 == 4 else None
    w, model = _weights(learn, times, train, history_on, seed)
    out = {q: [] for q in ("rows", "source", "unit", "kind", "p", "partner", "lag", "shift", "b", "score", "rest")}
    for q, cand, s, bad, f in done:
        n = len(q)
        at, p = np.zeros(n, int), np.ones(n)
        if len(cand) > 1:
            z = -w[0] * s
            if model is not None:
                z = z + w[1] * np.stack([model.decision_function(history(times[q], train[v])) for v in cand], 1)
            z = np.exp(z - z.max(1, keepdims=True))
            z /= z.sum(1, keepdims=True)
            at, p = z.argmax(1), z.max(1)
        clear = p >= sure
        for j in range(1, len(cand)):                                   # not into a unit that fires inside the refractory period
            m = np.flatnonzero(clear & (at == j))
            i = np.searchsorted(train[cand[j]], times[q[m]])
            P = np.r_[-1e9, train[cand[j]], 1e9]
            hit = np.minimum(times[q[m]] - P[i], P[i + 1] - times[q[m]]) < REFRAC
            clear[m[hit]] = False
        goes = clear & ~bad
        unit = np.where(goes, np.asarray(cand)[at], cand[0])
        kind = np.where(bad, 3, np.where(~clear, 2, np.where(f["off"], 1, 0)))
        own = f["partner"] == unit                                      # the second spike is the cell it now is: no pair
        for key, v in (("rows", q), ("source", np.full(n, cand[0])), ("unit", unit), ("kind", kind), ("p", p),
                       ("partner", np.where(own, -1, f["partner"])), ("lag", f["lag"]), ("shift", f["shift"]), ("b", f["b"]),
                       ("score", f["score"]), ("rest", f["rest"])):
            out[key].append(v)
    out = {q: np.concatenate(v) for q, v in out.items()}
    o = np.argsort(out["rows"], kind="stable")
    out = {q: v[o] for q, v in out.items()}
    return dict(out, units=units, two_cell=two, noisy=noisy, weights=w)


def _nearest(rows, t, tc, n):
    return rows if len(rows) <= n else rows[np.argpartition(np.abs(t - tc), n - 1)[:n]]


def _weights(learn, times, train, history_on, seed):
    """((weight of the neighbours, of the history), the history's classifier or None), learnt on clean spikes: each against
    its look-alikes.  The classifier on one half of the spikes, the weights on the other."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    if not learn:
        return (1.0, 0.0), None
    N, H = [], []                                                       # per pair: own minus rival; the two histories
    for q, cand, s in learn:
        h = [history(times[q], train[v]) for v in cand] if history_on else None
        for j in range(1, len(cand)):
            N.append(s[:, j] - s[:, 0])
            if history_on:
                H.append(np.stack([h[0], h[j]], 1))
    N = np.concatenate(N)
    first = np.random.default_rng(seed).random(len(N)) < 0.5
    model, D = None, N[:, None]
    if history_on and min(first.sum(), (~first).sum()) >= 200:
        H = np.concatenate(H)
        x, y = np.concatenate([H[first, 0], H[first, 1]]), np.repeat([1, 0], int(first.sum()))
        model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_leaf_nodes=12, min_samples_leaf=40,
                                               random_state=seed).fit(x, y)
        D = np.c_[N, model.decision_function(H[:, 0]) - model.decision_function(H[:, 1])]
    use = ~first if model is not None else np.ones(len(N), bool)
    lr = LogisticRegression(fit_intercept=False, C=1.0).fit(np.concatenate([D[use], -D[use]]), np.repeat([1, 0], int(use.sum())))
    w = np.maximum(lr.coef_[0], 0)
    return (float(w[0]), float(w[1]) if model is not None else 0.0), model


# ── the children ─────────────────────────────────────────────────────────────────────────────────────
def tidy(times, clu, new, clc, spk, peak, r, *, stretch_min=90.0, join=1.0, grow=0.0):
    """(clc, clp) of the stage: the sifted spikes as children by unit, kind and stretch; the clean children of a unit in one
    stretch joined while their medians lie within `join` bands (0 = as they are).  A joined child keeps the id of its largest."""
    clc = np.asarray(clc, np.int64).copy()
    t0 = float(times.min())
    step = max(stretch_min * 60, 1.0)
    n_st = max(1, int(round((float(times.max()) - t0) / step)))
    st = np.minimum(((times - t0) / ((float(times.max()) - t0) / n_st + 1e-6)).astype(int), n_st - 1)
    sifted = np.zeros(len(clu), bool)
    sifted[r["rows"]] = True
    joined = 0
    if join > 0:
        rows = np.flatnonzero(np.isin(clu, r["units"]) & ~sifted)
        rows = rows[np.lexsort((clc[rows], clu[rows]))]
        cut = np.flatnonzero(np.diff(clu[rows])) + 1
        for g in np.split(rows, cut):
            if not len(g):
                continue
            ids, a, cnt = np.unique(clc[g], return_index=True, return_counts=True)
            if len(ids) < 2:
                continue
            kids = [g[i:i + n] for i, n in zip(a, cnt)]
            at = np.array([np.bincount(st[x]).argmax() for x in kids])
            for s in np.unique(at):
                m = [i for i in np.flatnonzero(at == s) if cnt[i] >= fbn.MIN_N]
                if len(m) < 2:
                    continue
                for grp in _group([fbn.shape_of(spk, np.sort(kids[i]), peak, grow=grow) for i in m], join):
                    if len(grp) > 1:
                        big = max((m[i] for i in grp), key=lambda i: cnt[i])
                        for i in grp:
                            clc[kids[m[i]]] = ids[big]
                        joined += len(grp) - 1
    nxt = int(max(clc[~np.array(fch.is_reserved(clc), bool)].max(initial=1), 1)) + 1
    key = np.stack([r["unit"], r["kind"], st[r["rows"]]], 1)
    for v in np.unique(key, axis=0):
        clc[r["rows"][(key == v).all(1)]] = nxt
        nxt += 1
    keep = clc < fch.RESERVED_LO
    clp = np.zeros(int(clc[keep].max()), np.int64)
    ok = keep & (clc > 0)
    clp[clc[ok] - 1] = new[ok]
    return clc, clp, joined


def _group(S, limit):
    """Average linkage of shapes at the band distance: groups [indices], the nearest pair first, up to `limit`."""
    n = len(S)
    D = np.full((n, n), np.inf)
    for i in range(n - 1):
        D[i, i + 1:] = fbn._pairs(S[i], S[i + 1:], False)
    D = np.minimum(D, D.T)
    w = np.sqrt([float(s["n"]) for s in S])
    G = [[i] for i in range(n)]
    while True:
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if not D[i, j] <= limit:
            return [g for g in G if g]
        d = (w[i] * D[i] + w[j] * D[j]) / (w[i] + w[j])
        d[[i, j]] = np.inf
        D[i], D[:, i] = d, d
        D[j], D[:, j] = np.inf, np.inf
        w[i] += w[j]
        G[i], G[j] = G[i] + G[j], []


# ── files ────────────────────────────────────────────────────────────────────────────────────────────
def membership(clu, new, r, pairs, single):
    """The stage's .eap as fiber_decollide.write_eap_membership takes it: (own, manifest).  A sifted spike names its unit at its
    shift and the second spike that was taken off, or the one the input stage names when none was; the others keep what the input stage's .eap says (pairs, single)."""
    half = lambda v: int(np.sign(v) * np.floor(abs(v) + 0.5))          # noqa: E731
    seen = np.zeros(len(clu), bool)
    seen[r["rows"]] = True
    manifest, alone = [], []
    for i in np.flatnonzero(r["partner"] >= 0):
        manifest.append(dict(source_idx=int(r["rows"][i]), k1=int(r["unit"][i]), tau1=half(r["shift"][i]),
                             k2=int(r["partner"][i]), tau2=half(r["lag"][i])))
    for row in r["rows"][r["partner"] < 0].tolist():                    # none taken off: a second spike the input names stays named
        others = [x for x in pairs.get(row, ()) if x[0] not in (int(clu[row]), int(new[row]))]
        manifest += [dict(source_idx=row, k1=int(new[row]), tau1=0, k2=v, tau2=d) for v, d in others]
        if not others:
            alone.append((row, int(new[row])))
    for row, c in pairs.items():
        if seen[row]:
            continue
        me = [x for x in c if x[0] == int(clu[row])][:1] or c[:1]
        manifest += [dict(source_idx=int(row), k1=me[0][0], tau1=me[0][1], k2=v, tau2=d) for v, d in c if v != me[0][0]]
    s = ~seen[single[0]]
    return (np.r_[single[0][s], np.array([a for a, _ in alone], np.int64)].astype(np.int64),
            np.r_[single[1][s], np.array([u for _, u in alone], np.int64)].astype(np.int64)), manifest


def write_table(path, r, times):
    with nio.atomic_write(path, "w") as fh:
        fh.write("# fiber-sift: the noisy spikes of the units, each with the cell it is (from = its cluster in the input sort); kind: "
                 "alone, second = a second spike was taken off (partner, at lag samples), unclear = no cell sure enough, misfit = "
                 "no cell fits; p = the likelihood of the likeliest cell; rest = left over, noise variances per point\n")
        fh.write("row\ttime_s\tfrom\tunit\tkind\tp\tpartner\tlag\tb\tscore\trest\n")
        for i in range(len(r["rows"])):
            q = int(r["partner"][i]) >= 0
            fh.write(f"{r['rows'][i]}\t{times[r['rows'][i]]:.6f}\t{r['source'][i]}\t{r['unit'][i]}\t{KINDS[r['kind'][i]]}\t{r['p'][i]:.3f}\t"
                     f"{r['partner'][i]}\t{r['lag'][i] if q else 0:g}\t{r['b'][i] if q else 0:.2f}\t{r['score'][i]:.2f}\t{r['rest'][i]:.2f}\n")
    return path


def build_parser(gcfg=None):
    ap = argparse.ArgumentParser(prog=PROG, description="Sort the noisy children of the units spike by spike: a second spike "
                                 "fitted and taken off, then the clean spikes of each look-alike cell from the same minutes and "
                                 "the cells' firing history say whose it is; and tidy the children.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", default="fc_cluster_placed", help="the sort: <base>.clu.<method>.<g>.<stage>")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_sifted)")
    ap.add_argument("--min-unit", type=int, default=100, help="smallest cluster that is a unit, clean spikes")
    ap.add_argument("--min-child", type=int, default=30, help="a child under this many clean spikes is noisy")
    ap.add_argument("--child-band", type=float, default=1.5,
                    help="a child is noisy when its median, the size free, lies more than this many bands from its unit's other "
                         "spikes near in time")
    ap.add_argument("--child-width", type=float, default=1.3, help="... or when its own band is this many times as wide as theirs")
    ap.add_argument("--child-split", type=float, default=0.0, dest="child_split",
                    help="... or when it holds two shapes: cut in two, its halves lie further apart than this x what 95 of 100 children "
                         "of one cell stay under (0 = not asked)")
    ap.add_argument("--block-min", type=float, default=20.0, help="stretch sifted at once, min")
    ap.add_argument("--within-min", type=float, default=15.0, help="clean spikes from up to this far outside the stretch, min")
    ap.add_argument("--rivals", type=int, default=3, help="look-alike units asked beside a spike's own (0 = none: no spike changes its unit)")
    ap.add_argument("--near-band", type=float, default=4.0, help="how far apart in bands two units still are look-alikes")
    ap.add_argument("--lag", type=int, default=20,
                    help="largest lag of a second spike, samples (four fifths of it must lie inside the window)")
    ap.add_argument("--min-score", type=float, default=0.4, help="a second spike is taken off from this score (fiber-collide's)")
    ap.add_argument("--b-min", type=float, default=0.6, help="smallest size of a second spike (1 = a whole one)")
    ap.add_argument("--b-max", type=float, default=1.5, help="largest")
    ap.add_argument("--k", type=int, default=10, help="clean neighbours per cell")
    ap.add_argument("--history", type=int, default=1, help="1 = the cells' firing history too, 0 = the shape alone")
    ap.add_argument("--sure", type=float, default=0.95, help="likelihood from which a spike is a cell's")
    ap.add_argument("--misfit", type=float, default=1.5, help="left over above this x the clean spikes' 99 %% quantile: fits no cell")
    ap.add_argument("--children", type=int, default=1, help="1 = tidy the children, 0 = the moved spikes as new children, the others as they were")
    ap.add_argument("--join-children", type=float, default=1.0, dest="join_children",
                    help="clean children of a unit and stretch within this many bands are joined (0 = none)")
    ap.add_argument("--join-grow", type=float, default=0.0, dest="join_grow",
                    help="--join-children: the band grows with the amplitude, by this share of it (fiber_bands; 0 = in noise alone)")
    ap.add_argument("--stretch-min", type=float, default=90.0, dest="stretch_min", help="time stretch of a child, min")
    ap.add_argument("--spkc", type=int, default=1, help="1 = write the stage's .spkc (fiber-spkc)")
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
    bad = [m for ok, m in ((a.min_unit >= MIN_REF and a.min_child >= 1, f"--min-unit >= {MIN_REF}, --min-child >= 1"),
                           (a.child_band > 0 and a.child_width >= 1 and a.child_split >= 0,
                            "--child-band above 0, --child-width 1 or more, --child-split 0 or more"),
                           (a.block_min > 0 and a.within_min >= 0 and a.stretch_min > 0,
                            "--block-min and --stretch-min above 0, --within-min 0 or more"),
                           (a.rivals >= 0 and a.near_band > 0 and a.k >= 1, "--rivals 0 or more, --near-band above 0, --k >= 1"),
                           (a.lag >= 0 and a.min_score > 0 and 0 < a.b_min < a.b_max,
                            "--lag 0 or more, --min-score above 0, --b-min above 0 and below --b-max"),
                           (0.5 < a.sure < 1 and a.misfit > 0 and a.join_children >= 0 and a.join_grow >= 0,
                            "--sure between 0.5 and 1, --misfit above 0, --join-children and --join-grow 0 or more"),
                           (all(v in (0, 1) for v in (a.history, a.children, a.spkc)), "--history, --children and --spkc 0 or 1")) if not ok]
    if bad:
        raise SystemExit(f"{PROG}: " + "; ".join(bad))
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or f"{tag}_sifted"
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    p = {k: nio.session_path(a.base, k, a.elec, variant=m, tag=tag) for k in ("clu", "clc", "clp")}
    if not os.path.exists(p["clu"]):
        raise SystemExit(f"{PROG}: no {p['clu']}")
    clu = np.asarray(nio.read_clu_file(p["clu"])[1], np.int64)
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
    if not len(spk) == len(clu) == len(res):
        raise SystemExit(f"{PROG}: .res {len(res):,}, .clu {len(clu):,}, .spk {len(spk):,} rows: not one sort")
    if os.path.exists(p["clc"]) and os.path.exists(p["clp"]):
        clc, clp = (np.asarray(nio.read_clu_file(p[k])[1], np.int64) for k in ("clc", "clp"))
    else:
        clc, clp = fas.hierarchy(clu, clu)
    if len(clc) != len(clu):
        raise SystemExit(f"{PROG}: {os.path.basename(p['clc'])} holds {len(clc):,} rows, the .clu {len(clu):,}")
    _, pairs, single = fco.known_cells(a.base, a.elec, tag, len(clu))
    times = res / sr
    r = sift(times, clu, spk, peak, clc=clc, named=pairs, sr=sr, min_unit=a.min_unit, min_child=a.min_child, child_band=a.child_band,
             child_width=a.child_width, child_split=a.child_split, block_min=a.block_min, within_min=a.within_min, rivals=a.rivals, near_band=a.near_band,
             lag=a.lag, min_score=a.min_score, b_min=a.b_min, b_max=a.b_max, k=a.k, history_on=bool(a.history), sure=a.sure,
             misfit=a.misfit, seed=a.seed, log=log)
    new = clu.copy()
    new[r["rows"]] = r["unit"]
    before, joined = len(np.unique(clc[clu > 1])), 0
    if a.children:
        clc, clp, joined = tidy(times, clu, new, clc, spk, peak, r, stretch_min=a.stretch_min, join=a.join_children, grow=a.join_grow)
    else:
        clc, clp = fco.moved_children(clu, new, clc, clp)
    path = nio.write_clu(a.base, a.elec, new, variant=m, tag=out)
    srw.carry(base, a.elec, tag, out)                             # the added rows of the input stage are this stage's
    nio.write_clu_file(nio.session_path(a.base, "clc", a.elec, variant=m, tag=out), clc)
    nio.write_clu_file(nio.session_path(a.base, "clp", a.elec, variant=m, tag=out), clp)
    own, manifest = membership(clu, new, r, pairs, single)
    had = len(single[0]) > 0 or pairs
    if had or manifest or os.path.exists(nio.session_path(a.base, "eap", a.elec, variant="", tag=out)):
        if not had:                                       # no record before: every unit's spikes name their unit
            q = np.flatnonzero(np.isin(new, r["units"]) & ~np.isin(np.arange(len(new)), r["rows"]))
            own = (np.r_[own[0], q], np.r_[own[1], new[q]])
        em = fdc.write_eap_membership(a.base, a.elec, parent_tag=out, n_spikes=len(clu), manifest=manifest, own=own, fresh=True)
        if em and a.spkc:
            try:
                from . import fiber_unmix as fum
            except ImportError:                           # pragma: no cover
                import fiber_unmix as fum
            fum._write_spkc(a.base, a.elec, new, out, m, nsamp, nchan, lambda s: log(s.replace("[unmix]", "[sift]", 1)))
    rep = write_table(nio.session_path(a.base, "sift", a.elec, variant=m, tag=out) + ".tsv", r, times)
    n, went = len(r["rows"]), int((r["unit"] != r["source"]).sum())
    if n:
        kinds = np.bincount(r["kind"], minlength=4)
        log(f"[sift] {n:,} noisy spikes: {kinds[0]:,} alone, {kinds[1]:,} with a second spike, {kinds[2]:,} unclear, {kinds[3]:,} fit no "
            f"cell; {went:,} went to another unit | weights: neighbours {r['weights'][0]:.1f}, history {r['weights'][1]:.2f}")
    if a.children:
        log(f"[sift] children: {before:,} -> {len(np.unique(clc[new > 1])):,} ({joined:,} clean ones joined to another)")
    log(f"[sift] wrote {os.path.basename(path)} (+ .clc/.clp) and {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
