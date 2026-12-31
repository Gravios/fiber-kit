#!/usr/bin/env python3
"""fiber-collide -- the second spikes inside kept clusters: a spike that is its unit plus another cell's.

Two spikes within a few samples of each other are one detection; the second spike is never a row of its own,
only part of the first one's waveform.  fiber-unmix explains the NOISE cluster's detections, fiber-place-collided
the spikes fiber-cluster set aside (a second spike 5 samples or more away).  fiber-collide fits every spike of
every kept cluster, down to a lag of 0.

    fiber-collide <session> <group> --clu-stage <tag> [--clu-method stderiv] [--out-tag <tag>_coll]
                  [--drift auto|<table>|none]

Per spike (raw windows in noise SD), per time block (`--bucket-s`):

  1. ITS UNIT ALONE.  The unit is its CHILDREN that fire then (.clc leaves with `--min-child` spikes within
     `--within-min`; the `--max-children` largest, the median of the `--child-n` spikes nearest in time each) and the
     median of its `--local-n` spikes nearest in time (nearest in the probe's position with a drift table).  One size
     (about 1) and one shift; the shape that leaves least is the spike's.
  2. A SECOND SPIKE OF A KNOWN CELL: the same plus the local median of another unit that fires then, at a lag of up to
     `--lag` samples (steps of half a sample), its size about 1 (`--b-min`..`--b-max`).  score = ln(left by the unit alone / left by both) x
     the second spike's size (at most 1): a clean spike asks for a second spike of about a quarter, a collision for a
     whole one.
  3. A SECOND SPIKE OF ANY CELL (`--any-cell`): one time, one shape per channel out of those the units' own medians
     show (--n-shapes), any size on each channel.  It finds a partner the sort does not have.
  4. ANOTHER UNIT ALONE (`--mislabeled`): a spike that another unit's children fit much better than its own unit's.

Accepted as a collision: the score is above the LIMIT, one for the whole group: the median over the units of the
`--null-q` quantile the same search reaches on a NULL, each spike's residual played backwards (its noise and power
stay, no real spike in it lines up with a template), and at least `--min-score`.  One limit and not one per
unit: in a cluster that holds many collisions a limit of its own would hide them.  Where the known cell leaves much
more than any cell would (`--unnamed-gap`), or no known cell passes and any cell does, the second spike is UNNAMED.

TWO CELLS IN ONE CLUSTER: a cluster that has no cell of its own, only two others firing together, is named, and is nobody's partner.
Either its median is two other units' medians added, or, where other spikes blur that median, its clean spikes show it: a larger unit
is silent around them (it fires IN them, so it has no spike 1-2 ms away), and most of their children are that unit plus one other.
Its spikes go to the LARGER of the two cells, with the smaller one as the partner, where the two leave no more of the spike than the
cluster's own shapes do (`--move-two-cells`); the known collisions among them too, and a pair that named the cluster names its
cells.  The rest is no cell's: it goes to the reserved cluster of the collided spikes that have no unit (16777215) and names none.

SPIKES WITHOUT A UNIT (`--give-back`): that cluster, as fiber-place-collided left it and with the rest above, is asked once more against the finished units.  A spike that
two units explain much better than one, and than two of which the second is turned round (its channels reversed: what two shapes gain by their
freedom alone), goes to the larger with the smaller as its partner; one that a single unit explains, and no other as well, goes back to it.  The
timing has the last word per unit.  The others stay.  No other spike changes its cluster.

Collisions the input stage's .eap already names (fiber-place-collided) are kept as they are and are in no template.

Writes the stage <out>: its .clu/.clc/.clp (the sort, with the moved spikes and their children under their new unit), its .eap (made anew: every fitted row its
own unit's class at its shift, a collision row also the partner's class at its lag; the rows the input stage's .eap
names and this fit does not touch keep their cells; .tcl classes shared with the session), the sparse .spkc of each
waveform space (fiber-spkc: the collision rows less the partner), <base>.collide.<method>.<g>.<out>.tsv (the collisions;
partner -1 = unnamed, which the .eap cannot hold) and <base>.mislabeled.<method>.<g>.<out>.tsv (spikes another unit fits
better: a list, nothing is moved).  The partners' hidden spikes are not rows yet.
"""
import argparse
import os
import shutil
import sys

import numpy as np

try:
    from . import config as cfgmod, neuro_io as nio, fiber_decollide as fdc, morpho_drift as mdr, fiber_chunks as fch
    from . import fiber_spkc as fsp
except ImportError:                                   # pragma: no cover - script use
    import config as cfgmod
    import neuro_io as nio, fiber_decollide as fdc, morpho_drift as mdr, fiber_chunks as fch
    import fiber_spkc as fsp

try:
    from . import stage_rows as srw
except ImportError:                                       # pragma: no cover - script use
    import stage_rows as srw

PROG = "fiber-collide"
_KNOBS = {
    "FK_COLLIDE_MIN_UNIT": ("min_unit", int), "FK_COLLIDE_LAG": ("lag", int), "FK_COLLIDE_NULL_Q": ("null_q", float),
    "FK_COLLIDE_MIN_SCORE": ("min_score", float), "FK_COLLIDE_MAX_CHILDREN": ("max_children", int),
    "FK_COLLIDE_ANY_CELL": ("any_cell", int), "FK_COLLIDE_MISLABELED": ("mislabeled", float),
    "FK_COLLIDE_MOVE_TWO_CELLS": ("move_two", int), "FK_COLLIDE_GIVE_BACK": ("give_back", int), "FK_COLLIDE_SPKC": ("spkc", int),
}
STEP = 0.5                    # samples between two shifts tried
SIZE_SD = 0.15                # spread of a spike's size about its unit's median (own and partner)
MIN_INSIDE = 0.8              # least share of a second spike's energy inside the window
BATCH, NULL_CAP = 4096, 1500  # rows fitted at once; rows per unit played backwards
MIN_LOCAL = 20                # a partner has this many spikes within --within-min of the time
GATE_PAIR, GATE_ANY = 1.1, 1.3    # a second spike is looked for in rows that leave this x the usual rest
MISLABELED = 0.4                                                          # default of --mislabeled
MOVE_LEFT, MOVE_TAIL = 1.1, 0.01   # a spike of a two-cell cluster is its two cells when they leave at most this x its own
                              # cluster, and no more than all but this share of the larger unit's own spikes leave
TWO_LEFT, TWO_RATIO, TWO_SIZE = 0.03, 3.0, 0.7   # a two-cell cluster: left by two units, by one / by two, smaller size
SILENT, SILENT_MIN = 0.35, 10.0   # a unit is silent around a cluster: its spikes 1-2 ms away over the expected, at least so many expected
KID_LEFT, KID_RATIO, KID_SHARE = 0.05, 2.5, 0.5   # ... and its children: the first two as TWO_*, and the share of the clean spikes in them
KID_CAP = 600                 # spikes of a child's median
BEAM = 60                     # set_aside(): first shapes tried with every second one
ASIDE_GAIN, ASIDE_TURNED = 0.4, 0.1   # a spike without a unit is two units' when they leave e^this times less than any one alone, and
                              # than two of which the second is turned round
ASIDE_NEXT, ASIDE_SIZE = 0.1, 0.75    # ... one unit's when any other leaves e^this times more, at least so large
ASIDE_LEFT = 1.3              # ... and either leaves at most this x what 1 - MOVE_TAIL of the unit's own spikes do


def moved(T, shifts):
    """(len(shifts), nsamp * nchan): the template T (nsamp, nchan) at each shift (samples later, fractions too)."""
    return np.stack([fsp.shifted(T, float(s)) for s in shifts]).reshape(len(shifts), -1).astype(np.float32)


def noise_sd(spk, rng, cap=20000):
    """(nchan,) SD of the signal at the windows' first five samples (MAD)."""
    q = np.sort(rng.choice(len(spk), min(cap, len(spk)), replace=False))
    w = np.asarray(spk[q], np.float32)[:, :5]
    return np.maximum(1.4826 * np.median(np.abs(w - np.median(w, axis=(0, 1))), axis=(0, 1)), 1e-6)


def unit_shapes(rows, times, clc, get, tc, *, local_n=300, child_n=100, within=600.0, min_child=30, max_children=5,
                shift=None):
    """The shapes of one unit at time tc: [the median of its local_n rows nearest in time (nearest in drift with
    `shift`), then the medians of its children that fire within `within` seconds].  get(rows) -> windows."""
    t = times[rows]
    dt = np.abs(t - tc)
    key = dt if shift is None else np.abs(shift(t) - float(shift(np.array([tc]))[0])) * 1e6 + dt
    k = min(local_n, len(rows))
    out = [np.median(get(np.sort(rows[np.argpartition(key, k - 1)[:k]])), 0)]
    if clc is None or max_children < 1:
        return out
    r, d = rows[dt <= within], dt[dt <= within]
    ids, n = np.unique(clc[r], return_counts=True)
    o = np.argsort(-n, kind="stable")[:max_children]
    o = o[n[o] >= min_child]
    if len(o) == 1 and n[o[0]] == len(r):                # one child that is all of the unit there: the same median
        return out
    for c in ids[o]:
        m = clc[r] == c
        q, e = r[m], d[m]
        k = min(child_n, len(q))
        out.append(np.median(get(np.sort(q[np.argpartition(e, k - 1)[:k]])), 0))
    return out


def fit_own(x, x2, H, k):
    """Each window of x (n, D) as one shape at the shifts H (s, D), its size near 1 (k = 1 / SIZE_SD^2).
    -> (what is left, the shift's index, the size)."""
    hh = (H * H).sum(1)
    hx = x @ H.T
    g = (hx + k) / (hh + k)
    c = x2[:, None] - 2 * g * hx + g * g * hh + (g - 1) ** 2 * k
    j = c.argmin(1)
    i = np.arange(len(x))
    return c[i, j], j, g[i, j]


def _near(js, n):
    """(rows, shift index) for every shift within one step of each row's own."""
    for d in (-1, 0, 1):
        v = np.clip(js + d, 0, n - 1)
        for w in np.unique(v):
            yield np.flatnonzero(v == w), w


def fit_pair(x, x2, H, js, P, pp, px, ok, k):
    """The same plus one column of the bank P (K, D), both sizes near 1.  px = x @ P.T.
    -> (left, column, own size, partner's size)."""
    n = len(x)
    best, col, a, b = np.full(n, np.inf), np.zeros(n, int), np.zeros(n), np.zeros(n)
    for i, w in _near(js, len(H)):
        h = H[w]
        hh, hp, hx, q = float(h @ h) + k, P @ h, (x[i] @ h + k)[:, None], px[i] + k
        den = hh * (pp + k) - hp ** 2
        g = (hx * (pp + k) - q * hp) / den
        s = (q * hh - hx * hp) / den
        c = x2[i][:, None] + 2 * k - g * hx - s * q
        c[:, ~ok] = np.inf
        j = c.argmin(1)
        z = np.arange(len(i))
        o = c[z, j] < best[i]
        ii = i[o]
        best[ii], col[ii], a[ii], b[ii] = c[z, j][o], j[o], g[z, j][o], s[z, j][o]
    return best, col, a, b


def fit_any(X, x2, H, js, B, nb, k):
    """The same plus a second spike of any cell: one atom of B (m, nsamp) at any size >= 0 on each channel.
    X (n, nsamp, nchan).  -> (left, atom, its depth on the deepest channel)."""
    n, ns, nc = X.shape
    best, atom, depth = np.full(n, np.inf), np.zeros(n, int), np.zeros(n)
    BX = np.einsum("ntc,mt->nmc", X, B, optimize=True)
    for i, w in _near(js, len(H)):
        h = H[w].reshape(ns, nc)
        ph, hh = B @ h, float((h * h).sum())
        hx = X[i].reshape(len(i), -1) @ h.ravel()
        g = (hx[:, None] + k - np.einsum("nmc,mc->nm", BX[i], ph) / nb) / (hh + k - (ph * ph).sum(1) / nb)
        a = np.maximum(BX[i] - g[:, :, None] * ph[None], 0) / nb[None, :, None]
        c = (x2[i][:, None] - 2 * g * hx[:, None] + g * g * hh + (g - 1) ** 2 * k - (a * a * nb[None, :, None]).sum(2))
        j = c.argmin(1)
        z = np.arange(len(i))
        o = c[z, j] < best[i]
        ii = i[o]
        best[ii], atom[ii], depth[ii] = c[z, j][o], j[o], a[z, j][o].max(1)
    return best, atom, depth


def shape_atoms(medians, lags, peak, n_shapes=16, min_depth=4.0, seed=0):
    """The one-channel shapes the units' medians show (channels `min_depth` noise SD deep or more; k-means), depth 1,
    the trough at sample `peak` + each lag.  -> (atoms (m, nsamp), their lags)."""
    from sklearn.cluster import KMeans
    ns = medians[0].shape[0]
    W = []
    for m in medians:
        for c in np.flatnonzero(-m[2:-2].min(0) >= min_depth):
            w = m[:, c]
            p = int(w[2:-2].argmin()) + 2
            W.append(fsp.shifted((w / -w[p])[:, None], peak - p)[:, 0])
    if not W:
        return np.zeros((0, ns), np.float32), np.zeros(0)
    W = np.array(W)
    C = KMeans(min(n_shapes, len(np.unique(W, axis=0))), n_init=4, random_state=seed).fit(W).cluster_centers_
    A = np.concatenate([np.stack([fsp.shifted(c[:, None], float(s))[:, 0] for s in lags]) for c in C]).astype(np.float32)
    keep = (A ** 2).sum(1) >= MIN_INSIDE * np.repeat((C ** 2).sum(1), len(lags))
    return A[keep], np.tile(np.asarray(lags, float), len(C))[keep]


def _bank(shapes, units, lags):
    """Every unit's local median at every lag: (P (K, D), their energies, their unit, inside enough)."""
    P = np.concatenate([moved(shapes[u][0], lags) for u in units])
    pp = (P ** 2).sum(1)
    full = np.repeat([float((shapes[u][0] ** 2).sum()) for u in units], len(lags))
    return P, pp, np.repeat(units, len(lags)), pp >= MIN_INSIDE * np.maximum(full, 1e-12)


def refractory(ta, tb, near=(0.001, 0.002), far=(0.010, 0.030)):
    """Pairs of two trains `near` seconds apart: (seen, expected from the pairs `far` apart)."""
    tb = np.sort(tb)
    cnt = lambda lo, hi: int(sum((np.searchsorted(tb, ta + b) - np.searchsorted(tb, ta + a)).sum()      # noqa: E731
                                 for a, b in ((lo, hi), (-hi, -lo))))
    return cnt(*near), cnt(*far) * (near[1] - near[0]) / (far[1] - far[0])


def _pair_by_unit(m, H, js, P, pp, ok, K, k):
    """One window m (D,) as the shape at shifts H plus ONE of K units of the bank (P: K units x lags, D), sizes near 1.
    -> per unit (left, lag index, the smaller size, the index of the shape's shift)."""
    left, at, size, own = np.full(K, np.inf), np.zeros(K, int), np.zeros(K), np.full(K, js)
    q = P @ m + k
    z = np.arange(K)
    for w in {max(js - 1, 0), js, min(js + 1, len(H) - 1)}:
        h = H[w]
        hh, hp, hx = float(h @ h) + k, P @ h, float(h @ m) + k
        den = hh * (pp + k) - hp ** 2
        g, s = (hx * (pp + k) - q * hp) / den, (q * hh - hx * hp) / den
        c = np.where(ok, float(m @ m) + 2 * k - g * hx - s * q, np.inf).reshape(K, -1)
        j = c.argmin(1)
        o = c[z, j] < left
        left[o], at[o] = c[z, j][o], j[o]
        size[o] = np.minimum(g, s).reshape(K, -1)[z, j][o]
        own[o] = w
    return left, at, size, own


def two_cell_clusters(blocks, units, count, trains, lags, own_shifts, top=8):
    """Clusters that are two other units firing together: over the time blocks, the cluster's median is one unit's
    plus another's at a lag, both near their whole size (TWO_SIZE), with at most TWO_LEFT of its energy left and
    TWO_RATIO x less than one unit leaves; it has fewer spikes than either; and it is as refractory with both as one
    cell (where that can be tested).  blocks: {unit: its shapes} per block; the `top` units closest to the cluster are
    tried as the first.  -> [(cluster, larger, smaller, where the larger and the smaller are (samples from the cluster's
    spikes), left by two, left by one)], the last two shares of its energy."""
    k, K = 1.0 / SIZE_SD ** 2, len(units)
    M = [np.stack([S[u][0].ravel() for u in units]) for S in blocks]
    banks = [_bank(S, units, lags) for S in blocks]
    H = [[moved(S[u][0], own_shifts) for u in units] for S in blocks]
    energy = np.mean([(m * m).sum(1) for m in M], 0)
    one, js = np.zeros((K, K)), np.zeros((len(blocks), K, K), int)       # cluster, the unit alone
    for b, m in enumerate(M):
        for i in range(K):
            e, js[b, :, i], _ = fit_own(m, (m * m).sum(1), H[b][i], k)
            one[:, i] += e
    np.fill_diagonal(one, np.inf)
    out = []
    for n, u in enumerate(units):
        best = (np.inf,)
        for i in np.argsort(one[n])[:top]:
            if not np.isfinite(one[n, i]) or count[units[i]] <= count[u]:
                continue
            left, size, lag, own = np.zeros(K), np.full(K, np.inf), np.zeros(K), np.zeros(K)
            for b, (P, pp, _, ok) in enumerate(banks):
                c, at, s, w = _pair_by_unit(M[b][n], H[b][i], js[b, n, i], P, pp, ok, K, k)
                left, size = left + c, np.minimum(size, s)
                lag, own = lag + lags[at] / len(blocks), own + own_shifts[w] / len(blocks)
            for j in range(K):
                if j in (n, i) or count[units[j]] <= count[u]:
                    left[j] = np.inf
            j = int(np.argmin(left))
            if left[j] < best[0]:
                best = (left[j], i, j, size[j], own[j], lag[j])
        tot = energy[n] * len(blocks)
        if not (np.isfinite(best[0]) and best[0] <= TWO_LEFT * tot and one[n].min() >= TWO_RATIO * best[0] and best[3] >= TWO_SIZE):
            continue
        i, j, at_i, at_j = best[1], best[2], float(best[4]), float(best[5])
        seen, expected = np.sum([refractory(trains[u], trains[units[v]]) for v in (i, j)], axis=0)
        if expected >= 5 and seen > 0.5 * expected:
            continue
        if energy[j] > energy[i]:
            i, j, at_i, at_j = j, i, at_j, at_i
        out.append((u, units[i], units[j], at_i, at_j, float(best[0] / tot), float(one[n].min() / tot)))
    return out


def two_cell_children(blocks, centers, units, good, times, trains, clc, get, lags, own_shifts, known=None, min_child=30, top=1):
    """Clusters that are two other units firing together, by their clean spikes and children (two_cell_clusters asks the median, which
    other spikes blur).  A larger unit is SILENT around the clean spikes `good`; and children with KID_SHARE of the clean spikes
    are that unit plus one other (which one may differ from child to child), both near their whole size.  Silent alone is not enough:
    two pieces of one cell are silent around each other too, but one unit explains them.  `known` {cluster: its two units}: clusters
    already known as two cells, no unit's part; their children are asked for further pairs with either.  The ones found here join
    them and the rest is asked again.
    blocks: {unit: its shapes} at the times `centers`.  -> {cluster: [(cluster, larger, smaller, where the larger and the smaller are,
    left by two, left by one, clean spikes, the silent unit), ...]}, the pair with the most spikes first (of a known one: the further pairs)."""
    k, out, rng = 1.0 / SIZE_SD ** 2, {}, np.random.default_rng(0)
    kids, known = {}, known or {}

    def children(u):
        if u not in kids:
            r, kids[u] = good[u], []
            ids, n = np.unique(clc[r], return_counts=True)
            for c in ids[n >= min_child]:
                q = r[clc[r] == c]
                p = q if len(q) <= KID_CAP else np.sort(rng.choice(q, KID_CAP, replace=False))
                m = np.median(get(p), 0).ravel()
                kids[u].append((len(q), len(p), m, int(np.abs(centers - np.median(times[q])).argmin())))
        return kids[u]

    def pairs_of(u, v, others):
        """The children of u that are v plus one of `others`: [entries], the clean spikes in them, all clean spikes asked."""
        pairs, total = {}, 0
        for n, used, m, b in children(u):
            total += n
            S, e0 = blocks[b], float(m @ m)
            one = min(float(fit_own(m[None], np.array([e0]), moved(S[w][0], own_shifts), k)[0][0]) for w in others)
            P, pp, _, ok = _bank(S, others, lags)
            H, z = moved(S[v][0], own_shifts), np.arange(len(others))
            # every shift of v (each call tries three): a strong partner pulls the one v has alone
            tries = [np.stack(_pair_by_unit(m, H, js, P, pp, ok, len(others), k)) for js in range(1, len(H) + 1, 3)]
            left, at, size, own = np.stack(tries)[np.argmin([q[0] for q in tries], 0), :, z].T
            at, own = at.astype(int), own.astype(int)
            left[others.index(v)] = np.inf
            left[size < TWO_SIZE] = np.inf
            j = int(left.argmin())
            if left[j] <= KID_LEFT * e0 + 0.5 * np.pi * len(m) / used and one >= KID_RATIO * left[j]:      # + a median's own noise
                pairs.setdefault(others[j], []).append((n, own_shifts[own[j]], lags[at[j]], left[j] / e0, one / e0, b))
        res = []
        for w, q in pairs.items():
            n = np.array([z[0] for z in q], float)
            at_v, at_w, two, one = (float(np.average([z[i] for z in q], weights=n)) for i in (1, 2, 3, 4))
            size = [np.mean([(blocks[z[5]][x][0] ** 2).sum() for z in q]) for x in (v, w)]
            big = (v, w, at_v, at_w) if size[0] >= size[1] else (w, v, at_w, at_v)
            res.append((u, *big, two, one, int(n.sum()), v))
        return sorted(res, key=lambda z: -z[7]), sum(z[7] for z in res), total

    while True:
        gone, new = set(known) | set(out), {}
        for u in units:
            if u in gone:
                continue
            quiet = []
            for v in units:
                if v != u and v not in gone and len(trains[v]) > len(trains[u]):
                    seen, expected = refractory(times[good[u]], trains[v])
                    if expected >= SILENT_MIN and seen <= SILENT * expected:
                        quiet.append((seen / expected, v))
            others = [v for v in units if v != u and v not in gone]
            for _, v in sorted(quiet)[:top]:
                q, inside, total = pairs_of(u, v, others)
                if total and inside >= KID_SHARE * total:
                    new[u] = q
                    break
        if not new:
            break
        out.update(new)
    others = [v for v in units if v not in known and v not in out]
    for u, two in known.items():
        have = {frozenset(two)}
        for v in two:
            if v in others:
                for q in pairs_of(u, v, others)[0]:
                    if frozenset(q[1:3]) not in have:
                        have.add(frozenset(q[1:3]))
                        out.setdefault(u, []).append(q)
    return out


def _most(r, blk, get, shapes, u, shifts, k, first=False):
    """What all but MOVE_TAIL of the unit's own spikes r leave of themselves, per point (first: by the local median alone)."""
    r = r[np.unique(np.linspace(0, len(r) - 1, min(len(r), 6000)).astype(int))]
    left = []
    for b in np.unique(blk[r]):
        x = get(r[blk[r] == b])
        x = x.reshape(len(x), -1)
        S = shapes[b][u][:1] if first else shapes[b][u]
        left.append(np.min([fit_own(x, (x * x).sum(1), moved(m, shifts), k)[0] for m in S], 0) / x.shape[1])
    return float(np.quantile(np.concatenate(left), 1 - MOVE_TAIL))


def split_two_cells(rows, own_rows, blk, named, get, shapes, two, lags, own_shifts, b_min, b_max):
    """The spikes of the two-cell clusters as their two cells (`two`: a cluster may be there with several pairs; the one that
    leaves least of a spike is the spike's).  rows: every spike of those clusters, own_rows: the
    units' spikes that are in no known collision, blk every spike's time block, named {row: [(unit, lag), ...]} what the .eap says of it.  A spike goes to the LARGER cell when
      * the two cells at a lag, both near their whole size, leave at most MOVE_LEFT x what its own cluster's shapes leave: the
        smaller cell is its second spike; or
      * the larger cell alone does, near its whole size: no second spike;
    and what is left is no more than all but MOVE_TAIL of the larger unit's own spikes leave.  Any other spike stays in its
    cluster here (collide takes them out of it).  A third unit the .eap names (fiber-place-collided) is taken off before, where its
    shape is known, and stays named.  -> list of dicts row, source, own, own_shift, a, partner (-1), lag, b, rest, rest2, score,
    third [(unit, lag)]."""
    k, out = 1.0 / SIZE_SD ** 2, []
    most = {big: _most(own_rows[big], blk, get, shapes, big, own_shifts, k) * get(rows[two[0][0]][:1]).size for big in {q[1] for q in two}}
    cells = {}
    for q in two:
        cells.setdefault(q[0], []).append(q[1:4])
    for u, duos in cells.items():
        its = {u}.union(*(q[:2] for q in duos))
        for b in np.unique(blk[rows[u]]):
            r = rows[u][blk[rows[u]] == b]
            S = shapes[b]
            W, third = get(r), []
            for i, row in enumerate(r):
                more = []
                for x, d in named.get(int(row), ()):
                    if x in its:
                        continue                                          # one of its cells again: the fit below places it
                    if x in S and x not in cells:
                        f = fsp.fit_partner(W[i], S[u][0], S[x][0], d)
                        if f["accepted"]:
                            W[i] -= np.float32(f["amp"]) * fsp.shifted(S[x][0], f["shift"])
                    more.append((x, d))
                third.append(more)
            D = W[0].size
            x = W.reshape(len(r), -1)
            x2 = (x * x).sum(1)
            mine = np.min([fit_own(x, x2, moved(m, own_shifts), k)[0] for m in S[u]], 0)
            e1, e2 = np.full(len(r), np.inf), np.full(len(r), np.inf)
            at1, a1, at2, lag, a2, b2 = (np.zeros(len(r)) for _ in range(6))
            to1, to2, with2 = (np.full(len(r), -1) for _ in range(3))
            for big, small, at_big in duos:
                near = own_shifts + np.rint(at_big / STEP) * STEP         # the larger cell's place in this cluster's spikes
                P, pp, _, ok = _bank(S, [small], lags)
                px = x @ P.T
                for m in S[big]:
                    H = moved(m, near)
                    e, js, g = fit_own(x, x2, H, k)
                    o = e < e1
                    e1[o], at1[o], a1[o], to1[o] = e[o], near[js[o]], g[o], big
                    for i, h in enumerate(H):                              # every shift: a strong partner pulls the one it has alone
                        c, col, ga, gb = fit_pair(x, x2, h[None], np.zeros(len(r), int), P, pp, px, ok, k)
                        o = c < e2
                        e2[o], at2[o], lag[o], a2[o], b2[o], to2[o], with2[o] = c[o], near[i], lags[col[o]], ga[o], gb[o], big, small
            tail = lambda to: np.array([most.get(int(v), np.inf) for v in to])        # noqa: E731
            whole = lambda v: (v >= b_min) & (v <= b_max)                              # noqa: E731
            both = (e2 <= np.minimum(MOVE_LEFT * mine, tail(to2))) & whole(b2) & whole(a2)
            alone = ~both & (e1 <= np.minimum(MOVE_LEFT * mine, tail(to1))) & whole(a1)
            for i in np.flatnonzero(both | alone):
                p = bool(both[i])
                out.append(dict(row=int(r[i]), source=int(u), own=int(to2[i] if p else to1[i]), own_shift=float(at2[i] if p else at1[i]),
                                a=float(a2[i] if p else a1[i]), partner=int(with2[i]) if p else -1, lag=float(lag[i]) if p else 0.0,
                                b=float(b2[i]) if p else 0.0, rest=float(e1[i] / D), rest2=float(e2[i] / D),
                                score=float(np.log(e1[i] / e2[i]) * min(max(b2[i], 0), 1)) if p else 0.0, third=third[i]))
    return out


def set_aside(rows, own_rows, blk, get, shapes, units, lags, b_min, b_max, there=None):
    """The spikes without a unit (the reserved cluster of the collided ones) fitted as one unit's spike, and as two units' added.  No unit
    is given here, so any may be the first: the BEAM best shapes alone, each with every unit at every lag beside it; the same again with
    the second shape's channels REVERSED, which no cell looks like: what two spikes gain by their freedom alone.
    rows: the spikes, own_rows {unit: its spikes in no known collision}, blk every spike's time block, there(block): the units that fire then
    (default: all).
    -> dict of arrays, a row each: unit, at, size, left (one unit); next (left by the best OTHER unit alone); big, small (the larger and the
    smaller by energy, -1: no pair), at_big, at_small, size_big, size_small, left2 (two units); turned (two, the second reversed); all left per point; and usual, usual2:
    what 1 - MOVE_TAIL of the unit's, and of the larger's, own spikes leave at most."""
    k, n = 1.0 / SIZE_SD ** 2, len(rows)
    out = {q: np.full(n, np.inf) for q in ("left", "next", "left2", "turned", "usual", "usual2")}
    out.update({q: np.zeros(n) for q in ("at", "size", "at_big", "at_small", "size_big", "size_small")})
    out.update({q: np.full(n, -1) for q in ("unit", "big", "small")})
    most = {u: _most(own_rows[u], blk, get, shapes, u, lags[np.abs(lags) <= 2], k, first=True) for u in units}
    every, L = units, len(lags)
    for b in np.unique(blk[rows]):
        z = np.flatnonzero(blk[rows] == b)
        S = shapes[b]
        units = every if there is None else there(b)
        K = len(units)
        if K < 2:
            continue
        P, pp, uid, ok = _bank(S, units, lags)
        X = get(rows[z])
        ns, nc = X.shape[1:]
        X = X.reshape(len(z), -1)
        T = P.reshape(-1, ns, nc)[:, :, ::-1].reshape(len(P), -1)
        G, GT = P @ P.T, P @ T.T
        x2, Q, QT = (X * X).sum(1), X @ P.T, X @ T.T
        g = (Q + k) / (pp + k)
        one = x2[:, None] - 2 * g * Q + g * g * pp + (g - 1) ** 2 * k
        one[:, ~ok] = np.inf
        per = one.reshape(len(z), K, L)
        energy = np.array([float((S[u][0] ** 2).sum()) for u in units])
        for a, i in enumerate(z):
            j = int(one[a].argmin())
            best = per[a].min(1)
            out["unit"][i], out["at"][i], out["size"][i], out["left"][i] = uid[j], lags[j % L], g[a, j], one[a, j] / X.shape[1]
            out["next"][i], out["usual"][i] = np.partition(best, 1)[1] / X.shape[1], most[uid[j]]
            c = (np.argpartition(per[a], 3, 1)[:, :4] + np.arange(K)[:, None] * L).ravel()
            c = c[np.argsort(one[a][c], kind="stable")[:BEAM]]
            found = []
            for M, q in ((G, Q[a]), (GT, QT[a])):
                hh, aa, hp = pp[c][:, None] + k, pp[None] + k, M[c]
                hx, qx = Q[a][c][:, None] + k, q[None] + k
                den = hh * aa - hp * hp
                u, v = (hx * aa - qx * hp) / den, (qx * hh - hx * hp) / den
                e = x2[a] + 2 * k - u * hx - v * qx
                e[~(ok[None] & (uid[c][:, None] != uid[None]) & (u >= b_min) & (u <= b_max) & (v >= b_min) & (v <= b_max))] = np.inf
                m, w = divmod(int(e.argmin()), e.shape[1])
                found.append((float(e[m, w]) / X.shape[1], c[m], w, u[m, w], v[m, w]))
            out["turned"][i] = found[1][0]
            e, m, w, u, v = found[0]
            if np.isfinite(e):
                if energy[w // L] > energy[m // L]:
                    m, w, u, v = w, m, v, u
                out["left2"][i], out["big"][i], out["small"][i], out["usual2"][i] = e, uid[m], uid[w], most[uid[m]]
                out["at_big"][i], out["at_small"][i], out["size_big"][i], out["size_small"][i] = lags[m % L], lags[w % L], u, v
    return out


def given_back(rows, fit, clu, times, trains):
    """Which of set_aside()'s spikes go to a unit: the pairs to the larger with the smaller as the partner, the single ones to their unit;
    dicts as split_two_cells gives.  The pairs are of many kinds, a few spikes each, so the timing is asked of all that name a unit
    as the larger, as the smaller or alone: where the unit fired in them it is silent around them (heard())."""
    with np.errstate(divide="ignore", invalid="ignore"):
        gain, turned = np.log(fit["left"] / fit["left2"]), np.log(fit["turned"] / fit["left2"])
        other = np.log(fit["next"] / fit["left"])
    pair = (fit["big"] >= 0) & (gain >= ASIDE_GAIN) & (turned >= ASIDE_TURNED) & (fit["left2"] <= ASIDE_LEFT * fit["usual2"])
    one = ~pair & (fit["unit"] >= 0) & (other >= ASIDE_NEXT) & (fit["size"] >= ASIDE_SIZE) & (fit["size"] <= 1 / ASIDE_SIZE ** 1.5) \
        & (fit["left"] <= ASIDE_LEFT * fit["usual"])
    out = []
    for i in np.flatnonzero(pair | one):
        q = dict(row=int(rows[i]), source=int(clu[rows[i]]), rest=float(fit["left"][i]), rest2=float(min(fit["left2"][i], 1e9)), third=[])
        if pair[i]:
            q.update(own=int(fit["big"][i]), own_shift=float(fit["at_big"][i]), a=float(fit["size_big"][i]), partner=int(fit["small"][i]),
                     lag=float(fit["at_small"][i]), b=float(fit["size_small"][i]), score=float(gain[i] * min(fit["size_small"][i], 1)))
        else:
            q.update(own=int(fit["unit"][i]), own_shift=float(fit["at"][i]), a=float(fit["size"][i]), partner=-1, lag=0.0, b=0.0, score=0.0)
        out.append(q)
    for role in ("own", "partner"):
        kept = heard([dict(source=q["partner"] >= 0, own=q[role], partner=-1, row=q["row"]) for q in out], times, trains)
        kept = {q["row"] for q in kept}
        out = [q for q in out if q["row"] in kept or (role == "partner" and q["partner"] < 0)]
    return out


def heard(moves, times, trains):
    """The moves whose cells the timing bears out.  The moved spikes of a cluster with the same unit and partner are asked together:
    where a cell of theirs would have SILENT_MIN spikes 1-2 ms from them by chance and has more than half of that, it did not fire
    in them, and they are not moved.  trains {unit: its times, sorted}."""
    groups = {}
    for q in moves:
        groups.setdefault((q["source"], q["own"], q["partner"]), []).append(q)
    out = []
    for (_, own, partner), g in groups.items():
        r = np.sort(times[[q["row"] for q in g]])
        near = [refractory(r, trains[v]) for v in (own, partner) if v in trains]
        if not any(expected >= SILENT_MIN and seen > 0.5 * expected for seen, expected in near):
            out += g
    return out


def collide(times, clu, spk, *, clc=None, taken=None, sr=32552.0, lag=10, own_shift=2, b_min=0.6, b_max=1.5, null_q=0.995,
            min_score=0.4, min_unit=200, local_n=300, child_n=100, min_child=30, max_children=5, within_min=10.0,
            bucket_s=300.0, skip=(0, 1), shift=None, any_cell=True, unnamed_gap=0.3, mislabeled=MISLABELED, n_shapes=16, seed=0,
            move_two=True, give_back=True, named=None, unsure=None, log=None):
    """The collision fit of a sort.  times (s), clu, spk (N, nsamp, nchan) raw; clc the children; taken (N,) bool: rows
    already known as collisions, neither fitted nor in a template; unsure (N,) bool: rows fitted but in no template (a child of
    collisions would explain them, and hide them); named {row: [(unit, lag), ...]}: what the taken ones are.  With
    move_two the spikes of a two-cell cluster go to the larger of its two cells (split_two_cells), the known collisions among
    them too; what is left of such a cluster is in `leftover` and is fitted as no unit's.  With give_back these and the reserved cluster of
    collided spikes without a unit go back to a unit where one or two explain them (set_aside, given_back).  Returns dict: units, two_cell (its main pair),
    spelled {two-cell cluster: [(cell, where)]}, leftover (rows), aside (the rows
    that were without a unit), back (those of them that got one), third {row: [(unit, lag)]}, limit, limit_any, and per fitted row (`rows`): own (a
    moved spike's new unit), source (its cluster in the sort), own_shift, a, partner, lag, b, score, rest (left by the unit alone, noise variances),
    rest2, any_score, any_lag, any_depth, other, rest_other, and accepted / unnamed / mislabeled."""
    log = log or (lambda m: None)
    clu, times = np.asarray(clu), np.asarray(times, float)
    clc = None if clc is None else np.asarray(clc)
    free = np.ones(len(clu), bool) if taken is None else ~np.asarray(taken, bool)
    ids, cnt = np.unique(clu[free], return_counts=True)
    units = [int(u) for u, n in zip(ids, cnt) if int(u) not in set(skip) and not fch.is_reserved(u) and n >= min_unit]
    if len(units) < 2:
        raise ValueError("fewer than two units with --min-unit spikes: nothing can collide")
    of = {u: np.flatnonzero((clu == u) & free) for u in units}
    count = {u: len(r) for u, r in of.items()}
    good = dict(of)                                                    # the spikes a unit's shapes are made of
    if unsure is not None:
        for u, r in of.items():
            q = r[~np.asarray(unsure, bool)[r]]
            good[u] = q if len(q) >= min_unit else r
    ns, nc = spk.shape[1:]
    D = ns * nc
    rng = np.random.default_rng(seed)
    sd = noise_sd(spk, rng)
    get = lambda r: np.asarray(spk[r], np.float32) / sd                # noqa: E731
    k = 1.0 / SIZE_SD ** 2
    t0, T = float(times.min()), float(times.max() - times.min()) + 1e-6
    nbk = max(int(np.ceil(T / bucket_s)), 1)
    centers = t0 + (np.arange(nbk) + 0.5) * (T / nbk)
    lags, own_shifts = np.arange(-lag, lag + 1e-9, STEP), np.arange(-own_shift, own_shift + 1e-9, STEP)
    log(f"[collide] {len(units)} units, {nbk} blocks of {T / nbk:.0f} s; a unit is the median of its {local_n} spikes "
        + ("nearest in drift" if shift is not None else "nearest in time")
        + (f" and of its children there (up to {max_children})" if clc is not None and max_children else ""))
    shapes = [{u: unit_shapes(good[u], times, clc, get, tc, local_n=local_n, child_n=child_n, within=within_min * 60.0,
                              min_child=min_child, max_children=max_children, shift=shift) for u in units}
              for tc in centers]
    pick = np.unique(np.linspace(0, nbk - 1, min(nbk, 6)).round().astype(int))
    two = two_cell_clusters([shapes[b] for b in pick], units, count, {u: times[of[u]] for u in units}, lags,
                            own_shifts)
    all_trains = {v: np.sort(times[clu == v]) for v in units}
    duos, spelled = list(two), {q[0]: [(q[1], q[3]), (q[2], q[4])] for q in two}
    if clc is not None:
        for u, q in two_cell_children(shapes, centers, units, good, times, all_trains, clc, get, lags,
                                      own_shifts, known={w[0]: w[1:3] for w in list(two)}, min_child=min_child).items():
            duos += [z[:7] for z in q]
            if u in spelled:                                               # its median said it: further pairs of its children
                continue
            two.append(q[0][:7])
            sure = q[0][7] > 0.5 * sum(z[7] for z in q)                    # else only the silent unit is in most of its spikes
            spelled[u] = [(c, at) for c, at in ((q[0][1], q[0][3]), (q[0][2], q[0][4])) if sure or c == q[0][8]]
    not_partner = {q[0] for q in two}
    moves, leftover = [], np.zeros(0, np.int64)
    if move_two and two:
        of_all = {q[0]: np.flatnonzero(clu == q[0]) for q in two}
        moves = split_two_cells(of_all, of, np.minimum(((times - t0) / (T / nbk)).astype(int), nbk - 1), named or {}, get, shapes,
                                duos, lags, own_shifts, b_min, b_max)
        moves = heard(moves, times, all_trains)
        done = np.isin(clu, list({q["source"] for q in moves}))          # not fitted again below
        free = free & ~done
        leftover = np.setdiff1d(np.flatnonzero(done), [q["row"] for q in moves])
    trains = {u: np.sort(times[of[u]]) for u in units}

    def firing(b):                                                     # partners: the units that fire there, but no two-cell cluster
        q = [u for u in units if u not in not_partner and
             np.diff(np.searchsorted(trains[u], centers[b] + within_min * 60.0 * np.array([-1, 1])))[0] >= MIN_LOCAL]
        return q if len(q) > 1 else [u for u in units if u not in not_partner]      # all of them when fewer than two do

    aside = np.union1d(np.flatnonzero(clu == fch.COLLIDED), leftover)
    given = []
    if give_back and len(aside) and len(units) - len(not_partner) > 1:
        cells = [u for u in units if u not in not_partner]
        fit = set_aside(aside, good, np.minimum(((times - t0) / (T / nbk)).astype(int), nbk - 1), get, shapes, cells, lags, b_min, b_max,
                        there=firing)
        given = given_back(aside, fit, clu, times, {u: all_trains[u] for u in cells})
        moves = moves + given
        leftover = np.setdiff1d(leftover, [q["row"] for q in given])
    m0 = [shapes[b][u][0] for b in pick for u in units]
    peak = int(np.argmin(np.median([m.min(1) / max(-m.min(), 1e-9) for m in m0], 0)))
    atoms, atom_lag = (shape_atoms(m0, lags, peak, n_shapes, seed=seed) if any_cell else (np.zeros((0, ns), np.float32), None))
    any_cell = len(atoms) > 0
    na = (atoms ** 2).sum(1)

    rows = np.flatnonzero(free & np.isin(clu, units))
    blk = np.minimum(((times[rows] - t0) / (T / nbk)).astype(int), nbk - 1)
    n = len(rows)
    res = {q: np.zeros(n) for q in ("a", "b", "lag", "own_shift", "score", "any_score", "any_lag", "any_depth")}
    res.update({q: np.full(n, np.inf) for q in ("rest", "rest2", "rest_any", "rest_other")})
    res.update(own=clu[rows].astype(int), partner=np.full(n, -1), other=np.full(n, -1))
    probe = np.zeros(n, bool)                                          # the rows also played backwards
    for u in units:
        i = np.flatnonzero(res["own"] == u)
        probe[rng.choice(i, min(NULL_CAP, len(i)), replace=False)] = True
    null, null_any = np.zeros(n), np.zeros(n)

    def score(e1, e2, size):
        with np.errstate(invalid="ignore"):                            # e2 infinite: nothing to fit there
            return np.where(np.isfinite(e2), np.log(np.maximum(e1, 1e-9) / np.minimum(np.maximum(e2, 1e-9), 1e300)), 0.0) \
                * np.clip(size, 0, 1)

    for b in range(nbk):
        mb = np.flatnonzero(blk == b)
        if not len(mb):
            continue
        S = shapes[b]
        fires = firing(b)
        P, pp, pu, inside = _bank(S, fires, lags)
        H = {u: [moved(m, own_shifts) for m in S[u]] for u in units}
        for c0 in range(0, len(mb), BATCH):
            m = mb[c0:c0 + BATCH]
            X = get(rows[m])
            x = X.reshape(len(m), -1)
            x2 = (x * x).sum(1)
            own = res["own"][m]
            for u in np.unique(own):                                   # 1. the unit alone
                i = np.flatnonzero(own == u)
                for h in H[u]:
                    e, js, g = fit_own(x[i], x2[i], h, k)
                    o = e / D < res["rest"][m[i]]
                    q = m[i[o]]
                    res["rest"][q], res["own_shift"][q], res["a"][q] = e[o] / D, own_shifts[js[o]], g[o]
            usual = np.median(res["rest"][m])
            hard = res["rest"][m] >= GATE_PAIR * min(usual, 1.0)
            px = np.zeros((len(m), len(P)), np.float32)
            px[hard] = x[hard] @ P.T
            harder = hard & (res["rest"][m] >= GATE_ANY * min(usual, 1.0))
            for u in np.unique(own):
                mine = own == u
                ok = inside & (pu != u)
                for back in (False, True):                             # as recorded, then the residual played backwards
                    sel = np.flatnonzero(mine & (probe[m] if back else hard))
                    if not len(sel):
                        continue
                    xs, xs2, pxs = x[sel], x2[sel], px[sel]
                    if back:
                        e0, best = np.full(len(sel), np.inf), np.zeros_like(xs)
                        for h in H[u]:
                            e, js, g = fit_own(xs, xs2, h, k)
                            o = e < e0
                            e0[o], best[o] = e[o], g[o, None] * h[js[o]]
                        xs = best + (xs - best).reshape(-1, ns, nc)[:, ::-1].reshape(len(sel), -1)
                        xs2, pxs = (xs * xs).sum(1), xs @ P.T
                    e1 = np.full(len(sel), np.inf)
                    e2, sz, col, al = np.full(len(sel), np.inf), np.zeros(len(sel)), np.zeros(len(sel), int), np.zeros(len(sel))
                    e3, dep, at = np.full(len(sel), np.inf), np.zeros(len(sel)), np.zeros(len(sel), int)
                    any_i = np.flatnonzero(probe[m[sel]] if back else harder[sel]) if any_cell else np.zeros(0, int)
                    for y, h in enumerate(H[u]):
                        e, js, _ = fit_own(xs, xs2, h, k)
                        e1 = np.minimum(e1, e)
                        c, cj, ga, gb = fit_pair(xs, xs2, h, js, P, pp, pxs, ok, k)     # 2. a known cell
                        o = c < e2
                        e2[o], sz[o], col[o], al[o] = c[o], gb[o], cj[o], ga[o]
                        if y == 0 and len(any_i):                                         # 3. any cell
                            e3[any_i], at[any_i], dep[any_i] = fit_any(xs[any_i].reshape(-1, ns, nc), xs2[any_i], h,
                                                                       js[any_i], atoms, na, k)
                    named = np.where((sz >= b_min) & (sz <= b_max), score(e1, e2, sz), 0.0)
                    found = np.where(np.isfinite(e3), score(e1, e3, dep / 3.0), 0.0)
                    q = m[sel]
                    if back:
                        null[q], null_any[q] = named, found
                        continue
                    res["rest2"][q], res["b"][q], res["score"][q] = e2 / D, sz, named
                    res["partner"][q], res["lag"][q] = pu[col], lags[col % len(lags)]
                    good = named > 0
                    res["a"][q[good]] = al[good]
                    res["rest_any"][q], res["any_score"][q], res["any_depth"][q] = e3 / D, found, dep
                    if any_cell:
                        res["any_lag"][q] = atom_lag[at]
            if mislabeled > 0:                                          # 4. another unit alone
                i = np.flatnonzero(hard)
                for u in fires:
                    j = i[own[i] != u]
                    if not len(j):
                        continue
                    for h in H[u]:
                        e, _, _ = fit_own(x[j], x2[j], h, k)
                        o = e / D < res["rest_other"][m[j]]
                        res["rest_other"][m[j[o]]], res["other"][m[j[o]]] = e[o] / D, u

    def limit(v):
        return max(float(np.median([np.quantile(v[probe & (res["own"] == u)], null_q) for u in units if u not in not_partner])),
                   float(min_score))
    lim, lim_any = limit(null), limit(null_any)
    with np.errstate(invalid="ignore", divide="ignore"):
        wrong = np.log(res["rest"] / res["rest_other"]) if mislabeled > 0 else np.full(n, -np.inf)
        gap = np.where(np.isfinite(res["rest_any"]), np.log(res["rest2"] / res["rest_any"]), -np.inf)
        # one spike of another unit says as much as two spikes: no collision
        single = (wrong > mislabeled) & (np.log(res["rest_other"] / np.minimum(res["rest2"], res["rest_any"])) < 0.1)
    known = (res["score"] > lim) & ~single
    accepted = known & ~((gap > unnamed_gap) & (res["any_score"] > lim_any))
    unnamed = ~accepted & ~single & (res["any_score"] > lim_any)
    res.update(rows=rows, units=units, two_cell=two, spelled=spelled, leftover=leftover, aside=aside,
               back=np.array([q["row"] for q in given], np.int64), limit=lim, limit_any=lim_any, accepted=accepted, unnamed=unnamed,
               mislabeled=(wrong > mislabeled) & ~accepted & ~unnamed, sr=float(sr),
               null_score=np.where(probe, null, np.nan), null_any=np.where(probe, null_any, np.nan),
               null_rate=float(np.mean(null[probe] > lim)), third={q["row"]: q["third"] for q in moves if q["third"]})
    res["source"] = res["own"].copy()
    if moves:                                                          # the moved spikes, in their place among the rows
        col = lambda key, kind: np.array([q[key] for q in moves], kind)          # noqa: E731
        add = {q: col(q, float) for q in ("own_shift", "a", "lag", "b", "score", "rest", "rest2")}
        add.update(rows=col("row", int), own=col("own", int), source=col("source", int), partner=col("partner", int),
                   accepted=col("partner", int) >= 0)
        blank = dict(any_score=0.0, any_lag=0.0, any_depth=0.0, rest_any=np.inf, rest_other=np.inf, other=-1, unnamed=False,
                     mislabeled=False, null_score=np.nan, null_any=np.nan)
        add.update({q: np.full(len(moves), v) for q, v in blank.items()})
        o = np.argsort(np.r_[res["rows"], add["rows"]], kind="stable")
        for q, v in add.items():
            res[q] = np.r_[res[q], v][o]
    for q in ("lag", "any_lag", "own_shift"):
        res[q + "_exact"] = res[q]
        res[q] = (np.sign(res[q]) * np.floor(np.abs(res[q]) + 0.5)).astype(int)    # halves away from 0 (fiber_spkc.fit_partner)
    return res


def pair_counts(res, times, clu, lag, cap=0.0):
    """Per (unit, partner): collisions accepted, and how many independent firing would give within
    +-lag samples (n_unit x n_partner x (2 lag + 1) / samples).  cap > 0: keep at most cap x that many
    of a pair, the highest scores (res["accepted"] is changed).  Returns [(unit, partner, found,
    expected, kept)]."""
    acc = res["accepted"]
    T = float(times.max() - times.min()) if len(times) > 1 else 1.0
    sr_t = T  # seconds; expected uses rates
    out = []
    pairs = sorted(set(zip(res["own"][acc].tolist(), res["partner"][acc].tolist())))
    for u, p in pairs:
        m = np.flatnonzero(acc & (res["own"] == u) & (res["partner"] == p))
        nu, npar = int((clu == u).sum()), int((clu == p).sum())
        exp = nu * (npar / sr_t) * (2 * lag + 1) / res["sr"]
        kept = len(m)
        if cap > 0 and len(m) > cap * exp:
            keep_n = int(np.ceil(cap * exp))
            drop = m[np.argsort(-res["score"][m])[keep_n:]]
            acc[drop] = False
            kept = keep_n
        out.append((u, p, len(m), exp, kept))
    return out


def two_cell_lines(res, clu):
    """One line per two-cell cluster: what it is, and where its spikes went.  clu: the input sort."""
    out = []
    for u, p, q, at, d, two, one in res["two_cell"]:
        gone = (res["source"] == u) & (res["own"] != u)
        ways, n = np.unique(np.stack([res["own"][gone], res["partner"][gone]], 1), axis=0, return_counts=True)
        o = np.argsort(-n, kind="stable")
        went = ", ".join(f"{n[i]:,} to {ways[i, 0]}" + (f" with {ways[i, 1]}" if ways[i, 1] >= 0 else " alone") for i in o[:6])
        rest = int((clu[res["leftover"]] == u).sum())
        out.append(f"cluster {u} is two cells, {p} + {q} at {d - at:+.1f} samples ({100 * two:.1f} % of its median left, one unit alone "
                   f"{100 * one:.1f} %): {int(gone.sum()):,} of its {int((clu == u).sum()):,} spikes moved" + (f" ({went})" if went else "")
                   + (f", {rest:,} fit no such pair and go to {fch.COLLIDED}" if rest else ""))
    return out


def back_line(res):
    """What became of the spikes without a unit; None when there were none."""
    if not len(res["aside"]):
        return None
    i = np.flatnonzero(np.isin(res["rows"], res["back"]))
    two = int((res["partner"][i] >= 0).sum())
    return (f"{len(res['aside']):,} collided spikes without a unit: {two:,} are two units' (to the larger, the smaller the partner), {len(i) - two:,} one unit's; "
            f"{len(res['aside']) - len(i):,} stay in {fch.COLLIDED}")


def write_table(path, res, times, pairs=(), notes=()):
    """The collisions: the accepted ones, then in the same table the unnamed ones (partner -1)."""
    i = np.flatnonzero(res["accepted"] | res["unnamed"])
    with nio.atomic_write(path, "w") as fh:
        for x in notes:
            fh.write(f"# {x}\n")
        for u, p, n, e, k in sorted(pairs, key=lambda x: -x[2]):
            fh.write(f"# pair {u}+{p}: {n} found, {e:.1f} if independent within the lag" + (f", {k} kept\n" if k != n else "\n"))
        fh.write("# fiber-collide: accepted collisions -- a row's unit plus a partner unit at a lag (samples, the partner's "
                 "spike relative to the row's time; -1 = a second spike no unit explains); a = the unit's size, b = the "
                 "partner's (1 = a whole spike; for -1 its depth in noise SD); score, and the group's limit it passed; rest = "
                 "left by the unit alone and by both, noise variances per point; from = the spike's cluster in the input sort (other "
                 "than unit: moved out of a two-cell cluster, or out of the reserved one)\n")
        fh.write("row\ttime_s\tunit\tpartner\tlag\ta\tb\tscore\tlimit\trest\trest_both\tfrom\n")
        for k in i:
            r, named = int(res["rows"][k]), bool(res["accepted"][k])
            v = ((res["partner"][k], res["lag"][k], res["b"][k], res["score"][k], res["limit"], res["rest2"][k]) if named else
                 (-1, res["any_lag"][k], res["any_depth"][k], res["any_score"][k], res["limit_any"], res["rest_any"][k]))
            fh.write(f"{r}\t{times[r]:.6f}\t{res['own'][k]}\t{v[0]}\t{v[1]}\t{res['a'][k]:.3f}\t{v[2]:.3f}\t{v[3]:.3f}\t"
                     f"{v[4]:.3f}\t{res['rest'][k]:.3f}\t{v[5]:.3f}\t{res['source'][k]}\n")
    return path


def read_table(path):
    """The collisions of a table: dict of arrays row, time_s, unit, partner (-1 = unnamed), lag, a, b, score, limit, rest,
    rest_both, from (its cluster in the input sort)."""
    keys = ("row", "time_s", "unit", "partner", "lag", "a", "b", "score", "limit", "rest", "rest_both", "from")
    vals = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(("#", "row")) or not ln.strip():
                continue
            vals.append([float(v) for v in ln.split("\t")])
    arr = np.array(vals).reshape(-1, len(keys))
    out = {k: arr[:, i] for i, k in enumerate(keys)}
    for k in ("row", "unit", "partner", "lag", "from"):
        out[k] = out[k].astype(np.int64)
    return out


def write_mislabeled(path, res, times):
    """The spikes another unit fits much better than their own: a list, nothing is moved."""
    with nio.atomic_write(path, "w") as fh:
        fh.write("# fiber-collide: spikes that another unit's shapes fit much better than their own unit's, one spike each; "
                 "rest = left, noise variances per point.  Nothing was moved.\n")
        fh.write("row\ttime_s\tunit\tother\trest\trest_other\n")
        for k in np.flatnonzero(res["mislabeled"]):
            r = int(res["rows"][k])
            fh.write(f"{r}\t{times[r]:.6f}\t{res['own'][k]}\t{res['other'][k]}\t{res['rest'][k]:.3f}\t{res['rest_other'][k]:.3f}\n")
    return path


def known_cells(base, elec, tag, n):
    """What the input stage's .eap already says: (taken (N,) bool, the rows that name two units or more; {row: [(unit, lag),
    ...]} for those; (rows, units, lags) of the rows that name one)."""
    none = (np.zeros(n, bool), {}, (np.zeros(0, int),) * 3)
    e = nio.read_eap(base, elec, tag=tag)
    tcl = nio.read_tcl(base, elec)
    if not e["ok"] or not tcl["ok"] or e["nSpikes"] != n:
        return none
    unit = np.full(e["nClasses"], -1, np.int64)
    for x in tcl["entries"]:
        v = str(x.get("provenance_clu"))
        if x.get("status") == "active" and int(x["col"]) < len(unit) and v.lstrip("-").isdigit():
            unit[int(x["col"])] = int(v)
    r, c = np.nonzero(e["cells"] != nio.EAP_ABSENT)
    keep = unit[c] >= 0
    r, c = r[keep], c[keep]
    lag = e["cells"][r, c].astype(np.int64)
    many = np.bincount(r, minlength=n) >= 2
    pairs = {}
    for i in np.flatnonzero(many[r]):
        pairs.setdefault(int(r[i]), []).append((int(unit[c[i]]), int(lag[i])))
    s = ~many[r]
    return many, pairs, (r[s], unit[c[s]], lag[s])


def unsure_rows(path, clu):
    """(N,) bool: the spikes fiber-sift could give no cell (kinds unclear and misfit), from its table; None without one, or
    when it is another sort's."""
    if not os.path.exists(path):
        return None
    out, hit, n = np.zeros(len(clu), bool), 0, 0
    with open(path) as fh:
        for line in fh:
            if line[0] == "#" or line.startswith("row"):
                continue
            q = line.rstrip("\n").split("\t")
            i = int(q[0])
            n += 1
            hit += i < len(clu) and int(clu[i]) == int(q[3])
            if i < len(clu) and q[4] in ("unclear", "misfit"):
                out[i] = True
    return out if n and hit == n else None


def membership(clu, res, pairs, single):
    """The stage's .eap as fiber_decollide.write_eap_membership takes it: (own, manifest).  The fitted rows name their
    unit at its shift, the accepted collisions also the partner at its lag; rows the fit did not touch keep what the input
    stage's .eap says of them (`pairs`, `single`: known_cells).  clu: the stage's (moved spikes in their new unit).

    A row that names a two-cell cluster as the partner names its cells instead (res["spelled"]: the two, or the one that most of its
    spikes hold), each where it is in that cluster's spikes, less one the row names already (a unit is one class, once).  The
    leftover of a two-cell cluster names nothing."""
    fitted = np.zeros(len(clu), bool)
    fitted[res["rows"]] = True
    fitted[res["leftover"]] = True                                     # looked at, and no cell's
    emptied = {u: q for u, q in res["spelled"].items() if ((res["source"] == u) & (res["own"] != u)).any()}

    def spelled(cells):
        out = [c for c in cells if c[0] not in emptied]
        for u, d in cells:
            if u in emptied:
                for v, at in emptied[u]:
                    if v not in [c[0] for c in out]:
                        out.append((v, d + int(np.rint(at))))
        return out

    manifest, alone = [], []
    for k in np.flatnonzero(res["accepted"] | (res["source"] != res["own"])):
        r, me = int(res["rows"][k]), (int(res["own"][k]), int(res["own_shift"][k]))
        others = [(int(res["partner"][k]), int(res["lag"][k]))] if res["accepted"][k] else []
        others += [c for c in spelled(res["third"].get(r, ())) if c[0] not in [me[0]] + [o[0] for o in others]]
        manifest += [dict(source_idx=r, k1=me[0], tau1=me[1], k2=p, tau2=d) for p, d in others]
        if not others:
            manifest.append(dict(source_idx=r, k1=me[0], tau1=me[1], k2=-1, tau2=0))
    for r, cells in pairs.items():
        if fitted[r]:
            continue                                                   # moved above
        me = [c for c in cells if c[0] == int(clu[r])][:1]
        rest = spelled([c for c in cells if c not in me]) if me else spelled(cells)
        me = me or rest[:1]
        rest = [c for c in rest if c[0] != me[0][0]]
        manifest += [dict(source_idx=r, k1=me[0][0], tau1=me[0][1], k2=p, tau2=d) for p, d in rest]
        if not rest:
            alone.append((r, me[0][0]))
    q = ~fitted[single[0]]
    stay = ~res["accepted"] & (res["source"] == res["own"])
    return (np.r_[res["rows"][stay], single[0][q], [r for r, _ in alone]].astype(np.int64),
            np.r_[res["own"][stay], single[1][q], [u for _, u in alone]].astype(np.int64)), manifest


def moved_children(clu, new, clc, clp):
    """(clc, clp) after the move: a child all of whose spikes go to one unit goes with them under its own id; the moved spikes
    of a child that is split are a new child of their unit."""
    clc, clp = np.asarray(clc, np.int64).copy(), list(np.asarray(clp, np.int64))
    went = new != clu
    for c in np.unique(clc[went]):
        m = clc == c
        for u in np.unique(new[m & went]):
            if (new[m] == u).all() and 1 <= c <= len(clp):
                clp[c - 1] = int(u)
            else:
                clp.append(int(u))
                clc[m & went & (new == u)] = len(clp)
    return clc, np.asarray(clp, np.int64)


def build_parser(gcfg=None):
    ap = argparse.ArgumentParser(prog=PROG, description="The second spikes inside kept clusters: every spike fitted as its "
                                 "unit (its children near in time) plus another cell's spike at a lag, down to 0.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", required=True, help="the sort: <base>.clu.<method>.<g>.<stage>")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_coll)")
    ap.add_argument("--drift", default="auto",
                    help="auto = <base>.morpho-drift.<method>.<g>.<clu-stage>.tsv when it is there; a path; none")
    ap.add_argument("--lag", type=int, default=10, help="largest lag of a partner, samples")
    ap.add_argument("--own-shift", type=int, default=2, dest="own_shift", help="largest shift of the row's own unit")
    ap.add_argument("--b-min", type=float, default=0.6, dest="b_min", help="smallest partner size (1 = a whole spike)")
    ap.add_argument("--b-max", type=float, default=1.5, dest="b_max", help="largest partner size")
    ap.add_argument("--null-q", type=float, default=0.995, dest="null_q",
                    help="the group's limit: this quantile of the scores of a unit's residuals played backwards, the median "
                         "over the units")
    ap.add_argument("--min-score", type=float, default=0.4, dest="min_score", help="... and at least this score")
    ap.add_argument("--min-unit", type=int, default=200, dest="min_unit", help="smallest cluster that is a unit")
    ap.add_argument("--local-n", type=int, default=300, dest="local_n", help="spikes per local median of a unit")
    ap.add_argument("--max-children", type=int, default=5, dest="max_children",
                    help="children of a unit used as its shapes beside its local median, the largest there (0 = the median alone)")
    ap.add_argument("--min-child", type=int, default=30, dest="min_child", help="fewest spikes of such a child near the time")
    ap.add_argument("--child-n", type=int, default=100, dest="child_n", help="spikes per child's median, the nearest in time")
    ap.add_argument("--within-min", type=float, default=10.0, dest="within_min", help="how near a child's spikes, minutes each side")
    ap.add_argument("--bucket-s", type=float, default=300.0, dest="bucket_s", help="time block of the shapes, s")
    ap.add_argument("--any-cell", type=int, default=1, dest="any_cell",
                    help="1 = also look for a second spike of a cell the sort does not have (partner -1 in the table; not in the .eap)")
    ap.add_argument("--unnamed-gap", type=float, default=0.3, dest="unnamed_gap",
                    help="a known partner that leaves e^this times more than any cell would is not named")
    ap.add_argument("--mislabeled", type=float, default=MISLABELED,
                    help="list the spikes another unit fits e^this times better (0 = off)")
    ap.add_argument("--move-two-cells", type=int, default=1, dest="move_two",
                    help="1 = the spikes of a cluster that is two units firing together go to the larger of the two, the smaller "
                         "one their partner, and what no such pair explains to the reserved cluster of the collided spikes without a unit; "
                         "0 = they stay (the cluster is only named)")
    ap.add_argument("--give-back", type=int, default=1, dest="give_back",
                    help="1 = the collided spikes without a unit (the reserved cluster) go to a unit where two units, or one, explain them; 0 = they stay")
    ap.add_argument("--skip", default="0,1", help="clusters that are neither units nor partners (noise)")
    ap.add_argument("--cap", type=float, default=0.0,
                    help="keep at most this many times the collisions independent firing gives a pair (highest scores "
                         "first); 0 = no cap (a pair that locks would be cut)")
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
    bad = [m for ok, m in ((a.lag >= 0 and a.own_shift >= 0, "--lag and --own-shift 0 or more"),
                           (0 < a.b_min < a.b_max, "--b-min above 0 and below --b-max"),
                           (0.5 < a.null_q < 1, "--null-q between 0.5 and 1"), (a.min_score > 0, "--min-score above 0"),
                           (a.min_unit >= 10 and a.local_n >= 10 and a.child_n >= 10 and a.min_child >= 10,
                            "--min-unit, --local-n, --child-n and --min-child 10 or more"),
                           (a.max_children >= 0 and a.within_min > 0 and a.bucket_s > 0,
                            "--max-children 0 or more, --within-min and --bucket-s above 0"),
                           (a.any_cell in (0, 1) and a.spkc in (0, 1) and a.move_two in (0, 1) and a.give_back in (0, 1),
                            "--any-cell, --move-two-cells, --give-back and --spkc 0 or 1"),
                           (a.mislabeled >= 0 and a.cap >= 0, "--mislabeled and --cap 0 or more")) if not ok]
    if bad:
        raise SystemExit(f"{PROG}: " + "; ".join(bad))
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or f"{tag}_coll"
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    cp = nio.session_path(a.base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp):
        raise SystemExit(f"{PROG}: no {cp}")
    clu = np.asarray(nio.read_clu_file(cp)[1], np.int64)
    info = sy.resolve_session_params(a.base, a.elec, verbose=False)
    base, sr, nsamp, nchan = info["base"], float(info["sr"]), int(info["nsamp"]), int(info["nchan"])
    rr = nio.resolve_any(base, "res", a.elec, preferred=m)
    if rr is None or not getattr(rr, "found", False):
        raise SystemExit(f"{PROG}: no .res for group {a.elec}")
    res_t = np.fromfile(rr.path, np.int64)
    rs = nio.resolve_input(base, "spk", a.elec, nio.prefer_standard())
    if not rs.found:
        raise SystemExit(f"{PROG}: no raw .spk for group {a.elec}")
    spk = nio.open_spk_file(rs.path, nsamp, nchan)
    res_t, spk = srw.times(res_t, rr.path, base, a.elec, tag), srw.waves(spk, rs.path, tag)    # a stage with added rows
    if not len(spk) == len(clu) == len(res_t):
        raise SystemExit(f"{PROG}: .res {len(res_t):,}, .clu {len(clu):,}, .spk {len(spk):,} rows: not one sort")
    lp = nio.session_path(a.base, "clc", a.elec, variant=m, tag=tag)
    clc = np.asarray(nio.read_clu_file(lp)[1], np.int64) if os.path.exists(lp) else None
    if clc is not None and len(clc) != len(clu):
        raise SystemExit(f"{PROG}: {os.path.basename(lp)} holds {len(clc):,} rows, the .clu {len(clu):,}")
    if clc is None and a.max_children:
        log(f"[collide] no {os.path.basename(lp)}: a unit is its local median alone")
    shift = None
    dp = None
    if a.drift == "auto":
        q = nio.session_path(a.base, "morpho-drift", a.elec, variant=m, tag=tag) + ".tsv"
        dp = q if os.path.exists(q) else None
    elif a.drift not in ("", "none"):
        dp = a.drift
    if dp:
        tab = mdr.read_table(dp)
        shift = lambda t: mdr.shift_at(tab, t)                       # noqa: E731
        log(f"[collide] drift: {os.path.basename(dp)} ({tab[2].min():+.1f}..{tab[2].max():+.1f} um)")
    taken, pairs_in, single = known_cells(a.base, a.elec, tag, len(clu))
    if taken.any():
        log(f"[collide] {int(taken.sum()):,} collisions of .{tag}'s .eap are kept and are in no template")
    sp = f"{a.base}.sift.{m}.{a.elec}.{tag}.tsv"
    unsure = unsure_rows(sp, clu)
    if unsure is not None:
        log(f"[collide] {int(unsure.sum()):,} spikes that {os.path.basename(sp)} calls unclear or misfit are fitted and are in no template")
    elif os.path.exists(sp):
        log(f"[collide] {os.path.basename(sp)} does not fit the sort (edited since?): not used")
    times = res_t / sr
    try:
        r = collide(times, clu, spk, clc=clc, taken=taken, sr=sr, lag=a.lag, own_shift=a.own_shift, b_min=a.b_min,
                    b_max=a.b_max, null_q=a.null_q, min_score=a.min_score, min_unit=a.min_unit, local_n=a.local_n,
                    child_n=a.child_n, min_child=a.min_child, max_children=a.max_children, within_min=a.within_min,
                    bucket_s=a.bucket_s, skip=[int(v) for v in a.skip.split(",") if v.strip()], shift=shift,
                    any_cell=bool(a.any_cell), unnamed_gap=a.unnamed_gap, mislabeled=a.mislabeled, seed=a.seed,
                    move_two=bool(a.move_two), give_back=bool(a.give_back), named=pairs_in, unsure=unsure, log=log)
    except ValueError as e:
        raise SystemExit(f"{PROG}: {e}") from None
    new = clu.copy()
    new[r["rows"]] = r["own"]
    new[r["leftover"]] = fch.COLLIDED
    pairs = pair_counts(r, times, new, a.lag, a.cap)
    acc = r["accepted"]
    notes = two_cell_lines(r, clu) + [x for x in (back_line(r),) if x]
    for x in notes:
        log(f"[collide] {x}")
    over = [(u, p, n, e) for u, p, n, e, _ in pairs if n > 3 * e + 5]
    if over:
        log(f"[collide] {len(over)} pairs hold more collisions than 3 x independent firing gives -- locking, or "
            f"false positives of a small partner: " + ", ".join(f"{u}+{p} {n} vs {e:.0f}" for u, p, n, e in
                                                             sorted(over, key=lambda x: -x[2])[:8])
            + ("" if a.cap else " (--cap N keeps at most N x that many)"))
    log(f"[collide] {int(acc.sum()):,} of {len(r['rows']):,} spikes of the units hold a second spike of a known unit (score "
        f"above {r['limit']:.2f}; {100 * r['null_rate']:.2f} % of the null passes), {int(r['unnamed'].sum()):,} one that no "
        f"unit explains (above {r['limit_any']:.2f}), {int(r['mislabeled'].sum()):,} fit another unit better")
    for u in r["units"]:
        mu = r["own"] == u
        if (acc & mu).sum():
            ps, cs = np.unique(r["partner"][acc & mu], return_counts=True)
            top = ", ".join(f"{p}: {c}" for p, c in sorted(zip(ps, cs), key=lambda x: -x[1])[:3])
            log(f"[collide]   unit {u}: {int((acc & mu).sum()):,} of {int(mu.sum()):,} (partners {top})")
    # the stage: the sort (the moved spikes in their unit), its .eap made anew
    src_p, dst_p = ({typ: nio.session_path(a.base, typ, a.elec, variant=m, tag=x) for typ in ("clu", "clc", "clp")}
                    for x in (tag, out))
    if (new == clu).all():
        for typ, path in src_p.items():
            if os.path.exists(path):
                shutil.copyfile(path, dst_p[typ])
    else:
        nio.write_clu_file(dst_p["clu"], new)
        if clc is not None and os.path.exists(src_p["clp"]):
            c2, p2 = moved_children(clu, new, clc, nio.read_clu_file(src_p["clp"])[1])
            nio.write_clu_file(dst_p["clc"], c2)
            nio.write_clu_file(dst_p["clp"], p2)
        clu = new
    srw.carry(base, a.elec, tag, out)                             # the added rows of the input stage are this stage's
    own, manifest = membership(clu, r, pairs_in, single)
    em = fdc.write_eap_membership(a.base, a.elec, parent_tag=out, n_spikes=len(clu), manifest=manifest, own=own, fresh=True)
    if em:
        log(f"[collide] wrote {os.path.basename(em['eap'])} ({em['cells']:,} cells) and {os.path.basename(em['tcl'])}")
    tp = write_table(nio.session_path(a.base, "collide", a.elec, variant=m, tag=out) + ".tsv", r, times, pairs, notes)
    log(f"[collide] wrote {os.path.basename(tp)}")
    if a.mislabeled:
        mp = write_mislabeled(nio.session_path(a.base, "mislabeled", a.elec, variant=m, tag=out) + ".tsv", r, times)
        log(f"[collide] wrote {os.path.basename(mp)}")
    if a.spkc and em:
        try:
            from . import fiber_unmix as fum
        except ImportError:                               # pragma: no cover
            import fiber_unmix as fum
        fum._write_spkc(a.base, a.elec, clu, out, m, nsamp, nchan, lambda x: log(x.replace("[unmix]", "[collide]", 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
