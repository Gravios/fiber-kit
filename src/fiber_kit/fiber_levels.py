"""Clusters that hold two cells of one shape at two energy levels, taken apart.  (0.180.0)

Every spike's difference from the cluster's median waveform is projected on its three largest components; two gaussians
are fitted there, and the cluster is split at the bottom of the valley between them along the line that separates them
best -- when there is a valley.  Two levels of energy lie along the median itself, so they are the first thing seen, but
a second cell of another shape is found the same way.  The parts are tried again, `rounds` deep.

ONLY ON SPIKES BROUGHT BACK TO ONE PLACE OF THE SHANK (fiber-autosort --drift): a cell that drifts past the sites changes
its amplitude as much as two cells differ.  g6 0312 -e, the joined sort: 27 splits, 18 of them between different units of
the ns2 sort; on the spikes as recorded the largest unit was cut in two along its drift (ARI 0.73 -> 0.66).
"""
import numpy as np

BEFORE, AFTER, NPC, CAP = 6, 8, 3, 10000                    # samples about the peak; components; spikes fitted


def valley(x, side):
    """(depth 0..1 of the density valley between the medians of the two sides along x, its place).  0 = no valley."""
    a, b = sorted((float(np.median(x[side])), float(np.median(x[~side]))))
    bw = 0.35 * min(float(x[side].std()), float(x[~side].std())) + 1e-9
    h, e = np.histogram(x, bins=2000)
    c, g = 0.5 * (e[1:] + e[:-1]), np.linspace(a, b, 60)
    f = (np.exp(-0.5 * ((g[:, None] - c) / bw) ** 2) * h).sum(1)
    k = int(f.argmin())
    return 1.0 - float(f[k] / max(min(f[0], f[-1]), 1e-9)), float(g[k])


def split_one(spk, rows, peak, *, depth=0.1, min_part=50, seed=0):
    """bool per row (True = the second part), or None when there is no valley of at least `depth`."""
    from sklearn.mixture import GaussianMixture
    lo, hi = max(0, peak - BEFORE), min(spk.shape[1], peak + AFTER)
    X = np.empty((len(rows), hi - lo, spk.shape[2]), np.float32)
    for i in range(0, len(rows), 20000):
        w = np.asarray(spk[rows[i:i + 20000]], np.float32)[:, lo:hi]
        X[i:i + 20000] = w - np.median(w, 1, keepdims=True)
    X = X.reshape(len(rows), -1)
    X -= np.median(X[::max(1, len(X) // 4000)], 0)
    st = max(1, len(X) // CAP)
    Y = X[::st].astype(np.float64)
    F = (X @ np.linalg.eigh(Y.T @ Y / len(Y))[1][:, ::-1][:, :NPC]).astype(np.float64)
    side = GaussianMixture(2, random_state=seed, n_init=3).fit(F[::st]).predict(F) == 1
    if min(side.sum(), (~side).sum()) < min_part:
        return None
    Sw = np.cov(F[side].T) + np.cov(F[~side].T)
    x = F @ np.linalg.solve(Sw + 1e-9 * np.trace(Sw) * np.eye(F.shape[1]), F[side].mean(0) - F[~side].mean(0))
    v, at = valley(x, side)
    part = x > at
    return part if v >= depth and min(part.sum(), (~part).sum()) >= min_part else None


def split_levels(clu, spk, peak, *, skip=(0, 1), usable=None, depth=0.1, min_n=300, min_part=50, rounds=3, seed=0):
    """(clu with every second part under a new id, [(cluster, spikes kept, new id, its spikes)]).  usable (bool per row):
    only clusters whose spikes are all usable.  Reserved ids are never touched nor given."""
    try:
        from . import fiber_chunks as fch
    except ImportError:                                    # pragma: no cover - script use
        import fiber_chunks as fch
    clu = np.asarray(clu, np.int64)
    out, done = clu.copy(), []
    ids, n = np.unique(clu, return_counts=True)
    own = ids[~fch.is_reserved(ids)]
    nxt = int(own.max(initial=1)) + 1
    o = np.argsort(clu, kind="stable")
    at = np.searchsorted(clu[o], ids)
    for c, k, i in zip(ids.tolist(), n.tolist(), at.tolist()):
        if c in skip or fch.is_reserved(c) or k < min_n:
            continue
        r = np.sort(o[i:i + k])
        if usable is not None and not usable[r].all():
            continue
        todo = [(r, c, 0)]
        while todo:
            r, c0, d = todo.pop()
            if d >= rounds or len(r) < min_n:
                continue
            p = split_one(spk, r, peak, depth=depth, min_part=min_part, seed=seed)
            if p is None:
                continue
            out[r[p]] = nxt
            done.append((c0, int((~p).sum()), nxt, int(p.sum())))
            todo += [(r[~p], c0, d + 1), (r[p], nxt, d + 1)]
            nxt += 1
    if done and fch.is_reserved(nxt - 1):
        raise ValueError("fiber_levels: the new ids reach the reserved block")
    return out, done


def split_children(clc, before, after):
    """The hierarchy's children nested in the split clusters: a child whose spikes went to two parts becomes two."""
    clc = np.asarray(clc, np.int64)
    moved = np.flatnonzero(np.asarray(before) != np.asarray(after))
    if not len(moved):
        return clc
    out, nxt = clc.copy(), int(clc.max()) + 1
    key, inv = np.unique(np.stack([clc[moved], np.asarray(after)[moved]], 1), axis=0, return_inverse=True)
    stay = set(np.unique(np.delete(clc, moved)).tolist())
    seen = set()
    for i, (ch, _) in enumerate(key.tolist()):
        if ch in stay or ch in seen:                       # the first part of a child that moved whole keeps its id
            out[moved[inv.ravel() == i]] = nxt
            nxt += 1
        seen.add(ch)
    return out
