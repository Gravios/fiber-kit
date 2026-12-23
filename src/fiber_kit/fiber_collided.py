"""fiber_collided -- the spikes with a second spike in their window, found before anything is sorted.

Two spikes within a window of each other are one detection: the row holds the sum of both, and in a sort it
pulls its cluster's template and widens its spread.  A second trough alone does not tell such a row: some
cells have a late trough of their own.  So each spike is compared with the ones that look like it WHERE IT
FIRED: the `K` nearest spikes of the same stretch of time in the `HALF` samples each side of the peak (raw
windows in noise SD, PCA).  Their median window is what the spike should look like further out; the score
is the deepest trough left when it is taken off (3-sample mean), `GAP` samples or more from the peak, on
any channel.  Above `thr` the row is collided.

What it cannot see: a second spike less than GAP samples away, which changes the peak itself.

The noise SD is per channel, from the first differences of the windows' first five samples (MAD): lower
than the SD of the signal itself, whose noise is correlated from sample to sample.  `THR` holds in these
units.  g6 0312 -e, synthetic collisions (a cell's spike plus another cell's median): 5 % of the clean
spikes score above 9.4; found at a lag of 4-6 samples 82 %, 7-13 samples 92 % (a second trough alone: 21 %
and 57 %).  17 % of that group's 1.35 M rows are above it (2026-12-23).

fiber-cluster (--collided 1) keeps these rows out of its sort and puts them into the reserved cluster
fiber_chunks.COLLIDED, which every stage leaves alone; fiber-place-collided puts them back at the end.
"""
import os

import numpy as np

THR, K, HALF, GAP = 9.4, 40, 3, 5
N_PC, POOL, BATCH, MIN_POOL = 10, 60000, 500, 1000


def noise_sd(W, rng, cap=20000):
    """(nchan,) noise SD from the first differences of the windows' first five samples."""
    n = len(W)
    q = np.sort(rng.choice(n, cap, replace=False)) if n > cap else np.arange(n)
    d = np.diff(np.asarray(W[q], np.float32)[:, :5], axis=1)
    return np.maximum(1.4826 * np.median(np.abs(d), axis=(0, 1)) / np.sqrt(2), 1e-6)


def windows(W, rows, sd):
    """The rows' raw windows less each channel's median, in noise SD (float32)."""
    x = np.asarray(W[rows], np.float32)
    return (x - np.median(x, 1, keepdims=True)) / np.asarray(sd, np.float32)


def smooth3(r):
    """3-sample mean along time; the two end samples as they are."""
    out = r.copy()
    out[:, 1:-1] = (r[:, :-2] + r[:, 1:-1] + r[:, 2:]) / 3
    return out


def far_samples(ns, peak, gap=GAP):
    """The samples `gap` or more from the peak, without the window's ends."""
    t = np.arange(1, ns - 1)
    return t[np.abs(t - peak) >= gap]


def leftover(X, peak, *, pool=None, k=K, seed=0, jobs=1):
    """(score, lag) of every window of X (n, ns, nchan; noise SD): the deepest trough beyond its look-alikes
    and where it lies (samples from the peak).  pool: the windows the look-alikes are taken from (X itself:
    a spike is then no look-alike of its own)."""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KDTree
    own = pool is None
    P = X if own else pool
    prow = np.arange(len(P))
    if len(P) > POOL:
        prow = np.sort(np.random.default_rng(seed).choice(len(P), POOL, replace=False))
        P = P[prow]
    near = slice(max(peak - HALF, 0), peak + HALF + 1)
    f = P[:, near].reshape(len(P), -1)
    pc = PCA(min(N_PC, f.shape[1]), random_state=0).fit(f)
    tree = KDTree(pc.transform(f))
    far = far_samples(X.shape[1], peak)
    k = min(k, len(P) - 1)
    score, lag = np.zeros(len(X), np.float32), np.zeros(len(X), np.int16)

    def batch(a):
        w = X[a:a + BATCH]
        j = tree.query(pc.transform(w[:, near].reshape(len(w), -1)), k + int(own), return_distance=False)
        if own:                                          # not itself: drop its own row, else the farthest
            me = prow[j] == np.arange(a, a + len(w))[:, None]
            me[~me.any(1), -1] = True
            j = j[~me].reshape(len(w), k)
        r = smooth3(w - np.median(P[j], axis=1))
        v = -r[:, far]
        m = v.max(2)
        t = m.argmax(1)
        score[a:a + len(w)] = m[np.arange(len(w)), t]
        lag[a:a + len(w)] = far[t] - peak
    starts = range(0, len(X), BATCH)
    if jobs > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(jobs) as ex:
            list(ex.map(batch, starts))
    else:
        for a in starts:
            batch(a)
    return score, lag


def stretches(res, sr, minutes):
    """Row edges of stretches of about `minutes` (at least half of it), res in time order or not."""
    res = np.asarray(res, np.int64)
    if not len(res):
        return []
    lo, hi = int(res.min()), int(res.max()) + 1
    n = max(int(round((hi - lo) / (minutes * 60.0 * sr))), 1)
    b = np.minimum((res - lo) * n // max(hi - lo, 1), n - 1)
    return [np.flatnonzero(b == i) for i in range(n)]


def collided_rows(W, res, sr, peak, *, thr=THR, minutes=20.0, exclude=None, seed=0, jobs=0, log=None):
    """(n,) bool: the rows with a second spike in their window, and their scores.  exclude: rows that are
    neither judged nor look-alikes (artifacts).  A stretch with under MIN_POOL spikes is not judged."""
    n = len(W)
    ex = np.zeros(n, bool) if exclude is None else np.asarray(exclude, bool)
    score = np.zeros(n, np.float32)
    jobs = (os.cpu_count() or 1) if jobs == 0 else max(1, int(jobs))
    use = np.flatnonzero(~ex)
    if len(use) >= MIN_POOL:
        sd = noise_sd(W, np.random.default_rng(seed))
        for i, r in enumerate(stretches(res[use], sr, minutes)):
            rows = use[r]
            if len(rows) < MIN_POOL:
                if log and len(rows):
                    log(f"[collided] {len(rows):,} spikes in stretch {i + 1}: too few to have look-alikes, not judged")
                continue
            score[rows], _ = leftover(windows(W, rows, sd), peak, seed=seed, jobs=jobs)
    return score > thr, score
