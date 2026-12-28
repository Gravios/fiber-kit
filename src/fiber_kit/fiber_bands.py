"""Do two sets of spikes lie in ONE BAND?  And does one fire as the other's burst spikes do?  (0.189.0)

A cell's spikes lie in a tight band about their median, on every channel, as wide at one hour as at the next (g6 0312 -e:
1.1-1.2 noise SD).  A cosine does not know that band: it is blind to size, and on eight channels a cell twice as small on
three of them still gives 0.97.  Nor does the width of the two sets TOGETHER (fiber_spread) show a small cell beside a
large one: a quarter of the spikes outside the band do not move the quartiles much.

distance() compares the medians instead, at their real size:
  * shape_of(): up to CAP spikes, each at its best shift to the set's median; the median, and per channel the band -- the
    interquartile range / 1.349, its mean square over the samples about the peak;
  * one pair: the second median at the shift (+-SHIFT) where it fits the first best with its size free, then their
    difference at the real size, the noise of two medians taken off, over the mean band of the two: the root mean square
    over the samples, on the WORST channel.  free=True leaves the size free there too (burst spikes, energy pieces).
  * two GROUPS: the mean over their members' pairs, each member weighing as the square root of its spikes (CAP at most).  A
    group is not reduced to one median: that one moves with every join, and a chain of small steps would pass.
Ask it WITHIN MINUTES: a cell that drifts leaves its own band in time.

GROW: a cell's spikes differ in size by a share of their size, so on a large channel two sets of one cell lie further apart, in noise,
than on a small one.  With grow > 0 the band that a distance at the real size is counted in is sqrt(band^2 + (grow x the median's
root mean square)^2); with the size free nothing grows.  g6 0312 -e, pieces of pyramidal cells, as many pairs under the limit either way (1.8
at grow 0, 1.62 at 0.15), judged by the pairs of spikes 0.8-2.5 ms apart over those of two separate cells: the 990 pairs that only 0.15 lets
through 0.02 +- 0.02, the 990 that only 0 does 0.53 +- 0.15.

PROPORTIONS: a band says how far two medians lie apart on a channel, not whether the channels keep their proportions.  A cell's spikes
grow and shrink on all channels together (7.5 % of their size, 5.6-13.5 % by cell); what is left on one channel alone is hardly more
than the noise (3 % where the spike is over 10 noise SD).  size_gap() takes the common size out and asks the channel that keeps its
proportion least, counted in SIZES (7 %) and the noise of the two medians.  g6 0312 -e, children of known cells in the same 20 minutes: of one
cell 95 of 100 under 5.4, of two cells 95 of 100 over 5.9.  The two units of eight clusters that a split found lie 1.1-1.6 bands apart, all under
the limit of a join (1.8), and 87 of 100 over 4 here.

split_of() asks the same INSIDE one set: cut in two along what its spikes differ in most, how far apart in bands do the
halves lie?  Any set can be cut; split_limit() is what 95 of 100 sets of one cell stay under.  A width does not tell: a tenth
of a look-alike cell's spikes leaves the band as it was (g6 0312 -e, blends of children 1.5-2.2 bands apart, 10 %: the
width told 63 of 100 pairs of a blend and a pure child right, the cut 94).

follows() asks the timing of a cell's burst spikes, which are smaller and out of the band: most of B comes shortly after a
spike of A, seldom before one, and hardly ever inside the refractory period.
"""
import numpy as np

BEFORE, AFTER, SHIFT, CAP, MIN_N = 9, 14, 3, 300, 25
FINE, OWN = 0.25, 2.0                                    # a spike's own shift: the step and the reach, samples
SIZES, SEEN, GAP_BAND = 0.07, 4.0, 2.2                   # size_gap(): how far a channel's proportion varies; noise SD a channel needs; gaps to a band
FAR = 8.0                                                # the largest distance given: past it, all are as far
BURST_MS = (3.0, 30.0)                                   # a burst's intervals


def _aligned(W, rows, peak, before, after, cap, seed):
    """Up to `cap` of the spikes, each at its best shift to their median, SHIFT samples of room on both sides."""
    try:
        from .fiber_autosort import realign, shifted
    except ImportError:                                  # pragma: no cover
        from fiber_autosort import realign, shifted
    n = len(rows)
    if n > cap:
        rows = np.sort(np.random.default_rng([seed, n, int(rows[0])]).choice(rows, cap, False))
    ns = W.shape[1]
    lo, hi = max(SHIFT, int(peak) - int(before)), min(ns - SHIFT, int(peak) + int(after) + 1)
    if hi - lo < 5:
        raise ValueError(f"windows of {ns} samples with the peak at {peak} are too short to compare bands")
    a, b = lo - SHIFT, hi + SHIFT                        # room for the shift between two medians
    if (b - a) % 2 == 0:                                 # shifted() cuts an odd number about its centre
        b, hi = b - 1, hi - 1
    half = (b - a) // 2
    own = np.arange(-OWN, OWN + 1e-9, FINE)
    return realign(shifted(np.asarray(W[rows], np.float64), own, a + half, half, baseline=0), amp=(0.5, 1.7))[0]


def grown(s2, m, grow):
    """The band's square on each channel with what a size that varies by `grow` of itself adds; m (samples, channels)."""
    return s2 + float(grow) ** 2 * (m * m).mean(0)


def shape_of(W, rows, peak, *, before=BEFORE, after=AFTER, cap=CAP, min_n=MIN_N, seed=0, grow=0.0):
    """The median and band of spikes `rows` of the windows W (n, samples, channels), or None under min_n of them.  s2 the band's
    square per channel, w2 the same with grow (module docstring)."""
    try:
        from .fiber_autosort import shift_matrix
    except ImportError:                                  # pragma: no cover
        from fiber_autosort import shift_matrix
    rows = np.asarray(rows, np.int64)
    if len(rows) < max(4, int(min_n)):
        return None
    n = len(rows)
    X = _aligned(W, rows, peak, before, after, cap, seed)
    m = np.median(X, 0)
    q = np.percentile(X[:, SHIFT:-SHIFT], [25, 75], axis=0)
    s2 = np.maximum((((q[1] - q[0]) / 1.349) ** 2).mean(0), 1e-9)
    K = shift_matrix(len(m), np.arange(-SHIFT, SHIFT + 1e-9, FINE), SHIFT, len(m) - SHIFT)
    sh = np.einsum("kij,jc->kic", K, m)
    m = m[SHIFT:-SHIFT]
    return dict(m=m, sh=sh, e=(sh * sh).sum((1, 2)), s2=s2, w2=grown(s2, m, grow), n=min(n, cap))


def size_gap(m, a, noise, sizes=SIZES):
    """How far the channels of m (..., samples, channels) are from the proportions of a, the size of the whole free, on the worst channel that
    either sees (SEEN noise SD).  noise (..., channels): the variance of the difference of the two at one sample.  0 where none is seen."""
    e = np.maximum((a * a).sum(-2), 1e-9)
    r = (m * a).sum(-2) / e                                                       # each channel's size, a = 1
    seen = np.maximum(-m.min(-2), -a.min(-2)) >= SEEN
    w = np.where(seen, e, 0.0)
    c = np.maximum((r * w).sum(-1) / np.maximum(w.sum(-1), 1e-9), 0.2)[..., None]
    z = np.abs(r / c - 1) / np.sqrt(sizes ** 2 + 4.8 * noise / e)                  # 4.8: neighbouring samples share their noise
    return np.where(seen, z, 0.0).max(-1)


def split_of(W, rows, peak, *, cap=400, parts=4, few=6, share=0.05, seed=0):
    """How far apart, in bands, the two halves of the spikes lie at the cut that parts them most; 0 with too few to cut.  The
    size of each spike is taken out first (a cell's spikes shrink in a burst), then the cut is sought along the `parts`
    strongest components of what is left and settled by moving each spike to the nearer half."""
    rows = np.asarray(rows, np.int64)
    if len(rows) < 2 * few:
        return 0.0
    X = _aligned(W, rows, peak, BEFORE, AFTER, cap, seed)[:, SHIFT:-SHIFT]
    n, m = len(X), np.median(X, 0)
    s2 = np.maximum((((np.percentile(X, 75, 0) - np.percentile(X, 25, 0)) / 1.349) ** 2).mean(0), 1e-9)
    g = (X * m).sum((1, 2)) / max((m * m).sum(), 1e-9)
    Z = ((X - g[:, None, None] * m) / np.sqrt(s2)).reshape(n, -1)
    U, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    P = U[:, :parts] * s[:parts]
    edge, best = max(few, int(share * n)), 0.0
    at = np.arange(edge, n - edge)
    if not len(at):
        return 0.0
    for j in range(P.shape[1]):
        x = np.sort(P[:, j])
        c = np.cumsum(x)
        gain = at * (n - at) * (c[at - 1] / at - (c[-1] - c[at - 1]) / (n - at)) ** 2
        for cut in (x[at[gain.argmax()]], np.quantile(x, 0.1), np.quantile(x, 0.9)):
            q = P[:, j] >= cut
            for _ in range(8):
                if min(q.sum(), n - q.sum()) < few:
                    break
                r = ((P - P[q].mean(0)) ** 2).sum(1) < ((P - P[~q].mean(0)) ** 2).sum(1)
                if (r == q).all():
                    break
                q = r
            k = int(q.sum())
            if min(k, n - k) < few:
                continue
            d = ((np.median(X[q], 0) - np.median(X[~q], 0)) ** 2).mean(0) - 1.57 * s2 * (1 / k + 1 / (n - k))
            best = max(best, float(np.sqrt(np.maximum(d, 0) / s2).max()))
    return best


def split_limit(n):
    """The split_of() that 95 of 100 sets of n spikes of one cell stay under (g6 0312 -e, 450 children): 1.34 bands for 80
    spikes, 1.02 for 200, 0.85 from 400."""
    return 0.45 + 8.0 / np.sqrt(np.clip(n, 12, 400))


def _pairs(a, B, free):
    """The distances of shape a to each of the shapes B."""
    sh, e = np.stack([b["sh"] for b in B]), np.stack([b["e"] for b in B])                  # (b, k, L, C), (b, k)
    c = np.einsum("bkic,ic->bk", sh, a["m"], optimize=True)
    g = np.clip(c / np.maximum(e, 1e-9), 0.4, 2.5)
    k = (g * g * e - 2 * g * c).argmin(1)
    at = np.arange(len(B))
    f = g[at, k][:, None, None] if free else 1.0
    D = ((a["m"] - f * sh[at, k]) ** 2).mean(1)                                            # (b, C)
    s2 = np.stack([b["s2"] for b in B])
    n = np.array([b["n"] for b in B], float)[:, None]
    key = "s2" if free else "w2"
    wide = (a.get(key, a["s2"]) + np.stack([b.get(key, b["s2"]) for b in B])) / 2
    D = np.maximum(D - 1.57 * (a["s2"] / a["n"] + s2 / n), 0) / wide                       # 1.57: the variance of a median
    return np.minimum(np.sqrt(D.max(1)), FAR)


def distance(A, B, free=False):
    """The band distance (module docstring) of two groups, lists of shape_of()'s; nan when either has none to compare."""
    A, B = [x for x in A if x is not None], [x for x in B if x is not None]
    if not A or not B:
        return float("nan")
    if len(A) > len(B):
        A, B = B, A
    w = np.sqrt([b["n"] for b in B])
    v = np.sqrt([a["n"] for a in A])
    return float(sum(x * (w * _pairs(a, B, free)).sum() for a, x in zip(A, v)) / (v.sum() * w.sum()))


def out_of_band(limit, A, B):
    """True when groups A and B lie further apart than `limit` bands (0 = not asked; nothing to compare passes)."""
    return limit > 0 and distance(A, B) > limit


def follows(ta, tb, sr, *, share=0.35, refrac_ms=2.0, burst_ms=BURST_MS, max_refrac=0.05):
    """Do the spikes tb come as A's burst spikes do?  (verdict, the share of tb within burst_ms after a spike of ta, less
    what A's rate gives by chance.)  True when that share is at least `share`, twice as many follow as precede, and the
    pairs inside the refractory period are at most max_refrac of those that follow."""
    ta, tb = np.sort(np.asarray(ta, np.int64)), np.sort(np.asarray(tb, np.int64))
    if len(ta) < 2 or not len(tb):
        return False, 0.0
    ms = float(sr) / 1000.0
    lo, hi, ref = burst_ms[0] * ms, burst_ms[1] * ms, float(refrac_ms) * ms

    def count(x, y):                                     # per tb: spikes of ta at x..y samples from it
        return np.searchsorted(ta, tb + y, "right") - np.searchsorted(ta, tb + x, "left")
    after, before = count(-hi, -lo) > 0, count(lo, hi) > 0
    # by chance: spikes of A a tenth of a second and more away, in stretches as long as the burst's
    far = np.mean([(count(-s - hi, -s - lo) > 0).mean() for s in (100 * ms, 150 * ms, 200 * ms)])
    got = float((after.mean() - far) / max(1.0 - far, 1e-9))
    near = int(count(-ref, ref).sum())
    return bool(got >= share and after.sum() >= 2 * before.sum() and near <= max_refrac * after.sum()), got
