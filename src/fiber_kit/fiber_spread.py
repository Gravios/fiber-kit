"""Would two sets of spikes be one cell by their SPREAD?  (0.172.0)

Two medians can agree within every threshold while their spikes do not: the union of two cells is wider than either.
union_spread compares, at every sample and channel about the spike, the interquartile range of the two sets together
with the larger of their own, and returns the mean of the five largest ratios: about 1 for two halves of one cell, more
where the two lie beside each other.  The sets are drawn equal in number, or the larger one would hide the smaller.

It must be asked WITHIN A STRETCH OF TIME.  Over a session a drifting cell is as wide as two (g6 0312: a unit's
amplitude IQR is 1.2 x its value within 20 minutes in the median, up to 3 x), and a veto on spikes pooled over the hours
refused right merges and helped nothing; within stretches it helped.  stretch_spread takes the stretches both sets fire
in and says nan when there is none: two pieces that never fire together cannot be judged so.
"""
import numpy as np

BEFORE, AFTER, SHIFT, TOP = 6, 8, 4, 5                    # the samples compared about the peak; the free shift; ratios averaged


def _draw(rows, k, seed):
    return rows if len(rows) <= k else np.sort(np.random.default_rng([seed, len(rows), int(rows[0])]).choice(rows, k, False))


def union_spread(W, a, b, peak, *, cap=200, min_n=25, before=BEFORE, after=AFTER):
    """The ratio (module docstring) of spikes a and b (rows of the windows W (n, samples, channels)); nan when either has
    fewer than min_n.  b is moved by the whole samples (+-4) that bring its median best onto a's.  Compared: the samples from `before` before the peak to `after` after it, cut to what
    stays in the window under that shift, on every channel."""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    n = min(len(a), len(b), cap)
    if n < max(4, min_n):
        return float("nan")
    ns = W.shape[1]
    lo, hi = max(SHIFT, peak - int(before)), min(ns - SHIFT, peak + int(after) + 1)
    if hi - lo < 3:                                      # a window too short to move in
        lo, hi = 0, ns
    A = np.asarray(W[_draw(a, n, 0)], np.float32)[:, lo:hi]
    Bw = np.asarray(W[_draw(b, n, 1)], np.float32)
    ma, mb = np.median(A, 0), np.median(Bw, 0)

    def cos(s):
        x = mb[lo + s:hi + s]
        return float((ma * x).sum() / max(np.linalg.norm(x), 1e-9))
    s = max(range(-SHIFT, SHIFT + 1) if lo >= SHIFT and hi <= ns - SHIFT else (0,), key=cos)
    B = Bw[:, lo + s:hi + s]

    def iqr(x):
        q = np.percentile(x, [25, 75], axis=0)
        return q[1] - q[0]
    own = np.maximum(np.maximum(iqr(A), iqr(B)), 1e-6)
    return float(np.sort((iqr(np.concatenate([A, B])) / own).ravel())[-TOP:].mean())


def stretch_spread(W, res, a, b, peak, stretch, *, cap=200, min_n=25, most=3, before=BEFORE,
                   after=AFTER):
    """union_spread within the stretches of `stretch` samples in which both sets have at least min_n spikes, the mean of
    the `most` best filled; nan when there is none."""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    if not len(a) or not len(b):
        return float("nan")
    t0 = min(res[a].min(), res[b].min())
    ka, kb = (res[a] - t0) // int(stretch), (res[b] - t0) // int(stretch)
    n = int(max(ka.max(), kb.max())) + 1
    m = np.minimum(np.bincount(ka, minlength=n), np.bincount(kb, minlength=n))
    ks = [k for k in np.argsort(-m, kind="stable")[:most] if m[k] >= min_n]
    if not ks:
        return float("nan")
    return float(np.mean([union_spread(W, a[ka == k], b[kb == k], peak, cap=cap, min_n=min_n, before=before,
                                       after=after) for k in ks]))
