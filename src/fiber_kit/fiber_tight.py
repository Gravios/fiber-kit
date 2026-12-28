"""First components with tight bands.  (0.183.0)

The band of a component is how far its spikes spread about its median waveform: per channel, the robust variance
(interquartile range) at each sample about the peak, averaged, over the channel's noise variance; 1 = the noise alone.
A mixture component can be a compact Gaussian in the features and still be wide on one channel -- two cells, two
energy levels, a burst's whole range.  Every component wider than the limit on ANY channel is cut in two along the
three largest components of its spikes less their median, and the pieces again, until all are tight or too small (MIN_N, MIN_PART).
What belongs together is the joins' to decide.

With grow > 0 the limit rises with the component's size on each channel, by (grow x its median's root mean square)^2: a cell's spikes differ
in size by a share of their size, and a limit in noise alone cuts a large cell into levels and leaves a small one whole.

g6 0312 -e, the top band of three 30-minute chunks: spikes in a component of another ns2 unit 5.1 % with 60 mixture
components, 3.6 % after cutting at 2.5 (143 components, 8 s a chunk); a mixture of 160: 3.9 % (70 s).
"""
import numpy as np

BEFORE, AFTER, NPC = 6, 8, 3                              # samples about the peak; components a cut looks at
MIN_N, MIN_PART = 50, 20                                  # smallest component cut, smallest piece


def about_median(W, rows, peak, baseline=None):
    """(n, nsamp', nchan) windows of the rows about the peak, each at its best shift (+-1.5) to their median; the median.
    baseline: the samples at a window's start whose mean is subtracted first (fiber_autosort.shifted; None = its default, 0 = none)."""
    from .fiber_autosort import shifted                              # which imports much of the kit
    X = np.asarray(W[rows], np.float64)
    ns, half = X.shape[1], (BEFORE + AFTER) // 2
    X = shifted(X, np.arange(-1.5, 1.51, 0.5), int(np.clip(peak - BEFORE + half, half, ns - 1 - half)), half,
                baseline=baseline)
    m = np.median(X[X.shape[0] // 2], 0)
    for _ in range(2):
        Y = X[((X - m) ** 2).sum((2, 3)).argmin(0), np.arange(len(rows))]
        m = np.median(Y, 0)
    return Y, m


def band_width(Y, noise):
    """(nchan,): the robust variance about the median over the noise variance, averaged over the samples."""
    q = np.percentile(Y, [25, 75], axis=0)
    return (((q[1] - q[0]) / 1.349) ** 2).mean(0) / noise


def cut(Y, m, noise, seed=0):
    """bool per spike: the second of two gaussians on the NPC largest components of the noise-scaled residuals."""
    from sklearn.mixture import GaussianMixture
    R = ((Y - m) / np.sqrt(noise)).reshape(len(Y), -1)
    F = R @ np.linalg.eigh(R.T @ R / len(R))[1][:, ::-1][:, :NPC]
    return GaussianMixture(2, random_state=seed, n_init=2, reg_covar=1e-3).fit(F).predict(F) == 1


def allowed(m, noise, limit, grow=0.0):
    """(nchan,): the widest band a component with the median m may have, in noise variances."""
    return limit + float(grow) ** 2 * (m * m).mean(0) / noise


def tighten(W, comps, peak, limit, noise, *, min_n=MIN_N, min_part=MIN_PART, seed=0, baseline=None, grow=0.0):
    """The components (rows arrays) with every one wider than `limit` (allowed()) on any channel cut until it is not; a component
    under min_n spikes, or whose cut leaves under min_part, stays.  Rows stay sorted."""
    out, todo = [], list(comps)[::-1]
    while todo:
        r = todo.pop()
        if len(r) >= min_n:
            Y, m = about_median(W, r, peak, baseline=baseline)
            if (band_width(Y, noise) > allowed(m, noise, limit, grow)).any():
                s = cut(Y, m, noise, seed)
                if min(s.sum(), (~s).sum()) >= min_part:
                    todo += [r[s], r[~s]]
                    continue
        out.append(r)
    return out
