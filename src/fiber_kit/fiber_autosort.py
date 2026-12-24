"""fiber-autosort — group the small fragments of a sort whose median waveforms agree (0.137.0).

The curator's loop on low-amplitude units, automated: take the small clusters a sort split a
low-amplitude cell into, realign each one's spikes to its own median, prune the spikes that do not
fit (for the median only; no spike is dropped), and merge the two fragments whose medians agree best
-- after the best sub-sample shift and an amplitude scale near 1 -- on the channels where the spike
is (the deepest --top-ch of the larger one, or --channels).  The merged group is realigned and pruned
again and the comparison goes on until no pair agrees within --thr.

Agreement is RELATIVE: the residual energy of one median fitted by the other, over its own energy,
taken both ways (the larger).  A measure scaled by the noise of a median stops merging as a group
grows (its median becomes precise, any real drift or burst variation then looks significant), so it
is not used.  The channels outside the comparison can VETO a merge: when the two medians differ
there by more than --veto-k standard errors of a median difference and by more than --veto-frac of
the larger trough, they are two cells that look alike where the spike is largest.

The spike TIMES veto too (0.164.0): two groups whose spikes fall within --refrac-ms of each other more than
--refrac-thr times as often as chance are two cells, however alike their medians (fiber_ccg.refractory_gate,
as fiber-overlap-merge and fiber-xcorr-merge have it).  It judges the whole groups, at the moment they would
merge, and says nothing where fewer than --refrac-min-exp pairs are expected.  Without it the stage undid the
others' vetoes: on g6 0312 it joined four pairs fiber-overlap-merge had just refused, and one group of 57,342
spikes held several cells with clean refractory periods of their own.

The SPIKES limit a merge too (--residual, 0.182.0): the most one median waveform may fit the spikes of both
groups worse than each group's own does, on any channel, in noise variances, within --spread-min minutes
(fiber_spread.stretch_residual).  --baseline (0.185.0) is the number of samples at a window's start whose mean
is subtracted before any spike is compared, in the realignment and in the limits: 3 as before, 0 for windows
cut from the filtered signal.  There that mean is noise put on every sample, and the part of the spike those
samples hold moves the window with the spike's size: on g6 0312 -e the two halves by size of one unit cost one
median 0.79 with it and 0.23 without (two look-alike units 1.22 and 0.79 at the 10th percentile).

Measured on g7 0316 `-e` (a lowmix sort, the 168 clusters of >= 10 spikes in the amplitude range of
four units the curator then built by hand from 20 of them): pairs of those 20 are grouped with
precision 1.00 / recall 0.49 at --thr 0.12 (0.66 at 0.16, 0.79 at 0.20), joining 11 / 27 / 53 other
clusters the curator had kept apart or not reached.  Without the veto (--veto-k 0) the same --thr
gives precision 0.62 / recall 0.34 and joins 27.

As a plan step (0.139.0): after fiber-lowmix in the `cluster` profile, fc_cluster_lowmix ->
fc_cluster_lowmix_autosort; the FK_AUTOSORT_* knobs set its flags' defaults.

Speed (0.138.0): moving the spikes by the sub-sample shifts is one matrix product (the Fourier shift of the
mirror-padded window applied to unit impulses once), the pair comparisons are vectorized one group against
all, and the pair table is an array: 14 s instead of 65 s for 421 clusters on one core, the same groups.
--jobs spreads the first realignment of every cluster over processes; --gpu realigns on CuPy.

Writes (standalone) the stage <out> (default <clu-stage>_autosort): the .clu with each group under the
smallest id of its members, the .clc kept (its children stay under their clusters; with no hierarchy,
one child per original cluster), the .clp rebuilt, and <base>.autosort.<method>.<g>.<out>.tsv (the
groups and the merges in order).  As a Klusters plugin (--final-clu; klusters/fiber-autosort.yaml)
it runs on the sub-session of the selected clusters and writes %final (one id per group, from 2)
with a .clc beside it whose children are the selected clusters, so the merged ones come back with
their origins as children.
"""
import argparse
import os
import sys

import numpy as np

try:
    from . import config as cfgmod
    from . import fiber_ccg as fcg
    from . import fiber_chunks as fch
    from . import morpho_places as mpl, fiber_levels as flv
    from . import fiber_lib as fl
    from . import fiber_spread as fsp
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:                                       # pragma: no cover
    import config as cfgmod
    import fiber_ccg as fcg
    import fiber_chunks as fch
    import morpho_places as mpl
    import fiber_levels as flv
    import fiber_lib as fl
    import fiber_spread as fsp
    import neuro_io as nio
    import session_yaml as sy

# FK_* knobs (CLI > env > $FK_CONFIG > default), as a plan step after fiber-lowmix (the `cluster` profile).
_KNOBS = {
    "FK_AUTOSORT_MIN_N": ("min_n", int), "FK_AUTOSORT_MAX_DEPTH": ("max_depth", float),
    "FK_AUTOSORT_CHANNELS": ("channels", str), "FK_AUTOSORT_TOP_CH": ("top_ch", int),
    "FK_AUTOSORT_HALF_WIN": ("half_win", int), "FK_AUTOSORT_MAX_SHIFT": ("max_shift", float),
    "FK_AUTOSORT_PRUNE_K": ("prune_k", float), "FK_AUTOSORT_THR": ("thr", float),
    "FK_AUTOSORT_MIN_RATIO": ("min_ratio", float), "FK_AUTOSORT_VETO_K": ("veto_k", float),
    "FK_AUTOSORT_AMP_SPAN": ("amp_span", float),
    "FK_AUTOSORT_SPREAD": ("spread", float), "FK_AUTOSORT_SPREAD_RAW": ("spread_raw", float), "FK_AUTOSORT_RESIDUAL": ("residual", float),
    "FK_AUTOSORT_BASELINE": ("baseline", int),
    "FK_AUTOSORT_SPREAD_ALIGNED": ("spread_aligned", int), "FK_AUTOSORT_SPREAD_MIN": ("spread_min", float),
    "FK_AUTOSORT_SPREAD_BEFORE": ("spread_before", int), "FK_AUTOSORT_SPREAD_AFTER": ("spread_after", int),
    "FK_AUTOSORT_VETO_FRAC": ("veto_frac", float), "FK_AUTOSORT_MAX_SPIKES": ("max_spikes", int),
    "FK_AUTOSORT_SKIP": ("skip", str), "FK_AUTOSORT_JOBS": ("jobs", int), "FK_AUTOSORT_SEED": ("seed", int),
    "FK_AUTOSORT_REFRAC_MS": ("refrac_ms", float), "FK_AUTOSORT_REFRAC_THR": ("refrac_thr", float),
    "FK_AUTOSORT_REFRAC_MIN_EXP": ("refrac_min_exp", float),
    "FK_AUTOSORT_DRIFT": ("drift", str), "FK_AUTOSORT_DRIFT_MISSING": ("drift_missing", str),
    "FK_AUTOSORT_DRIFT_BY": ("drift_by", str),
    "FK_AUTOSORT_LEVELS": ("levels", float), "FK_AUTOSORT_LEVELS_MIN": ("levels_min", int),
}


# ── waveforms ────────────────────────────────────────────────────────────────────────────────────────
_KCACHE = {}


def shift_matrix(ns, shifts, lo, hi):
    """(nshift, hi-lo, ns): the linear map from a window of ns samples to its samples lo..hi-1 moved by each
    shift -- the Fourier shift of the mirror-padded window, applied to unit impulses once and cached, so
    moving n spikes is one matrix product instead of 2 x nshift FFTs per call."""
    key = (int(ns), tuple(np.round(np.asarray(shifts, float), 9)), int(lo), int(hi))
    if key not in _KCACHE:
        E = np.eye(ns)
        F = np.fft.rfft(np.concatenate([E, E[::-1]], axis=0), axis=0)          # (ns+1, ns): one impulse per column
        f = np.fft.rfftfreq(2 * ns)[:, None]
        _KCACHE[key] = np.stack([np.fft.irfft(F * np.exp(-2j * np.pi * f * s), n=2 * ns, axis=0)[:ns][lo:hi]
                                 for s in shifts])
    return _KCACHE[key]


BASELINE = 3                                      # samples at a window's start whose mean shifted() subtracts by default


def shifted(W, shifts, centre, half, xp=np, baseline=None):
    """W (n, nsamp, nchan) -> (nshift, n, 2*half+1, nchan): each spike moved by every shift (samples,
    sub-sample by the Fourier shift on the mirror-padded window), the baseline (the mean of the window's
    first `baseline` samples; None = BASELINE, 0 = none) subtracted, cut to center +- half.  xp: numpy, or
    CuPy for the GPU (backend.xp()).
    The baseline is for windows that carry an offset.  In windows cut from the high-passed signal the first
    samples are background like the rest (it is not slow against 1 ms), so their mean is noise put on every
    sample, and the part of the spike they hold moves the window with the spike's size: on g6 0312 -e
    spike-free windows have 0.77 of the edge noise's variance before it and 1.6 after (0.185.0)."""
    b = BASELINE if baseline is None else int(baseline)
    W = xp.asarray(np.asarray(W), dtype=xp.float64)
    if b > 0:
        W = W - W[:, :b].mean(1, keepdims=True)
    K = xp.asarray(shift_matrix(W.shape[1], shifts, centre - half, centre + half + 1))
    nk, L, ns = K.shape
    n, _, C = W.shape
    out = K.reshape(nk * L, ns) @ W.transpose(1, 0, 2).reshape(ns, n * C)     # one BLAS product
    return out.reshape(nk, L, n, C).transpose(0, 2, 1, 3)


def realign(S, amp=(0.8, 1.25), iters=3, xp=np):
    """S from shifted().  Each spike takes the shift at which a scaled copy of the group's median fits it
    best; the median is taken again (iters times).  Returns (aligned (n, L, C), residual per spike) as
    numpy arrays, whatever xp computed them."""
    k0 = S.shape[0] // 2
    m = xp.median(S[k0], axis=0)
    S = xp.ascontiguousarray(S)
    SS = (S * S).sum((2, 3))                                    # |s|^2 per shift and spike
    X, r = S[k0], None
    idx = xp.arange(S.shape[1])
    for _ in range(iters):
        mm = float((m * m).sum())
        Sm = S.reshape(S.shape[0], S.shape[1], -1) @ m.reshape(-1)
        a = xp.clip(Sm / max(mm, 1e-9), amp[0], amp[1])
        r = SS - 2 * a * Sm + a * a * mm                        # |s - a m|^2
        k = r.argmin(0)
        X = S[k, idx]
        m = xp.median(X, axis=0)
    out = r.min(0)
    if xp is not np:
        return xp.asnumpy(X), xp.asnumpy(out)
    return X, out


def prune(r, k):
    """Spikes whose residual is within median + k x 1.4826 MAD (k <= 0: all)."""
    if k <= 0 or len(r) < 5:
        return np.ones(len(r), bool)
    med = np.median(r)
    return r <= med + k * 1.4826 * np.median(np.abs(r - med))


def fshift(m, s):
    """A median (L, C) moved by s samples (Fourier shift, mirror-padded)."""
    F = np.fft.rfft(np.concatenate([m, m[::-1]], axis=0), axis=0)
    f = np.fft.rfftfreq(2 * len(m))[:, None]
    return np.fft.irfft(F * np.exp(-2j * np.pi * f * s), axis=0)[:len(m)]


class Group:
    """A group of clusters: its members, its pruned aligned spikes' median, that median at every shift."""

    def __init__(self, members, rows, X, n, shifts):
        self.members, self.rows, self.n = list(members), rows, int(n)
        self.m = np.median(X, 0)
        self.sh = np.stack([fshift(self.m, s) for s in shifts])
        self.depth = -self.m.min(0)                       # trough depth per channel


def compare_many(g, hs, masks, amp, sig2, veto_k, veto_frac):
    """compare() of g with every group of hs at once; masks (H, C) boolean, the channels compared per pair.
    Returns arrays (rel, ratio, veto) of length H."""
    H = len(hs)
    Hm = np.stack([h.m for h in hs])                              # (H, L, C)
    Hsh = np.stack([h.sh for h in hs])                            # (H, K, L, C)
    M = masks[:, None, :].astype(np.float64)                      # (H, 1, C)
    lo, hi = amp
    # g's median fitted by h's shifted medians
    ga = g.m[None] * M                                            # (H, L, C)
    e1 = (ga * ga).sum((1, 2))
    num1 = np.einsum("hklc,hlc->hk", Hsh, ga)
    den1 = np.einsum("hklc,hc->hk", Hsh * Hsh, masks.astype(np.float64))
    sc1 = np.clip(num1 / np.maximum(den1, 1e-9), lo, hi)
    d1 = e1[:, None] - 2 * sc1 * num1 + sc1 * sc1 * den1
    k1 = d1.argmin(1)
    r1 = d1[np.arange(H), k1] / np.maximum(e1, 1e-9)
    # h's median fitted by g's shifted medians
    ha = Hm * M
    e2 = (ha * ha).sum((1, 2))
    num2 = np.einsum("klc,hlc->hk", g.sh, ha)
    den2 = np.einsum("klc,hc->hk", g.sh * g.sh, masks.astype(np.float64))
    sc2 = np.clip(num2 / np.maximum(den2, 1e-9), lo, hi)
    d2 = e2[:, None] - 2 * sc2 * num2 + sc2 * sc2 * den2
    k2 = d2.argmin(1)
    r2 = d2[np.arange(H), k2] / np.maximum(e2, 1e-9)
    rel = np.maximum(r1, r2)
    pa = np.where(masks, g.depth[None], -np.inf).max(1)
    pb = np.where(masks, np.stack([h.depth for h in hs]), -np.inf).max(1)
    ratio = np.minimum(pa, pb) / np.maximum(np.maximum(pa, pb), 1e-9)
    veto = np.zeros(H, bool)
    other = ~masks
    if veto_k > 0 and other.any():
        ar = np.arange(H)
        R1 = np.abs(g.m[None] - sc1[ar, k1][:, None, None] * Hsh[ar, k1])        # the better way decides
        R2 = np.abs(Hm - sc2[ar, k2][:, None, None] * g.sh[k2])
        R = np.where((r1 <= r2)[:, None, None], R1, R2)
        diff = np.where(other[:, None, :], R, 0.0).max((1, 2))
        se = np.sqrt(sig2 * 1.57 * (1.0 / g.n + 1.0 / np.array([h.n for h in hs], float)))
        top = np.maximum(np.abs(g.m).max(), np.abs(Hm).max((1, 2)))
        veto = (diff > veto_k * se) & (diff > veto_frac * top) & other.any(1)
    return rel, ratio, veto


def compare(g, h, chans, amp, sig2, veto_k, veto_frac):
    """(relative difference, amplitude ratio, vetoed) of two groups.  The difference is the residual energy
    of one median fitted by the other (best shift, scale in amp) over its own energy, on `chans`, the
    larger of the two ways.  Vetoed when, at the best fit, another channel differs by more than veto_k
    standard errors of a median difference and more than veto_frac of the larger trough."""
    mask = np.zeros((1, g.m.shape[1]), bool)
    mask[0, list(chans)] = True
    rel, ratio, veto = compare_many(g, [h], mask, amp, sig2, veto_k, veto_frac)
    return float(rel[0]), float(ratio[0]), bool(veto[0])


def drift_correct(W, d, y):
    """Spikes W (n, nsamp, nchan) recorded while the cells sat d um (per spike) further along the shank
    than on average (morpho_drift's sign), brought back to the average place: each site takes the value
    the spike had d um further on, linearly interpolated between the sites by their coordinate y along
    the shank (as the drift table gives them).  Beyond the end sites the end value is kept."""
    W = np.asarray(W, np.float64)
    y = np.asarray(y, float)
    o = np.argsort(y)
    ys = y[o]
    q = y[None, :] + np.asarray(d, float)[:, None]                      # (n, C) where each site reads
    j = np.clip(np.searchsorted(ys, q), 1, len(ys) - 1)
    w = np.clip((q - ys[j - 1]) / np.maximum(ys[j] - ys[j - 1], 1e-9), 0.0, 1.0)
    a, b = o[j - 1], o[j]                                               # channel indices, (n, C)
    n = np.arange(len(W))[:, None]
    Wa = W[n, :, a].transpose(0, 2, 1)                                  # (n, nsamp, C)
    Wb = W[n, :, b].transpose(0, 2, 1)
    return Wa * (1 - w)[:, None, :] + Wb * w[:, None, :]


class DriftView:
    """The .spk rows, each corrected for the drift at its time (drift_correct) when read."""

    def __init__(self, spk, dz, y):
        self.base, self.dz, self.y = spk, np.asarray(dz, float), np.asarray(y, float)
        self.shape = spk.shape
        self.filename = getattr(spk, "filename", None)
        self.offset = getattr(spk, "offset", 0)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, rows):
        return drift_correct(self.base[rows], self.dz[rows], self.y)


class PlaceView:
    """The .spk rows, each site scaled to what the spike's cell gives it at the shank's mean place (morpho_places): a
    site is scaled by its own ratio, no site is mixed with another.  at: per row the index into log_ratio, -1 = as it is."""

    def __init__(self, spk, dz, at, log_ratio):
        self.base, self.dz, self.at, self.lr = spk, np.asarray(dz, float), np.asarray(at), np.asarray(log_ratio, float)
        self.shape = spk.shape
        self.filename = getattr(spk, "filename", None)
        self.offset = getattr(spk, "offset", 0)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, rows):
        W = np.asarray(self.base[rows], np.float64)
        at = self.at[rows]
        f = np.clip((self.dz[rows] - mpl.SHIFTS[0]) / (mpl.SHIFTS[1] - mpl.SHIFTS[0]), 0, len(mpl.SHIFTS) - 1)
        i = np.minimum(f.astype(int), len(mpl.SHIFTS) - 2)
        w = (f - i)[:, None]
        g = np.exp(-(self.lr[at, i] * (1 - w) + self.lr[at, i + 1] * w))
        g[at < 0] = 1.0
        return W * g[:, None, :]


def drift_per_spike(table_path, times_s):
    """(drift per spike in um, the sites' coordinates) from a fiber-morpho drift table."""
    try:
        from . import morpho_drift as mdr
    except ImportError:                                   # pragma: no cover
        import morpho_drift as mdr
    y = mdr.read_sites(table_path)
    if y is None:
        raise ValueError(f"{table_path}: no sites line (a table from before fiber-kit 0.140.0): run fiber-morpho "
                         "drift again")
    if len(np.unique(y)) < len(y):
        raise ValueError(f"{table_path}: two sites at one place along the shank; the drift cannot be interpolated")
    return mdr.shift_at(mdr.read_table(table_path), times_s), y


def _realign_cluster(rows, spk, shifts, centre, half, amp, prune_k, xp=np, baseline=None):
    X, res = realign(shifted(spk[rows], shifts, centre, half, xp=xp, baseline=baseline), amp, xp=xp)
    keep = prune(res, prune_k)
    return rows[keep], X[keep]


_WORKER = {}


def _pool_init(path, shape, threads, view=None):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(threads)
    mm = np.memmap(path, np.int16, "r", shape=shape)
    _WORKER["spk"] = view[0](mm, *view[1:]) if view else mm


def _pool_task(args):
    c, rows, shifts, centre, half, amp, prune_k, baseline = args
    return (c,) + _realign_cluster(rows, _WORKER["spk"], shifts, centre, half, amp, prune_k, baseline=baseline)


def _first_pass(tasks, spk, jobs, shifts, centre, half, amp, prune_k, xp, log, baseline=None):
    """{cluster: (kept rows, aligned spikes)} for every cluster, in this process or in `jobs` spawned
    workers (each opens the .spk itself).  Workers run when jobs != 1, the .spk is a file, and the GPU
    is not in use (CUDA does not cross processes); the result does not depend on jobs."""
    ncpu = os.cpu_count() or 1
    n = min(len(tasks), ncpu if jobs <= 0 else jobs)
    path = getattr(spk, "filename", None)
    if n <= 1 or path is None or xp is not np or len(tasks) < 8:
        return {c: _realign_cluster(r, spk, shifts, centre, half, amp, prune_k, xp=xp, baseline=baseline) for c, r in tasks}
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    threads = max(1, ncpu // n)
    log(f"[autosort] first pass: {len(tasks)} clusters on {n} processes ({threads} BLAS threads each)")
    shape = tuple(int(v) for v in spk.shape)
    if getattr(spk, "offset", 0):
        return {c: _realign_cluster(r, spk, shifts, centre, half, amp, prune_k, baseline=baseline) for c, r in tasks}
    view = (DriftView, spk.dz, spk.y) if isinstance(spk, DriftView) else \
        (PlaceView, spk.dz, spk.at, spk.lr) if isinstance(spk, PlaceView) else None
    with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"), initializer=_pool_init,
                             initargs=(str(path), shape, threads, view)) as ex:
        args = [(c, r, shifts, centre, half, amp, prune_k, baseline) for c, r in tasks]
        return {c: (rr, X) for c, rr, X in ex.map(_pool_task, args, chunksize=max(1, len(args) // (4 * n)))}


def autosort(clu, spk, *, units=None, min_n=10, max_depth=0.0, channels=None, top_ch=3, half=8, max_shift=2.0,
             shift_step=0.25, amp=(0.8, 1.25), prune_k=3.0, thr=0.12, min_ratio=0.75, veto_k=4.0, veto_frac=0.25,
             max_spikes=3000, skip=(0, 1), seed=0, jobs=1, gpu=False, drift=None, times=None, refrac=0,
             refrac_thr=0.3, refrac_min_exp=5.0, amp_span=0.0, spread=0.0, spread_spk=None, peak=None,
             stretch=0, spread_win=(fsp.BEFORE, fsp.AFTER), spread_raw=0.0, spread_aligned=False,
             residual=0.0, baseline=None, log=None):
    """Group the clusters of `clu` (spk (n, nsamp, nchan) rows in the same order).  Returns
    dict(groups=[sorted member lists], merges=[(rel, ratio, a members, b members)], refused=[the same and the
    refractory ratio], units, vetoed pairs).
    jobs: processes for the first pass (one realignment per cluster; 0 = one per core); gpu: realign on
    CuPy (backend.xp()).  Neither changes the result beyond floating-point rounding.  drift: (um per spike,
    the sites' coordinates along the shank) -- every spike is brought back to the cells' average place
    (drift_correct; with (um, row -> cell, log ratios) of morpho_places instead, PlaceView) before it is realigned, so fragments of one cell from different times compare as one.
    amp_span: largest over smallest trough among a group's clusters (0 = any); min_ratio compares two medians, which a
    growing group carries along.
    spread: largest interquartile range of two groups' spikes together over the larger of their own, on the windows
    spread_spk (default spk) with the spike at sample `peak`, within stretches of `stretch` samples (fiber_spread; 0 = any;
    groups that never fire in one stretch pass).  Needs times.  spread_raw: the same limit on the raw windows (spk as
    given, without the drift correction); a pair must pass both.  spread_aligned: every spike realigned first.
    residual: the most a shared median waveform may fit the two groups' spikes worse than their own two, on any channel of
    the raw windows, in noise variances (fiber_spread.stretch_residual; 0 = any), within the same stretches.
    baseline: the samples at a window's start whose mean is subtracted before any spike is compared (shifted(); None =
    BASELINE, 0 = none), in the realignment, the spread and the residual alike.
    times, refrac (samples): the refractory veto on the groups' spike times (0 or no times: none)."""
    log = log or (lambda m: None)
    raw = spk
    if drift is not None:
        spk = PlaceView(spk, *drift) if len(drift) == 3 else DriftView(spk, *drift)
    xp = np
    if gpu:
        from . import backend as be
        xp = be.xp()
        if xp is np:
            log("[autosort] --gpu: no CuPy device, running on the CPU")
    rng = np.random.default_rng(seed)
    clu = np.asarray(clu)
    ids, cnt = np.unique(clu, return_counts=True)
    cand = [int(c) for c, k in zip(ids, cnt) if k >= min_n and int(c) not in set(skip) and not fch.is_reserved(c)]
    if units is not None:
        cand = [c for c in cand if c in set(units)]
    if len(cand) < 2:
        return dict(groups=[[c] for c in cand], merges=[], refused=[], wider=[], units=cand, vetoed=0, depth={})
    ns = spk.shape[1]
    shifts = np.arange(-max_shift, max_shift + 1e-9, shift_step)
    rows_of = {c: np.flatnonzero(clu == c) for c in cand}

    def sample(r):
        return np.sort(rng.choice(r, max_spikes, replace=False)) if len(r) > max_spikes else r
    # the window center: the median trough sample of the units' deepest channel
    tr = []
    for c in cand:
        m = np.median(np.asarray(spk[sample(rows_of[c])[:500]], np.float64), 0)
        tr.append(int(np.abs(m).max(1).argmax()))
    centre = int(np.clip(np.median(tr), half + 1, ns - half - 2))
    first = _first_pass([(c, sample(rows_of[c])) for c in cand], spk, jobs, shifts, centre, half, amp, prune_k, xp, log,
                        baseline=baseline)
    groups, sse = {}, []
    for c in cand:
        r, X = first[c]
        groups[c] = Group([c], r, X, len(rows_of[c]), shifts)
        sse.append(((X - groups[c].m) ** 2).ravel())
    sig2 = float(np.median(np.concatenate(sse))) / 0.4549 if sse else 1.0      # median of chi2(1) = 0.4549
    depth = {c: float(groups[c].depth.max()) for c in cand}
    if max_depth > 0:
        out = [c for c in cand if depth[c] > max_depth]
        for c in out:
            del groups[c]
        if out:
            log(f"[autosort] {len(out)} clusters deeper than --max-depth {max_depth:g} left as they are")
    keys = sorted(groups)
    N = len(keys)
    nchan = spk.shape[2]
    fixed = None
    if channels:
        fixed = np.zeros(nchan, bool)
        fixed[[c for c in channels if c < nchan]] = True

    def masks_for(g, hs):
        """Channels compared per pair: --channels, or the top_ch deepest of the deeper median."""
        if fixed is not None:
            return np.repeat(fixed[None], len(hs), 0)
        M = np.zeros((len(hs), nchan), bool)
        for i, h in enumerate(hs):
            deep = g if g.depth.max() >= h.depth.max() else h
            M[i, np.argsort(-deep.depth)[:max(1, top_ch)]] = True
        return M
    # pair tables by position in keys (upper triangle used); a pair can merge when ok
    REL = np.full((N, N), np.inf)
    OK = np.zeros((N, N), bool)
    RAT = np.zeros((N, N))
    vetoed = 0

    def fill(i, js):
        nonlocal vetoed
        if not len(js):
            return 0
        g = groups[keys[i]]
        hs = [groups[keys[j]] for j in js]
        rel, ratio, veto = compare_many(g, hs, masks_for(g, hs), amp, sig2, veto_k, veto_frac)
        a_, b_ = np.minimum(i, js), np.maximum(i, js)
        REL[a_, b_] = rel
        RAT[a_, b_] = ratio
        sp = np.array([fl.span_ok(amp_span, *((depth[m],) * 2 for m in g.members + h.members)) for h in hs], bool)
        OK[a_, b_] = (ratio >= min_ratio) & sp & ~veto & (rel < thr)
        return int(veto.sum())
    for i in range(N - 1):
        vetoed += fill(i, np.arange(i + 1, N))
    log(f"[autosort] {N} clusters (>= {min_n} spikes), window {centre - half}..{centre + half} of {ns} "
        f"samples, shifts +-{max_shift:g}, noise sd {np.sqrt(sig2):.0f}; {vetoed} pairs vetoed by another channel")
    alive = np.ones(N, bool)
    merges, refused, wider = [], [], []
    judge = times is not None and refrac > 0
    noise = fsp.edge_noise(raw) if residual > 0 else None
    wide = (spread > 0 or spread_raw > 0 or residual > 0) and times is not None and peak is not None and stretch > 0
    if judge or wide:
        times = np.asarray(times, np.int64)
        dur = int(times.max() - times.min()) + 1
    while True:
        cand_rel = np.where(OK, REL, np.inf)
        flat = int(cand_rel.argmin())
        x, y = divmod(flat, N)
        if not np.isfinite(cand_rel[x, y]):
            break
        rel = float(REL[x, y])
        gx, gy = groups[keys[x]], groups[keys[y]]
        if judge:
            ta, tb = (np.sort(times[np.concatenate([rows_of[m] for m in g.members])]) for g in (gx, gy))
            v = fcg.refractory_gate(ta, tb, dur, refrac, thr=refrac_thr, min_exp=refrac_min_exp)
            if v["verdict"] == "veto":                   # until one of the two has grown (fill judges it anew)
                refused.append((rel, float(RAT[x, y]), sorted(gx.members), sorted(gy.members), float(v["ratio"])))
                OK[x, y] = False
                continue
        if wide:
            ra, rb = (np.sort(np.concatenate([rows_of[m] for m in g.members])) for g in (gx, gy))
            if any(lim > 0 and fsp.stretch_spread(w, times, ra, rb, peak, stretch, before=spread_win[0],
                                                  after=spread_win[1], aligned=spread_aligned, baseline=baseline) > lim
                   for w, lim in ((raw, spread_raw), (raw if spread_spk is None else spread_spk, spread))) \
                    or residual > 0 and fsp.stretch_residual(raw, times, ra, rb, peak, stretch, noise, before=spread_win[0],
                                                             after=spread_win[1], baseline=baseline) > residual:
                wider.append((sorted(gx.members), sorted(gy.members)))
                OK[x, y] = False
                continue
        r = sample(np.concatenate([rows_of[m] for m in gx.members + gy.members]))
        rr, X = _realign_cluster(r, spk, shifts, centre, half, amp, prune_k, xp=xp, baseline=baseline)
        g = Group(gx.members + gy.members, rr, X, gx.n + gy.n, shifts)
        merges.append((rel, float(RAT[x, y]), sorted(gx.members), sorted(gy.members)))
        del groups[keys[y]]
        groups[keys[x]] = g
        alive[y] = False
        for t in (REL, OK):
            t[y, :] = t[:, y] = (np.inf if t is REL else False)
            t[x, :] = t[:, x] = (np.inf if t is REL else False)
        fill(x, np.flatnonzero(alive & (np.arange(N) != x)))
    out = [sorted(g.members) for g in groups.values()]
    out += [[c] for c in cand if c not in {m for g in out for m in g}]
    return dict(groups=sorted(out), merges=merges, refused=refused, wider=wider, units=cand, vetoed=int(vetoed), depth=depth)


def relabel(clu, groups):
    """Every member of a group takes the group's smallest id."""
    new = np.asarray(clu).copy()
    for g in groups:
        for m in g[1:]:
            new[clu == m] = g[0]
    return new


def hierarchy(clu, new, clc=None):
    """(clc, clp) for the relabelled .clu: the given .clc kept (whole clusters were merged, so its atoms
    stay nested), or without one a child per original cluster -- id + 10000 for the cluster whose id the
    group kept, 20000 + id for the others (the numbering of neurosuite-3's clc.md)."""
    clu = np.asarray(clu, np.int64)
    new = np.asarray(new, np.int64)
    if clc is None:
        clc = np.where(clu == new, clu + 10000, clu + 20000)
        clc[clu <= 1] = clu[clu <= 1]
        nxt = int(clc[~fch.is_reserved(clu)].max(initial=0)) + 1
        for c in np.unique(clu[fch.is_reserved(clu)]):   # the .clp has an entry per child id up to the largest
            clc[clu == c] = nxt; nxt += 1
    clc = np.asarray(clc, np.int64)
    a2f = {}
    for a_, f in zip(clc, new):
        if a2f.setdefault(int(a_), int(f)) != int(f):
            raise ValueError(f"atom {a_} would be under two clusters")
    clp = np.zeros(int(clc.max()), np.int64)
    for a_, f in a2f.items():
        if a_ > 0:
            clp[a_ - 1] = f
    return clc, clp


def write_report(path, res, clu, parts=()):
    ids, cnt = np.unique(clu, return_counts=True)
    n = dict(zip(ids.tolist(), cnt.tolist()))
    with open(path, "w") as fh:
        fh.write("# fiber-autosort: groups of clusters whose median waveforms agree, and the merges in order\n")
        fh.write("kind\tcluster\tmembers\tspikes\trel_diff\tamp_ratio\trefrac_ratio\n")
        for c, n1, c2, n2 in parts:                          # before the merges: a cluster of two levels taken apart
            fh.write(f"split\t{c}\t{c}+{c2}\t{n1}+{n2}\t\t\t\n")
        for g in res["groups"]:
            if len(g) > 1:
                fh.write(f"group\t{g[0]}\t{','.join(map(str, g))}\t{sum(n.get(m, 0) for m in g)}\t\t\t\n")
        for rel, ratio, a_, b_ in res["merges"]:
            fh.write(f"merge\t{min(a_ + b_)}\t{','.join(map(str, a_))}+{','.join(map(str, b_))}\t"
                     f"{sum(n.get(m, 0) for m in a_ + b_)}\t{rel:.4f}\t{ratio:.3f}\t\n")
        for rel, ratio, a_, b_, rr in res.get("refused", []):
            fh.write(f"refused\t{min(a_ + b_)}\t{','.join(map(str, a_))}+{','.join(map(str, b_))}\t"
                     f"{sum(n.get(m, 0) for m in a_ + b_)}\t{rel:.4f}\t{ratio:.3f}\t{rr:.3f}\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="fiber-autosort",
        description="Group the small fragments of a sort whose median waveforms agree where the spike is: each "
                    "realigned to its own median and pruned, then merged greedily (best sub-sample shift, scale "
                    "near 1) while the relative difference stays under --thr; a channel outside the comparison "
                    "that differs vetoes a merge, and so does a cross-correlogram without a refractory dip.  Writes <clu-stage>_autosort, or %%final as a Klusters plugin.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", default="", help="the sort: <base>.clu.<method>.<g>.<stage> ('' = no stage tag)")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_autosort)")
    ap.add_argument("--final-clu", default=None, metavar="PATH",
                    help="Klusters plugin mode (klusters/fiber-autosort.yaml): the input is the sub-session's seed "
                         ".clu; the groups are written to PATH (one id per group, from 2) with a .clc beside it whose "
                         "children are the selected clusters")
    ap.add_argument("--min-n", type=int, default=10, help="smallest cluster that is compared")
    ap.add_argument("--max-depth", type=float, default=0.0,
                    help="clusters whose median trough is deeper than this (ADC units) are left as they are; 0 = all")
    ap.add_argument("--channels", default="",
                    help="channels compared, 1-based within the group ('1,2,3'); '' = the --top-ch deepest of the larger median")
    ap.add_argument("--top-ch", type=int, default=3, help="channels compared when --channels is not given")
    ap.add_argument("--half-win", type=int, default=8, help="samples each side of the trough compared")
    ap.add_argument("--max-shift", type=float, default=2.0, help="largest realignment shift, samples")
    ap.add_argument("--shift-step", type=float, default=0.25, help="shift step, samples")
    ap.add_argument("--amp-lo", type=float, default=0.8, help="smallest amplitude scale of a fit")
    ap.add_argument("--amp-hi", type=float, default=1.25, help="largest amplitude scale of a fit")
    ap.add_argument("--prune-k", type=float, default=3.0,
                    help="spikes beyond median + k x 1.4826 MAD of the realignment residual are left out of the median (0 = none)")
    ap.add_argument("--thr", type=float, default=0.12, help="largest relative difference of two medians that merge")
    ap.add_argument("--min-ratio", type=float, default=0.75, help="smallest trough ratio of two medians that merge")
    ap.add_argument("--amp-span", type=float, default=0.0,
                    help="largest over smallest trough among all the clusters of a group (0 = no limit)")
    ap.add_argument("--spread", type=float, default=0.0,
                    help="largest interquartile range of two groups' spikes together over the larger of their own, within "
                         "--spread-min minutes (0 = no limit)")
    ap.add_argument("--residual", type=float, default=0.0,
                    help="the most one median waveform may fit the spikes of two groups worse than each group's own does, on any "
                         "channel of the raw windows, in noise variances, within --spread-min minutes (0 = no limit)")
    ap.add_argument("--baseline", type=int, default=BASELINE,
                    help="samples at a window's start whose mean is subtracted before spikes are compared, in the "
                         "realignment, --spread and --residual (0 = none: for windows cut from the filtered signal, "
                         "where that mean is noise put on every sample)")
    ap.add_argument("--spread-raw", type=float, default=0.0, dest="spread_raw",
                    help="the same limit as --spread on the raw (standard) windows; a merge must pass both (0 = off). The "
                         "raw windows tell neighbouring cells apart that the spatial derivative makes alike")
    ap.add_argument("--spread-aligned", type=int, default=0, dest="spread_aligned",
                    help="--spread, --spread-raw: 1 = every spike realigned to its own group's median first (sub-sample)")
    ap.add_argument("--spread-min", type=float, default=20.0,
                    help="--spread: minutes of a stretch; drift widens a cell over longer ones")
    ap.add_argument("--spread-before", type=int, default=fsp.BEFORE, help="--spread: samples compared before the peak")
    ap.add_argument("--spread-after", type=int, default=fsp.AFTER, help="--spread: samples compared after the peak")
    ap.add_argument("--veto-k", type=float, default=4.0,
                    help="a channel outside the comparison vetoes a merge above this many standard errors (0 = no veto)")
    ap.add_argument("--veto-frac", type=float, default=0.25,
                    help="... and above this fraction of the larger trough")
    ap.add_argument("--refrac-ms", type=float, default=2.0,
                    help="refractory veto: period, ms, on the .res of the sort (0 = no veto)")
    ap.add_argument("--refrac-thr", type=float, default=0.3,
                    help="refractory veto: largest observed/expected ratio of the two groups' pairs in it")
    ap.add_argument("--refrac-min-exp", type=float, default=5.0,
                    help="refractory veto: fewest expected pairs to judge")
    ap.add_argument("--max-spikes", type=int, default=3000, help="spikes per cluster or group its median is taken on")
    ap.add_argument("--skip", default="0,1", help="clusters left as they are (noise)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", "-j", type=int, default=1,
                    help="processes for the first pass, one realignment per cluster (0 = one per core).  The merges "
                         "that follow are sequential; the result does not depend on it")
    ap.add_argument("--drift", default="",
                    help="correct every spike for the shank's drift first: a fiber-morpho drift table (a path), or the "
                         "tag of the sort it was measured on (<base>.morpho-drift.<method>.<g>.<tag>.tsv); '' = none")
    ap.add_argument("--drift-by", default="places", choices=("places", "sites"),
                    help="--drift: places = each site's amplitude scaled by what the cell's fixed place predicts for the shift "
                         "(the morpho-moves file beside the table; no site is mixed with another); sites = interpolated "
                         "between the sites along the shank")
    ap.add_argument("--levels", type=float, default=0.0,
                    help="before the merges, split a cluster that holds two cells (two energy levels, mostly): two gaussians on "
                         "the 3 components of its spikes less its median, cut when the valley between them is at least this "
                         "deep (0..1; 0 = off).  Only with --drift and --drift-by places")
    ap.add_argument("--levels-min", type=int, default=300, dest="levels_min", help="--levels: smallest cluster tried")
    ap.add_argument("--drift-missing", default="error", choices=("error", "skip"),
                    help="a --drift table that is not there stops the stage, or the stage runs without it")
    ap.add_argument("--gpu", action="store_true",
                    help="realign on the GPU (CuPy, the [gpu] extra; FIBER_KIT_GPU as for the other stages); "
                         "the CPU without a device")
    gcfg = cfgmod.load_global_config()
    for name, (dest, typ) in _KNOBS.items():
        act = next(x for x in ap._actions if x.dest == dest)
        act.default = cfgmod.knob_value(name, typ, act.default, gcfg)
        act.help = f"{act.help} [{name}; default {act.default!r}]"
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:                                  # pragma: no cover
        import stages as _stages
    cfgmod.check_choice_defaults(ap)
    _stages.add_io_aliases(ap, "fiber-autosort")
    a = ap.parse_args(argv)
    log = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    bad = [m for ok, m in ((a.min_n >= 2, "--min-n >= 2"), (a.half_win >= 2, "--half-win >= 2"),
                           (0 <= a.baseline <= 8, "--baseline 0 (none) to 8 samples"),
                           (a.max_shift >= 0 and a.shift_step > 0, "--max-shift >= 0, --shift-step > 0"),
                           (0 < a.amp_lo <= 1 <= a.amp_hi, "--amp-lo <= 1 <= --amp-hi"), (a.thr > 0, "--thr > 0"),
                           (0 <= a.min_ratio <= 1, "0 <= --min-ratio <= 1"), (a.top_ch >= 1, "--top-ch >= 1"),
                           (a.max_spikes >= 20, "--max-spikes >= 20"),
                           (a.refrac_ms >= 0 and a.refrac_thr >= 0 and a.refrac_min_exp > 0,
                            "--refrac-ms and --refrac-thr >= 0, --refrac-min-exp > 0"), (a.jobs >= 0, "--jobs >= 0"),
                           (a.spread >= 0 and a.spread_min > 0, "--spread >= 0, --spread-min > 0"),
                           (a.spread_before >= 1 and a.spread_after >= 1, "--spread-before and --spread-after >= 1")) if not ok]
    if bad:
        raise SystemExit("fiber-autosort: " + "; ".join(bad))
    m = a.clu_method
    tag = a.clu_stage
    cp = nio.session_path(a.base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp) and a.final_clu and tag:             # a sub-session's seed has no stage tag
        tag = ""
        cp = nio.session_path(a.base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp):
        raise SystemExit(f"fiber-autosort: no {cp}")
    out = a.out_tag or (f"{tag}_autosort" if tag else "autosort")
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    clu = np.asarray(nio.read_clu_file(cp)[1], np.int64)
    info = sy.load_session(a.base, a.elec)
    nsamp, nchan = int(info["nsamp"]), len(info["channels"])
    rs = nio.resolve_input(a.base, "spk", a.elec, nio.prefer_standard())
    if not rs.found:
        raise SystemExit(f"fiber-autosort: no raw .spk for group {a.elec} (the medians are taken on the raw waveforms)")
    spk = nio.open_spk_file(rs.path, nsamp, nchan)
    if len(spk) != len(clu):
        raise SystemExit(f"fiber-autosort: .clu {len(clu):,} and {os.path.basename(rs.path)} {len(spk):,} rows: not one sort")
    res, sr = None, info.get("sr")
    if a.refrac_ms > 0 or a.drift or a.spread > 0 or a.spread_raw > 0 or a.residual > 0:
        rr = nio.resolve_any(a.base, "res", a.elec, preferred=m)
        if rr is not None and rr.found and sr:
            res = np.asarray(nio.read_res_file(rr.path), np.int64)
            if len(res) != len(clu):
                raise SystemExit(f"fiber-autosort: .res {len(res):,} and .clu {len(clu):,} rows: not one sort")
    refrac = 0
    if a.refrac_ms > 0:
        if res is not None:
            refrac = fcg.refrac_samples(a.refrac_ms, sr)
        elif a.final_clu:                                # a sub-session without times: shape alone, and say so
            log("[autosort] WARNING: no .res or sampling rate in the sub-session: merging without the refractory veto")
        else:
            raise SystemExit("fiber-autosort: the refractory veto needs the .res and the sampling rate (the session's "
                             "yaml); --refrac-ms 0 merges by shape alone")
    drift = None
    if a.drift:
        dp = a.drift if (os.sep in a.drift or a.drift.endswith(".tsv")) else \
            nio.session_path(a.base, "morpho-drift", a.elec, variant=m, tag=a.drift) + ".tsv"
        if not os.path.exists(dp):
            if a.drift_missing == "skip":
                log(f"[autosort] no drift table {os.path.basename(dp)}: sorting without the drift (--drift-missing skip)")
            else:
                raise SystemExit(f"fiber-autosort: no drift table {dp} (fiber-morpho-drift writes it; "
                                 "--drift-missing skip runs without)")
        else:
            if res is None:
                raise SystemExit("fiber-autosort: --drift needs the .res and the sampling rate (the session's yaml)")
            try:
                dz, y = drift_per_spike(dp, res / float(sr))
            except ValueError as e:
                raise SystemExit(f"fiber-autosort: {e}") from None
            if len(y) != nchan:
                raise SystemExit(f"fiber-autosort: the drift table has {len(y)} sites, the group {nchan} channels")
            how = "interpolated between the sites"
            if a.drift_by == "sites":
                drift = (dz, y)
            else:
                mv = mpl.moves_path(dp)
                why = "is not there"
                if os.path.exists(mv):
                    try:
                        at, lr = mpl.read_moves(mv, clu)
                        drift = (dz, at, lr)
                        how = f"each site scaled as its cell's place says ({len(lr)} clusters, {np.mean(at >= 0):.1%} of the spikes)"
                    except ValueError as e:
                        why = f"is not of this sort ({e})"
                if drift is None:
                    m_ = f"{os.path.basename(mv)} {why} (fiber-morpho-drift with FK_MORPHO_DRIFT_REFIT writes it; --drift-by sites)"
                    if a.drift_missing != "skip":
                        raise SystemExit(f"fiber-autosort: {m_}")
                    log(f"[autosort] {m_}: sorting without the drift (--drift-missing skip)")
            if drift is not None:
                log(f"[autosort] drift {os.path.basename(dp)}: {dz.min():+.1f}..{dz.max():+.1f} um; spikes brought back "
                    f"to the cells' average place, {how}")
    chans = [int(v) - 1 for v in a.channels.split(",") if v.strip()] if a.channels else None
    if chans and not all(0 <= c < nchan for c in chans):
        ap.error(f"--channels must be within 1..{nchan}")
    skip = [int(v) for v in a.skip.split(",") if v.strip()]
    log(f"[autosort] {os.path.basename(cp)}: {len(clu):,} spikes, {len(np.unique(clu))} clusters; "
        f"{os.path.basename(rs.path)}")
    sw = None
    if (a.spread > 0 or a.spread_raw > 0 or a.residual > 0) and (res is None or info.get("peak") is None):
        if not a.final_clu:
            raise SystemExit("fiber-autosort: --spread, --spread-raw and --residual need the .res, the sampling rate and the peak sample (the session's "
                             "yaml); --spread 0 merges without it")
        log("[autosort] WARNING: no .res or peak sample in the sub-session: merging without the spread limit")
    elif a.spread > 0:
        mp = None if a.final_clu else nio.method_spk_path(a.base, a.elec, m)[0]
        sw = spk if mp is None else nio.open_spk_file(mp, spk.shape[1], nchan)
        if len(sw) != len(clu):
            raise SystemExit(f"fiber-autosort: {os.path.basename(mp)} holds {len(sw):,} spikes, the sort {len(clu):,}")
    whole, parts = clu, []
    if a.levels > 0:
        if drift is None or len(drift) != 3:
            log("[autosort] --levels needs the spikes brought back to one place (--drift with --drift-by places): no cluster is split")
        elif info.get("peak") is None:
            raise SystemExit("fiber-autosort: --levels needs the peak sample (the session's yaml)")
        else:
            clu, parts = flv.split_levels(clu, PlaceView(spk, *drift), int(info["peak"]), skip=skip, usable=drift[1] >= 0,
                                          depth=a.levels, min_n=a.levels_min, seed=a.seed)
            log(f"[autosort] {len(parts)} clusters of two levels split: " + ", ".join(f"{c} -> {n1:,} + {n2:,} ({c2})"
                                                                              for c, n1, c2, n2 in parts[:12])
                + (" ..." if len(parts) > 12 else ""))
    r = autosort(clu, spk, min_n=a.min_n, max_depth=a.max_depth, channels=chans, top_ch=a.top_ch, half=a.half_win,
                 max_shift=a.max_shift, shift_step=a.shift_step, amp=(a.amp_lo, a.amp_hi), prune_k=a.prune_k,
                 thr=a.thr, min_ratio=a.min_ratio, amp_span=a.amp_span, veto_k=a.veto_k, veto_frac=a.veto_frac,
                 max_spikes=a.max_spikes, skip=skip, seed=a.seed, jobs=a.jobs, gpu=a.gpu, drift=drift, times=res, refrac=refrac,
                 refrac_thr=a.refrac_thr, refrac_min_exp=a.refrac_min_exp, spread=a.spread, spread_spk=sw,
                 peak=info.get("peak"), stretch=int(a.spread_min * 60 * float(sr or 0)),
                 spread_win=(a.spread_before, a.spread_after),
                 spread_raw=a.spread_raw, spread_aligned=bool(a.spread_aligned),
                 residual=a.residual, baseline=a.baseline, log=log)
    multi = [g for g in r["groups"] if len(g) > 1]
    log(f"[autosort] {len(r['merges'])} merges: {len(multi)} groups of {sum(len(g) for g in multi)} clusters; "
        f"{len(r['refused'])} refused by the refractory period, {len(r['wider'])} by spread or residual")
    new = relabel(clu, r["groups"])
    if a.final_clu:
        ids = sorted(np.unique(new).tolist())
        lab = np.searchsorted(ids, new) + 2                        # Klusters makes a cluster of every id; 0/1 not used
        nio.write_clu_file(a.final_clu, lab)
        origin = flv.split_children(np.searchsorted(sorted(np.unique(whole).tolist()), whole) + 20000, whole, clu)
        clc, clp = hierarchy(clu, lab, origin)
        if ".clu." in os.path.basename(a.final_clu):
            d, b = os.path.split(a.final_clu)
            for kind, arr in (("clc", clc), ("clp", clp)):
                nio.write_clu_file(os.path.join(d, b.replace(".clu.", f".{kind}.", 1)), arr)
        log(f"[autosort] --final-clu: {os.path.basename(a.final_clu)} ({len(ids)} clusters; the selected clusters "
            f"as their children)")
        return 0
    pc = nio.session_path(a.base, "clc", a.elec, variant=m, tag=tag)
    pp = nio.session_path(a.base, "clp", a.elec, variant=m, tag=tag)
    old_clc = np.asarray(nio.read_clu_file(pc)[1], np.int64) if os.path.exists(pc) and os.path.exists(pp) else None
    if old_clc is not None and len(old_clc) != len(clu):
        old_clc = None
    if old_clc is not None:
        old_clc = flv.split_children(old_clc, whole, clu)
    clc, clp = hierarchy(clu, new, old_clc)
    path = nio.write_clu(a.base, a.elec, new, variant=m, tag=out)
    nio.write_clu_file(nio.session_path(a.base, "clc", a.elec, variant=m, tag=out), clc)
    nio.write_clu_file(nio.session_path(a.base, "clp", a.elec, variant=m, tag=out), clp)
    rep = write_report(nio.session_path(a.base, "autosort", a.elec, variant=m, tag=out) + ".tsv", r, clu, parts)
    log(f"[autosort] wrote {os.path.basename(path)} (+ .clc/.clp: "
        f"{'the sort children kept' if old_clc is not None else 'a child per original cluster'}) and {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
