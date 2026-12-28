"""fiber-morpho drift -- the shank's movement along its axis, from the units' fitted cells.

Each unit that `fiber-morpho localize` placed has a model cell at a place.  Moving the probe by d um
along the shank changes the profile (normalized peak-to-peak per site) the model predicts for every
unit at once, in a way the model knows.  Per time window, the change of each unit's observed profile
from its whole-session profile is fitted by the model's change for ONE shared d -- anchored, so each
unit's static misfit cancels.

Several timescales (FK_MORPHO_DRIFT_SCALES, s) are fitted that way, and combined by least squares on
the finest one's bins: each window's fit is an observation of the mean drift over its bins, with its
noise variance; a random-walk prior on the drift, whose step variance is chosen by the marginal
likelihood.  The noise variance of a window is measured, not assumed: two disjoint halves of the
units (even / odd) are fitted apart at each scale, their disagreement is the noise of one half, and a
window's variance is that scaled by its number of units.  A bootstrap over spikes would not see what a
unit does on its own (it underestimates; measured on g7 0316, 2026-12-18).

Writes <base>.morpho-drift.<method>.<g>.<tag>.tsv: per bin its start and end (s), the shift (um,
relative to the session's mean place; + = the cells sit further from the first site), its posterior
sd and the number of units that fired enough in it.  Header lines (#) say which units, the scales,
each scale's noise and the prior.
"""
import numpy as np

SCALES = (30.0, 60.0, 120.0, 300.0, 900.0)


class DriftError(ValueError):
    pass


def profile(w):
    """Normalized peak-to-peak per site of a mean waveform (nsamp, nchan) -> (nchan,)."""
    p = np.ptp(np.asarray(w, float), axis=0)
    return p / max(float(p.max()), 1e-12)


def model_changes(sources, rows, site_xy, dgrid, sr, lo, hi, nsamp):
    """Per row (whole-cluster fit): the model's normalized profile at its place moved by each d of
    dgrid along the shank, minus the one at d = 0 -> {cluster: (len(dgrid), nchan)}.  Rows whose
    morphology is not among the sources are left out."""
    try:
        from . import morpho_pack as mpk
    except ImportError:                                   # pragma: no cover
        import morpho_pack as mpk
    by = {s["label"]: i for i, s in enumerate(sources)}
    out = {}
    k = len(dgrid)
    j0 = int(np.argmin(np.abs(dgrid)))
    rows = [r for r in rows if r["morphology"] in by]
    if not rows:
        return out
    pos = np.concatenate([np.column_stack([np.full(k, r["x"]), r["depth"] + np.asarray(dgrid, float), np.full(k, r["lateral"])])
                          for r in rows])
    V, _ = mpk.footprints(sources, np.repeat([by[r["morphology"]] for r in rows], k), np.repeat([r["rot"] for r in rows], k), pos,
                          site_xy, sr=sr, lo=lo, hi=hi, nsamp=nsamp, peak=max(nsamp // 2 - 3, 1))
    for a, r in enumerate(rows):
        M = np.ptp(np.asarray(V[a * k:(a + 1) * k], float), axis=1)
        M = M / np.maximum(M.max(axis=1, keepdims=True), 1e-12)
        out[int(r["cluster"])] = M - M[j0]
    return out


class Unit:
    """A unit's spike times (s) and a way to get the mean waveform of any subset of its spikes."""

    def __init__(self, cluster, times, rows, spk, dM):
        self.cluster = int(cluster)
        self.t = np.asarray(times, float)
        self.rows = np.asarray(rows, np.int64)        # rows of the .spk
        self.spk = spk
        self.dM = np.asarray(dM, float)
        self.all = profile(np.asarray(spk[self.rows], np.float64).mean(0))
        self.seen = {}                                # (scale, window) -> profile: dM changes from round to round, these do not

    def window_profile(self, sel):
        return profile(np.asarray(self.spk[np.sort(self.rows[sel])], np.float64).mean(0))


def fit_scale(units, scale, T, dgrid, min_spikes=20, only=None, times=None):
    """Shared shift per window of `scale` s: (d (nw,), units per window (nw,)); nan without a unit."""
    nw = int(np.ceil(T / scale))
    cost = np.zeros((nw, len(dgrid)))
    cnt = np.zeros(nw)
    for ui, u in enumerate(units):
        if only is not None and ui not in only:
            continue
        t = u.t if times is None else times[ui]
        win = np.minimum((t // scale).astype(int), nw - 1)
        order = np.argsort(win, kind="stable")
        bounds = np.searchsorted(win[order], np.arange(nw + 1))
        for k in range(nw):
            sel = order[bounds[k]:bounds[k + 1]]
            if len(sel) < min_spikes:
                continue
            if times is None:
                if (scale, k) not in u.seen:
                    u.seen[scale, k] = u.window_profile(sel)
                o = u.seen[scale, k] - u.all
            else:
                o = u.window_profile(sel) - u.all
            cost[k] += ((o[None, :] - u.dM) ** 2).sum(1)
            cnt[k] += 1
    d = np.asarray(dgrid, float)[np.argmin(cost, 1)]
    d[cnt < 1] = np.nan
    return d, cnt


def scale_fits(units, T, dgrid, scales=SCALES, min_spikes=20, times=None, grid_var=None):
    """Per scale (d, v, cnt): v is each window's noise variance from the even / odd halves of the
    units, scaled by the window's unit count (inf without a fit).  Also the halves' noise per scale."""
    ev = set(range(0, len(units), 2)); od = set(range(1, len(units), 2))
    step = float(np.median(np.diff(dgrid))) if len(dgrid) > 1 else 1.0
    floor = grid_var if grid_var is not None else step ** 2 / 4.0
    out, noise = {}, {}
    for s in scales:
        d, cnt = fit_scale(units, s, T, dgrid, min_spikes, times=times)
        da, ca = fit_scale(units, s, T, dgrid, min_spikes, only=ev, times=times)
        db, cb = fit_scale(units, s, T, dgrid, min_spikes, only=od, times=times)
        m = ~np.isnan(da) & ~np.isnan(db)
        nh = float(np.median(np.r_[ca[m], cb[m]])) if m.any() else 1.0
        vh = float(np.var(da[m] - db[m]) / 2) if m.sum() > 2 else np.inf
        v = np.where(cnt > 0, vh * nh / np.maximum(cnt, 1), np.inf)
        v = np.maximum(v, floor)
        out[s] = (d, v, cnt)
        noise[s] = (vh, nh, int(m.sum()))
    return out, noise


def combine(fits, T, scales=SCALES, q=None):
    """All scales at once on the finest scale's bins: (x, sd, q).  Each window's fit observes the
    mean of x over its bins (weight 1 / its variance); x follows a random walk of step variance q per
    bin, chosen by the marginal likelihood when not given (28 values, 1e-3 .. 30 um^2)."""
    b = float(min(scales))
    nb = int(np.ceil(T / b))
    rows, y, var = [], [], []
    for s in scales:
        d, v, _ = fits[s]
        per = max(int(round(s / b)), 1)
        for k in range(len(d)):
            if np.isnan(d[k]) or not np.isfinite(v[k]):
                continue
            h = np.zeros(nb)
            a, e = k * per, min((k + 1) * per, nb)
            if a >= nb:
                continue
            h[a:e] = 1.0 / (e - a)
            rows.append(h); y.append(d[k]); var.append(v[k])
    if len(y) < 2:
        raise DriftError("fewer than two windows have a fit: too few units fire enough "
                         "(lower FK_MORPHO_DRIFT_MIN_SPIKES or use longer scales)")
    H, y, V = np.array(rows), np.array(y), np.array(var)
    i = np.arange(nb)

    def post(qq):
        P0 = 100.0 + qq * np.minimum.outer(i, i)
        Sy = H @ P0 @ H.T + np.diag(V)
        L = np.linalg.cholesky(Sy)
        a = np.linalg.solve(L, y)
        ll = -0.5 * float(a @ a) - float(np.log(np.diag(L)).sum())
        G = np.linalg.solve(Sy, H @ P0).T
        x = G @ y
        Pp = P0 - G @ H @ P0
        return ll, x, np.sqrt(np.clip(np.diag(Pp), 0, None))

    if q is None:
        qs = np.logspace(-3, 1.5, 28)
        lls = [post(qq)[0] for qq in qs]
        q = float(qs[int(np.argmax(lls))])
    _, x, sd = post(q)
    return x - x.mean(), sd, q


def write_table(path, x, sd, nunits, bin_s, header=()):
    with open(path + ".partial", "w") as fh:
        for h in header:
            fh.write("# " + h + "\n")
        fh.write("t_start_s\tt_end_s\tshift_um\tsd_um\tunits\n")
        for k in range(len(x)):
            fh.write(f"{k * bin_s:.3f}\t{(k + 1) * bin_s:.3f}\t{x[k]:.3f}\t{sd[k]:.3f}\t{int(nunits[k])}\n")
    import os
    os.replace(path + ".partial", path)
    return path


def read_table(path):
    """(t_start, t_end, shift, sd) arrays of a drift table."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(("#", "t_start")) or not ln.strip():
                continue
            rows.append([float(v) for v in ln.split("\t")[:4]])
    if not rows:
        raise DriftError(f"{path}: no rows")
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


SITES_HEAD = "sites along the shank (um, + = the shift's direction): "


def read_sites(path):
    """The sites' coordinates along the shank that a drift table was measured in (its header line
    SITES_HEAD, 0.140.0), or None for an older table."""
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.startswith("#"):
                break
            h = ln[1:].strip()
            if h.startswith(SITES_HEAD.strip()):
                return np.array([float(v) for v in h[len(SITES_HEAD.strip()):].split(",") if v.strip()])
    return None


def shift_at(table, t):
    """The drift (um) at times t (s), from read_table's output (piecewise constant per bin)."""
    t0, t1, x, _ = table
    k = np.clip(np.searchsorted(t1, np.asarray(t, float), side="right"), 0, len(x) - 1)
    return x[k]


def refit(units, grid, spk, T, dgrid, scales=SCALES, min_spikes=20, rounds=12, log=print):
    """The drift and the units' places in turn, until the drift stays: the places from all times (morpho_places.fit_place),
    the drift from what they predict.  The first round starts from the units' own dM.  Returns run()'s result; the units'
    dM is then what the last places predict."""
    try:
        from . import morpho_places as mpl
    except ImportError:                                   # pragma: no cover
        import morpho_places as mpl
    edges = np.append(np.arange(0.0, T, 300.0), T + 1.0)
    A = [mpl.amplitudes(spk, u.rows, u.t, edges, min_n=15) for u in units]
    dgrid = np.asarray(dgrid, float)
    slow = tuple(s for s in scales if s >= 300.0) or scales
    b0 = float(min(scales))

    def at(x, b, t):
        return x[np.minimum((np.asarray(t) // b).astype(int), len(x) - 1)]
    x, *_ = run(units, T, dgrid, slow, min_spikes)
    b = float(min(slow))
    for r in range(int(rounds)):
        mid = 0.5 * (edges[:-1] + np.minimum(edges[1:], T))
        for u, (amp, n) in zip(units, A):
            if not (n > 0).any():
                continue
            f = mpl.fit_place(grid, amp, n, at(x, b, mid))
            m = np.average(amp[n > 0], axis=0, weights=n[n > 0]) / np.average(mpl.ratio_at(f.log_ratio, at(x, b, mid[n > 0])),
                                                                              axis=0, weights=n[n > 0])
            P = m[None] * mpl.ratio_at(f.log_ratio, dgrid)         # the unit's own amplitudes, changed as its place says
            ref = (m[None] * mpl.ratio_at(f.log_ratio, at(x, b, mid[n > 0])) * n[n > 0][:, None]).sum(0) / n.sum()
            u.dM = P / P.max(1, keepdims=True) - ref / ref.max()
        y, *_ = run(units, T, dgrid, slow, min_spikes)
        step = float(np.sqrt(np.mean((y - x) ** 2)))
        x = y
        log(f"  round {r + 1}: {x.min():+.1f}..{x.max():+.1f} um, changed by {step:.2f} um rms")
        if step < 0.25:
            break
    out = run(units, T, dgrid, scales, min_spikes)
    assert len(out[0]) == int(np.ceil(T / b0))
    return out


def run(units, T, dgrid, scales=SCALES, min_spikes=20, q=None):
    """The whole fit: (x, sd, q, unit counts on the finest bins, per-scale noise)."""
    fits, noise = scale_fits(units, T, dgrid, scales, min_spikes)
    x, sd, q = combine(fits, T, scales, q)
    b = float(min(scales))
    _, cnt = fits[b][0], fits[b][2]
    nb = len(x)
    cnt = np.r_[cnt, np.zeros(max(nb - len(cnt), 0))][:nb]
    return x, sd, q, cnt, noise
