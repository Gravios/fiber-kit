"""One fixed place per cell, fitted to the whole session, and how its amplitudes change as the shank moves.

The shank moves along its own axis; the cells do not move.  So a unit's place -- its depth, and above all its
distance from the shank and its offset across it, which a single profile hardly tells -- is seen from several
sides while it drifts past the sites, and the way each site's amplitude grows and shrinks says where it is.
fiber-morpho localize fits a place to the session's mean profile alone.  Here the place is the one whose
simulated amplitudes match the unit's mean profile AND its change with the shank's shift, over all times.

What comes out is, per unit, the amplitude on each site at a shift d over the one at the session's mean place
(PlaceFit.log_ratio): not a straight line in d, since the field falls off with distance, and one site's own ratio,
so sites of unequal gain are never mixed.  g6 0312 -e (28 units of the ns2 sort, drift from the other units, times
left out of the fit): 66 % of the change of the amplitudes explained, 39 % with the place of the mean profile, none by
interpolating between the sites; with the drift shuffled in time, none (2026-12-23).

The simulated WAVEFORMS are not used, only their peak-to-peak amplitudes: the waveforms change more from site to site
than recorded ones do.
"""
import numpy as np

try:
    from . import morpho_eap as me, morpho_geom as mg, morpho_pack as mpk, npz_safe
    from .cores import one_blas_thread, workers
except ImportError:                                       # pragma: no cover - script use
    import morpho_eap as me
    import morpho_geom as mg
    import morpho_pack as mpk
    import npz_safe
    from cores import one_blas_thread, workers

LATERALS = (8.0, 14.0, 20.0, 30.0, 45.0, 65.0)
ROTATIONS = (0.0, 90.0, 180.0, 270.0)
DEPTH_STEP, X_STEP, MARGIN, REACH = 10.0, 15.0, 40.0, 60.0    # um; places up to MARGIN beyond the end sites, moved up to REACH
SHIFTS = np.arange(-60.0, 60.1, 2.5)
CHANGE, TOP, CANDIDATES = 0.1, 10, 3000                     # weight of the mean profile's misfit; places averaged; tried
CLIP = 2.5                                                # a site's amplitude is never changed by more than this factor


class PlaceGrid:
    """log amplitude (n entries, n depths, nchan): entry = (source, rotation, lateral, x)."""

    def __init__(self, log_amp, depths, entries, core):
        self.log_amp, self.depths, self.entries, self.core = log_amp, np.asarray(depths, float), entries, core
        a = np.exp(log_amp[:, core].reshape(-1, log_amp.shape[2]))
        self.unit = a / np.linalg.norm(a, axis=1)[:, None]
        self.source = np.array([e[0] for e in entries])

    def moved(self, e, k, d):
        """log amplitudes (len(d), len(e), nchan) of entries e at depth index k, moved by each d um."""
        p = np.asarray(k)[None] + np.asarray(d, float)[:, None] / DEPTH_STEP
        p = np.clip(p, 0, len(self.depths) - 1)
        i = np.minimum(p.astype(int), len(self.depths) - 2)
        w = (p - i)[..., None]
        e = np.broadcast_to(np.asarray(e)[None], i.shape)
        return self.log_amp[e, i] * (1 - w) + self.log_amp[e, i + 1] * w


def build_grid(sources, site_xy, *, lo=800.0, hi=1e9, jobs=0):
    """The grid from the simulated cells (morpho_pack.load_sources), high-passed as the recording is."""
    from concurrent.futures import ThreadPoolExecutor
    xy = np.asarray(site_xy, float)
    xy = xy - xy[0]
    y0, y1 = xy[:, 1].min() - MARGIN, xy[:, 1].max() + MARGIN
    n = int(np.ceil((y1 - y0) / DEPTH_STEP)) + 1
    m = int(np.ceil(REACH / DEPTH_STEP))
    depths = y0 + DEPTH_STEP * np.arange(-m, n + m)
    xs = np.arange(xy[:, 0].min() - 2 * X_STEP, xy[:, 0].max() + 2 * X_STEP + 1, X_STEP)
    combos = [(lat, x) for lat in LATERALS for x in xs]
    sites = np.concatenate([me.sites_3d(xy - np.array([x, dy]), z=lat) for lat, x in combos for dy in depths])   # every cell's

    def one(i):
        s = sources[i]
        im = me.bandpass(np.asarray(s["im"], float), s["dt"], lo, hi)
        u, sv, vt = np.linalg.svd(im, full_matrices=False)       # the field is linear in it: a few terms carry it
        r = int(np.searchsorted(np.cumsum(sv ** 2) / np.sum(sv ** 2), 0.9999)) + 1
        a, b = u[:, :r] * sv[:r], vt[:r]
        c = mpk._compartments(s)
        out = []
        for rot in ROTATIONS:
            cr = mg.rotate_z(c, rot)
            v = a @ (b @ me.transfer_matrix(cr, sites))
            out.append(np.ptp(v, 0).reshape(len(combos), len(depths), len(xy)))
        return out
    jobs = workers(jobs)
    if jobs > 1 and len(sources) > 1:
        with one_blas_thread(), ThreadPoolExecutor(min(jobs, len(sources))) as ex:
            parts = list(ex.map(one, range(len(sources))))
    else:
        parts = [one(i) for i in range(len(sources))]
    A = np.concatenate([p for q in parts for p in q])
    entries = [(i, rot, lat, float(x)) for i in range(len(sources)) for rot in ROTATIONS for lat, x in combos]
    A = np.maximum(A, 1e-6 * A.max(axis=(1, 2), keepdims=True))
    return PlaceGrid(np.log(A).astype(np.float32), depths, entries, slice(m, m + n))


class PlaceFit:
    """log_ratio (len(SHIFTS), nchan), misfit of the mean profile (distance of unit vectors), place (source, rotation,
    lateral, x, depth) of the best entry at the session's mean shift."""

    def __init__(self, log_ratio, misfit, place):
        self.log_ratio, self.misfit, self.place = log_ratio, misfit, place


def fit_place(grid, amp, n, d, *, change=CHANGE, top=TOP):
    """amp (bins, nchan): a unit's amplitude per site in each time bin; n: its spikes there; d: the shank's shift there (um)."""
    m = np.asarray(n) > 0
    w, d = np.asarray(n, float)[m], np.asarray(d, float)[m]
    amp = np.asarray(amp, float)[m]
    mean = np.average(amp, axis=0, weights=w)
    p = mean / np.linalg.norm(mean)
    y = amp / mean
    dm = float(np.average(d, weights=w))
    miss = 2 - 2 * grid.unit @ p.astype(np.float32)
    k = min(CANDIDATES, len(miss))
    c = np.argpartition(miss, k - 1)[:k]
    ncore = grid.unit.shape[0] // len(grid.entries)
    e, z = c // ncore, c % ncore + grid.core.start
    b = np.round((d - dm) / 2.5).astype(int)                 # bins at one shift are one observation
    ub, inv = np.unique(b, return_inverse=True)
    wb = np.bincount(inv, weights=w)
    yb = np.stack([np.bincount(inv, weights=w * y[:, j]) for j in range(y.shape[1])], 1) / wb[:, None]
    R = np.exp(grid.moved(e, z, ub * 2.5))
    R /= np.average(R, axis=0, weights=wb)[None]
    cost = ((((yb[:, None] - R) * p) ** 2).sum(2) * wb[:, None]).sum(0) / wb.sum() + change * miss[c]
    pick, seen = [], set()
    for i in np.argsort(cost, kind="stable"):                # the best place of each of the `top` best cells
        s = grid.source[e[i]]
        if s in seen:
            continue
        seen.add(s); pick.append(i)
        if len(pick) == top:
            break
    L = grid.moved(e[pick], z[pick], SHIFTS - dm) - grid.moved(e[pick], z[pick], [-dm])
    lr = np.clip(L.mean(1), -np.log(CLIP), np.log(CLIP))
    q = pick[0]
    return PlaceFit(lr, float(np.sqrt(max(miss[c[q]], 0))), tuple(grid.entries[e[q]]) + (float(grid.depths[z[q]]) - dm,))


def ratio_at(log_ratio, d):
    """Amplitude per site at the shifts d over the one at 0: (len(d), nchan), linear between SHIFTS."""
    f = np.clip((np.asarray(d, float) - SHIFTS[0]) / (SHIFTS[1] - SHIFTS[0]), 0, len(SHIFTS) - 1)
    i = np.minimum(f.astype(int), len(SHIFTS) - 2)
    w = (f - i)[:, None]
    return np.exp(log_ratio[i] * (1 - w) + log_ratio[i + 1] * w)


def amplitudes(spk, rows, times, edges, *, min_n=5, cap=300, seed=0):
    """(amp (bins, nchan), n (bins,)): per time bin, the size of the unit's own mean waveform on each site, by projection
    (no noise bias, unlike a peak-to-peak), in its peak-to-peak units.  A bin with fewer than min_n spikes has n 0."""
    rng = np.random.default_rng([seed, len(rows)])

    def cut(r):
        x = np.asarray(spk[np.sort(r)], np.float32)
        return x - np.median(x, 1, keepdims=True)
    rows = np.asarray(rows)
    t = cut(rows if len(rows) <= 1500 else rng.choice(rows, 1500, replace=False)).mean(0)
    pk = int(np.unravel_index(np.argmin(t), t.shape)[0])
    win = slice(max(pk - 8, 0), pk + 14)
    t = t[win]
    e, p = np.maximum((t ** 2).sum(0), 1e-9), np.ptp(t, 0)
    b = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, len(edges) - 2)
    amp, n = np.zeros((len(edges) - 1, t.shape[1])), np.zeros(len(edges) - 1, int)
    for k in np.unique(b):
        r = rows[b == k]
        if len(r) < min_n:
            continue
        n[k] = len(r)
        r = r if len(r) <= cap else rng.choice(r, cap, replace=False)
        amp[k] = (cut(r).mean(0)[win] * t).sum(0) / e * p
    return np.maximum(amp, 0.02 * p.max()), n


def moves_path(table_path):
    """The file beside a drift table: <base>.morpho-moves.<method>.<g>.<tag>.npz."""
    import os
    d, f = os.path.split(table_path)
    if ".morpho-drift." in f and f.endswith(".tsv"):
        return os.path.join(d, f.replace(".morpho-drift.", ".morpho-moves.")[:-4] + ".npz")
    return table_path + ".moves.npz"


def write_moves(path, fits, counts):
    """fits {cluster: PlaceFit}, counts {cluster: spikes}."""
    ids = sorted(fits)
    npz_safe.savez(path, clusters=np.array(ids, np.int64), spikes=np.array([counts[c] for c in ids], np.int64),
                   shifts=SHIFTS, log_ratio=np.stack([fits[c].log_ratio for c in ids]).astype(np.float32),
                   misfit=np.array([fits[c].misfit for c in ids], np.float32),
                   place=np.array([fits[c].place[1:] for c in ids], np.float32))
    return path


def read_moves(path, clu):
    """(row -> index (-1 = none), log ratios (k, len(SHIFTS), nchan)) for the sort clu.  ValueError when the file is of
    another sort: a cluster of it is not there or holds another number of spikes."""
    z = npz_safe.load(path)
    if not np.allclose(z["shifts"], SHIFTS):
        raise ValueError(f"{path}: another version's shifts: run fiber-morpho-drift again")
    ids, cnt = z["clusters"], z["spikes"]
    u, k, m = np.unique(clu, return_inverse=True, return_counts=True)
    j = np.searchsorted(u, ids)
    if not len(ids) or np.any(j >= len(u)) or np.any(u[np.minimum(j, len(u) - 1)] != ids) or np.any(m[j] != cnt):
        raise ValueError(f"{path}: made on another sort than this .clu: run fiber-morpho-drift on it")
    of = np.full(len(u), -1)
    of[j] = np.arange(len(ids))
    return of[k], np.asarray(z["log_ratio"], np.float64)
