#!/usr/bin/env python3
# ════════════════════════════════════════════════════════════════════════════
#  morpho_localize.py — where is each cluster, and does it contain one cell?
#
#  A forward model turns a cluster's per-channel amplitude profile into a
#  POSITION.  That is a merge and link criterion built on none of the evidence
#  the existing ones use: not waveform cosine, not refractory statistics, not
#  feature-space distance.  Two clusters that localize to the same point are
#  the same cell; two that do not, are not.
#
#  Measured on g5 group 5, with a fitted CA1 basket cell:
#
#    resolution        split-half floor 2.5 um at ~4000 spikes; the RMSE
#                      landscape triples over 5 um of depth
#    co-localisation   clusters 262 and 263 agree to a median 2.5 um across
#                      eight 24-minute blocks -- exactly the floor
#    drift             one cluster's atoms trace 152.5 -> 175 um over 5 hours
#    two cells in one  within a single chunk, two atoms of cluster 263 sit
#                      26.6 um and 21.4 um apart, against floors of 5.0 and 2.5
#
#  WHY IT IS AFFORDABLE.  The extracellular transfer matrix is position-
#  dependent and time-independent, so one simulation per morphology supports the
#  whole position grid.  Building a table is seconds; fitting a cluster to it is
#  a table search.  Nothing here re-simulates per cluster.
#
#  WHAT IT CANNOT DO, stated because it bounds every use below.  It is blind to
#  genuinely co-located cells -- two somata at the same point produce the same
#  profile whatever their spikes look like -- and that is exactly the population
#  left over once the spatial criteria are exhausted.  It also inherits the
#  model's systematic error: a good fit here is RMSE ~0.011 against a split-half
#  floor of ~0.002, so the model is ~6x from describing the data perfectly, and
#  a reported position is only as good as the morphology being roughly right.
# ════════════════════════════════════════════════════════════════════════════

import numpy as np

try:
    from . import npz_safe
    from .cores import one_blas_thread, worker_init, workers
except ImportError:
    import npz_safe
    from cores import one_blas_thread, worker_init, workers


def profile(waves):
    """Normalized per-channel peak-to-peak of a mean waveform.

    Normalized because the fit must not depend on absolute amplitude: the same
    cell at the same place recorded through a different gain, or with a
    different spike count, must land in the same position.  Shape carries the
    geometry; scale does not.
    """
    w = np.asarray(waves, np.float64)
    if w.ndim == 3:
        w = w.mean(0)
    p = np.ptp(w, axis=0)
    m = p.max()
    return p / m if m > 0 else p


def amplitude(waves):
    """Peak-to-peak of the mean waveform on its largest channel, in the file's units.

    What `profile` divides out.  The shape says where along and across the shank a
    cell is; how FAR from the probe it is, the shape says only weakly, and the size
    says strongly -- once the sizes of all the units are read on one scale
    (`fit_with_amplitude`).
    """
    w = np.asarray(waves, np.float64)
    if w.ndim == 3:
        w = w.mean(0)
    return float(np.ptp(w, axis=0).max())


def _coded(names):
    """(labels, code per name).  The names of a table come in runs, one per morphology: only the runs are looked up."""
    a = np.asarray(names, dtype=str)
    if not a.size:
        return a, np.zeros(0, np.int32)
    head = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1]
    lab, inv = np.unique(a[head], return_inverse=True)
    return lab, np.repeat(inv.astype(np.int32), np.diff(np.r_[head, len(a)]))


BLOCK = 4096            # table rows compared at once: 9 float32 columns of it are 150 kB, a core's own cache
QUERIES = 16384         # queries per pass over the table (their smallest value per block is kept: 1000 blocks x 64 kB)
ROWS = 2048             # spikes averaged at once


class PositionTable:
    """Precomputed (morphology, rotation, depth, lateral, x) -> profile lookup.

    Built once per probe geometry and reused for every cluster in the session.
    Entries carry their generating parameters so a fit is reportable, not just
    a number.

    grid columns: rotation, depth, lateral (distance from the probe face), and
    -- since 0.117.0 -- x, the offset across the shank within the probe plane,
    measured from the first site as depth is.  A table from before has three
    columns and reads as x = 0 everywhere.
    """

    __slots__ = ("profiles", "grid", "labels", "codes", "meta", "amp", "_logamp", "_scan", "_span")

    def __init__(self, profiles, grid, names, meta=None, amp=None):
        self.profiles = np.asarray(profiles, float)   # (N, nchan)
        self.grid = np.asarray(grid, float)           # (N, 3|4) rot, dy, lat[, x]
        # (N,) morphology per row, as labels and a code per row: four million strings take longer to look
        # through than the profiles do.  `names` gives them as the list they were.
        self.labels, self.codes = _coded(names)
        self.meta = meta or {}
        # (N,) the model's peak-to-peak on the largest site, uV, before the profile was
        # normalized (0.122.0).  None in a table from before: such a table fits shapes only.
        self.amp = None if amp is None else np.asarray(amp, float)
        self._logamp = None
        self._scan = {}
        self._span = None

    @property
    def names(self):
        lab = [str(v) for v in self.labels]
        return [lab[c] for c in self.codes]

    @property
    def span(self):
        """[(lowest, highest), ...] of the grid's columns."""
        if self._span is None:
            self._span = [(float(v.min()), float(v.max())) for v in self.grid.T]
        return self._span

    def __len__(self):
        return len(self.profiles)

    def _row(self, j, err):
        g = self.grid[j]
        return dict(morphology=str(self.labels[self.codes[j]]), rot=float(g[0]), depth=float(g[1]),
                    lateral=float(g[2]), x=float(g[3]) if len(g) > 3 else 0.0,
                    rmse=float(err), index=int(j))

    def fit(self, prof):
        """Nearest entry to a profile.  Returns dict with position and RMSE."""
        return self.fit_many([prof])[0]

    def fit_many(self, profs, jobs=0):
        """Fit MANY profiles at once (`nearest`).  Identical results to fit(), and to a scan of the table per
        profile (`_one`)."""
        Q = np.atleast_2d(np.asarray(profs, float))
        return [self._row(j, e) for j, e, _ in self.nearest(Q, jobs=jobs)]

    def _one(self, q):
        e = np.sqrt(((self.profiles - q) ** 2).mean(1))
        j = int(np.argmin(e))
        return self._row(j, e[j])

    def _amps(self):
        if self._logamp is None:
            self._logamp = np.log(np.clip(self.amp, 1e-300, None))
        return self._logamp

    def _one_amp(self, q, log_target, rmse_tol, log_tol):
        """Nearest entry in shape AND size.  log_target = log(real amplitude / scale)."""
        e = np.sqrt(((self.profiles - q) ** 2).mean(1))
        d = self._amps() - log_target
        c = (e / rmse_tol) ** 2 + (d / log_tol) ** 2
        j = int(np.argmin(c))
        return self._amp_row(j, e[j], d[j], c[j])

    def _amp_row(self, j, e, d, c):
        r = self._row(j, e)
        r.update(amp_model=float(self.amp[j]), amp_ratio=float(np.exp(-d)), cost=float(c))
        return r

    def fit_amp_many(self, profs, amps, scale, rmse_tol=0.03, amp_tol=1.5, jobs=0):
        """Fit profiles with their amplitudes, on a given scale.

        The cost of an entry is (rmse / rmse_tol)^2 + (log ratio / log amp_tol)^2,
        where ratio = real amplitude / (scale * the entry's amplitude): a shape error
        of rmse_tol weighs as much as a size error of the factor amp_tol.  Each fit
        carries amp_model (uV), amp_ratio (1 = the size the model gives there) and
        cost.  Needs a table built with amplitudes (0.122.0).
        """
        if self.amp is None:
            raise ValueError("this table was built without amplitudes; rebuild it")
        Q = np.atleast_2d(np.asarray(profs, float))
        lt = np.log(np.clip(np.atleast_1d(np.asarray(amps, float)), 1e-300, None)) - np.log(float(scale))
        ltol = float(np.log(amp_tol))
        if not (ltol > 0 and rmse_tol > 0):
            raise ValueError("rmse_tol must be positive and amp_tol above 1")
        return [self._amp_row(j, e, d, c) for j, e, (d, c) in
                self.nearest(Q, size=(lt, float(rmse_tol), ltol), jobs=jobs)]

    # -- the scan ---------------------------------------------------------------
    def _prepared(self, sized):
        """The table for the scan: (float32 columns less their mean, their squared norms, that mean, block edges, the
        label of each block).  sized = (rmse_tol, log_tol) adds the log amplitude as one more column, scaled so that the
        squared distance of two rows is nchan x rmse_tol^2 x the cost of fit_amp_many."""
        key = None if sized is None else tuple(sized)
        if key not in self._scan:
            P = self.profiles
            mu = P.mean(0)
            col = [P - mu]
            if sized is not None:
                f = np.sqrt(P.shape[1]) * sized[0] / sized[1]
                la = self._amps() * f
                mu = np.append(mu, la.mean())
                col.append((la - mu[-1])[:, None])
            T = np.concatenate(col, 1).astype(np.float32)
            cut = np.flatnonzero(np.diff(self.codes)) + 1                # a block holds one morphology
            edge = np.unique(np.concatenate([np.arange(0, len(P), BLOCK), cut, [len(P)]]))
            self._scan = {k: v for k, v in self._scan.items() if k is None}      # one sized copy at a time
            self._scan[key] = (T, np.einsum("ij,ij->i", T, T), mu, edge, self.codes[edge[:-1]])
        return self._scan[key]

    def nearest(self, Q, size=None, index=None, jobs=0):
        """The nearest entry to each row of Q: [(row, rmse, extra), ...].

        size = (log targets, rmse_tol, log_tol): nearest in shape and size, extra = (log ratio, cost).
        index = the row each query was given already: nearest in shape among the OTHER morphologies, extra = the
        rmse of the given row; row is -1 where the table holds one morphology.

        Every query needs every entry, and an entry is a few numbers: reading the table is what takes the time, not
        the arithmetic.  One scan per query reads it once each, so threads wait for the memory, and a unit at a time
        leaves most of them without work.  Here a thread takes a BLOCK of the table, which stays in its cache, and
        compares it with all the queries by one matrix product; the table is read once per QUERIES queries.
        That product is in float32 and only says which blocks can hold the nearest entry; those few are scanned by
        the exact formula, so the result is the scan's, to the last bit and with its first-of-equals rule.
        """
        Q = np.atleast_2d(np.asarray(Q, float))
        if len(Q) > QUERIES:
            out = []
            for a in range(0, len(Q), QUERIES):
                s = slice(a, a + QUERIES)
                out += self.nearest(Q[s], None if size is None else (size[0][s], *size[1:]),
                                    None if index is None else index[s], jobs)
            return out
        T, n2, mu, edge, label = self._prepared(None if size is None else size[1:])
        X = Q if size is None else np.column_stack([Q, np.asarray(size[0]) * np.sqrt(Q.shape[1]) * size[1] / size[2]])
        X = (X - mu)
        qn = np.einsum("ij,ij->i", X, X)
        X = np.asfortranarray(X.astype(np.float32).T)                    # (columns, queries)
        nb, n = len(edge) - 1, workers(jobs)
        low = np.empty((nb, len(Q)), np.float32)                         # smallest |entry|^2 - 2 entry.query per block

        def scan(bs):
            for b in bs:
                t, m = T[edge[b]:edge[b + 1]], n2[edge[b]:edge[b + 1], None]
                for a in range(0, len(Q), 256):
                    d = t @ X[:, a:a + 256]
                    d *= -2.0
                    d += m
                    d.min(0, out=low[b, a:a + 256])
        eps = 64.0 * np.finfo(np.float32).eps * (float(n2.max()) + qn)   # more than the float32 product can be off
        given = None if index is None else self.codes[np.asarray(index, int)]

        def exact(k):
            q, ok = Q[k], slice(None)
            v = low[:, k]
            if given is not None:
                ok = np.flatnonzero(label != given[k])
                if not len(ok):
                    return -1, float("nan"), self._rmse(q, index[k])
                v = v[ok]
            cand = np.flatnonzero(v <= v.min() + eps[k])
            if given is not None:
                cand = ok[cand]
            best = None
            for b in cand:
                lo, hi = edge[b], edge[b + 1]
                e = np.sqrt(((self.profiles[lo:hi] - q) ** 2).mean(1))
                if size is None:
                    c = e
                else:
                    d = self._amps()[lo:hi] - size[0][k]
                    c = (e / size[1]) ** 2 + (d / size[2]) ** 2
                j = int(np.argmin(c))
                if best is None or c[j] < best[0]:
                    best = (c[j], int(lo) + j, e[j], None if size is None else (d[j], c[j]))
            return best[1], best[2], (best[3] if given is None else self._rmse(q, index[k]))
        with one_blas_thread():
            if n == 1:
                scan(range(nb))
                return [exact(k) for k in range(len(Q))]
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(n) as ex:
                list(ex.map(scan, np.array_split(np.arange(nb), min(nb, 8 * n))))
                return [r for p in ex.map(lambda ks: [exact(k) for k in ks],
                                          np.array_split(np.arange(len(Q)), min(len(Q), 8 * n))) for r in p]

    def _rmse(self, q, j):
        return np.sqrt(((self.profiles[int(j):int(j) + 1] - q) ** 2).mean(1))[0]

    def save(self, path):
        extra = {} if self.amp is None else dict(amp=self.amp.astype(np.float32))
        npz_safe.savez(path, profiles=self.profiles, grid=self.grid,
                       names=np.asarray(self.labels, dtype=str)[self.codes], meta=npz_safe.text(self.meta), **extra)

    @staticmethod
    def load(path):
        z = npz_safe.load(path)
        return PositionTable(z["profiles"], z["grid"], z["names"], npz_safe.meta(z),
                             amp=z["amp"] if "amp" in z.files else None)


def fit_with_amplitude(table, profs, amps, rmse_tol=0.03, amp_tol=1.5, n_iter=20, jobs=0):
    """Positions from shape and size together, and the one scale that links them.

    The units of one group are recorded through one gain and simulated by one model,
    so real amplitude = scale * model amplitude should hold for all of them with ONE
    scale.  A shape-only fit does not give that: units it puts beside the probe come
    out too small for that place and units it puts far away too large (g7 of
    sirotaA-jg-000005-20120316: the ratio follows the fitted distance, r = 0.59).

    Start from the shape-only fits and their median ratio; refit every unit with the
    size as a second term (fit_amp_many); take the median ratio of the new fits as
    the scale; repeat until the scale moves by less than 1 %.  The median keeps a few
    units of another cell class from setting the scale.

    Returns (fits, info): info has scale, scale_first (shape-only), spread_first and
    spread (the factor by which the ratio varies between units, before and after),
    n_iter and converged.
    """
    Q = np.atleast_2d(np.asarray(profs, float)); A = np.asarray(amps, float)
    if table.amp is None:
        raise ValueError("this table was built without amplitudes; rebuild it")
    if len(Q) == 0:
        return [], dict(scale=float("nan"), scale_first=float("nan"), spread_first=float("nan"),
                        spread=float("nan"), n_iter=0, converged=False)

    def spread(lr):
        return float(np.exp(1.4826 * np.median(np.abs(lr - np.median(lr)))))

    f0 = table.fit_many(Q, jobs=jobs)
    lr = np.log(A) - np.log(np.array([table.amp[f["index"]] for f in f0]))
    scale = float(np.exp(np.median(lr)))
    info = dict(scale_first=scale, spread_first=spread(lr), converged=False)
    fits = f0
    done_it = 0
    for _ in range(int(n_iter)):
        done_it += 1
        fits = table.fit_amp_many(Q, A, scale, rmse_tol, amp_tol, jobs=jobs)
        lr = np.log(A) - np.log(np.array([f["amp_model"] for f in fits]))
        new = float(np.exp(np.median(lr)))
        done = abs(np.log(new / scale)) < 0.01
        scale = new
        if done:
            info["converged"] = True
            break
    # the fits as they stand on the final scale
    fits = table.fit_amp_many(Q, A, scale, rmse_tol, amp_tol, jobs=jobs)
    lr = np.log(A) - np.log(np.array([f["amp_model"] for f in fits]))
    info.update(scale=scale, spread=spread(lr), n_iter=done_it)
    return fits, info


def _one_morphology(args):
    """Load, simulate and sweep ONE morphology.  Top-level so it can be pickled.

    Returns (label, profiles, grid) rather than writing into shared state, which
    is what lets this run in a worker process.
    """
    (path, kind, xy, rotations, depths, laterals, d_lambda, max_comp,
     dt, t_stop, stim_amp, sigma, xs) = args
    try:
        from . import morpho_geom as mg, morpho_cable as mc, morpho_eap as me
        from . import morpho_chan_ca1 as mca
    except ImportError:
        import morpho_geom as mg, morpho_cable as mc, morpho_eap as me
        import morpho_chan_ca1 as mca
    kw = {} if sigma is None else dict(sigma=sigma)
    c = mg.orient(mg.compartmentalize(mg.load(path), d_lambda=d_lambda,
                                      max_comp=max_comp))
    im = mc.simulate(mc.Cell(c, mca.biophys(kind)), dt=dt, t_stop=t_stop,
                     stim_amp=stim_amp, record_v=False)["im"]
    label = str(path).split("/")[-1].replace(".CNG.swc", "").replace(".swc", "")
    P, G, A = [], [], []
    nch = len(xy)
    for rot in rotations:
        cr = mg.rotate_z(c, rot)
        for dy in depths:
            # Every (lateral, x) of one depth in ONE transfer matrix: the sites of
            # different entries are independent columns, so this is the same
            # arithmetic as one call per entry, without the per-call overhead that
            # an x dimension multiplies by its length.
            combos = [(lat, x) for lat in laterals for x in xs]
            sites = np.concatenate([me.sites_3d(xy - np.array([x, dy]), z=lat)
                                    for lat, x in combos])
            pp = np.ptp(im @ me.transfer_matrix(cr, sites, **kw), 0).reshape(len(combos), nch)
            for (lat, x), p in zip(combos, pp):
                if p.max() <= 0:
                    continue
                P.append(p / p.max()); G.append((rot, dy, lat, x)); A.append(float(p.max()))
    return label, P, G, A


def build_table(morphologies, site_xy, kinds=None, rotations=(0, 90, 180, 270),
                depths=None, laterals=None, d_lambda=0.5, max_comp=550,
                dt=0.02, t_stop=9.0, stim_amp=8.0, sigma=None, progress=None,
                jobs=1, meta=None, xs=None):
    """Simulate each morphology once, then sweep positions with matmuls.

    site_xy must be the group's own geometry RE-REFERENCED to its first site.
    A .probe file gives absolute array coordinates -- group 5 of a Buzsaki64L
    sits near x = 1000 um -- and using them unshifted puts the electrode a
    millimetre from a cell simulated at the origin.

    xs: offsets of the soma ACROSS the shank within the probe plane (um),
    measured -- as depth is -- from the first site.  The default is (0,), the
    column of the first site, which is what every table before 0.117.0 was.  On
    a probe whose sites are staggered left and right -- up to +-20.7 um on a
    Buzsaki64L -- a cell elsewhere across the shank gives a profile that
    alternates between neighboring sites, and no entry at x = 0 can reproduce
    it.  One traced CA1 pyramidal cell on sirotaA-jg-000005-20120316 group 7:
    median RMSE 0.154 at x = 0 alone, 0.064 with xs = -40..40 um.

    meta: extra entries for the table's own record (morpho_audit.table_meta
    supplies the site geometry, the grid and the presets), so that a cached
    table can be checked against the run that loads it.
    """
    depths = np.arange(0, 201, 5.0) if depths is None else np.asarray(depths, float)
    laterals = np.arange(5, 71, 5.0) if laterals is None else np.asarray(laterals, float)
    xy = np.asarray(site_xy, float)
    xy = xy - xy[0]
    xs = (0.0,) if xs is None else tuple(float(v) for v in np.atleast_1d(xs))
    # One task per morphology.  Loading dominates the per-cell cost (3.2 s of
    # 3.7 s excluding the sweep), and every stage -- load, simulate, sweep -- is
    # independent between cells, so this parallelizes without any shared state.
    tasks = [(q, (kinds or {}).get(q, "pvbasket"), xy, tuple(rotations),
              np.asarray(depths, float), np.asarray(laterals, float),
              d_lambda, max_comp, dt, t_stop, stim_amp, sigma, xs)
             for q in morphologies]
    P, Gd, nm = [], [], []
    Am = []
    jobs = max(1, int(jobs))
    if jobs > 1 and len(tasks) > 1:
        import multiprocessing as _mp
        # A worker inherits the parent's BLAS thread count, so N processes each
        # spawning N threads oversubscribes the machine badly.  The matmuls here
        # are small (a few hundred by 8) and gain nothing from threading anyway.
        # worker_init sets it to one in the worker; the variables below only reach
        # a spawned one, which loads its own BLAS.
        import os as _os
        _prev = {v: _os.environ.get(v) for v in
                 ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        for v in _prev:
            _os.environ[v] = "1"
        try:
            # fork where available, spawn as a fallback.  spawn re-imports the
            # parent's __main__ in every worker, which costs a full numpy import
            # per worker -- material at 64 of them -- and outright FAILS when the
            # parent was started from stdin, because the worker then tries to
            # re-execute a "<stdin>" path that does not exist.  fork has neither
            # problem.
            try:
                _ctx = _mp.get_context("fork")
            except ValueError:                        # not available (Windows)
                _ctx = _mp.get_context("spawn")
            with _ctx.Pool(min(jobs, len(tasks)), initializer=worker_init) as pool:
                for k, (label, p, g, a_) in enumerate(
                        pool.imap(_one_morphology, tasks, chunksize=1)):
                    P.extend(p); Gd.extend(g); nm.extend([label] * len(p)); Am.extend(a_)
                    if progress:
                        progress(k + 1, len(tasks), label)
        finally:
            for v, old_v in _prev.items():
                if old_v is None:
                    _os.environ.pop(v, None)
                else:
                    _os.environ[v] = old_v
    else:
        for k, t in enumerate(tasks):
            label, p, g, a_ = _one_morphology(t)
            P.extend(p); Gd.extend(g); nm.extend([label] * len(p)); Am.extend(a_)
            if progress:
                progress(k + 1, len(tasks), label)
    if not P:
        raise ValueError("no usable positions — check site_xy and the grid")
    rec = dict(n_morph=str(len(morphologies)), n_pos=str(len(P)))
    rec.update({str(k): str(v) for k, v in (meta or {}).items()})
    rec["amp"] = "1"
    return PositionTable(P, Gd, nm, meta=rec, amp=Am)


# ── uncertainty ─────────────────────────────────────────────────────────────
MIN_HALVES = 40         # spikes: fewer are not split in half


def unit_means(spk, rows, n_rep=0, jobs=0):
    """The mean waveform of every unit, and of the halves split_half_floor would split it into: [(mean, halves), ...].

    rows: the spike indices of each unit.  halves: 2 n_rep means, first and second half of each random split (the splits
    are split_half_floor's own, default_rng(0) for each unit), or None under MIN_HALVES spikes or with n_rep 0.
    The units are cut into pieces of ROWS spikes and the pieces, not the units, are shared out: one unit can hold a third
    of the spikes.  The sums are of int16 samples in float64, so they are exact and the pieces' order does not matter.
    """
    ns, nc = spk.shape[1:]
    sums, half, todo = [], [], []
    for u, r in enumerate(rows):
        n, m = len(r), None
        if n_rep and n >= MIN_HALVES:
            rng = np.random.default_rng(0)
            m = np.zeros((n, int(n_rep)))
            for k in range(int(n_rep)):
                m[rng.permutation(n)[:n // 2], k] = 1.0
        half.append(m)
        sums.append(np.zeros((1 + (0 if m is None else m.shape[1]), ns * nc)))
        todo += [(u, a) for a in range(0, n, ROWS)]

    def piece(t):
        u, a = t
        x = np.asarray(spk[rows[u][a:a + ROWS]]).reshape(-1, ns * nc).astype(np.float64)
        s = x.sum(0)[None]
        return u, s if half[u] is None else np.concatenate([s, half[u][a:a + ROWS].T @ x])
    n = workers(jobs)
    with one_blas_thread():
        if n == 1 or len(todo) < 2:
            for u, s in map(piece, todo):
                sums[u] += s
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(n) as ex:
                for u, s in ex.map(piece, todo):
                    sums[u] += s
    out = []
    for r, m, s in zip(rows, half, sums):
        n, h = len(r), len(r) // 2
        w = s.reshape(-1, ns, nc)
        out.append((w[0] / n, None if m is None else [q for v in w[1:] for q in (v / h, (w[0] - v) / (n - h))]))
    return out


def split_half_floors(table, halves, amp_fit=None, jobs=0):
    """split_half_floor for many units at once, from unit_means' halves (None: nan)."""
    own = [u for u, h in enumerate(halves) if h is not None]
    w = [v for u in own for v in halves[u]]
    out = np.full(len(halves), np.nan)
    if not w:
        return out
    profs = [profile(v) for v in w]
    f = (table.fit_many(profs, jobs=jobs) if amp_fit is None else
         table.fit_amp_many(profs, [amplitude(v) for v in w], amp_fit["scale"], amp_fit["rmse_tol"], amp_fit["amp_tol"], jobs=jobs))
    at = 0
    for u in own:
        k = len(halves[u])
        out[u] = float(np.median([separation(f[at + i], f[at + i + 1]) for i in range(0, k, 2)]))
        at += k
    return out


def split_half_floor(table, waves, n_rep=8, rng=None, amp_fit=None):
    """Position scatter from splitting one population in half.

    This is the resolution the data supports, and it is what every distance
    below must be compared against.  It is not a property of the grid: a
    cluster of 400 spikes and one of 40,000 have very different floors, and a
    fixed micrometre threshold would be far too strict for one and useless for
    the other.

    amp_fit: dict(scale, rmse_tol, amp_tol) -- fit the halves with their amplitudes
    on that scale, as the units themselves were (fit_with_amplitude).
    """
    rng = rng or np.random.default_rng(0)
    w = np.asarray(waves, np.float64)
    if len(w) < MIN_HALVES:
        return np.nan
    # Build all 2*n_rep half-profiles first and fit them in ONE batch.
    profs, amps = [], []
    for _ in range(int(n_rep)):
        q = rng.permutation(len(w)); h = len(q) // 2
        for half in (w[q[:h]], w[q[h:]]):
            profs.append(profile(half)); amps.append(amplitude(half))
    f = (table.fit_many(profs) if amp_fit is None else
         table.fit_amp_many(profs, amps, amp_fit["scale"], amp_fit["rmse_tol"], amp_fit["amp_tol"]))
    d = [separation(f[2 * k], f[2 * k + 1]) for k in range(int(n_rep))]
    return float(np.median(d))


def separation(a, b):
    """Distance between two fits, in the probe's own micrometres.

    Depth, distance from the probe face, and the offset across the shank; a fit
    from a table without the last is at x = 0.
    """
    return float(np.sqrt((a["depth"] - b["depth"]) ** 2 + (a["lateral"] - b["lateral"]) ** 2
                         + (a.get("x", 0.0) - b.get("x", 0.0)) ** 2))


# ── the two tests ───────────────────────────────────────────────────────────
def colocalised(table, waves_a, waves_b, k=3.0, floor_min=5.0, rng=None):
    """Do two populations occupy the same position?  A merge criterion.

    Passing means only that the two are spatially indistinguishable, which is
    necessary for a merge and not sufficient -- co-located cells pass trivially.
    Combine with refractory and waveform evidence; the value here is that this
    is independent of both.
    """
    fa = table.fit(profile(waves_a)); fb = table.fit(profile(waves_b))
    fl = max(x for x in (split_half_floor(table, waves_a, rng=rng),
                         split_half_floor(table, waves_b, rng=rng), 0.0)
             if np.isfinite(x))
    sep = separation(fa, fb)
    thr = max(k * fl, floor_min)
    return dict(same=bool(sep <= thr), separation=sep, floor=fl, threshold=thr,
                fit_a=fa, fit_b=fb)


def within_chunk_split(table, atom_waves, k=3.0, floor_min=7.5, rng=None):
    """Do several atoms from the SAME time window sit at different positions?

    Comparing atoms ACROSS chunks measures drift and will flag every drifting
    unit -- that mistake was made once and is the reason this function insists
    the caller supply atoms from one window.  Within a window drift cannot
    account for a separation, so a large one means two cells in one cluster.
    """
    fits = [table.fit(profile(w)) for w in atom_waves]
    floors = [split_half_floor(table, w, rng=rng) for w in atom_waves]
    fl = max([f for f in floors if np.isfinite(f)] or [0.0])
    worst, pair = 0.0, (0, 0)
    for i in range(len(fits)):
        for j in range(i + 1, len(fits)):
            s = separation(fits[i], fits[j])
            if s > worst:
                worst, pair = s, (i, j)
    thr = max(k * fl, floor_min)
    return dict(split=bool(worst > thr), separation=worst, pair=pair,
                floor=fl, threshold=thr, fits=fits)


def trajectory(table, blocks, rng=None):
    """Position per time block — a drift trace in micrometres.

    blocks is an iterable of (label, waves).  Returns one record per block with
    the fit, its floor, and the step from the previous block, so a trajectory
    can be read against its own resolution rather than eyeballed.
    """
    out, prev = [], None
    for lab, w in blocks:
        f = table.fit(profile(w))
        fl = split_half_floor(table, w, rng=rng)
        step = np.nan if prev is None else separation(prev, f)
        out.append(dict(label=lab, n=len(np.asarray(w)), floor=fl, step=step, **f))
        prev = f
    return out
