"""A packed volume: every cell of the layer around the shank, not one at a time.

`morpho_localize` asks where ONE cell must sit to give a cluster's profile.  This
module asks the opposite question: put cells around the shank at the density the
anatomy gives, let each fire at a rate, and see what the probe should record --

  * how many cells are large enough to be detected, and how many of those have a
    neighbor whose waveform is too similar to tell apart (`census`);
  * the covariance across the sites of everything else, the background
    (`background_cov`), and how far away it comes from (`cov_by_distance`);
  * how that covariance compares with a measured one (`compare_cov`).

Coordinates are those of `morpho_localize`: x across the shank and depth along it,
both from the group's first site, and lateral away from the probe face (negative =
behind the shank).  Cells keep their apical axis along the shank, as there.

The background covariance uses Campbell's theorem: for independent Poisson trains
the covariance of the summed signal is  sum_i rate_i * integral w_i(t) w_i(t)^T dt.
Independence is the assumption; synchrony (ripples, theta) adds to it.

What is NOT modeled: the shank as an insulating body (cells behind it are seen as
if it were not there), tilt of the apical axis, synchrony, axons of passage and
synaptic currents, and any difference between deep and superficial cells.
"""
import numpy as np

try:
    from . import morpho_geom as mg, morpho_cable as mc, morpho_eap as me
    from . import morpho_chan_ca1 as mca
    from .cores import one_blas_thread, worker_init, workers
except ImportError:                                   # pragma: no cover - script use
    import morpho_geom as mg, morpho_cable as mc, morpho_eap as me
    import morpho_chan_ca1 as mca
    from cores import one_blas_thread, worker_init, workers

# Layers.  density: somata per mm^3 inside the band; thickness: of the band of somata
# along the apical axis (um); min_dist: closest two soma centers may come (um);
# rate_median / rate_sigma: log-normal firing rate (Hz, sigma in natural-log units).
LAYERS = {
    # Rat dorsal CA1 stratum pyramidale.  The density is the figure used in the
    # 2026-12-16 layer notes.  rate_median is the rate averaged over the session;
    # `active` is the share of the cells that fire at any one moment (10-20 % of
    # pyramidal cells), so a cell fires at rate / active while it is on.
    "ca1-pyramidale": dict(density=272400.0, thickness=60.0, min_dist=10.0,
                           rate_median=0.5, rate_sigma=1.0, active=0.15, ever=1.0),
    # Interneurons in and beside the pyramidal layer (oriens to proximal radiatum).
    # ASSUMED, not measured: 10,000 /mm3 over 150 um is about 9 % of the pyramidal
    # count; they fire continuously, at several Hz.
    "ca1-interneurons": dict(density=10000.0, thickness=150.0, min_dist=15.0,
                             rate_median=8.0, rate_sigma=0.8, active=1.0, ever=1.0),
}

CELL_COLS = ["cell", "population", "morphology", "rot", "x", "depth", "lateral", "dist",
             "rate", "active", "amp", "peak_chan", "snr", "detectable", "nn", "nn_d", "nn_err"]


def n_expected(density, radius, thickness):
    """Somata in a cylinder of that radius around the shank, band of that thickness."""
    return float(density) * 1e-9 * np.pi * float(radius) ** 2 * float(thickness)


def place(density, radius, thickness, layer_depth, x_centre=0.0, min_dist=10.0,
          shank_half_width=30.0, shank_clear=15.0, rng=None, max_tries=200, avoid=None,
          n=None):
    """Soma positions (n, 3) = x, depth, lateral.

    A cylinder of `radius` around the shank axis (x = x_centre, lateral = 0), a band
    of `thickness` centered at `layer_depth`.  No two centers nearer than `min_dist`
    (random sequential placement), and none inside the shank: |lateral| <
    shank_clear while |x - x_centre| < shank_half_width.

    n is density * volume, rounded; the shank's volume is NOT subtracted from it,
    the displaced cells go beside it.  Raises if the density cannot be packed.

    avoid (m, 3): positions already taken (cells whose place is known); new centers
    keep min_dist from them too.  n: place this many instead of density * volume.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = int(round(n_expected(density, radius, thickness))) if n is None else max(int(n), 0)
    avoid = np.zeros((0, 3)) if avoid is None else np.asarray(avoid, float).reshape(-1, 3)
    m0 = len(avoid)
    pos = np.empty((m0 + n, 3)); pos[:m0] = avoid
    n = m0 + n
    k = m0
    cell = max(float(min_dist), 1e-6)
    grid = {}

    def key(p):
        return (int(np.floor(p[0] / cell)), int(np.floor(p[1] / cell)), int(np.floor(p[2] / cell)))

    for j in range(m0):
        grid.setdefault(key(pos[j]), []).append(j)

    tries = 0
    while k < n:
        m = max(64, 2 * (n - k))
        r = float(radius) * np.sqrt(rng.random(m)); a = 2 * np.pi * rng.random(m)
        cand = np.c_[x_centre + r * np.cos(a),
                     layer_depth + (rng.random(m) - 0.5) * float(thickness),
                     r * np.sin(a)]
        ok = ~((np.abs(cand[:, 2]) < shank_clear) & (np.abs(cand[:, 0] - x_centre) < shank_half_width))
        placed = 0
        for p in cand[ok]:
            if k >= n:
                break
            g = key(p)
            near = False
            if min_dist > 0:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            for j in grid.get((g[0] + dx, g[1] + dy, g[2] + dz), ()):
                                if np.sum((pos[j] - p) ** 2) < min_dist ** 2:
                                    near = True
            if near:
                continue
            pos[k] = p; grid.setdefault(g, []).append(k); k += 1; placed += 1
        tries = tries + 1 if placed == 0 else 0
        if tries > max_tries:
            raise ValueError(f"cannot place {n - m0} cells at min_dist {min_dist:g} um: "
                             f"{k - m0} placed; lower the density or the distance")
    return pos[m0:]


def rates(n, median=0.5, sigma=1.0, rng=None, ever=1.0):
    """Log-normal session-average firing rates (Hz); a share 1 - ever never fires."""
    rng = np.random.default_rng() if rng is None else rng
    r = float(median) * np.exp(float(sigma) * rng.standard_normal(int(n)))
    if ever < 1.0:
        r = r * (rng.random(int(n)) < float(ever))
    return r


def _simulate_one(args):
    path, kind, d_lambda, max_comp, dt, t_stop, stim_amp = args
    c = mg.orient(mg.compartmentalize(mg.load(path), d_lambda=d_lambda, max_comp=max_comp))
    im = mc.simulate(mc.Cell(c, mca.biophys(kind)), dt=dt, t_stop=t_stop, stim_amp=stim_amp,
                     record_v=False)["im"]
    label = str(path).split("/")[-1].replace(".CNG.swc", "").replace(".swc", "")
    return dict(label=label, kind=kind, cmp={k: getattr(c, k) for k in type(c).__slots__},
                im=im, dt=dt)


def simulate_sources(paths, kinds=None, default_kind="pyramidal", jobs=1, d_lambda=0.5,
                     max_comp=550, dt=0.02, t_stop=9.0, stim_amp=8.0, progress=None):
    """One spike per morphology: its compartments and membrane currents.

    The simulation is `morpho_localize.build_table`'s (same defaults), so a cell is
    the same cell in both.  Returns a list of dicts (label, kind, cmp, im, dt).
    """
    kinds = kinds or {}
    tasks = [(p, kinds.get(p, default_kind), d_lambda, max_comp, dt, t_stop, stim_amp)
             for p in paths]
    out = []
    if jobs in (0, 1) or len(tasks) < 2:
        for i, t in enumerate(tasks):
            out.append(_simulate_one(t))
            if progress:
                progress(i + 1, len(tasks))
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(workers(jobs), len(tasks)), initializer=worker_init) as ex:
            for i, r in enumerate(ex.map(_simulate_one, tasks)):
                out.append(r)
                if progress:
                    progress(i + 1, len(tasks))
    return out


def save_sources(path, sources):
    """Simulated sources as one .npz, so that a second run does not simulate again."""
    import json
    d = {"meta": np.array(json.dumps([dict(label=s["label"], kind=s["kind"], dt=s["dt"],
                                           cmp=sorted(s["cmp"])) for s in sources]))}
    for i, s in enumerate(sources):
        d[f"{i}__im"] = np.asarray(s["im"], np.float32)
        for k, v in s["cmp"].items():
            d[f"{i}__cmp__{k}"] = np.asarray(v)
    np.savez_compressed(path, **d)


def load_sources(path, labels=None, kinds=None):
    """Sources from save_sources.  labels / kinds: what the run asks for, in order;
    returns None when the file holds another set, so that the caller simulates."""
    import json
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if labels is not None and [m["label"] for m in meta] != list(labels):
        return None
    if kinds is not None and [m["kind"] for m in meta] != list(kinds):
        return None
    return [dict(label=m["label"], kind=m["kind"], dt=m["dt"], im=z[f"{i}__im"].astype(float),
                 cmp={k: z[f"{i}__cmp__{k}"] for k in m["cmp"]}) for i, m in enumerate(meta)]


def source_label(path):
    return str(path).split("/")[-1].replace(".CNG.swc", "").replace(".swc", "")


def _compartments(src):
    return mg.Compartments(**src["cmp"])


TOGETHER = 32            # cells filtered and resampled in one call


def footprints(sources, which, rot, pos, site_xy, sr=32552.0, lo=800.0, hi=1e9, sigma=None,
               nsamp=32, peak=13, jobs=0):
    """What each placed cell puts on the sites.

    sources: from simulate_sources; which (n,): index into it; rot (n,): degrees
    about the apical axis; pos (n, 3): x, depth, lateral.  site_xy as given to
    `morpho_localize` (it is re-referenced to its first site here as there).

    Returns (V, W): V (n, nt, nchan) the whole filtered spike at the acquisition
    rate, uV -- what the background sums; W (n, nsamp, nchan) the window around the
    trough of the largest channel, as a .spk would hold it (zeros where the window
    runs off the simulated time).  lo/hi: the recording's filter (Hz); lo <= 0 is
    a low-pass alone.

    The cells are filtered and resampled TOGETHER cells at a time, as columns of one array: designing the filter and
    the spline costs more than using them.  The batches are shared out over `jobs` threads (0 = every CPU).
    """
    xy = np.asarray(site_xy, float); xy = xy - xy[0]
    kw = {} if sigma is None else dict(sigma=sigma)
    cmp_ = [_compartments(s) for s in sources]
    n, nch = len(which), len(xy)
    if not n:
        return np.zeros((0, 0, nch), np.float32), np.zeros((0, int(nsamp), nch), np.float32)

    def batch(cells):
        """V and W of these cells, which are of one length and time step."""
        ve = []
        for i in cells:
            cr = mg.rotate_z(cmp_[int(which[i])], float(rot[i]))
            sites = me.sites_3d(xy - np.array([pos[i, 0], pos[i, 1]]), z=float(pos[i, 2]))
            ve.append(sources[int(which[i])]["im"] @ me.transfer_matrix(cr, sites, **kw))
        dt = sources[int(which[cells[0]])]["dt"]
        v, _ = me.resample(me.bandpass(np.concatenate(ve, 1), dt, lo, hi), dt, sr)
        m = min(nt, len(v))
        for k, i in enumerate(cells):
            u = v[:, k * nch:(k + 1) * nch]
            V[i, :m] = u[:m]
            w, _ = me.extract_window(u, int(nsamp), int(peak))
            if w is not None:
                W[i] = w
    like = {}
    for i in range(n):
        s = sources[int(which[i])]
        like.setdefault((s["dt"], len(s["im"])), []).append(i)
    todo = [c[a:a + TOGETHER] for c in like.values() for a in range(0, len(c), TOGETHER)]
    nt = me.resample(np.zeros((len(sources[int(which[0])]["im"]), 1)), sources[int(which[0])]["dt"], sr)[0].shape[0]
    V = np.zeros((n, nt, nch), np.float32)                   # as long as the first cell's
    W = np.zeros((n, int(nsamp), nch), np.float32)
    k = min(workers(jobs), len(todo))
    with one_blas_thread():
        if k < 2:
            for c in todo:
                batch(c)
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(k) as ex:
                list(ex.map(batch, todo))
    return V, W


def amplitude(W):
    """(amp, chan): peak-to-peak on the largest channel (uV) and that channel."""
    if len(W) == 0:
        return np.zeros(0), np.zeros(0, int)
    p = W.max(1) - W.min(1)
    return p.max(1), p.argmax(1)


def cell_cov(V, sr):
    """(n, nchan, nchan): each cell's sum_t V(t) V(t)^T / sr, the covariance one spike
    per second of it adds.  Computed once; every background is a weighted sum of it."""
    V = np.asarray(V)
    if len(V) == 0:
        return np.zeros((0, V.shape[2], V.shape[2]))
    out = np.empty((len(V), V.shape[2], V.shape[2]))
    for a in range(0, len(V), 256):
        v = V[a:a + 256].astype(float)
        out[a:a + 256] = np.einsum("itc,itd->icd", v, v, optimize=True) / float(sr)
    return out


def moments(G, rate, active, n=200, rng=None, mask=None):
    """The background from one moment to the next.

    At any moment each cell is on with probability `active` (n,) and then fires at
    rate / active, so its average is `rate`.  Draws n moments and returns the
    background variance (trace of the covariance) of each, divided by the average
    one: a cell population that is all on gives 1 every time; the fewer cells are
    on at once, the more the background swings.  mask: the cells that count.
    """
    rng = np.random.default_rng() if rng is None else rng
    tr = np.trace(G, axis1=1, axis2=2) * np.asarray(rate, float)
    if mask is not None:
        tr = tr * np.asarray(mask, bool)
    a = np.clip(np.asarray(active, float), 1e-9, 1.0)
    mean = tr.sum()
    if mean <= 0:
        return np.ones(int(n))
    on = rng.random((int(n), len(tr))) < a
    return (on * (tr / a)).sum(1) / mean


def background_cov(V, rate, sr, mask=None):
    """Channel covariance (uV^2) of independent Poisson trains of these spikes.

    Campbell: sum_i rate_i * sum_t V_i(t) V_i(t)^T / sr.  mask: the cells to count
    (default all) -- pass ~detectable for the background a sorter is left with.
    """
    nch = V.shape[2]
    if len(V) == 0:
        return np.zeros((nch, nch))
    r = np.asarray(rate, float)
    if mask is not None:
        r = r * np.asarray(mask, bool)
    return np.einsum("i,itc,itd->cd", r, V.astype(float), V.astype(float), optimize=True) / float(sr)


def cov_by_distance(V, rate, sr, dist, edges):
    """Share of the background variance (trace of the covariance) per distance shell."""
    tot = np.array([np.trace(background_cov(V, rate, sr, (dist >= a) & (dist < b)))
                    for a, b in zip(edges[:-1], edges[1:])])
    s = tot.sum()
    return tot / s if s > 0 else tot


def compare_cov(model, measured):
    """How alike two channel covariances are, apart from their scale.

    shape_r: correlation of the entries of the two CORRELATION matrices above the
    diagonal (the pattern between channels); profile_r: correlation of the two
    diagonals (which channels are noisy); scale: trace(measured) / trace(model).
    """
    a = np.asarray(model, float); b = np.asarray(measured, float)
    iu = np.triu_indices(a.shape[0], 1)

    def corr(c):
        d = np.sqrt(np.clip(np.diag(c), 1e-300, None))
        return c / np.outer(d, d)

    def r(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")

    ta = np.trace(a)
    return dict(shape_r=r(corr(a)[iu], corr(b)[iu]), profile_r=r(np.diag(a), np.diag(b)),
                scale=float(np.trace(b) / ta) if ta > 0 else float("nan"),
                mean_corr_model=float(corr(a)[iu].mean()), mean_corr_measured=float(corr(b)[iu].mean()))


def fit_cov(model, measured):
    """measured ~ a * model + b * identity, both non-negative (least squares).

    The cells give a covariance with a pattern across the sites; noise of the
    electrodes and amplifiers gives the same variance on each and none between
    them.  Returns a, b, r2 and `cell_share`, the part of the measured variance
    the pattern takes.  The scale a absorbs the recording's gain, the model's
    absolute amplitude and every source with the same pattern (synchrony among
    the same cells included), so only the SHARE is to be read.
    """
    from scipy.optimize import nnls
    M = np.asarray(model, float); Y = np.asarray(measured, float)
    A = np.c_[M.ravel(), np.eye(len(M)).ravel()]
    sc = np.array([np.linalg.norm(A[:, 0]) or 1.0, np.linalg.norm(A[:, 1])])
    co, _ = nnls(A / sc, Y.ravel())
    a, b = co / sc
    res = Y - a * M - b * np.eye(len(M))
    tot = np.sum((Y - Y.mean()) ** 2)
    tr = np.trace(Y)
    return dict(a=float(a), b=float(b), r2=float(1 - np.sum(res ** 2) / tot) if tot > 0 else float("nan"),
                cell_share=float(a * np.trace(M) / tr) if tr > 0 else float("nan"))


def snr_all(W, V, rate, sr, extra_sd=0.0, k_detect=4.0, G=None):
    """Trough of every cell in sds of the background it leaves (see solve_noise)."""
    p = dict(pos=np.zeros((len(W), 3)), V=V, W=W, rate=rate, G=G)
    sd, C, det, hit = solve_noise(p, sr, extra_sd, k_detect)
    if not np.all(sd > 0):
        return np.full(len(W), np.inf), sd
    return census(W, sd, k_detect)["snr"], sd


def calibrate_floor(W, V, rate, sr, n_ref, k_ref=10.0, k_detect=4.0, lo=1e-3, hi=1e3, n_iter=40):
    """The extra noise (uV, the same on every site) at which n_ref cells reach k_ref sds.

    A volume of independent cells alone leaves almost no background (solve_noise),
    so the count of detectable cells is set by what else is in the recording.  The
    recording says how many units stand k_ref sds out; this finds the noise that
    makes the model agree, by bisection on a logarithmic scale.  What the model
    then says about SMALLER cells is its prediction.  Returns the sd, or nan when
    even no extra noise gives fewer than n_ref.
    """
    G = cell_cov(V, sr)

    def count(x):
        return int(np.sum(snr_all(W, V, rate, sr, x, k_detect, G)[0] >= k_ref))
    if count(lo) < n_ref:
        return float("nan")
    a, b = np.log(lo), np.log(hi)
    for _ in range(int(n_iter)):
        m = 0.5 * (a + b)
        if count(np.exp(m)) >= n_ref:
            a = m
        else:
            b = m
    return float(np.exp(a))


def census(W, noise_sd, k_detect=4.0, d_min=4.0):
    """Which cells a sorter could see, and which of those it could tell apart.

    noise_sd: per-channel sd of everything else (uV), scalar or (nchan,).
    detectable: the trough on the largest channel is at least k_detect noise sds
    deep (a detection threshold).  For the detectable cells, d' between two
    waveforms is the norm of their difference in noise sds (white noise per sample
    -- optimistic, the real background is correlated across channels and time), and
    a matched classifier errs with probability Phi(-d'/2).  nn / nn_d / nn_err: the
    most similar other detectable cell.  separable: nn_d >= d_min.
    """
    from scipy.stats import norm
    n = len(W)
    sd = np.broadcast_to(np.asarray(noise_sd, float), (W.shape[2],)) if n else np.ones(1)
    out = dict(snr=np.zeros(n), detectable=np.zeros(n, bool), nn=np.full(n, -1),
               nn_d=np.full(n, np.nan), nn_err=np.full(n, np.nan), separable=np.zeros(n, bool))
    if n == 0:
        return out
    Z = W.astype(float) / sd
    out["snr"] = (-Z.min(1)).max(1)
    det = out["snr"] >= k_detect
    out["detectable"] = det
    idx = np.flatnonzero(det)
    if len(idx) == 1:
        out["separable"][idx] = True
    if len(idx) > 1:
        F = Z[idx].reshape(len(idx), -1)
        g = F @ F.T; q = np.diag(g)
        D = np.sqrt(np.clip(q[:, None] + q[None, :] - 2 * g, 0, None))
        np.fill_diagonal(D, np.inf)
        j = D.argmin(1)
        out["nn"][idx] = idx[j]; out["nn_d"][idx] = D[np.arange(len(idx)), j]
        out["nn_err"][idx] = norm.cdf(-out["nn_d"][idx] / 2)
        out["separable"][idx] = out["nn_d"][idx] >= d_min
    return out


def pack(sources, site_xy, layer, radius=150.0, layer_depth=50.0, x_centre=0.0, rng=None,
         population="pyramidal", sr=32552.0, lo=800.0, hi=1e9, sigma=None, nsamp=32, peak=13,
         shank_half_width=30.0, shank_clear=15.0, avoid=None, n=None, jobs=0):
    """Place one population and compute what it records.  layer: a LAYERS entry.
    avoid, n: as in place() -- room already taken, and a count instead of the density's.

    Returns a dict of per-cell arrays (pos, which, rot, rate, active, dist, V, W, G,
    amp, peak_chan, population, morphology).  rate is the session average; a cell
    fires at rate / active while it is on.  Cells of the layer's silent share
    (1 - ever) are placed, so that they take up room, and then left out.
    """
    rng = np.random.default_rng() if rng is None else rng
    pos = place(layer["density"], radius, layer["thickness"], layer_depth, x_centre,
                layer.get("min_dist", 10.0), shank_half_width, shank_clear, rng,
                avoid=avoid, n=n)
    n_placed = len(pos)
    rate = rates(n_placed, layer.get("rate_median", 0.5), layer.get("rate_sigma", 1.0), rng,
                 layer.get("ever", 1.0))
    pos = pos[rate > 0]; rate = rate[rate > 0]          # a cell that never fires records nothing
    n = len(pos)
    which = rng.integers(0, len(sources), n) if n else np.zeros(0, int)
    rot = rng.random(n) * 360.0
    V, W = footprints(sources, which, rot, pos, site_xy, sr, lo, hi, sigma, nsamp, peak, jobs)
    amp, ch = amplitude(W)
    dist = np.hypot(pos[:, 0] - x_centre, pos[:, 2]) if n else np.zeros(0)
    return dict(pos=pos, which=which, rot=rot, rate=rate, dist=dist, V=V, W=W, amp=amp,
                peak_chan=ch, population=np.array([population] * n, dtype=object),
                active=np.full(n, float(layer.get("active", 1.0))), G=cell_cov(V, sr),
                morphology=np.array([sources[int(k)]["label"] for k in which], dtype=object))


def join(packs):
    """Several populations as one."""
    packs = [p for p in packs if len(p["pos"])]
    if not packs:
        raise ValueError("no cells")
    nt = max(p["V"].shape[1] for p in packs)
    out = {}
    for k in packs[0]:
        if k == "which":              # an index into each population's own sources
            continue
        if k == "V":
            out[k] = np.concatenate([np.pad(p["V"], ((0, 0), (0, nt - p["V"].shape[1]), (0, 0)))
                                     for p in packs])
        else:
            out[k] = np.concatenate([p[k] for p in packs])
    return out


def solve_noise(p, sr, thermal_sd=0.0, k_detect=4.0, n_iter=200):
    """The background's own sd, consistent with which cells are detectable.

    The background is every cell that is NOT detectable, plus thermal noise; which
    cells are detectable depends on the background.  Start with every cell in the
    background and move the detectable ones out; the background can only fall, so
    the detectable set only grows and the loop ends.  Without a thermal floor it
    can end with every cell detectable and no background at all: that is a real
    property of a volume of independent cells and nothing else, and `floor_hit`
    says so.  Returns (sd per channel, covariance, detectable mask, floor_hit).
    """
    n = len(p["pos"]); nch = p["V"].shape[2]
    det = np.zeros(n, bool)
    C = np.eye(nch) * float(thermal_sd) ** 2
    sd = np.sqrt(np.diag(C))
    G = p["G"] if p.get("G") is not None else cell_cov(p["V"], sr)
    r = np.asarray(p["rate"], float)
    for _ in range(int(n_iter)):
        C = np.tensordot(r * ~det, G, 1) + np.eye(nch) * float(thermal_sd) ** 2
        sd = np.sqrt(np.diag(C))
        if not np.any(sd > 0):
            break
        # a site with no background at all: anything on it stands out
        new = det | census(p["W"], np.where(sd > 0, sd, 1e-9 * sd.max()), k_detect)["detectable"]
        if np.array_equal(new, det):
            break
        det = new
    return sd, C, det, bool(n and det.all())


def write_cells(path, p, cen):
    with open(path, "w") as fh:
        fh.write("# x, depth: from the first site; lateral: from the probe face (negative = behind); "
                 "dist: from the shank axis (um)\n")
        fh.write("# rate: session average (Hz); active: share of the time the cell is on, "
                 "it then fires at rate / active\n")
        fh.write("# amp: peak-to-peak on the largest channel (uV); snr: trough in background sds; "
                 "nn_d: d' to the most similar other detectable cell; nn_err: its error rate\n")
        fh.write("\t".join(CELL_COLS) + "\n")
        for i in range(len(p["pos"])):
            v = [i, p["population"][i], p["morphology"][i], "%.0f" % p["rot"][i],
                 "%.1f" % p["pos"][i, 0], "%.1f" % p["pos"][i, 1], "%.1f" % p["pos"][i, 2],
                 "%.1f" % p["dist"][i], "%.3f" % p["rate"][i], "%.2f" % p["active"][i],
                 "%.2f" % p["amp"][i],
                 int(p["peak_chan"][i]), "%.2f" % cen["snr"][i], int(cen["detectable"][i]),
                 int(cen["nn"][i]),
                 "" if np.isnan(cen["nn_d"][i]) else "%.2f" % cen["nn_d"][i],
                 "" if np.isnan(cen["nn_err"][i]) else "%.4f" % cen["nn_err"][i]]
            fh.write("\t".join(str(x) for x in v) + "\n")


def summarize(p, cen, sd, C, sr, d_min=4.0, edges=(0, 25, 50, 75, 100, 150, 200, 300, 1e9)):
    """Lines of text for one packing."""
    n = len(p["pos"]); det = cen["detectable"]
    lines = [f"{n} cells; background sd per channel {sd.min():.1f}..{sd.max():.1f} uV"]
    lines.append(f"detectable: {int(det.sum())}; of these separable (d' >= {d_min:g} to every "
                 f"other): {int(cen['separable'].sum())}")
    if det.any():
        lines.append("  detectable cells: distance from the shank axis median %.0f um, largest %.0f um; "
                     "amplitude median %.0f uV" % (np.median(p["dist"][det]), p["dist"][det].max(),
                                                   np.median(p["amp"][det])))
    e = [x for x in edges if x <= p["dist"].max() + 1e-9] if n else []
    e = np.array(e + [np.inf]) if len(e) else np.array([0, np.inf])
    sh = cov_by_distance(p["V"], p["rate"], sr, p["dist"], e)
    sh_bg = cov_by_distance(p["V"], p["rate"] * ~det, sr, p["dist"], e)
    lab = ["%g-%s" % (a, "%g" % b if np.isfinite(b) else "") for a, b in zip(e[:-1], e[1:])]
    lines.append("variance by distance (um), all cells: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in zip(lab, sh)))
    lines.append("variance by distance (um), undetectable only: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in zip(lab, sh_bg)))
    return lines


# ── seeded: the units a sort already has are put where they were fitted ──────
def robust_sd(x):
    """Per-column sd from the median absolute deviation."""
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x, 0)), 0)


def trough_snr(W, sd):
    """(n,): deepest trough over the channels, in sds of that channel."""
    if len(W) == 0:
        return np.zeros(0)
    return (-(np.asarray(W, float) / np.asarray(sd, float)).min(1)).max(1)


def seed_units(rows, waves, sources, site_xy, sr=32552.0, lo=800.0, hi=1e9, sigma=None, jobs=0):
    """The sorted units as cells of the volume, and the scale between model and recording.

    rows: whole-cluster rows of a `localize` sidecar (dicts: cluster, morphology, rot,
    depth, lateral, x, rmse).  waves: {cluster: mean waveform (nsamp, nchan)} in the
    RECORDING's units.  sources: the simulated cells; a unit whose fitted morphology
    is not among them is left out and counted.

    For each unit the model cell at the fitted place gives a model amplitude; the
    recording gives the real one.  Their ratio is the scale (recording units per
    model uV), one per unit.  A model with the right amplitudes and a fit at the right
    place gives the same ratio for every unit; `scale_spread` (sd of the log ratio,
    as a factor) says how far from that it is.

    Returns dict: cluster, pos (n, 3), amp_real, amp_model, ratio, scale (median),
    scale_spread, W (the real waveforms), skipped.
    """
    by = {s["label"]: i for i, s in enumerate(sources)}
    keep, which, rot, pos = [], [], [], []
    skipped = 0
    for r in rows:
        k = int(r["cluster"])
        if r["morphology"] not in by or k not in waves:
            skipped += 1
            continue
        keep.append(k); which.append(by[r["morphology"]]); rot.append(float(r["rot"]))
        pos.append([float(r.get("x", 0.0) or 0.0), float(r["depth"]), float(r["lateral"])])
    pos = np.array(pos, float).reshape(-1, 3)
    if not keep:
        return dict(cluster=np.zeros(0, int), pos=pos, amp_real=np.zeros(0), amp_model=np.zeros(0),
                    ratio=np.zeros(0), scale=float("nan"), scale_spread=float("nan"),
                    W=np.zeros((0, 0, len(site_xy))), skipped=skipped)
    Wr = np.stack([np.asarray(waves[k], float) for k in keep])
    _, Wm = footprints(sources, np.array(which), np.array(rot), pos, site_xy, sr, lo, hi, sigma,
                       Wr.shape[1], max(Wr.shape[1] // 2 - 3, 1), jobs)
    a_real, _ = amplitude(Wr); a_model, _ = amplitude(Wm)
    ok = a_model > 0
    ratio = np.where(ok, a_real / np.where(ok, a_model, 1.0), np.nan)
    lg = np.log(ratio[ok])
    return dict(cluster=np.array(keep), pos=pos, amp_real=a_real, amp_model=a_model, ratio=ratio,
                scale=float(np.exp(np.median(lg))) if ok.any() else float("nan"),
                scale_spread=float(np.exp(1.4826 * np.median(np.abs(lg - np.median(lg))))) if ok.any() else float("nan"),
                W=Wr, skipped=skipped)


def seeded_census(known_snr, fill_snr, levels, k_ref=10.0):
    """What is missing, given what is sorted.

    known_snr: the sorted units; fill_snr: the cells packed around them, as if every
    one fired.  Assumption, stated: every cell at or above k_ref sds HAS been sorted.
    Then the packed cells at that level cannot be firing, and the share of the
    population that fires is  known / (known + fill)  there.  Below k_ref the same
    share of the population should fire; what the sort does not hold of it is missing.

    Returns dict: share (the firing share), rows: one per band [level, next level)
    with known, fill, expected (share * (known + fill)) and missing (expected -
    known, not below 0).  share is nan when the model has no cell at k_ref at all.
    """
    known_snr = np.asarray(known_snr, float); fill_snr = np.asarray(fill_snr, float)
    kr = int((known_snr >= k_ref).sum()); fr = int((fill_snr >= k_ref).sum())
    share = kr / (kr + fr) if kr + fr > 0 else float("nan")
    lev = sorted(float(v) for v in levels)
    rows = []
    for a, b in zip(lev, lev[1:] + [np.inf]):
        kn = int(((known_snr >= a) & (known_snr < b)).sum())
        fi = int(((fill_snr >= a) & (fill_snr < b)).sum())
        ex = share * (kn + fi) if np.isfinite(share) else float("nan")
        rows.append(dict(lo=a, hi=b, known=kn, fill=fi, expected=ex,
                         missing=max(ex - kn, 0.0) if np.isfinite(ex) else float("nan")))
    return dict(share=share, rows=rows, known_ref=kr, fill_ref=fr)
