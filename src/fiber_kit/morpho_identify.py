# ════════════════════════════════════════════════════════════════════════════
#  morpho_identify.py — what a probe geometry can tell apart about a cell.
#
#  The question behind "why do clusters hop between morphologies": given a unit's
#  AVERAGE footprint on a probe, at the noise of an average of n spikes, which
#  (morphology, position, orientation) are indistinguishable from the true one?
#  That is a property of the probe and the noise, not of any sort, so it is
#  answered by simulation alone:
#
#    1. simulate each morphology's spike once (the transmembrane currents do not
#       depend on where the probe is), compressed to a low-rank form;
#    2. place it on a grid of positions around the CENTRE of the probe -- x across
#       one shank pitch around the middle shank, depth around the middle of the
#       recorded span, distance z from the probe plane, rotation about the depth
#       axis -- and record the peak-to-peak on every site (the PositionTable's
#       profile, morpho_localize, extended to the whole probe and to x);
#    3. for a sample of entries taken as the truth, call every entry
#       indistinguishable whose normalised profile differs by less than
#           tol_i = sqrt( (d' * sigma_avg / amp_i)^2 + model_err^2 ),
#       sigma_avg = noise_uv / sqrt(n_spikes): the noise of the average (d' is
#       the usual detectability index between two hypotheses), and model_err the
#       norm of the model's own mismatch to real profiles -- systematic, so no
#       amount of averaging removes it.  morphology.md measures a good fit at an
#       RMSE of ~0.011 on 8 channels (a norm of ~0.03) against a split-half floor
#       of ~0.002: on real data the model error, not the noise, sets tol;
#    4. report how often the morphology and the orientation are resolved (every
#       indistinguishable entry has the true one), and how far the indistinguish-
#       able positions spread in x, depth and z -- split by how many shanks see
#       the cell (a site sees it if its peak-to-peak exceeds d' * sigma_avg).
#
#  Approximations, stated because they bound the numbers:
#    * profile = per-site peak-to-peak of the unfiltered model potential, as in
#      morpho_localize; the noise on a site's ptp is taken as sigma_avg;
#    * homogeneous isotropic medium, point sites, no insulating shank: a cell at
#      +z and -z gives the same profile, so z is reported as distance only;
#    * the canonical orientation (apical deeper) is assumed known -- the layer
#      order says so on a CA1 penetration -- and only the rotation about the
#      depth axis is sampled;
#    * cells near the probe's ends or outer shanks are not sampled (they see less
#      of the probe and are worse resolved than these numbers say).
#    * resolution is bounded by the grid: an offset of 0 means "nothing beyond
#      one grid step is confusable", reported as "< step".
#  The numbers COMPARE probes under one set of assumptions; they are not
#  accuracies for a recording.
# ════════════════════════════════════════════════════════════════════════════
import numpy as np

try:
    from . import morpho_cable as mc, morpho_eap as me, morpho_geom as mg
except ImportError:
    import morpho_cable as mc, morpho_eap as me, morpho_geom as mg


def lowrank_currents(cmp_, bio, dt=0.02, t_stop=9.0, stim=6.0, energy=0.99999):
    """Simulate one spike; return (US (nt, r), Vt (r, ncomp)) with im ~= US @ Vt.
    The potential at any sites is then US @ (Vt @ K): r is a few tens against
    thousands of compartments, which is what makes a whole-probe grid affordable."""
    im = mc.simulate(mc.Cell(cmp_, bio), dt=dt, t_stop=t_stop, stim_amp=stim, record_v=False)["im"]
    im = np.asarray(im, float)
    U, S, Vt = np.linalg.svd(im, full_matrices=False)
    e = np.cumsum(S ** 2)
    if e[-1] <= 0:
        raise ValueError("the cell carried no current (did it spike?)")
    r = int(np.searchsorted(e / e[-1], energy) + 1)
    return U[:, :r] * S[:r], Vt[:r]


def position_grid(geom, dx=10.0, x_span=None, dd=10.0, d_span=100.0, zs=tuple(range(10, 101, 10)),
                  rots=(0, 90, 180, 270)):
    """Cell positions around the probe's centre: (x, depth, z, rot) rows.
    x covers one shank pitch around the middle shank (or +-100 um on a single shank),
    depth d_span around the middle of the recorded span."""
    sx = geom.shank_x()
    mid = sx[len(sx) // 2]
    if x_span is None:
        x_span = float(np.median(np.diff(sx))) if len(sx) > 1 else 200.0
    xs = mid + np.arange(-x_span / 2, x_span / 2 + 1e-9, dx)
    dmid = 0.5 * (geom.xy[:, 1].min() + geom.xy[:, 1].max())
    ds = dmid + np.arange(-d_span / 2, d_span / 2 + 1e-9, dd)
    g = np.array([(x, d, z, r) for r in rots for z in zs for d in ds for x in xs], float)
    return g


def build(geom, cells, grid, r_max=350.0, sigma=None, progress=None):
    """Profiles of every (cell, position).  cells: list of (name, cmp_, US, Vt).
    Returns dict(amp (N,), prof (N, nsite) normalised, ptp (N, nsite) uV, grid (N, 4), name (N,))."""
    sites = geom.xy
    kw = {} if sigma is None else dict(sigma=sigma)
    amps, profs, ptps, G, names = [], [], [], [], []
    for ci, (name, cmp_, US, Vt) in enumerate(cells):
        rot_cache = {}
        for x, d, z, rot in grid:
            c = rot_cache.get(rot)
            if c is None:
                c = rot_cache[rot] = mg.rotate_z(cmp_, rot) if rot else cmp_
            rel = np.column_stack([sites[:, 0] - x, sites[:, 1] - d, np.full(len(sites), float(z))])
            near = np.linalg.norm(rel, axis=1) <= r_max
            p = np.zeros(len(sites))
            if near.any():
                K = me.transfer_matrix(c, rel[near], **kw)            # (ncomp, nnear)
                V = US @ (Vt @ K)                                     # (nt, nnear)
                p[near] = np.ptp(V, axis=0)
            a = p.max()
            if a <= 0:
                continue
            amps.append(a); ptps.append(p.astype(np.float32)); profs.append((p / a).astype(np.float32))
            G.append((x, d, z, rot)); names.append(name)
        if progress:
            progress(ci + 1, len(cells), name)
    return dict(amp=np.asarray(amps), prof=np.asarray(profs), ptp=np.asarray(ptps),
                grid=np.asarray(G, float), name=np.asarray(names))


def identify(table, geom, noise_uv=10.0, n_spikes=2000, dprime=3.0, detect_uv=50.0, n_test=300,
             seed=0, chunk=64, model_err=0.0):
    """Per test entry: is the morphology / rotation resolved, and how far do the
    indistinguishable positions spread?  Entries below detect_uv (largest site) are
    neither tests nor candidates -- the cell would never be detected."""
    keep = table["amp"] >= detect_uv
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        raise ValueError(f"no entry reaches {detect_uv:g} uV on any site: lower --detect, or the cells do "
                         "not spike strongly enough")
    P = table["prof"][idx].astype(np.float64)
    G = table["grid"][idx]; nm = table["name"][idx]; amp = table["amp"][idx]; ptp = table["ptp"][idx]
    rng = np.random.default_rng(seed)
    tests = rng.choice(len(idx), size=min(int(n_test), len(idx)), replace=False)
    sig_avg = float(noise_uv) / np.sqrt(float(n_spikes))
    out = []
    PP = (P ** 2).sum(1)
    for k in range(0, len(tests), chunk):
        T = tests[k:k + chunk]
        d2 = PP[T][:, None] + PP[None, :] - 2.0 * (P[T] @ P.T)
        d2 = np.maximum(d2, 0.0)
        for row, i in zip(d2, T):
            tol = float(np.hypot(dprime * sig_avg / amp[i], model_err))
            C = np.flatnonzero(row < tol * tol)
            seen = ptp[i] >= dprime * sig_avg
            same = C[nm[C] == nm[i]]
            out.append(dict(
                name=str(nm[i]), x=G[i, 0], depth=G[i, 1], z=G[i, 2], rot=G[i, 3], amp=float(amp[i]),
                n_cand=int(C.size), morph_ok=bool((nm[C] == nm[i]).all()),
                rot_ok=bool((G[same, 3] == G[i, 3]).all()),
                dx=float(np.abs(G[C, 0] - G[i, 0]).max()), dd=float(np.abs(G[C, 1] - G[i, 1]).max()),
                dz=float(np.abs(G[C, 2] - G[i, 2]).max()),
                shanks=int(len(np.unique(geom.shank[seen]))) if seen.any() else 0))
    g = table["grid"]
    steps = [float(np.min(np.diff(np.unique(g[:, k])))) if len(np.unique(g[:, k])) > 1 else float("nan")
             for k in range(3)]
    return out, dict(n_entries=int(keep.sum()), n_all=int(len(keep)), sigma_avg=sig_avg,
                     model_err=float(model_err), steps=steps)


def summarise(rows):
    """Fractions resolved and spreads, overall and by shanks seeing the cell (1 / 2+)."""
    def part(rr):
        if not rr:
            return None
        f = lambda k: float(np.mean([r[k] for r in rr]))                         # noqa: E731
        q = lambda k, p: float(np.percentile([r[k] for r in rr], p))             # noqa: E731
        return dict(n=len(rr), morph_ok=f("morph_ok"), rot_ok=f("rot_ok"),
                    dx50=q("dx", 50), dx90=q("dx", 90), dd50=q("dd", 50), dd90=q("dd", 90),
                    dz50=q("dz", 50), dz90=q("dz", 90), cand50=q("n_cand", 50))
    return dict(all=part(rows), one_shank=part([r for r in rows if r["shanks"] <= 1]),
                multi_shank=part([r for r in rows if r["shanks"] >= 2]))


def _off(v, step):
    return f"<{step:g}" if v < step else f"{v:.0f}"


def format_summary(geom, meta, s):
    sx, sd, sz = meta["steps"]
    L = [geom.describe(),
         f"  entries detectable: {meta['n_entries']:,} of {meta['n_all']:,}; noise of the average "
         f"{meta['sigma_avg']:.2f} uV; model error {meta['model_err']:g}; grid steps x {sx:g}, depth {sd:g}, "
         f"z {sz:g} um"]
    hdr = (f"  {'cells':12s} {'n':>5s} {'morph ok':>9s} {'rot ok':>7s} {'x 50/90':>11s} {'depth 50/90':>12s} "
           f"{'z 50/90':>11s} {'cands':>6s}")
    L.append(hdr)
    for k, lab in (("all", "all"), ("one_shank", "1 shank"), ("multi_shank", "2+ shanks")):
        p = s[k]
        if p is None:
            L.append(f"  {lab:12s} {0:>5d}")
            continue
        L.append(f"  {lab:12s} {p['n']:>5d} {p['morph_ok']:>9.2f} {p['rot_ok']:>7.2f} "
                 f"{_off(p['dx50'], sx):>5s}/{_off(p['dx90'], sx):<5s} {_off(p['dd50'], sd):>6s}/{_off(p['dd90'], sd):<5s} "
                 f"{_off(p['dz50'], sz):>5s}/{_off(p['dz90'], sz):<5s} {p['cand50']:>6.0f}")
    L.append("  (morph/rot ok: share of cells whose every indistinguishable entry has the true morphology / "
             "rotation; x, depth, z: largest offset among indistinguishable entries, um, median/90th pct)")
    return "\n".join(L)
