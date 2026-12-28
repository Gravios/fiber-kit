# ════════════════════════════════════════════════════════════════════════════
#  morpho_audit.py — is a localization run trustworthy, and if not, why not?
#
#  `fiber-morpho localize` ends in one number per cluster (RMSE) and one line on
#  the terminal.  When that number is bad there was nothing to look at: not the
#  geometry the table was built on, not the cells that went into it, not how
#  close the second-best answer was.  Everything here exists to answer the
#  questions a bad run raises, in the order they should be asked.
#
#    1. GEOMETRY.  The forward model puts the apical axis along +y and the soma
#       `depth` beyond the group's FIRST site.  A .probe whose y is the height
#       above the shank tip, top site first, therefore runs away from the cell:
#       every site lies on the basal side and no depth >= 0 puts the soma
#       between two sites.  The fits then pile up at depth 0.  Measured on
#       sirotaA-jg-000005-20120316 group 7 (800 Hz, 30 curated units, 71
#       pyramidal reconstructions): median RMSE 0.070 with 11 fits on the depth
#       edge as the file stands, 0.048 with 1 on the edge once the shank is
#       mirrored (FIBER_PROBE_FLIP_Y / --flip-y).
#    2. THE CELLS.  A reconstruction can pass the fetch gate and still not be a
#       cell the cable model can run: a traced-without-diameters file carries
#       one placeholder radius on every dendrite.  With 0.25 um dendrites and a
#       5.6 um soma the model cell has 3,150 um^2 of membrane and 2.3 GOhm of
#       input resistance, and the 8 nA trigger pulse drives it to +190 mV --
#       beyond the sodium reversal, which no action potential can do.  What the
#       table then holds is the footprint of the pulse.
#    3. THE STIMULUS.  The trigger is a 1 ms somatic current pulse whose current
#       is booked as a membrane sink at the soma (that is what keeps the total
#       membrane current at zero).  A spike that rises while the pulse is still
#       on is superimposed on that sink.  `post_pulse_share` says how much of
#       the extracellular peak-to-peak is left when the pulse window is cut.
#    4. THE TABLE.  A cached table is specific to one site geometry, one grid
#       and one set of cells, and the file used to record none of them.
#    5. THE FIT.  Per cluster: is the answer on the edge of the grid, how much
#       worse is the best OTHER morphology, and does a four-parameter point
#       source describe the same eight numbers better.
#
#  Nothing here changes a fit.  The sidecar `fiber-morpho localize` writes is
#  the same with or without an audit.
# ════════════════════════════════════════════════════════════════════════════
import hashlib

import numpy as np

# Bounds for "this is a neuron the model can run", not for "this is a typical
# CA1 cell".  They are wide on purpose: a flag must mean the simulation left
# what any hippocampal neuron does, so that a flagged cell is a broken input
# and not a matter of opinion.  The pyramidal and interneuron entries differ
# where the two classes differ by construction (spike width, membrane area).
# Sites spread by twice this across the shank count as staggered.
STAGGER_UM = 5.0

BOUNDS = dict(
    soma_diam_um=(8.0, 40.0),          # CA1 somata are roughly 10-25 um across
    dend_diam_um=(0.3, None),          # below this a "diameter" is a tracing placeholder
    area_um2=(8000.0, None),           # a reduced/ball-and-stick cell is exempt (see flags)
    amp_mV=(70.0, 135.0),              # somatic spike from rest
    half_width_ms=(0.15, 2.0),
    overshoot_mV=5.0,                  # allowed above E_Na before the peak is not a spike
    post_pulse_share=0.5,              # less than half of the field outlives the pulse
)


# ── geometry ────────────────────────────────────────────────────────────────
def geometry_report(site_xy, depths, xs=None):
    """What the position grid can reach on this site geometry.

    The table places the soma at (0, depth) in the frame where the group's first
    site is the origin and the apical axis is +y, so a site k sits at
    y_k - y_0 - depth relative to the soma.  Returned:

      y_rel        site y relative to the first site (um)
      direction    +1 if y grows with the channel order, -1 if it falls, 0 if flat
      soma_inside  True if some depth of the grid puts the soma between the
                   outermost sites along y
      apical_side  share of the sites that lie on the apical (+y) side of the
                   soma at the middle depth of the grid
      stagger      half the spread of the sites across the shank (um)
      x_centre     the shank's center across the shank, measured from the first site (um)
      warnings     list of strings, empty when there is nothing to say

    xs: the grid's offsets across the shank, if the caller has them.  With sites
    staggered across the shank and a grid that holds one offset alone, a cell
    anywhere else across the shank cannot be represented, and that is said.  (Without xs nothing is
    said about it: the function is then only asked about depth.)
    """
    xy = np.asarray(site_xy, float)
    y = xy[:, 1] - xy[0, 1]
    d = np.asarray(depths, float)
    span = (float(y.min()), float(y.max()))
    direction = int(np.sign(y[-1] - y[0])) if len(y) > 1 else 0
    # the default grid always contains the first site (y = 0), so "between two
    # sites" has to mean strictly inside the span, not on its end
    strictly = bool(((d > span[0]) & (d < span[1])).any())
    mid = float(np.median(d)) if len(d) else 0.0
    apical = float(np.mean(y - mid > 0)) if len(y) else 0.0
    warn = []
    if not strictly:
        warn.append(
            "no depth of the grid puts the soma between two sites: the sites span "
            f"y = {span[0]:.0f}..{span[1]:.0f} um from the first one and the depths "
            f"{d.min():.0f}..{d.max():.0f} um.  With a .probe whose y is the height above "
            "the tip (top site first) the shank runs to -y; mirror it (--flip-y or "
            "FIBER_PROBE_FLIP_Y) or give a negative --depth-min")
    if direction < 0 and strictly:
        warn.append("site y falls with the channel order; the model's apical axis (+y) "
                    "points to the FIRST site's side of the shank")
    stagger = 0.5 * float(xy[:, 0].max() - xy[:, 0].min()) if len(xy) else 0.0
    # x, like depth, is measured from the first site
    centre = 0.5 * float(xy[:, 0].max() + xy[:, 0].min()) - float(xy[0, 0]) if len(xy) else 0.0
    if xs is not None:
        xv = np.atleast_1d(np.asarray(xs, float))
        if stagger >= STAGGER_UM and float(xv.max() - xv.min()) < 1e-9:
            warn.append(
                f"the sites are staggered +-{stagger:.0f} um across the shank and the grid keeps "
                "every cell in the column of the FIRST site: a cell elsewhere across the shank "
                "gives a profile that alternates between neighboring sites, which no entry can "
                f"reproduce.  Give the grid an offset across the shank (the shank's center is at "
                f"x = {centre:+.0f} um; e.g. --x-min {centre - 40:.0f} --x-max {centre + 40:.0f})")
    return dict(y_rel=y, direction=direction, span=span, soma_inside=strictly,
                apical_side=apical, stagger=stagger, x_centre=centre, warnings=warn)


def geometry_signature(site_xy):
    """A short hash of the site geometry as the table sees it (first site at 0)."""
    xy = np.asarray(site_xy, float)
    xy = np.round(xy - xy[0], 2) + 0.0          # + 0.0 turns -0.0 into 0.0
    return hashlib.sha1(xy.astype("<f8").tobytes()).hexdigest()[:12]


def _span(v):
    v = np.atleast_1d(np.asarray(v, float))
    return "%g:%g:%d" % (v.min(), v.max(), len(v))


def grid_differences(meta, rotations, depths, laterals, xs):
    """Where a cached table's recorded grid differs from the one asked for.

    A list of strings, empty if they agree or the table records no grid.  A
    cached table is used as it is; this only says that the options had no effect.
    """
    want = dict(rotations=",".join("%g" % r for r in rotations), depth=_span(depths),
                lateral=_span(laterals), x=_span(xs))
    out = []
    for k, w in want.items():
        have = (meta or {}).get(k)
        if have is None and k == "x" and (meta or {}).get("geometry"):
            have = "0:0:1"                    # a recorded table from before the x dimension
        if have is not None and have != w:
            out.append(f"{k}: table {have}, asked {w}")
    return out


def table_meta(site_xy, rotations, depths, laterals, kinds, sim=None, version="", xs=(0.0,)):
    """What a cached table must be able to say about itself."""
    d = np.asarray(depths, float); la = np.asarray(laterals, float)
    kn = sorted(set((kinds or {}).values()))
    return dict(geometry=geometry_signature(site_xy),
                n_sites=str(len(np.asarray(site_xy))),
                rotations=",".join("%g" % r for r in rotations),
                depth="%g:%g:%d" % (d.min(), d.max(), len(d)),
                lateral="%g:%g:%d" % (la.min(), la.max(), len(la)), x=_span(xs),
                kinds=",".join(kn), sim=str(sim or ""), built_with=str(version))


def check_table(meta, site_xy):
    """Compare a cached table's record with the geometry in use.

    Returns (verdict, message): "ok", "unknown" (a table from before the record
    existed -- nothing to compare) or "mismatch".
    """
    sig = (meta or {}).get("geometry")
    if not sig:
        return "unknown", ("the cached table records no site geometry (built before "
                           "0.115.0); it cannot be checked against this probe")
    now = geometry_signature(site_xy)
    if sig != now:
        return "mismatch", (f"the cached table was built on another site geometry "
                            f"({sig}, this run {now}): another probe, another channel "
                            "list, or a different --flip-y")
    return "ok", f"cached table matches the site geometry ({now})"


# ── the cells ───────────────────────────────────────────────────────────────
def swc_diameters(path):
    """Diameters (um) straight from an SWC file: (soma, dendrites, axon).

    Read from the file, not from the compartments, because compartmentalization
    averages along a section and would hide a file that carries one value.
    """
    soma, dend, axon = [], [], []
    with open(path) as fh:
        for line in fh:
            s = line.split()
            if not s or s[0].startswith("#") or len(s) < 7:
                continue
            try:
                t = int(float(s[1])); r = float(s[5])
            except ValueError:
                continue
            (soma if t == 1 else axon if t == 2 else dend if t in (3, 4) else []).append(2.0 * r)
    return np.asarray(soma, float), np.asarray(dend, float), np.asarray(axon, float)


def morphology_metrics(path):
    """Size of a reconstruction as the cable model will see it."""
    soma, dend, axon = swc_diameters(path)
    return dict(
        soma_diam_um=float(soma.max()) if len(soma) else float("nan"),
        dend_diam_um=float(np.median(dend)) if len(dend) else float("nan"),
        dend_diam_distinct=int(len(np.unique(np.round(dend, 3)))) if len(dend) else 0,
        n_dend_points=int(len(dend)), n_axon_points=int(len(axon)))


def spike_metrics(t, v_soma, im, K_ref, stim_start, stim_dur, ena):
    """What the simulated spike is, from the soma trace and one reference site.

    K_ref is the transfer vector (ncomp,) to a site beside the soma.  The pulse
    window is [stim_start, stim_start + stim_dur + 0.1) ms: the 0.1 ms covers
    the capacitive transient of switching the pulse off.
    """
    t = np.asarray(t, float); v = np.asarray(v_soma, float)
    pre = t < stim_start - 0.1
    rest = float(v[pre].mean()) if pre.any() else float(v[0])
    k = int(v.argmax()); peak = float(v[k])
    half = rest + 0.5 * (peak - rest)
    above = np.flatnonzero(v >= half)
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.0
    hw = float((above[-1] - above[0]) * dt) if len(above) else 0.0
    e = np.asarray(im, float) @ np.asarray(K_ref, float)
    post = t >= stim_start + stim_dur + 0.1
    tot = float(np.ptp(e)); after = float(np.ptp(e[post])) if post.any() else 0.0
    tr = int(e.argmin())
    return dict(v_rest_mV=rest, v_peak_mV=peak, amp_mV=peak - rest, half_width_ms=hw,
                t_peak_ms=float(t[k]),
                peak_in_pulse=bool(stim_start <= t[k] < stim_start + stim_dur),
                overshoot_mV=peak - float(ena),
                eap_p2p_uV=tot, eap_t2p_ms=float(e[tr:].argmax() * dt),
                post_pulse_share=(after / tot) if tot > 0 else 0.0)


def flags(m, reduced=False):
    """Names of the bounds a cell's metrics leave.  Empty list: nothing to say.

    reduced: a cable template without 3-D points (Bezaire's interneuron set) has
    no tracing to judge, so the size flags do not apply to it.
    """
    out = []
    g = m.get
    if not reduced:
        if g("n_dend_points", 0) and (g("dend_diam_distinct", 9) <= 2
                                      or g("dend_diam_um", 9.0) <= BOUNDS["dend_diam_um"][0]):
            out.append("diam-placeholder")
        sd = g("soma_diam_um")
        if sd is not None and np.isfinite(sd) and sd < BOUNDS["soma_diam_um"][0]:
            out.append("soma-small")
        a = g("area_um2")
        if a is not None and np.isfinite(a) and a < BOUNDS["area_um2"][0]:
            out.append("area-small")
        if g("n_axon_points", 1) == 0:
            out.append("no-axon")
    if "v_peak_mV" in m:
        if m["v_peak_mV"] < 0.0:
            out.append("no-spike")
        else:
            if m["overshoot_mV"] > BOUNDS["overshoot_mV"]:
                out.append("above-ENa")
            lo, hi = BOUNDS["amp_mV"]
            if not (lo <= m["amp_mV"] <= hi):
                out.append("amplitude")
            lo, hi = BOUNDS["half_width_ms"]
            if not (lo <= m["half_width_ms"] <= hi):
                out.append("width")
        if m.get("post_pulse_share", 1.0) < BOUNDS["post_pulse_share"]:
            out.append("pulse-dominated")
    return out


def audit_cell(path, kind, d_lambda=0.5, max_comp=550, dt=0.02, t_stop=9.0,
               stim_amp=8.0, stim_start=2.0, stim_dur=1.0, ref_um=30.0, sigma=None):
    """Simulate ONE morphology as the table build does and describe the result.

    Costs one simulation with the voltage recorded, i.e. about what the cell
    costs in the table build without the position sweep.
    """
    try:
        from . import morpho_geom as mg, morpho_cable as mc, morpho_eap as me
        from . import morpho_chan_ca1 as mca
    except ImportError:
        import morpho_geom as mg, morpho_cable as mc, morpho_eap as me
        import morpho_chan_ca1 as mca
    c = mg.orient(mg.compartmentalize(mg.load(path), d_lambda=d_lambda, max_comp=max_comp))
    bio = mca.biophys(kind)
    r = mc.simulate(mc.Cell(c, bio), dt=dt, t_stop=t_stop, stim_amp=stim_amp,
                    stim_start=stim_start, stim_dur=stim_dur, record_v=True)
    kw = {} if sigma is None else dict(sigma=sigma)
    K = me.transfer_matrix(c, np.array([[0.0, 0.0, float(ref_um)]]), **kw)[:, 0]
    m = morphology_metrics(path) if str(path).lower().endswith(".swc") else {}
    m.update(n_comp=int(len(c.area)), area_um2=float(np.sum(c.area)),
             axon_um=float(np.sum(c.L[c.type == mg.AXON])))
    m.update(spike_metrics(r["t"], r["v"][:, 0], r["im"], K, stim_start, stim_dur, bio.ena))
    m["kind"] = kind
    m["flags"] = flags(m, reduced=not str(path).lower().endswith(".swc"))
    return m


CELL_COLS = ["morphology", "kind", "flags", "n_comp", "area_um2", "soma_diam_um",
             "dend_diam_um", "dend_diam_distinct", "axon_um", "v_rest_mV", "v_peak_mV",
             "amp_mV", "half_width_ms", "t_peak_ms", "peak_in_pulse", "overshoot_mV",
             "eap_p2p_uV", "eap_t2p_ms", "post_pulse_share"]


def _label(path):
    return str(path).split("/")[-1].replace(".CNG.swc", "").replace(".swc", "")


def _fmt(v):
    if isinstance(v, (list, tuple)):
        return ",".join(v) if v else "-"
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (float, np.floating)):
        return "%.4g" % v
    return str(v)


def write_cells(path, rows):
    with open(path, "w") as fh:
        fh.write("# cells of a fiber-morpho localize table, simulated as the table build does\n")
        fh.write("# flags: diam-placeholder soma-small area-small no-axon no-spike above-ENa "
                 "amplitude width pulse-dominated ('-' = none)\n")
        fh.write("\t".join(CELL_COLS) + "\n")
        for r in rows:
            fh.write("\t".join(_fmt(r.get(c, "")) for c in CELL_COLS) + "\n")


def audit_cells(paths, kinds, default_kind="pvbasket", progress=None, **kw):
    """audit_cell over a morphology list; a cell that fails to load is reported, not fatal."""
    rows = []
    for k, q in enumerate(paths):
        kind = (kinds or {}).get(q, default_kind)
        try:
            m = audit_cell(q, kind, **kw)
        except Exception as exc:                       # noqa: BLE001 - reported per cell
            m = dict(kind=kind, flags=["failed: " + str(exc)[:60]])
        m["morphology"] = _label(q)
        rows.append(m)
        if progress:
            progress(k + 1, len(paths), m["morphology"], m["flags"])
    return rows


def summarize_cells(rows):
    """Counts per flag, and the lines worth printing."""
    cnt = {}
    for r in rows:
        for f in r.get("flags", []):
            cnt[f.split(":")[0]] = cnt.get(f.split(":")[0], 0) + 1
    clean = sum(1 for r in rows if not r.get("flags"))
    lines = [f"{len(rows)} cells audited, {clean} without a flag"]
    for f, n in sorted(cnt.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {f}: {n}")
    hard = [f for f in ("diam-placeholder", "above-ENa", "no-spike", "failed") if cnt.get(f)]
    if hard:
        lines.append("  [warn] " + ", ".join(hard) + ": these cells do not produce a "
                     "physiological action potential; their rows of the table are the "
                     "footprint of the trigger pulse or of nothing")
    return cnt, lines


# ── the fit ─────────────────────────────────────────────────────────────────
def fit_detail(table, prof, tol=1e-9, index=None):
    """The best entry, where it sits on the grid, and the best OTHER morphology.

    Returns the dict PositionTable.fit returns, extended by:
      depth_edge / lateral_edge / x_edge
                                  -1 at the low end of the grid, +1 at the high end, 0 inside
                                  (x_edge is 0 for a table that holds one offset alone)
      x                           offset across the shank from the first site (0 for a table without it)
      runner_up, runner_up_rmse   the best entry among the other morphologies
      margin                      runner_up_rmse - rmse (0 when the table has one morphology)
      model                       the table's profile at the best entry

    index: the entry a fit CHOSE, when that is not the nearest in shape (a fit with
    the amplitude); everything is then reported for that entry, and the runner-up is
    still the nearest shape among the other morphologies.
    """
    return fit_details(table, [prof], None if index is None else [index], tol)[0]


def fit_details(table, profs, index=None, tol=1e-9, jobs=0):
    """fit_detail for many profiles at once."""
    Q = np.atleast_2d(np.asarray(profs, float))
    if not len(profs):
        return []
    if index is None:
        index = [r[0] for r in table.nearest(Q, jobs=jobs)]
    g, name = table.grid, [str(v) for v in table.labels]

    def edge(v, col):
        lo, hi = table.span[col]
        if hi - lo <= tol:
            return 0
        return -1 if abs(v - lo) <= tol else (1 if abs(v - hi) <= tol else 0)
    out = []
    for j, (j2, e2, e) in zip(index, table.nearest(Q, index=index, jobs=jobs)):
        rot, dy, lat = g[j][:3]
        xo = float(g[j][3]) if g.shape[1] > 3 else 0.0
        ru, ru_e = (name[table.codes[j2]], float(e2)) if j2 >= 0 else ("", float(e))
        out.append(dict(morphology=name[table.codes[j]], rot=float(rot), depth=float(dy), lateral=float(lat),
                        x=xo, x_edge=edge(xo, 3) if g.shape[1] > 3 else 0,
                        rmse=float(e), index=int(j), depth_edge=edge(dy, 1), lateral_edge=edge(lat, 2),
                        runner_up=ru, runner_up_rmse=ru_e, margin=ru_e - float(e),
                        model=np.asarray(table.profiles[j], float)))
    return out


def point_source_rmse(prof, site_xy):
    """RMSE of a point source (monopole + dipole, fiber_localize's own fit) on the same
    normalized profile: the yardstick a morphology has to beat.  NaN if the fit fails."""
    try:
        from . import fiber_localize as floc
    except ImportError:
        import fiber_localize as floc
    a = np.asarray(prof, float)
    try:
        s = floc._fit(a, np.asarray(site_xy, float), dipole=True)
        pred, _ = floc._model(s[0], np.asarray(site_xy, float), True)
        return float(np.sqrt(np.mean((a - pred) ** 2)))
    except Exception:                                   # noqa: BLE001 - a yardstick, not a result
        return float("nan")


def _point_source(a):
    return point_source_rmse(*a)


def point_source_rmses(profs, site_xy, jobs=0):
    """point_source_rmse for many profiles, a process per CPU: each is a least-squares fit in Python."""
    try:
        from .cores import worker_init, workers
    except ImportError:
        from cores import worker_init, workers
    todo = [(p, site_xy) for p in profs]
    n = min(workers(jobs), len(todo) // 8)                 # a process has to be worth its start
    if n < 2:
        return [_point_source(t) for t in todo]
    import multiprocessing as mp
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    with ctx.Pool(n, initializer=worker_init) as pool:
        return pool.map(_point_source, todo, chunksize=max(1, len(todo) // (8 * n)))


REPORT_COLS = ["cluster", "atom", "n", "rmse", "amp_ratio", "depth_edge", "lateral_edge", "x_edge", "runner_up",
               "runner_up_rmse", "margin", "point_rmse", "profile", "model"]


def write_report(path, rows, header=()):
    with open(path, "w") as fh:
        fh.write("# audit of a fiber-morpho localize run; one row per row of the sidecar\n")
        for h in header:
            fh.write("# " + h + "\n")
        fh.write("# depth_edge / lateral_edge / x_edge: -1 low end of the grid, +1 high end, "
                 "0 inside\n")
        fh.write("# margin: rmse of the best OTHER morphology minus rmse; point_rmse: "
                 "monopole + dipole on the same profile\n")
        fh.write("\t".join(REPORT_COLS) + "\n")
        for r in rows:
            v = dict(r)
            for k in ("profile", "model"):
                v[k] = ",".join("%.3f" % x for x in np.asarray(r[k], float))
            fh.write("\t".join(_fmt(v[c]) for c in REPORT_COLS) + "\n")


def summarize_fits(rows, max_rmse=0.06):
    """The lines a run should end with, from the cluster-level audit rows."""
    c = [r for r in rows if r["atom"] < 0]
    if not c:
        return []
    rm = np.array([r["rmse"] for r in c]); pr = np.array([r["point_rmse"] for r in c])
    de = sum(1 for r in c if r["depth_edge"]); le = sum(1 for r in c if r["lateral_edge"])
    xe = sum(1 for r in c if r.get("x_edge", 0))
    lines = [f"audit: {len(c)} clusters; {int(np.sum(rm > max_rmse))} above --max-rmse "
             f"{max_rmse:g}; on the grid edge: depth {de}, lateral {le}, x {xe}"]
    if np.isfinite(pr).any():
        lines.append(f"  point source on the same profiles: median RMSE {np.nanmedian(pr):.4f} "
                     f"(morphology table {np.median(rm):.4f}); the table is better in "
                     f"{int(np.nansum(rm < pr))} of {int(np.isfinite(pr).sum())}")
    mg_ = np.array([r["margin"] for r in c])
    lines.append(f"  margin to the best other morphology: median {np.median(mg_):.4f}; "
                 f"under 0.005 in {int(np.sum(mg_ < 0.005))} (the morphology is not identified)")
    if de > 0.2 * len(c):
        lines.append("  [warn] more than a fifth of the fits sit on the depth edge: the grid "
                     "does not contain the cells (see the geometry lines above)")
    if le > 0.2 * len(c):
        lines.append("  [warn] more than a fifth of the fits sit on the lateral edge: widen "
                     "--lat-min / --lat-max")
    if xe > 0.2 * len(c):
        lines.append("  [warn] more than a fifth of the fits sit on the x edge: widen "
                     "--x-min / --x-max")
    return lines
