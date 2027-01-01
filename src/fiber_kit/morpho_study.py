#!/usr/bin/env python3
# ════════════════════════════════════════════════════════════════════════════
#  morpho_study.py — the experiments this modeling stack exists to run.
#
#  Four sub-commands:
#
#    variance  cells x biophysics x rotation x position -> footprints, and a
#              variance decomposition saying how much of the observed waveform
#              spread each factor actually accounts for.  The point is NOT the
#              headline "morphologies differ" (they obviously do) but the
#              RATIO: if position outweighs morphology, then a sorter's job is
#              geometry, not cell typing, and a template library indexed by
#              morphology class would be a category error.
#
#    bap       back-propagation amplitude/latency vs path distance, swept over
#              the dendritic A-current, which is the experimentally observed
#              axis along which real CA1 cells differ most.
#
#    input     the laminar afferent map (morpho_input) for a given morphology.
#
#    state     the analysis that ties the two halves together: drive the cell
#              through one pathway at a time and measure how much the recorded
#              footprint moves, in the same cosine units the linker's veto uses,
#              against a drift displacement of known size for calibration.
#
#  Every sub-command writes an .npz next to its report so a claim can be
#  re-checked without re-running the simulation.
# ════════════════════════════════════════════════════════════════════════════
import argparse, os, sys, time
import numpy as np

try:
    from . import morpho_geom as mg, morpho_cable as mc, morpho_eap as me
    from . import morpho_input as mi, morpho_archetype as ma
    from . import morpho_envelope as mv
    from . import morpho_chan_ca1 as mca
    from . import morpho_validate as mvd
    from . import morpho_features as mf
    from . import cores, morpho_localize as mlz
    from . import neuro_io as nio
    from . import morpho_fetch as mfe
    from . import morpho_probes as mpr, morpho_identify as mid
    from . import morpho_audit as mau
    from . import morpho_pack as mpk
    from . import session_yaml as sy
    from . import morpho_package as mpkg
    from . import morpho_places as mpl
    from . import morpho_clu as mcl
    from . import config as cfgmod
    from . import npz_safe, fiber_chunks as fch
except ImportError:
    import morpho_geom as mg, morpho_cable as mc, morpho_eap as me
    import morpho_input as mi, morpho_archetype as ma
    import morpho_envelope as mv
    import morpho_chan_ca1 as mca
    import morpho_validate as mvd
    import morpho_features as mf
    import cores
    import morpho_localize as mlz
    import neuro_io as nio
    import morpho_fetch as mfe
    import morpho_probes as mpr, morpho_identify as mid
    import morpho_audit as mau
    import morpho_pack as mpk
    import session_yaml as sy
    import morpho_package as mpkg
    import morpho_places as mpl
    import morpho_clu as mcl
    import config as cfgmod
    import npz_safe, fiber_chunks as fch
try:
    from .usage import UsageError
except ImportError:                                   # run as a script
    from usage import UsageError


# ── shared plumbing ─────────────────────────────────────────────────────────
def _load_cell(spec, d_lambda=0.1, max_comp=2500):
    """spec is a morphology file path, or 'archetype:<kind>[:k=v,...]'."""
    if spec.startswith("archetype:"):
        parts = spec.split(":")
        kind = parts[1]
        kw = {}
        if len(parts) > 2 and parts[2]:
            for item in parts[2].split(","):
                k, v = item.split("=")
                kw[k] = float(v)
        c = ma.build(kind, d_lambda=d_lambda, **kw)
        c.name = kind
        return c
    c = mg.compartmentalize(mg.load(spec), d_lambda=d_lambda, max_comp=max_comp)
    c = mg.orient(c)
    c.name = os.path.splitext(os.path.basename(spec))[0]
    return c


def _sites(args):
    if getattr(args, "probe", None):
        ch = [int(v) for v in args.channels.split(",")] if args.channels else None
        if ch is None:
            raise UsageError("fiber-morpho: --probe requires --channels (site ids are never inferred "
                             "from index arithmetic; that is what the probe file is for)")
        try:
            xy = me.group_geometry(args.probe.split(",")[0], ch)
        except Exception:
            xy = me.load_probe(args.probe.split(","), ch)
        # Re-reference to the group's own site 0.  A .probe file gives absolute
        # coordinates on the array -- group 5 of a Buzsaki64L sits at x ~ 1000 um
        # -- and the cell is simulated at the origin, so using them unshifted puts
        # the electrode a millimetre away and every spike falls below detection.
        # Within-group geometry is the only part that matters for one group.
        return np.asarray(xy, float) - np.asarray(xy, float)[0]
    return me.staggered_octrode(n=args.nchan)


def _post(args, W):
    """Push simulated footprints into the recorded feature space, if asked.

    A cosine threshold calibrated on raw footprints is NOT the threshold that
    applies to stderiv features: the transform is linear but not orthogonal, so
    it does not preserve angles.  Any comparison against a session whose .spk and
    .fet are stderiv has to happen after this.
    """
    spec = getattr(args, "sdiff_pairs", None)
    if not spec:
        return W
    sets = me.parse_sdiff_sets(spec)
    return me.stderiv(np.asarray(W, float), sets, drop_last=bool(getattr(args, "drop_last", False)))


def _spike(cell_cmp, bio, dt, t_stop, amp):
    cell = mc.Cell(cell_cmp, bio)
    return cell, mc.simulate(cell, dt=dt, t_stop=t_stop, stim_amp=amp)


def _footprint(im, cmp_, xy, soma_y, lateral, dt, args, rot=0.0):
    """Place the probe, cut a .spk-convention window.  Returns (wave, metrics)
    or (None, None) if the spike did not fit in the window."""
    c = mg.rotate_z(cmp_, rot) if rot else cmp_
    s = me.sites_3d(xy - np.array([0.0, soma_y]), z=lateral)
    out = me.waveform(im, c, s, dt, sr=args.sr, nsamp=args.nsamp, peak=args.peak,
                      sigma=args.sigma)
    if out["wave"] is None:
        return None, None
    w = _post(args, out["wave"])
    return w, me.metrics(w, xy[:w.shape[1]], sr=args.sr)


def _ss(vectors, labels):
    """Between-group sum of squares for one factor, on stacked unit vectors."""
    v = np.asarray(vectors, float)
    gm = v.mean(0)
    ss = 0.0
    for lab in np.unique(labels):
        m = labels == lab
        ss += m.sum() * float(((v[m].mean(0) - gm) ** 2).sum())
    return ss


def _report_variance(waves, factors, out, names):
    """Variance decomposition on unit-normalized footprints.

    A balanced factorial design is sampled, so each factor's between-level sum
    of squares is directly comparable and they sum to no more than the total.
    Reported as percent of total SS; the remainder is interaction plus anything
    the design does not cross.
    """
    V = np.stack([me.normalize(w).ravel() for w in waves])
    tot = float(((V - V.mean(0)) ** 2).sum())
    lines = []
    for k in names:
        lines.append((k, 100.0 * _ss(V, np.asarray(factors[k])) / max(tot, 1e-30)))
    return V, tot, lines


# ── variance ────────────────────────────────────────────────────────────────
def cmd_variance(args):
    xy = _sites(args)
    depths = [float(v) for v in args.depths.split(",")]
    laterals = [float(v) for v in args.laterals.split(",")]
    rots = [float(v) for v in args.rotations.split(",")]
    kas = [float(v) for v in args.ka_scales.split(",")]
    cells = args.cells.split(",")

    waves, rows = [], []
    fac = dict(cell=[], ka=[], rot=[], depth=[], lateral=[], position=[])
    t0 = time.time()
    for spec in cells:
        c = _load_cell(spec, args.d_lambda, args.max_comp)
        for ka in kas:
            bio = mc.Biophys(ka_scale=ka, gna=args.gna, gkdr=args.gkdr)
            _, res = _spike(c, bio, args.dt, args.t_stop, args.stim)
            vmax = float(res["v"][:, 0].max())
            if vmax < args.spike_thresh:
                print(f"[variance] {c.name} ka={ka}: no spike (Vmax {vmax:.1f} mV) — skipped",
                      file=sys.stderr)
                continue
            for rot in rots:
                for dy in depths:
                    for lat in laterals:
                        w, m = _footprint(res["im"], c, xy, dy, lat, args.dt, args, rot)
                        if w is None:
                            continue
                        waves.append(w); fac["cell"].append(c.name); fac["ka"].append(ka)
                        fac["rot"].append(rot); fac["depth"].append(dy)
                        fac["lateral"].append(lat); fac["position"].append(f"{dy}/{lat}")
                        rows.append((c.name, ka, rot, dy, lat, m["amp"], m["width_ms"],
                                     m["decay_um"], m["spread_um"], m["peak_chan"], vmax))
    if not waves:
        raise SystemExit("fiber-morpho variance: no footprints produced")
    W = np.stack(waves)
    V, tot, lines = _report_variance(waves, fac, args.out,
                                     ["cell", "position", "rot", "ka"])

    cellv = np.asarray(fac["cell"])
    within, between = [], []
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            d = 1.0 - float(V[i] @ V[j])
            (within if cellv[i] == cellv[j] else between).append(d)
    within = np.asarray(within); between = np.asarray(between)

    print(f"\n=== waveform variance ({len(W)} footprints, {time.time()-t0:.0f}s) ===")
    print(f"design: {len(set(cellv))} morphologies x {len(kas)} ka x {len(rots)} rot "
          f"x {len(depths)*len(laterals)} positions")
    print("\nshape variance (percent of total SS on unit-normalized footprints)")
    for k, pct in lines:
        print(f"  {k:<10s} {pct:6.1f}%")
    print(f"  {'residual':<10s} {100.0 - sum(p for _, p in lines):6.1f}%   "
          "(interactions)")
    print("\ncosine distance 1-cos(a,b)")
    print(f"  same morphology, different nuisance : median {np.median(within):.3f} "
          f"[{np.percentile(within,5):.3f}, {np.percentile(within,95):.3f}]  n={len(within)}")
    print(f"  different morphology                : median {np.median(between):.3f} "
          f"[{np.percentile(between,5):.3f}, {np.percentile(between,95):.3f}]  n={len(between)}")
    ov = float((between < np.percentile(within, 95)).mean())
    print(f"  different-morphology pairs below the within-morphology 95th pct: {100*ov:.1f}%")

    print("\nper-cell footprint summary (median over nuisance factors)")
    print(f"  {'cell':<20s} {'amp uV':>8s} {'width ms':>9s} {'decay um':>9s} {'spread um':>10s}")
    arr = np.array([r[5:9] for r in rows], float)
    for nm in dict.fromkeys(cellv):
        m = cellv == nm
        q = np.nanmedian(arr[m], axis=0)
        print(f"  {nm:<20s} {q[0]:8.1f} {q[1]:9.3f} {q[2]:9.0f} {q[3]:10.0f}")

    if args.out:
        np.savez_compressed(args.out, waves=W, cell=cellv, ka=np.asarray(fac["ka"]),
                            rot=np.asarray(fac["rot"]), depth=np.asarray(fac["depth"]),
                            lateral=np.asarray(fac["lateral"]), xy=xy,
                            within=within, between=between)
        print(f"\nwrote {args.out}")


# ── bap ─────────────────────────────────────────────────────────────────────
def cmd_bap(args):
    kas = [float(v) for v in args.ka_scales.split(",")]
    print(f"{'cell':<20s} {'ka':>5s} {'Vsoma':>7s} " +
          "".join(f"{lo:>4.0f}-{hi:<4.0f}" for lo, hi in
                  [(0, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 600)]))
    store = {}
    for spec in args.cells.split(","):
        c = _load_cell(spec, args.d_lambda, args.max_comp)
        for ka in kas:
            bio = mc.Biophys(ka_scale=ka, gna=args.gna, gkdr=args.gkdr)
            cell, res = _spike(c, bio, args.dt, args.t_stop, args.stim)
            b = mc.bap_profile(res, c)
            den = c.type != mg.AXON
            row = []
            for lo, hi in [(0, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 600)]:
                m = den & (b["dist"] >= lo) & (b["dist"] < hi)
                row.append(float(np.median(b["amp"][m])) if m.sum() else np.nan)
            print(f"{c.name:<20s} {ka:5.2f} {b['soma_peak']:7.1f} " +
                  "".join(f"{v:9.1f}" for v in row))
            store[f"{c.name}|{ka}"] = np.stack([b["dist"], b["amp"], b["tpeak"]])
    print("\ncolumns are median bAP amplitude (mV above local baseline) by path distance (um)")
    if args.out:
        np.savez_compressed(args.out, **store)
        print(f"wrote {args.out}")


# ── input ───────────────────────────────────────────────────────────────────
def cmd_input(args):
    pw = (mi.parse_bezaire(args.bezaire, post=args.post) if args.bezaire
          else mi.load_table(post=args.post))
    if not pw:
        raise SystemExit(f"fiber-morpho input: no pathways for post={args.post!r}")
    c = _load_cell(args.cells.split(",")[0], args.d_lambda, args.max_comp)
    prof = mi.laminar_profile(pw, c)
    names = [n for n, _, _ in mi.LAYERS]
    print(f"afferent topology onto {args.post} mapped onto {c.name}")
    print("  layers (um, soma center = 0): " +
          ", ".join(f"{n} [{lo:.0f},{hi:.0f})" for n, lo, hi in mi.LAYERS))
    print(f"\n{'pre':<18s}{'region':<15s}{'E/I':>4s}{'nsyn':>8s}{'g nS':>9s}" +
          "".join(f"{n:>8s}" for n in names) + f"{'outside':>9s}")
    for (pre, reg), d in sorted(prof.items(), key=lambda kv: -kv[1]["total"]):
        r = d["counts"]
        print(f"{pre:<18s}{reg:<15s}{'E' if d['excitatory'] else 'I':>4s}"
              f"{d['total']:8.0f}{d['gmax_nS']:9.1f}" +
              "".join(f"{r[n]:8.0f}" for n in names) + f"{r['outside']:9.0f}")
    out_frac = sum(d["counts"]["outside"] for d in prof.values()) / \
        max(sum(d["total"] for d in prof.values()), 1e-9)
    print(f"\n{100*out_frac:.0f}% of synapses fall outside the layer stack — these are "
          "compartments\nbeyond the modeled 450 um of CA1, i.e. the reconstruction is "
          "taller than the\nsource model's laminar coordinate.  Treat that fraction as "
          "unassigned, not absent.")
    if args.out:
        np.savez_compressed(args.out, **{f"{p}|{r}": np.array(
            [d["counts"][n] for n in names] + [d["counts"]["outside"], d["total"], d["gmax_nS"]])
            for (p, r), d in prof.items()})
        print(f"wrote {args.out}")


# ── state ───────────────────────────────────────────────────────────────────
def cmd_state(args):
    """Pathway-driven dendritic depolarization vs. drift, in cosine units."""
    xy = _sites(args)
    pw = mi.load_table(post=args.post)
    c = _load_cell(args.cells.split(",")[0], args.d_lambda, args.max_comp)
    bio = mc.Biophys(ka_scale=args.ka, gna=args.gna, gkdr=args.gkdr)
    nt = int(round(args.t_stop / args.dt))
    dy, lat = args.depth, args.lateral

    cell = mc.Cell(c, bio)
    res0 = mc.simulate(cell, dt=args.dt, t_stop=args.t_stop, stim_amp=args.stim)
    w0, m0 = _footprint(res0["im"], c, xy, dy, lat, args.dt, args)
    if w0 is None:
        raise SystemExit("fiber-morpho state: baseline spike did not fit the extraction window")

    print(f"baseline: {c.name}  amp {m0['amp']:.1f} uV  width {m0['width_ms']:.3f} ms  "
          f"peak ch{m0['peak_chan']}  Vsoma {res0['v'][:,0].max():.1f} mV")
    print(f"\n{'condition':<34s}{'amp uV':>8s}{'d-amp %':>9s}{'1-cos':>9s}{'dVdend mV':>11s}")

    rows = []
    for p in pw:
        if p.pre not in args.pathways.split(","):
            continue
        act = {p.pre: np.array([args.syn_time])}
        drive = mi.Drive([p], c, args.dt, nt, act, active_fraction=args.active_fraction,
                         rng=np.random.default_rng(args.seed))
        if len(drive) == 0:
            continue
        cell = mc.Cell(c, bio)
        res = mc.simulate(cell, dt=args.dt, t_stop=args.t_stop, stim_amp=args.stim,
                          drive=drive)
        w, m = _footprint(res["im"], c, xy, dy, lat, args.dt, args)
        if w is None:
            print(f"{p.pre+'/'+p.region:<34s}   spike left the extraction window")
            continue
        elig = mi.eligible(p, c)
        k = int(res["v"][:, 0].argmax())
        dv = float(np.median(res["v"][k, elig] - res0["v"][k, elig])) if elig.any() else 0.0
        d = 1.0 - me.cosine(w0, w)
        print(f"{p.pre+'/'+p.region:<34s}{m['amp']:8.1f}"
              f"{100*(m['amp']-m0['amp'])/m0['amp']:9.1f}{d:9.4f}{dv:11.2f}")
        rows.append((p.pre, p.region, m["amp"], d, dv))

    print(f"\n{'drift calibration':<34s}{'amp uV':>8s}{'d-amp %':>9s}{'1-cos':>9s}")
    for um in [float(v) for v in args.drift.split(",")]:
        w, m = _footprint(res0["im"], c, xy, dy + um, lat, args.dt, args)
        if w is None:
            continue
        d = 1.0 - me.cosine(w0, w)
        print(f"{'probe moved %+.0f um'%um:<34s}{m['amp']:8.1f}"
              f"{100*(m['amp']-m0['amp'])/m0['amp']:9.1f}{d:9.4f}")
        rows.append((f"drift{um:+.0f}", "", m["amp"], d, 0.0))

    print("\nRead this as: how many microns of drift would a sorter have to attribute to a\n"
          "change that was actually synaptic state.  A pathway whose 1-cos matches that of\n"
          "a several-micron displacement is a nuisance direction a drift model can absorb\n"
          "wrongly; one far below the smallest drift step is not worth modeling.")
    if args.out:
        np.savez_compressed(args.out, base=w0, xy=xy,
                            label=np.array([f"{a}|{b}" for a, b, _, _, _ in rows]),
                            amp=np.array([r[2] for r in rows]),
                            cosd=np.array([r[3] for r in rows]),
                            dvdend=np.array([r[4] for r in rows]))
        print(f"wrote {args.out}")


# ── envelope ────────────────────────────────────────────────────────────────
def cmd_envelope(args):
    """Build the physiologically admissible waveform-change envelope."""
    xy = _sites(args)
    pats = args.patterns.split(",")
    poss = [tuple(float(x) for x in p.split("/")) for p in args.positions.split(",")]
    ars = [float(v) for v in args.na_ar.split(",")]
    plats = [float(v) for v in args.plateaus.split(",")]

    groups, nsim = {}, 0
    t0 = time.time()
    for spec in args.cells.split(","):
        c = _load_cell(spec, args.d_lambda, args.max_comp)
        for ar in ars:
            for plat in plats:
                for pat in pats:
                    times = mv.train_times(pat)
                    cell = mc.Cell(c, mc.Biophys(na_ar=ar, gna=args.gna, gkdr=args.gkdr))
                    _, im, v = mv.simulate_train(cell, times, dt=args.dt,
                                                 stim_amp=args.stim, plateau=plat)
                    nsim += 1
                    for dy, lat in poss:
                        sites = me.sites_3d(xy - np.array([0.0, dy]), z=lat)
                        W, _ = mv.train_footprints(im, c, sites, times, args.dt, sr=args.sr,
                                                   nsamp=args.nsamp, peak=args.peak,
                                                   sigma=args.sigma, v=v,
                                                   v_thresh=args.v_thresh,
                                                   detect_uv=args.detect)
                        if len(W):
                            groups.setdefault((c.name, ar, plat, dy, lat), []).append(W)

    R, D, AF, nsp = [], [], [], 0
    for _key, Ws in groups.items():
        # Pairs are formed WITHIN one cell at one electrode position, pooling
        # firing states.  Pairing across positions would fold the geometry
        # variance measured by `variance` back into a gate that must not
        # contain it: the gate's job is to say what one cell at one electrode
        # can do.
        W = np.concatenate(Ws)
        if len(W) < 3:
            continue
        nsp += len(W)
        r, d = mv.pairwise(W)
        R.append(r); D.append(d)
        af, _ = mv.along_curve_fraction(W)
        AF.append(af)
    if not R:
        raise SystemExit("fiber-morpho envelope: no usable spikes — lower --detect or --stim")
    R = np.concatenate(R); D = np.concatenate(D); AF = np.asarray(AF, float)
    af = float(np.nanmedian(AF))
    env = mv.build_envelope(R, D, q=args.q, nbin=args.nbin, along_frac=af,
                            meta=dict(cells=args.cells, detect_uv=str(args.detect),
                                      na_ar=args.na_ar, plateaus=args.plateaus,
                                      patterns=args.patterns, q=str(args.q)))

    print(f"=== physiological envelope ({nsim} trains, {nsp} detected spikes, "
          f"{len(R)} within-cell pairs, {time.time()-t0:.0f}s) ===")
    print(f"detection threshold      {args.detect:.0f} uV")
    print(f"amplitude ratio          median {np.median(R):.2f}  p95 {np.percentile(R,95):.2f}  "
          f"max {R.max():.2f}")
    print(f"variance along d(r)      {af:.3f}   (fraction of direction variance the "
          f"energy curve explains)")
    print(f"\n{'amplitude ratio':<22s}{'max admissible 1-cos':>22s}{'pairs':>8s}")
    for k in range(len(env.cos_thr)):
        lo = env.edges[k]
        hi = env.edges[k + 1] if k + 1 < len(env.edges) else np.inf
        n = int(((lo <= R) & (hi > R)).sum())
        rng = f"{lo:.2f} - {hi:.2f}" if np.isfinite(hi) else f">= {lo:.2f}"
        print(f"{rng:<22s}{env.cos_thr[k]:22.4f}{n:8d}")
    print(f"\nratio above {env.ratio_max:.2f} is not reachable by one cell at this "
          "detection threshold:\nany merge requiring it is rejected outright.")
    if args.out:
        env.save(args.out)
        print(f"wrote {args.out}")
    return env


def cmd_gate(args):
    """Apply an envelope to candidate merge pairs."""
    env = mv.Envelope.load(args.envelope)
    z = npz_safe.load(args.templates)
    key = args.key or ("templates" if "templates" in z else z.files[0])
    T = np.asarray(z[key], float)
    if T.ndim != 3:
        raise SystemExit(f"fiber-morpho gate: {key} must be (nunit, nsamp, nchan), got {T.shape}")
    lab = [str(x) for x in z[args.labels]] if args.labels and args.labels in z.files \
        else [str(i) for i in range(len(T))]
    print(f"envelope: {env}")
    print(f"{'a':>6s}{'b':>6s}{'ratio':>8s}{'1-cos':>9s}{'allowed':>9s}  verdict")
    nok = 0
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            ok, rho, d, thr = env.admissible(T[i], T[j])
            nok += ok
            why = "" if ok else ("amplitude ratio unreachable" if rho > env.ratio_max
                                 else "shape change exceeds physiology")
            print(f"{lab[i]:>6s}{lab[j]:>6s}{rho:8.3f}{d:9.4f}{thr:9.4f}  "
                  f"{'ADMISSIBLE' if ok else 'REJECT'} {why}")
    tot = len(T) * (len(T) - 1) // 2
    print(f"\n{nok}/{tot} candidate pairs are physiologically admissible")
    print("Admissible means only that ONE CELL COULD produce both; it is a necessary\n"
          "condition for a merge, never a sufficient one.  Refractory, drift and\n"
          "feature-space evidence still apply.")


# ── shape ───────────────────────────────────────────────────────────────────
def cmd_shape(args):
    """Shape-only variance at MATCHED amplitude — the intra-chunk over-merge bound.

    Within one chunk the electrode does not move and the cell does not change
    type, so the only thing that varies is the cell's own state.  The quantity
    that governs whether a within-chunk merge is safe is therefore how much the
    SHAPE can change with amplitude held fixed: an amplitude-ratio-indexed
    envelope is the wrong tool here, because two fragments of the same size are
    exactly the case it says nothing about.

    Pairs are taken within one cell at one probe position with amplitude ratio
    below --match, pooling firing states and synaptic states.  Between-type
    distances are computed at the SAME positions, so the two numbers are
    directly comparable and the gap between them is the whole discriminative
    budget a cosine threshold has to live in.
    """
    xy = _sites(args)
    poss = [tuple(float(x) for x in p.split("/")) for p in args.positions.split(",")]
    pats = args.patterns.split(",")
    kinds = args.types.split(",")
    pw = {p.pre: p for p in mi.load_table(post="pyramidalcell")}
    drives = [None] + [(k, f) for k in args.drive_pathways.split(",") if k
                       for f in [float(x) for x in args.drive_fractions.split(",")]]

    per_type, rows = {}, []
    t0 = time.time()
    for spec in args.cells.split(","):
        c = _load_cell(spec, args.d_lambda, args.max_comp)
        for kind in kinds:
            bank = {}
            for pat in pats:
                times = mv.train_times(pat)
                nt = int(round((max(times) + 6.0) / args.dt))
                for dspec in drives:
                    drive = None
                    if dspec is not None:
                        pre, frac = dspec
                        if pre not in pw:
                            continue
                        drive = mi.Drive([pw[pre]], c, args.dt, nt,
                                         {pre: np.array([max(times[0] - 3.0, 0.5)])},
                                         active_fraction=frac,
                                         rng=np.random.default_rng(0))
                        if len(drive) == 0:
                            drive = None
                    cell = mc.Cell(c, mca.biophys(kind, na_ar=args.na_ar))
                    _, im, v = mv.simulate_train(cell, times, dt=args.dt,
                                                 stim_amp=args.stim, drive=drive)
                    for dy, lat in poss:
                        sites = me.sites_3d(xy - np.array([0.0, dy]), z=lat)
                        W, _ = mv.train_footprints(im, c, sites, times, args.dt, sr=args.sr,
                                                   nsamp=args.nsamp, peak=args.peak,
                                                   sigma=args.sigma, v=v,
                                                   v_thresh=args.v_thresh,
                                                   detect_uv=args.detect)
                        if len(W):
                            bank.setdefault((dy, lat), []).append(_post(args, W))
            D = []
            for _key, Ws in bank.items():
                W = np.concatenate(Ws)
                if len(W) < 2:
                    continue
                r, d = mv.pairwise(W)
                D.append(d[r <= args.match])
            D = np.concatenate(D) if D else np.zeros(0)
            if len(D):
                per_type[kind] = per_type.get(kind, {})
                per_type[kind][c.name] = D
                mm = {k: np.concatenate(v_) for k, v_ in bank.items()}
                rows.append((c.name, kind, len(D), float(np.median(D)),
                             float(np.percentile(D, 99)), float(D.max()),
                             mm))

    if not rows:
        raise SystemExit("fiber-morpho shape: no matched-amplitude pairs — lower --detect or --stim")
    print(f"=== shape variance at matched amplitude (ratio <= {args.match:.2f}, "
          f"{time.time()-t0:.0f}s) ===")
    print(f"detection {args.detect:.0f} uV | states: {len(pats)} ISI patterns x "
          f"{len(drives)} synaptic conditions\n")
    print(f"{'morphology':<16s}{'cell type':<14s}{'pairs':>7s}{'median':>10s}"
          f"{'p99':>10s}{'max':>10s}")
    for nm, kind, n, med, p99, mx, _ in rows:
        flag = " *" if kind in mca.INCOMPLETE else ""
        print(f"{nm:<16s}{kind + flag:<14s}{n:>7d}{med:>10.4f}{p99:>10.4f}{mx:>10.4f}")

    allD = np.concatenate([r[3 - 3] if False else per_type[r[1]][r[0]] for r in rows])
    floor = float(np.percentile(allD, 99))
    print(f"\nphysiological SHAPE floor (99th pct over everything): 1-cos = {floor:.4f}")

    # between-type distances at the same positions
    banks = {}
    for nm, kind, *_rest in rows:
        banks[(nm, kind)] = _rest[-1]
    keys = sorted(banks)
    cross = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if keys[i][0] != keys[j][0] or keys[i][1] == keys[j][1]:
                continue
            for pos in set(banks[keys[i]]) & set(banks[keys[j]]):
                A, B = banks[keys[i]][pos], banks[keys[j]][pos]
                da, db = mv._dirs(A), mv._dirs(B)
                cross.append(1.0 - (da @ db.T).ravel())
    if cross:
        cross = np.concatenate(cross)
        print(f"between cell TYPES, same morphology and position: median "
              f"{np.median(cross):.4f}  5th pct {np.percentile(cross, 5):.4f}")
        print(f"separation ratio (type median / within-cell p99): "
              f"{np.median(cross)/max(floor,1e-9):.1f}x")

    thr = 1.0 - args.threshold
    print(f"\nAgainst an operating cosine threshold of {args.threshold:.2f} "
          f"(1-cos = {thr:.3f}):")
    print(f"  physiology needs at most {floor:.4f}; the remaining {thr - floor:+.4f} "
          f"is budget for\n  template-estimation noise, NOT for physiology.  If the "
          "sort's templates are\n  estimated from enough spikes that their own cosine "
          "error is below that,\n  the threshold is looser than anything the cell can "
          "justify and is a\n  candidate cause of intra-chunk over-merging.")
    if any(k in mca.INCOMPLETE for _, k, *_ in rows):
        print("\n* these types omit Ca / KCa (and where listed HCN, KvM): the AHP is "
              "outside\n  the 1.3 ms window, but Ca accumulation across a burst is a "
              "real shape-variance\n  source that is MISSING here, so the floor above "
              "is a LOWER bound.")
    if args.out:
        np.savez_compressed(args.out, floor=floor,
                            **{f"{nm}|{kind}": per_type[kind][nm] for nm, kind, *_ in rows})
        print(f"\nwrote {args.out}")


# ── validate ────────────────────────────────────────────────────────────────
def cmd_validate(args):
    """Confront the model with a curated sort."""
    s = mvd.Sort(args.base, args.group, args.nsamp, args.nchan,
                 variant=args.variant, tag=args.tag)
    sr = args.sr
    sizes = s.sizes()
    print(f"group {args.group}: {len(s.res)} spikes, {len(sizes)} clusters")
    for k, (path, var) in s.provenance.items():
        print(f"  {k:<4s}{os.path.basename(path):<62s}[{var}]")

    main = args.main
    if main is None:
        main = max(sizes, key=lambda k: sizes[k])
        print(f"\nmain cluster not given; using the largest, {main} "
              f"({sizes[main]} spikes)")
    frags = ([int(v) for v in args.fragments.split(",")] if args.fragments else
             [k for k in sorted(sizes) if k != main
              and abs(k - main) <= args.neighbours and sizes[k] >= args.min_spikes])
    Tm = s.template(main)
    tb = mvd.time_budget(s, main, args.nblock)
    budget = float(np.nanmax(tb))
    nf_main = mvd.split_half_noise(s, main)
    ref0 = mvd.refractory(s, [main], sr, args.ref_ms)

    print(f"\nmain {main}: n={sizes[main]}  p2p={mvd.p2p(Tm):.0f}  "
          f"split-half {nf_main:.4f}  ISI<{args.ref_ms:.0f}ms {100*ref0:.3f}%")
    print(f"time budget across {args.nblock} blocks of {main}: max 1-cos "
          f"{budget:.4f}  (the within-unit variation this sort already accepts)")

    print(f"\n{'clu':>6s}{'n':>7s}{'1-cos':>9s}{'noise':>8s}{'d/noise':>8s}"
          f"{'vs budget':>10s}{'lat%':>7s}{'chance%':>8s}{'merge ISI%':>11s}"
          f"{'t5-t95 min':>12s}")
    rows = []
    for k in frags:
        if sizes.get(k, 0) < 8:
            continue
        T = s.template(k)
        d = mvd.cos_dist(T, Tm)
        nf = mvd.split_half_noise(s, k)
        lat, ch = mvd.latency_enrichment(s, main, k, sr, args.window_ms)
        rf = mvd.refractory(s, [main, k], sr, args.ref_ms)
        t = s.minutes(k, sr)
        lo, hi = np.percentile(t, [5, 95])
        print(f"{k:>6d}{sizes[k]:>7d}{d:>9.4f}{nf:>8.4f}{d/max(nf,1e-9):>8.1f}"
              f"{d/max(budget,1e-9):>10.1f}{100*lat:>7.1f}{100*ch:>8.1f}"
              f"{100*rf:>11.3f}{f'{lo:.0f}-{hi:.0f}':>12s}")
        rows.append((k, sizes[k], d, nf, lat, ch, rf, lo, hi))

    if args.recovery:
        ks = [main] + [r[0] for r in rows]
        try:
            rec, base, niso = mvd.recovery_curve(s, ks, sr)
        except ValueError as e:
            print(f"\nrecovery: {e}")
        else:
            print(f"\nrecovery over {main} + {len(rows)} fragments "
                  f"(normalised to {niso} spikes with ISI > 200 ms, p2p {base:.0f})")
            print(f"{'preceding ISI':>16s}{'n':>8s}{'amp ratio':>11s}{'1-cos':>9s}")
            for lo, hi, n, r, dd in rec:
                lab = f"{lo:.0f}-{hi:.0f} ms" if np.isfinite(hi) else f">{lo:.0f} ms"
                print(f"{lab:>16s}{n:>8d}{r:>11.3f}{dd:>9.4f}")
            print("\nIf amp ratio is flat, adaptation is not moving this unit's "
                  "amplitude and\na gate built on predicted amplitude ratio does not "
                  "apply to it.  Compare the\n1-cos column with the fragment "
                  "distances above: firing state has to account\nfor them, or "
                  "something else does.")

    print("\nNo verdict is printed on purpose.  The refractory column has almost no "
          "power at\na few hundred spikes; latency enrichment is shared by a burst "
          "continuation and by\na synaptically driven partner; and a fragment inside "
          "its own split-half noise has\nnot been shown to deviate at all.  These are "
          "inputs to a decision, not one.")
    if args.out:
        np.savez_compressed(args.out, main=main, budget=budget,
                            clu=np.array([r[0] for r in rows]),
                            n=np.array([r[1] for r in rows]),
                            cosd=np.array([r[2] for r in rows]),
                            noise=np.array([r[3] for r in rows]),
                            lat=np.array([r[4] for r in rows]),
                            chance=np.array([r[5] for r in rows]),
                            refrac=np.array([r[6] for r in rows]),
                            t5=np.array([r[7] for r in rows]),
                            t95=np.array([r[8] for r in rows]), tb=tb)
        print(f"\nwrote {args.out}")


# ── span ────────────────────────────────────────────────────────────────────
def cmd_span(args):
    """Model-predicted within-cell span, per cell type, in the session's features.

    Reported as radius / |template|, which is dimensionless.  That is not
    fastidiousness: the model produces microvolts and the recording produces
    ADU, so an absolute comparison would be reporting the acquisition gain.  The
    ratio is also the quantity that should be constant across cells if the span
    is a fixed fraction of amplitude, and constant in ABSOLUTE terms if it is
    not -- so publishing the ratio lets the reader check which.
    """
    pca = mf.load_pca(args.pca)
    xy = _sites(args)
    sets = me.parse_sdiff_sets(args.sdiff_pairs) if args.sdiff_pairs else None
    pats = args.patterns.split(",")
    pw = {p.pre: p for p in mi.load_table(post="pyramidalcell")}
    drives = [None] + [(k, f) for k in args.drive_pathways.split(",") if k
                       for f in [float(x) for x in args.drive_fractions.split(",")]]
    print(f"{'cell':<20s}{'type':<14s}{'states':>7s}{'radius':>9s}{'|templ|':>9s}"
          f"{'r/|t|':>8s}{'rel':>7s}  per-channel var fraction")
    base = None
    for spec in args.cells.split(","):
        # Split the CA1 type off the RIGHT: a spec is "<morphology>[:<type>]" and
        # the morphology may itself contain colons ("template:/path/x.hoc"), so
        # partitioning from the left eats the path.  Only strip the suffix when it
        # actually names a type, or a plain path with no type would be truncated.
        name, kind = spec, "pyramidal"
        head, sep, tail = spec.rpartition(":")
        if sep and tail in mca.CA1_TYPES:
            name, kind = head, tail
        c = _load_cell_laminar(name, args)
        W = []
        for pat in pats:
            times = mv.train_times(pat)
            nt = int(round((max(times) + 6.0) / args.dt))
            for d in drives:
                drive = None
                if d is not None and d[0] in pw:
                    drive = mi.Drive([pw[d[0]]], c, args.dt, nt,
                                     {d[0]: np.array([max(times[0] - 3.0, 0.5)])},
                                     active_fraction=d[1],
                                     rng=np.random.default_rng(args.seed))
                    if len(drive) == 0:
                        drive = None
                cell = mc.Cell(c, mca.biophys(kind))
                _, im, v = mv.simulate_train(cell, times, dt=args.dt,
                                             stim_amp=args.stim, drive=drive)
                sites = me.sites_3d(xy - np.array([0.0, args.depth]), z=args.lateral)
                Wk, _ = mv.train_footprints(im, c, sites, times, args.dt, sr=args.sr,
                                            nsamp=args.nsamp, peak=args.peak,
                                            sigma=args.sigma, v=v, v_thresh=0.0)
                if len(Wk):
                    W.append(Wk)
        if not W:
            print(f"{os.path.basename(name):<20s}{kind:<14s}   no spikes survived extraction")
            continue
        W = np.concatenate(W)
        F = mf.to_features(W, pca, sdiff_sets=sets)
        mu = F.mean(0)
        R = float(np.sqrt(((F - mu) ** 2).sum(1).mean()))
        q = R / max(float(np.linalg.norm(mu)), 1e-30)
        if base is None:
            base = q
        vc = ((F - mu) ** 2).mean(0).reshape(pca.nch, pca.ncomp).sum(1)
        vc = vc / max(vc.sum(), 1e-30)
        print(f"{os.path.basename(name):<20s}{kind:<14s}{len(W):>7d}{R:>9.1f}"
              f"{np.linalg.norm(mu):>9.0f}{q:>8.3f}{q/base:>7.2f}  {np.round(vc, 3)}")
    print("\nThis is the PHYSIOLOGICAL span only — the model has no recording noise,\n"
          "so it is a lower bound on a cluster's observed radius, and the per-channel\n"
          "fractions are the discriminator: physiological variance CONCENTRATES on the\n"
          "channels carrying the state-dependent current, while additive noise spreads\n"
          "uniformly.  Compare against `fiber-morpho validate` on a curated unit.")


def _load_cell_laminar(name, args):
    """Load a morphology, without re-orienting a cable template.

    A cable template's layout is already laminar (morpho_geom places it from the
    section names), so orient()'s axis search would stand a symmetric cell
    upright.  Reconstructions carry no laminar convention and do need it.
    """
    if name.startswith("template:"):
        secs = mg.load_cable_template(name.split(":", 1)[1])
        return mg.orient(mg.compartmentalize(secs, d_lambda=args.d_lambda),
                         axis=(0.0, 1.0, 0.0))
    return _load_cell(name, args.d_lambda, args.max_comp)


# ── what the session's parameter file already says ──────────────────────────
def _probe_str(probe):
    return ",".join(probe) if isinstance(probe, (list, tuple)) else str(probe)


def _session_fill(args, who, nsamp_default, filt=False):
    """Fill what the command line left out from <base>.yaml: channels of the group, nsamp, sr,
    the probe file(s) and -- filt -- the recording's filter (programs: ndm_hipass).

    <base>.yaml is looked for first (a derived session such as <root>-e has its own), then the
    root session's.  A flag given on the command line always wins and is never checked against the
    file.  Says in one line what it took and from where; without a file the old fallbacks apply.
    """
    import os
    took, yp = [], None
    if getattr(args, "base", None) and getattr(args, "lineage", None):
        try:
            args.base = nio.with_lineage(args.base, args.lineage)
        except ValueError as e:
            raise SystemExit(f"{who}: {e}") from None
    if getattr(args, "base", None) and getattr(args, "group", None) is not None:
        yp = sy.find_session_yaml(args.base)
        if yp is None:
            root, codes = nio.parse_signal_base(args.base)
            if codes:
                yp = sy.find_session_yaml(root)
        if yp is not None:
            try:
                info = sy.load_session(args.base, int(args.group), path=yp)
            except (ValueError, KeyError) as e:
                raise SystemExit(f"{who}: {e}") from None
            if args.channels is None:
                args.channels = ",".join(str(c) for c in info["channels"])
                took.append("channels " + args.channels)
            if args.nsamp is None and info.get("nsamp"):
                args.nsamp = int(info["nsamp"]); took.append(f"nsamp {args.nsamp}")
            if args.sr is None and info.get("sr"):
                args.sr = float(info["sr"]); took.append(f"sr {args.sr:g}")
            if args.probe is None and info.get("probe"):
                missing = [q for q in info["probe"] if not os.path.exists(q)]
                if missing:
                    print(f"  [{who}] {yp} names a probe file that is not there: {missing[0]}")
                else:
                    args.probe = list(info["probe"])
                    took.append("probe " + ", ".join(os.path.basename(q) for q in args.probe))
            if filt:
                # The filter is ndm_hipass's: what the PIPELINE gave that step, and only then the
                # plugin's entry in the session file (session_yaml.effective_parameters).
                hp, hsrc, hconf = sy.effective_parameters(yp, "ndm_hipass")
                for k in ("highPassHz", "lowPassHz"):
                    if k in hconf:
                        print(f"  [{who}] the pipeline's ndm_hipass nodes disagree on {k} "
                              f"({', '.join(hconf[k])}); the "
                              + ("session file's value is used" if k in hp else "fallback is used")
                              + f" -- give --{'lo' if k == 'highPassHz' else 'hi'} to say which")
                try:
                    if args.lo is None and hp.get("highPassHz") not in (None, ""):
                        args.lo = float(hp["highPassHz"])
                        took.append(f"high-pass {args.lo:g} Hz ({hsrc['highPassHz']})")
                    if args.hi is None and float(hp.get("lowPassHz") or 0) > 0:
                        args.hi = float(hp["lowPassHz"])
                        took.append(f"low-pass {args.hi:g} Hz ({hsrc['lowPassHz']})")
                except (TypeError, ValueError):
                    print(f"  [{who}] ndm_hipass parameters of {yp} are not numbers; not used")
    if yp is not None:
        print(f"session: {yp}: " + ("; ".join(took) if took else "nothing taken, all given on the command line"))
    elif getattr(args, "base", None):
        print(f"session: no parameter file for {args.base}; using the command line and the fallbacks")
    if args.probe is None or args.channels is None:
        raise SystemExit(f"{who}: no probe file / channels: the session's parameter file names none"
                         if yp is not None else
                         f"[{who}] give --probe and --channels, or --base and --group of a session "
                         "with a parameter file")
    if args.nsamp is None:
        args.nsamp = int(nsamp_default)
    if args.sr is None:
        args.sr = 32552.0
    if hasattr(args, "nchan") and args.nchan is None:
        args.nchan = len(args.channels.split(","))
    if filt:
        if args.lo is None:
            args.lo = 800.0
        if args.hi is None:
            args.hi = 1e9


def _orientation(args, who):
    """Site geometry of the group in the model's frame, and where the apical dendrites point.

    The model grows the apical dendrite along +y.  --apical says which end of the shank that is:
    `tip` (dorsal CA1 entered from above: oriens at the top site, radiatum beyond the tip) or
    `surface` (neocortex).  It assumes what the neurosuite-3 probe files hold, y = height above
    the tip, and mirrors the shank when needed; --flip-y says the mirroring by hand and
    FIBER_PROBE_FLIP_Y is the default when neither is given.

    Returns (xy, towards): towards is "tip" or "surface" as the geometry finally stands (None
    for sites at one height), found from the file and not from the option, so the line the run
    prints is true whichever way the orientation was given.
    """
    ch = [int(v) for v in args.channels.split(",")]
    nprobe = len(args.probe) if isinstance(args.probe, (list, tuple)) else 1
    flip_y = getattr(args, "flip_y", None)
    apical = getattr(args, "apical", None)
    if apical and flip_y not in (None, ""):
        raise SystemExit(f"{who}: give --apical or --flip-y, not both")
    if apical == "tip":
        flip = list(range(nprobe))
    elif apical == "surface":
        flip = []
    else:
        flip = [int(v) for v in flip_y.split(",") if v.strip()] if flip_y not in (None, "") else None
    xy = me.group_geometry(args.probe, ch, flip_y=flip)
    raw = me.group_geometry(args.probe, ch, flip_y=[])          # as the file has it: y above the tip
    if np.ptp(raw[:, 1]) <= 0:
        return xy, None
    tipmost = int(np.argmin(raw[:, 1]))
    return xy, ("tip" if int(np.argmax(xy[:, 1])) == tipmost else "surface")


def _orientation_line(args, xy, towards):
    ch = args.channels.split(",")
    first_is_top = xy[0, 1] == xy[:, 1].min()
    if towards is None:
        return "orientation: the sites are at one height; the apical axis has no end on this group"
    return ("orientation: apical dendrites point towards the %s (%s channel, %s); soma depth is "
            "counted from the first site (%s) in that direction"
            % ("probe tip" if towards == "tip" else "top of the shank, away from the tip",
               "last" if first_is_top else "first", ch[-1] if first_is_top else ch[0], ch[0]))


# ── localize ────────────────────────────────────────────────────────────────
def _fk_version():
    try:
        from . import __version__ as v
    except ImportError:
        try:
            from __init__ import __version__ as v
        except ImportError:
            v = ""
    return v


def _audit_rows(tab, units, profs, fits, xy, sized, jobs=0):
    """The audit's rows for units [(cluster, atom, rows), ...] with their profiles and fits.  sized: the fits were made
    with the amplitude, so the entry they chose is not the nearest in shape."""
    ds = mau.fit_details(tab, profs, [f["index"] for f in fits], jobs=jobs)
    ps = mau.point_source_rmses(profs, xy, jobs=jobs)
    return [dict(cluster=k, atom=a, n=len(i), rmse=d["rmse"],
                 amp_ratio=f.get("amp_ratio", float("nan")) if sized else float("nan"),
                 depth_edge=d["depth_edge"], lateral_edge=d["lateral_edge"], x_edge=d["x_edge"], runner_up=d["runner_up"],
                 runner_up_rmse=d["runner_up_rmse"], margin=d["margin"], point_rmse=p, profile=q, model=d["model"])
            for (k, a, i), q, f, d, p in zip(units, profs, fits, ds, ps)]


def _clean_only(args, clu, res, spk):
    """--clean 1: (N,) bool, the spikes that stand for their cluster (fiber_sift.clean_spikes: in no collision the .eap knows, in
    a child that is one shape and lies in its cluster's band); None with --clean 0 or no .clc of the sort."""
    import os
    if not args.clean:
        return None
    try:
        from . import fiber_collide as fco, fiber_sift as fst
    except ImportError:                                   # pragma: no cover
        import fiber_collide as fco
        import fiber_sift as fst
    path = nio.session_path(args.base, "clc", args.group, args.variant, args.tag)
    clc = np.fromfile(path, dtype=np.int32)[1:] if os.path.exists(path) else np.zeros(0, np.int32)
    if len(clc) != len(clu):
        print(f"  [warn] no .clc of this sort at {path}: every spike of a cluster is used (--clean)")
        return None
    taken = fco.known_cells(args.base, args.group, args.tag, len(clu))[0]
    peak = int(sy.resolve_session_params(args.base, args.group, verbose=False)["peak"])
    ok = fst.clean_spikes(res / args.sr, clu, clc, spk, peak, ~taken)
    unit = np.asarray(clu) > 1
    print(f"clean children only: {int((ok & unit).sum()):,} of {int(unit.sum()):,} spikes stand for their clusters "
          f"({int((taken & unit).sum()):,} are known collisions)")
    return ok


def cmd_localize(args):
    """Fit a position to every cluster and atom; write a sidecar.

    The position table is built once and CACHED, because it depends only on the
    probe geometry and the morphology set -- not on the sort.  A rerun after
    re-clustering reuses it, which is what makes this cheap enough to sit in a
    pipeline rather than be run by hand once.
    """
    import glob
    _session_fill(args, "localize", 42)
    xy, _towards = _orientation(args, "localize")
    _depths = np.arange(args.depth_min, args.depth_max + 1e-9, args.step)
    _laterals = np.arange(args.lat_min, args.lat_max + 1e-9, args.step)
    _rot = [float(v) for v in args.rotations.split(",")]
    if args.x_max < args.x_min:
        raise UsageError("fiber-morpho localize: --x-max is below --x-min")
    _xs = (np.arange(args.x_min, args.x_max + 1e-9, args.x_step)
           if args.x_max > args.x_min else np.array([float(args.x_min)]))
    # The geometry is said out loud on every run: which way the shank runs
    # relative to the model's apical axis decides whether the grid can hold the
    # cells at all, and the only symptom of getting it wrong is a worse RMSE.
    geo = mau.geometry_report(xy, _depths, xs=_xs)
    print(_orientation_line(args, xy, _towards))
    print("geometry: sites along the apical axis, from the first: %s um; soma depths %g..%g um; "
          "sites staggered +-%.0f um across the shank "
          "(center at x = %+.0f um from the first site), soma offsets x %s um; signature %s"
          % (", ".join("%.0f" % v for v in geo["y_rel"]),
             _depths.min(), _depths.max(), geo["stagger"], geo["x_centre"],
             ("%g..%g" % (_xs.min(), _xs.max())) if len(_xs) > 1 else ("%g only" % _xs[0]),
             mau.geometry_signature(xy)))
    for w_ in geo["warnings"]:
        print("  [warn] " + w_)

    # Resolve the SESSION inputs before building anything.  The table build is
    # the expensive step -- 21 minutes for 155 morphologies -- and it used to run
    # first, so a mistyped variant cost the whole build before failing on a
    # missing .clu.  Nothing here is expensive; it is a spelling check.
    # .clu is MethodSpecific -- the pinned name is the whole point, since a clu
    # from another method is a different sort -- so it is checked at its exact
    # path.  .res and .spk are SHARED: one physical copy whatever token produced
    # it, because detection may run under one method and extraction under
    # another.  Checking those at a pinned path is the mistake the artifact
    # classes exist to prevent, and it rejected a session whose .res was simply
    # tagged with a different token.
    _cp = nio.session_path(args.base, "clu", args.group, args.variant, args.tag)
    if not os.path.exists(_cp):
        _alt = nio.resolve_any(args.base, "clu", args.group, preferred=args.variant)
        _hint = (f"; did you mean --variant {_alt.variant}?"
                 if getattr(_alt, "found", False) and _alt.variant != args.variant else "")
        raise SystemExit(f"fiber-morpho localize: no .clu at {_cp}{_hint}")
    _rr = nio.resolve_any(args.base, "res", args.group, preferred=args.variant)
    if not _rr.found:
        raise SystemExit(f"fiber-morpho localize: no .res for group {args.group} under any method token")
    # .spk is listed as Shared, but in fiber-kit its tokens hold DIFFERENT
    # CONTENT: .spk.standard is the raw window and .spk.stderiv_C5 a spatial
    # derivative of it.  resolve_any is therefore the WRONG tool here -- it would
    # hand back a transformed waveform when the raw one is absent.  Localization
    # must FAIL instead, because the derivative removes the amplitude-distance
    # relationship a position fit reads; prefer_standard() encodes exactly that.
    _pref = nio.prefer_standard() if args.spk_variant == "standard" else [args.spk_variant, ""]
    _rs0 = nio.resolve_input(args.base, "spk", args.group, _pref)
    if not _rs0.found:
        raise SystemExit(
            f"[localize] no .spk.{args.spk_variant} for group {args.group}. Localisation "
            "needs the UNTRANSFORMED waveform and will not fall back to a derived one.")
    cached = bool(args.table and os.path.exists(args.table))
    paths, kinds = [], {}
    if getattr(args, "contract", None) and args.morphologies and (not cached or args.audit_cells):
        # The package is held to its contract, and the run then uses the manifest's cells with
        # the manifest's presets: nothing else that lies in the directory.
        if not os.path.isdir(args.morphologies):
            raise UsageError("fiber-morpho localize: --contract takes a package: --morphologies must be ONE "
                             "directory with its morphologies.tsv")
        rep = mpkg.require(mpkg.check(args.morphologies, args.contract, min_cells=args.min_cells),
                           args.contract_mode, "localize")
        if rep["paths"]:
            args.morphologies = ",".join(rep["paths"])
            args.manifest = [rep["manifest"]]; args.allow_unmanifested = False; args.strict_kind = True
    if cached and not args.audit_cells:
        pass
    elif not args.morphologies:
        raise UsageError("fiber-morpho localize: --morphologies is required to build a table"
                         + (" or to audit its cells" if cached else ""))
    else:
        # A directory, a glob, or a comma-separated list.  --max-morph used to
        # take the first N ALPHABETICALLY, which silently selected an unrelated
        # cell type and produced RMSE 0.22 instead of 0.01 with no error --
        # the caller must be able to say WHICH morphologies, not how many.
        # Each comma-separated entry is resolved INDEPENDENTLY as a directory,
        # a glob, or a file.  The first version treated every comma entry as a
        # file path, so `--morphologies a/,b/` produced two directory paths that
        # passed the existence check and only failed later, as two entries with
        # an empty basename and no biophysics rule.
        paths = []
        for entry in [e.strip() for e in args.morphologies.split(",") if e.strip()]:
            if os.path.isdir(entry):
                got = sorted(glob.glob(os.path.join(entry, "*.swc")))
                if not got:
                    raise SystemExit(f"fiber-morpho localize: no .swc files under {entry}")
            elif any(ch in entry for ch in "*?["):
                got = sorted(glob.glob(entry))
                if not got:
                    raise SystemExit(f"fiber-morpho localize: glob matched nothing: {entry}")
            elif os.path.exists(entry):
                got = [entry]
            else:
                raise SystemExit(f"fiber-morpho localize: no such morphology, directory or glob: {entry}")
            paths.extend(got)
        seen, uniq = set(), []
        for q in paths:
            r = os.path.realpath(q)
            if r not in seen:
                seen.add(r); uniq.append(q)
        if len(uniq) != len(paths):
            print(f"  [note] {len(paths)-len(uniq)} duplicate path(s) dropped")
        paths = uniq
        if not paths:
            raise SystemExit("fiber-morpho localize: --morphologies resolved to nothing")

        if not paths:
            raise SystemExit(f"fiber-morpho localize: no .swc under {args.morphologies}")
        # Per-morphology biophysics.  A single --kind across a mixed set runs
        # pyramidal reconstructions with interneuron conductances, which yields
        # a plausible-looking waveform that is simply wrong and which nothing
        # downstream can flag.  The manifest already records cell_type, so the
        # preset is read from it rather than asserted on the command line.
        # A manifest is the record of what PASSED the gate at fetch time.  Files
        # left on disk that never made it in are rejects -- 110 of 194 in the
        # reference set: 83 with no axon, 20 that load as disconnected trees --
        # and a directory glob picks them all up.  They are dropped here with a
        # count, because "not adopted" is a different failure from "adopted but
        # its cell_type maps to no preset", and only the second is what
        # --strict-kind is about.  --allow-unmanifested keeps them on --kind.
        mans = list(args.manifest or [])
        if mans and not args.allow_unmanifested:
            known = set()
            for mp in mans:
                if not os.path.exists(mp):
                    raise SystemExit(f"fiber-morpho localize: no such manifest: {mp}")
                known |= {r.get("neuron_name", "") for r in mfe.read_manifest(mp)}
            keep = [q for q in paths
                    if os.path.basename(q).replace(".CNG.swc", "").replace(".swc", "") in known]
            if len(keep) != len(paths):
                print(f"  [note] {len(paths)-len(keep)} of {len(paths)} .swc files are not in "
                      f"any manifest and were dropped; they did not pass the fetch gate. "
                      f"Use --allow-unmanifested to include them on --kind {args.kind}")
            if not keep:
                raise SystemExit("fiber-morpho localize: no morphology in --morphologies appears in "
                                 "--manifest; check that they describe the same directory")
            paths = keep
        kinds = dict.fromkeys(paths, args.kind)
        if mans:
            # Repeatable, because a morphology set fetched per cell class has one
            # manifest per directory.  Later manifests win on a name collision.
            km, unk = {}, None
            for mp in mans:
                if not os.path.exists(mp):
                    raise SystemExit(f"fiber-morpho localize: no such manifest: {mp}")
                k1, u1 = mfe.kinds_from_manifest(
                    mp, paths, default=(None if args.strict_kind else args.kind))
                km.update(k1)
                unk = u1 if unk is None else [x for x in unk if x[0] in {y[0] for y in u1}]
            unk = unk or []
            kinds.update(km)
            if unk:
                print(f"  [warn] {len(unk)} manifested morphologies have a cell_type "
                      f"matching no biophysics rule; "
                      + ("refusing (--strict-kind)" if args.strict_kind
                         else f"using --kind {args.kind}"))
                for n_, t_ in unk[:5]:
                    print(f"    {n_ or '<unnamed>'}: {t_[:60]}")
                if args.strict_kind:
                    raise SystemExit("fiber-morpho localize: refusing to simulate with a guessed preset")
            rows_m = {}
            for mp in mans:
                rows_m.update({r["neuron_name"]: r.get("cell_type", "")
                               for r in mfe.read_manifest(mp)})
            approx = [(os.path.basename(q), mfe.approximated_as(rows_m.get(
                os.path.basename(q).replace(".CNG.swc", "").replace(".swc", ""), "")))
                      for q in paths]
            approx = [(n_, a_) for n_, a_ in approx if a_]
            if approx:
                print(f"  [note] {len(approx)} morphologies use an APPROXIMATE preset "
                      "(no exact match in CA1_TYPES): "
                      + ", ".join(sorted({a_ for _, a_ in approx})))
            import collections as _c
            print("  biophysics: " + ", ".join(
                f"{k}={v}" for k, v in sorted(_c.Counter(kinds.values()).items())))
    if cached:
        tab = mlz.PositionTable.load(args.table)
        print(f"table: {len(tab)} positions (cached, {args.table})")
        verdict, msg = mau.check_table(tab.meta, xy)
        if verdict == "mismatch" and not args.force_table:
            raise SystemExit("fiber-morpho localize: " + msg + ".  Rebuild it (another --table path) "
                             "or pass --force-table to fit against it anyway")
        print(("  [warn] " if verdict != "ok" else "  ") + msg)
        for d_ in mau.grid_differences(tab.meta, _rot, _depths, _laterals, _xs):
            print("  [warn] the cached table is used as it was built — " + d_)
    else:
        nw = min(cores.workers(args.jobs), max(1, len(paths)))
        if nw > 1:
            print(f"  building with {nw} worker processes")
        t0 = time.time()
        tab = mlz.build_table(paths, xy,
                              rotations=_rot, depths=_depths, laterals=_laterals,
                              kinds=kinds, jobs=nw, xs=_xs,
                              meta=mau.table_meta(xy, _rot, _depths, _laterals, kinds,
                                                  sim="dt=0.02 t_stop=9 stim=8nA/1ms",
                                                  version=_fk_version(), xs=_xs),
                              progress=lambda k, n, lab: print(f"  [{k}/{n}] {lab}"))
        print(f"table: {len(tab)} positions from {len(paths)} morphologies "
              f"in {time.time()-t0:.0f}s")
        if args.table:
            tab.save(args.table); print(f"  cached to {args.table}")

    if args.audit_cells:
        print("auditing the cells (one simulation each) ...")
        cells = mau.audit_cells(paths, kinds, default_kind=args.kind,
                                progress=lambda k, n, lab, fl: print(
                                    f"  [{k}/{n}] {lab}" + ("  " + ",".join(fl) if fl else "")))
        mau.write_cells(args.audit_cells, cells)
        for ln in mau.summarize_cells(cells)[1]:
            print("  " + ln)
        print(f"  wrote {args.audit_cells}")

    # Localization MUST use the raw waveform.  The channel difference removes
    # the common mode, which is precisely the amplitude-distance relationship a
    # position fit reads -- the same reason read_pca refuses to fall back to
    # stderiv.  Sort() resolves .spk by the clustering variant, so the raw file
    # is opened explicitly here rather than inherited.
    s = mvd.Sort(args.base, args.group, args.nsamp, args.nchan,
                 variant=args.variant, tag=args.tag)
    rs = _rs0
    s.spk = nio.open_spk_file(rs.path, args.nsamp, args.nchan)
    print(f"  waveforms: {os.path.basename(rs.path)} [{rs.variant}]")
    sr = args.sr
    clu = s.clu
    clc = None
    if args.atoms:
        cpath = nio.session_path(args.base, "clc", args.group, args.variant, args.tag)
        if os.path.exists(cpath):
            clc = np.fromfile(cpath, dtype=np.int32)[1:]
            if len(clc) != len(clu):
                print(f"  [warn] .clc has {len(clc)} entries for {len(clu)} spikes; "
                      "ignoring atoms"); clc = None
        else:
            print(f"  [warn] no .clc at {cpath}; cluster-level only")

    tmin = s.res.astype(np.float64) / sr / 60.0
    sizes = {k: v for k, v in s.sizes().items() if not fch.is_reserved(k)}   # not sorted: no unit to place
    # Everything to place is listed first, averaged in one go and fitted in one go.  One unit at a time (before
    # 0.191.0) every step waits for the one before it, and most cores for most of the time.
    clean = _clean_only(args, clu, s.res, s.spk)
    units = []                                # (cluster, atom, the spikes)
    by = [np.argsort(v, kind="stable") if v is not None else None for v in (clu, clc)]
    at = [v[o] if v is not None else None for v, o in zip((clu, clc), by)]

    def of(which, ident):
        lo, hi = np.searchsorted(at[which], [ident, ident + 1])
        return by[which][lo:hi]
    for k in sorted(sizes):
        if sizes[k] < args.min_spikes:
            continue
        i = of(0, k)
        units.append((k, -1, i if clean is None else i[clean[i]]))
        if clc is not None:
            units += [(k, int(a), j) for a, j in ((a, of(1, a)) for a in np.unique(clc[i])) if len(j) >= args.min_spikes_atom]
    t0 = time.time()
    waves = mlz.unit_means(s.spk, [u[2] for u in units], n_rep=args.n_rep, jobs=args.jobs)
    profs = [mlz.profile(w) for w, _ in waves]
    amps = [mlz.amplitude(w) for w, _ in waves]
    t1 = time.time()
    # With --amp-fit the clusters are fitted TOGETHER first: the one scale between the
    # model's microvolts and the file's units is theirs jointly, and every fit after
    # that (atoms, split halves) is made on it.
    ampfit = None
    if args.amp_fit:
        if tab.amp is None:
            raise SystemExit("fiber-morpho localize: --amp-fit needs a table built with amplitudes "
                             "(0.122.0): delete --table or give another path")
        ks = [u for u, (k, a, _) in enumerate(units) if a < 0 and k >= args.amp_min_cluster]
        if len(ks) < 3:
            raise SystemExit(f"fiber-morpho localize: --amp-fit needs at least 3 clusters, found {len(ks)}")
        _, info = mlz.fit_with_amplitude(tab, [profs[u] for u in ks], [amps[u] for u in ks],
                                         rmse_tol=args.amp_rmse_tol, amp_tol=args.amp_tol, jobs=args.jobs)
        ampfit = dict(scale=info["scale"], rmse_tol=args.amp_rmse_tol, amp_tol=args.amp_tol)
        print("amplitude fit: %d clusters, scale %.4g file units per model uV (shape alone: %.4g); "
              "the ratio real / model varies between units by a factor %.2f, shape alone %.2f; "
              "%d iteration(s)%s"
              % (len(ks), info["scale"], info["scale_first"], info["spread"], info["spread_first"],
                 info["n_iter"], "" if info["converged"] else "  [warn] the scale did not settle"))
    fits = ([] if not units else tab.fit_many(profs, jobs=args.jobs) if ampfit is None
            else tab.fit_amp_many(profs, amps, jobs=args.jobs, **ampfit))
    floors = mlz.split_half_floors(tab, [h for _, h in waves], amp_fit=ampfit, jobs=args.jobs)
    rows = [dict(cluster=k, atom=a, chunk=-1 if a < 0 else int(np.median(tmin[i]) // args.chunk_min), n=len(i),
                 **f, floor=float(fl)) for (k, a, i), f, fl in zip(units, fits, floors)]
    t2 = time.time()
    arows = _audit_rows(tab, units, profs, fits, xy, ampfit is not None, jobs=args.jobs) if args.audit else []
    print("  %d populations: averaged in %.1f s, fitted in %.1f s%s, on %d threads"
          % (len(units), t1 - t0, t2 - t1, ", audited in %.1f s" % (time.time() - t2) if args.audit else "",
             cores.workers(args.jobs)))

    # x is LAST: a reader that takes the first ten columns by position keeps working.
    cols = ["cluster", "atom", "chunk", "n", "morphology", "rot", "depth",
            "lateral", "rmse", "floor", "x"]
    if ampfit is not None:
        cols.append("amp_ratio")            # after x, for the same reason
    # NOT `.pos`: in a hippocampus session that extension already means the
    # animal's tracked position, and a file called <session>.pos sitting beside
    # <session>.whl would be read as behavior by anyone scanning the directory.
    # `fk-cpos` is cluster position, in the type slot the convention expects, so
    # session_path builds it and resolve_any can find it.
    out = args.out or nio.session_path(args.base, "fk-cpos", args.group,
                                       variant=args.variant, tag=args.tag)
    with open(out, "w") as fh:
        fh.write("# positions fitted by fiber-morpho localize\n")
        fh.write(f"# probe={_probe_str(args.probe)} channels={args.channels} "
                 f"table={len(tab)} morphologies\n")
        fh.write("# atom=-1 is the whole cluster; floor is that population's own "
                 "split-half resolution in um\n")
        fh.write("# depth: along the shank from the first site; lateral: from the probe face; "
                 "x: across the shank within the probe plane, from the first site\n")
        if ampfit is not None:
            fh.write("# fitted with the amplitude: scale=%.6g file units per model uV, "
                     "rmse_tol=%g, amp_tol=%g; amp_ratio: real amplitude / (scale x the model's "
                     "there), 1 = the size the model gives\n"
                     % (ampfit["scale"], ampfit["rmse_tol"], ampfit["amp_tol"]))
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(
                ("%.4g" % r[c] if isinstance(r[c], float) else str(r[c])) for c in cols) + "\n")
    nc = sum(1 for r in rows if r["atom"] < 0)
    print(f"\nwrote {out}: {nc} clusters, {len(rows)-nc} atoms")
    med = np.median([r["rmse"] for r in rows if r["atom"] < 0])
    mfl = np.median([r["floor"] for r in rows if r["atom"] < 0 and np.isfinite(r["floor"])])
    print(f"  median cluster fit RMSE {med:.4f} ; median resolution {mfl:.1f} um")
    # The edge count is printed on every run, audited or not: it costs nothing
    # and a grid that does not contain the cells is the commonest silent failure.
    gd = tab.grid
    cl_rows = [r for r in rows if r["atom"] < 0]
    for name, col, key in (("depth", 1, "depth"), ("lateral", 2, "lateral"), ("x", 3, "x")):
        if col >= gd.shape[1]:
            continue
        lo, hi = float(gd[:, col].min()), float(gd[:, col].max())
        if hi - lo < 1e-9:
            continue
        ne = sum(1 for r in cl_rows if abs(r[key] - lo) < 1e-9 or abs(r[key] - hi) < 1e-9)
        if ne:
            print(f"  {ne} of {len(cl_rows)} cluster fits sit on the {name} edge of the grid "
                  f"({lo:g}..{hi:g} um)" + ("  [warn] the grid does not contain these cells"
                                           if ne > 0.2 * len(cl_rows) else ""))
    if args.audit:
        mau.write_report(args.audit, arows, header=[
            f"probe={_probe_str(args.probe)} channels={args.channels} "
            f"apical={_towards or '-'} flip_y={args.flip_y or '-'} "
            f"geometry={mau.geometry_signature(xy)}",
            "table: " + " ".join(f"{k}={v}" for k, v in sorted(tab.meta.items())
                                 if k not in ("n_pos",))])
        for ln in mau.summarize_fits(arows, max_rmse=args.max_rmse):
            print(ln)
        print(f"  wrote {args.audit}")

    if not args.split_scan or clc is None:
        return 0
    print("\nwithin-chunk atom splits (two positions in one time window):")
    hit = 0
    for k in sorted(sizes):
        per = {}
        for r in rows:
            if r["cluster"] == k and r["atom"] >= 0:
                per.setdefault(r["chunk"], []).append(r)
        for ch, v in sorted(per.items()):
            if len(v) < 2:
                continue
            v = sorted(v, key=lambda r: -r["n"])[:2]
            sep = mlz.separation(v[0], v[1])
            fl = max([r["floor"] for r in v if np.isfinite(r["floor"])] or [0.0])
            thr = max(3 * fl, args.split_floor)
            if max(v[0]["rmse"], v[1]["rmse"]) > args.max_rmse:
                continue
            if sep > thr:
                hit += 1
                print("  clu %-6d chunk %-4d atoms %d/%d  sep %5.1f um  thr %4.1f"
                      % (k, ch, v[0]["atom"], v[1]["atom"], sep, thr))
    print(f"  {hit} chunk(s) flagged — those clusters hold more than one cell")
    return 0


# ── CLI ─────────────────────────────────────────────────────────────────────
def cmd_identify(args):
    """What each probe geometry can tell apart about a cell (morpho_identify):
    morphology, orientation and position resolved from an average footprint, by
    simulation alone.  Each cell is simulated once and reused for every geometry."""
    cells = []
    for spec in args.cells.split(","):
        c = _load_cell(spec, args.d_lambda, args.max_comp)
        try:
            US, Vt = mid.lowrank_currents(c, mc.Biophys(gna=args.gna, gkdr=args.gkdr), dt=args.dt,
                                          t_stop=args.t_stop, stim=args.stim)
        except ValueError as e:
            print(f"[identify] {spec}: {e}; left out", flush=True)
            continue
        # Labeled by the full spec: two archetype variants share a kind name, and a shared label
        # would make every pair of them "resolved" by definition.
        label = spec if spec.startswith("archetype:") else (getattr(c, "name", "") or spec)
        if any(label == q[0] for q in cells):
            label = f"{label}#{len(cells)}"
        cells.append((label, c, US, Vt))
        print(f"[identify] {cells[-1][0]}: {len(c.mid)} compartments, currents of rank {US.shape[1]}", flush=True)
    if not cells:
        raise SystemExit("fiber-morpho identify: no cell spiked")
    zs = tuple(float(v) for v in args.zs.split(","))
    rots = tuple(float(v) for v in args.rots.split(","))
    saved = {}
    for spec in args.geometries.split(";"):
        g = mpr.geometry(spec.strip())
        grid = mid.position_grid(g, dx=args.dx, dd=args.dd, d_span=args.d_span, zs=zs, rots=rots)
        t0 = time.time()
        table = mid.build(g, cells, grid, r_max=args.r_max, sigma=args.sigma)
        rows, meta = mid.identify(table, g, noise_uv=args.noise_uv, n_spikes=args.n_spikes,
                                  dprime=args.dprime, detect_uv=args.detect, n_test=args.n_test, seed=args.seed,
                                  model_err=args.model_err)
        print(mid.format_summary(g, meta, mid.summarise(rows))
              + f"\n  ({len(grid)} positions x {len(cells)} cells in {time.time() - t0:.0f} s)", flush=True)
        key = g.name.replace("/", "_")
        for k in ("x", "depth", "z", "rot", "amp", "n_cand", "dx", "dd", "dz", "shanks"):
            saved[f"{key}__{k}"] = np.array([r[k] for r in rows], float)
        for k in ("morph_ok", "rot_ok"):
            saved[f"{key}__{k}"] = np.array([r[k] for r in rows], bool)
        saved[f"{key}__name"] = np.array([r["name"] for r in rows])
    if args.out:
        np.savez_compressed(args.out, **saved)
        print(f"[identify] wrote {args.out}")
    return 0


def _common(p):
    p.add_argument("--cells", default="archetype:pyramidal",
                   help="comma-separated morphology paths and/or archetype:<kind>[:k=v,..]")
    p.add_argument("--d-lambda", type=float, default=0.1, dest="d_lambda")
    p.add_argument("--max-comp", type=int, default=2500, dest="max_comp")
    p.add_argument("--dt", type=float, default=0.01, help="ms")
    p.add_argument("--t-stop", type=float, default=14.0, dest="t_stop", help="ms")
    p.add_argument("--stim", type=float, default=6.0, help="somatic pulse, nA")
    p.add_argument("--gna", type=float, default=0.025)
    p.add_argument("--gkdr", type=float, default=0.01)
    p.add_argument("--out", default=None, help="write results .npz here")
    return p


def _probe(p):
    p.add_argument("--probe", default=None, help="NeuroSuite .probe file(s), comma-separated")
    p.add_argument("--channels", default=None, help="global channel ids for the group")
    p.add_argument("--nchan", type=int, default=8, help="fallback octrode site count")
    p.add_argument("--sr", type=float, default=32552.0)
    p.add_argument("--nsamp", type=int, default=42)
    p.add_argument("--peak", type=int, default=21)
    p.add_argument("--sigma", type=float, default=me.SIGMA_DEFAULT, help="S/m")
    p.add_argument("--sdiff-pairs", default=None, dest="sdiff_pairs",
                   help="session sdiffPairs; applies the stderiv transform so simulated "
                        "footprints live in the recorded feature space")
    p.add_argument("--drop-last", type=int, default=0, dest="drop_last",
                   help="also drop the last channel, as SDIFF_PASS does at the PCA stage")
    return p


# ── pack ────────────────────────────────────────────────────────────────────
def _pack_paths(spec):
    import glob
    import os
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if os.path.isdir(part):
            out += sorted(glob.glob(os.path.join(part, "*.swc")))
        else:
            out += sorted(glob.glob(part)) or [part]
    return out


def _layer_from_sidecar(path):
    """Median depth of the whole-cluster rows of a `localize` sidecar."""
    d = []
    with open(path) as fh:
        rows = [ln.rstrip("\n").split("\t") for ln in fh if not ln.startswith("#")]
    h = rows[0]
    for r in rows[1:]:
        r = dict(zip(h, r))
        if r.get("atom") == "-1" and r.get("chunk", "-1") == "-1":
            d.append(float(r["depth"]))
    if not d:
        raise SystemExit(f"fiber-morpho pack: no whole-cluster rows in {path}")
    return float(np.median(d)), len(d)


def _pack_out(args, kind):
    """Where pack writes `kind` (table | cells | npz), or None: the explicit --out-<kind> path, else
    the --out prefix with the suffix of before (table: .seeded.tsv / .summary.tsv, given as `suffix`)."""
    explicit = getattr(args, "out_" + kind, None)
    if explicit:
        return explicit
    if not args.out:
        return None
    return args.out + {"cells": ".cells.tsv", "npz": ".npz"}.get(kind, getattr(args, "_table_suffix", ".tsv"))


def _pack_sources(paths, kinds, default_kind, jobs, cache, what):
    """Simulate, or read the cache when it holds exactly this set."""
    import os
    lab = [mpk.source_label(q) for q in paths]
    kn = [kinds.get(q, default_kind) for q in paths]
    if cache and os.path.exists(cache):
        src = mpk.load_sources(cache, lab, kn)
        if src is not None:
            print(f"  {what}: {len(src)} simulated cells read from {cache}")
            return src
        print(f"  {what}: {cache} holds another set of cells; simulating and replacing it")
    done = [0]

    def prog(i, n):
        if i == n or i - done[0] >= max(1, n // 10):
            done[0] = i
            print(f"  {what}: simulated {i} of {n}", flush=True)
    src = mpk.simulate_sources(paths, kinds=kinds, default_kind=default_kind, jobs=jobs,
                               progress=prog)
    if cache:
        mpk.save_sources(cache, src)
    return src


def _seed_inputs(args, nchan):
    """Whole-cluster rows of the sidecar, mean waveforms and the measured noise sd."""
    import os
    for k in ("base", "group"):
        if getattr(args, k) in (None, ""):
            raise UsageError("fiber-morpho pack: --seed-from needs --base, --group, --variant and --tag: "
                             "the clu the sidecar was fitted on, and its spk")
    with open(args.seed_from) as fh:
        ln = [x.rstrip("\n").split("\t") for x in fh if not x.startswith("#")]
    rows = [dict(zip(ln[0], x)) for x in ln[1:]]
    rows = [r for r in rows if r.get("atom") == "-1" and r.get("chunk", "-1") == "-1"]
    if args.seed_max_rmse is not None:
        n0 = len(rows)
        rows = [r for r in rows if float(r["rmse"]) <= args.seed_max_rmse]
        print(f"  seed: {n0 - len(rows)} of {n0} units have a fit above --seed-max-rmse "
              f"{args.seed_max_rmse:g} and are not placed (they are still counted as sorted)")
    cp = nio.session_path(args.base, "clu", args.group, args.variant, args.tag)
    if not os.path.exists(cp):
        raise SystemExit(f"fiber-morpho pack: no .clu at {cp}")
    pref = nio.prefer_standard() if args.spk_variant == "standard" else [args.spk_variant, ""]
    rs = nio.resolve_input(args.base, "spk", args.group, pref)
    if rs is None:
        raise SystemExit(f"fiber-morpho pack: no .spk.{args.spk_variant} for group {args.group}")
    clu = np.fromfile(cp, dtype=np.int32)[1:]
    spk = np.memmap(rs.path, dtype=np.int16, mode="r").reshape(-1, args.nsamp, nchan)
    if len(spk) != len(clu):
        raise SystemExit(f"fiber-morpho pack: {rs.path} holds {len(spk)} spikes, the clu {len(clu)}")
    waves = {}
    for c in np.unique(clu):
        if c < 2 or fch.is_reserved(c):
            continue
        i = np.flatnonzero(clu == c)
        if len(i) < args.seed_min_spikes:
            continue
        if len(i) > 4000:
            i = i[np.linspace(0, len(i) - 1, 4000).astype(int)]
        waves[int(c)] = np.asarray(spk[i], np.float64).mean(0)
    if args.cov:
        sd = np.sqrt(np.diag(np.load(args.cov))); how = f"the diagonal of {args.cov}"
    else:
        j = np.linspace(0, len(spk) - 1, min(len(spk), 20000)).astype(int)
        sd = mpk.robust_sd(np.asarray(spk[j, 0, :], np.float64))
        how = "the first sample of the spike windows (robust; a little above the true background)"
    return rows, waves, sd, how


def _pack_seeded(args, xy, xc, depth, layer, src, isrc, ilayer, ks):
    """The volume with the sorted units in their fitted places; see cmd_pack."""
    rows, waves, sd, how = _seed_inputs(args, len(xy))
    allsrc = list(src) + list(isrc or [])
    inter_labels = {s_["label"] for s_ in (isrc or [])}
    kn = mpk.seed_units(rows, waves, allsrc, xy, sr=args.sr, lo=args.lo, hi=args.hi, jobs=args.jobs)
    if len(kn["cluster"]) == 0 or not np.isfinite(kn["scale"]):
        raise SystemExit("fiber-morpho pack: no unit of the sidecar has a morphology of this set: give "
                         "--morphologies (and --inter) as localize had them")
    known_snr_all = mpk.trough_snr(np.stack([waves[k] for k in sorted(waves)]), sd)
    print("seeded: %d sorted units, %d of them placed at their fitted position (the others "
          "have no row in the sidecar, or a morphology that is not in this set; they are "
          "counted, not placed); noise sd %.0f..%.0f recording units, from %s"
          % (len(waves), len(kn["cluster"]), sd.min(), sd.max(), how))
    print("  scale: %.1f recording units per model uV (median of real / model amplitude over the "
          "placed units); unit to unit it varies by a factor %.2f"
          % (kn["scale"], kn["scale_spread"]))
    if kn["scale_spread"] > 2.0:
        print("  [warn] the scale varies by more than a factor 2 between units: the fitted "
              "places or the model's amplitudes are off, and every count below moves with it")
    kpos = kn["pos"]
    in_cyl = np.hypot(kpos[:, 0] - xc, kpos[:, 2]) <= args.radius
    rowmorph = {int(r["cluster"]): r["morphology"] for r in rows}
    is_int = np.array([rowmorph[int(c)] in inter_labels for c in kn["cluster"]], bool)
    lay = dict(layer, ever=1.0)
    n_pyr = int(round(mpk.n_expected(lay["density"], args.radius, lay["thickness"]))) - int((in_cyl & ~is_int).sum())
    acc = []
    first = None
    for it in range(int(args.seeds)):
        seed = int(args.seed) + it
        p = mpk.pack(src, xy, lay, radius=args.radius, layer_depth=depth, x_centre=xc,
                     rng=np.random.default_rng(seed), sr=args.sr, lo=args.lo, hi=args.hi,
                     nsamp=args.nsamp, peak=args.nsamp // 2 - 3, shank_clear=args.shank_clear,
                     avoid=kpos, n=n_pyr, jobs=args.jobs)
        if isrc is not None:
            n_int = int(round(mpk.n_expected(ilayer["density"], args.radius, ilayer["thickness"]))) - int((in_cyl & is_int).sum())
            q = mpk.pack(isrc, xy, ilayer, radius=args.radius, layer_depth=depth, x_centre=xc,
                         rng=np.random.default_rng(seed + 100003), population="interneuron",
                         sr=args.sr, lo=args.lo, hi=args.hi, nsamp=args.nsamp,
                         peak=args.nsamp // 2 - 3, shank_clear=args.shank_clear,
                         avoid=np.r_[kpos, p["pos"]], n=n_int, jobs=args.jobs)
            p = mpk.join([p, q])
        fill_snr = mpk.trough_snr(p["W"] * kn["scale"], sd)
        cen = mpk.seeded_census(known_snr_all, fill_snr, ks, args.k_ref)
        # what the cells below the detection level add to the background, in the recording's units
        low = fill_snr < args.k_detect
        share = cen["share"] if np.isfinite(cen["share"]) else 1.0
        bgv = share * np.trace(np.tensordot(p["rate"] * low, p["G"], 1)) * kn["scale"] ** 2
        acc.append((cen, float(bgv / np.sum(sd ** 2))))
        if first is None:
            first = (p, fill_snr, seed)
    sh = np.array([c["share"] for c, _ in acc], float)
    print("over %d packings: with every cell at or above %g sds taken as sorted (%d units; the "
          "packing puts %.1f more there), %.0f %% of the cells fire (+- %.0f)"
          % (len(acc), args.k_ref, acc[0][0]["known_ref"],
             np.mean([c["fill_ref"] for c, _ in acc]), 100 * np.nanmean(sh), 100 * np.nanstd(sh)))
    print("  %-12s %8s %10s %10s %10s" % ("sds", "sorted", "packed", "expected", "missing"))
    out_rows = []
    for b in range(len(acc[0][0]["rows"])):
        r0 = acc[0][0]["rows"][b]
        f = np.array([c["rows"][b]["fill"] for c, _ in acc], float)
        e = np.array([c["rows"][b]["expected"] for c, _ in acc], float)
        m = np.array([c["rows"][b]["missing"] for c, _ in acc], float)
        lab = "%g-%s" % (r0["lo"], "%g" % r0["hi"] if np.isfinite(r0["hi"]) else "")
        print("  %-12s %8d %10.1f %10.1f %7.1f +- %.1f" % (lab, r0["known"], f.mean(), np.nanmean(e),
                                                         np.nanmean(m), np.nanstd(m)))
        out_rows.append((lab, r0["known"], f.mean(), np.nanmean(e), np.nanmean(m), np.nanstd(m)))
    print("  the firing cells below %g sds give %.0f %% of the measured background variance"
          % (args.k_detect, 100 * np.mean([b for _, b in acc])))
    args._table_suffix = ".seeded.tsv"
    o_tab, o_cells, o_npz = (_pack_out(args, k) for k in ("table", "cells", "npz"))
    if o_tab:
        with open(o_tab, "w") as fh:
            fh.write("# sorted: units of the clu; packed: cells placed around them, as if all fired; "
                     "expected: firing share x (sorted + packed); missing: expected - sorted\n")
            fh.write("# scale %.4g recording units per model uV, spread factor %.3g; firing share "
                     "%.4g; k_ref %g; %d packings\n"
                     % (kn["scale"], kn["scale_spread"], np.nanmean(sh), args.k_ref, len(acc)))
            fh.write("sds\tsorted\tpacked\texpected\tmissing\tmissing_sd\n")
            for r in out_rows:
                fh.write("%s\t%d\t%.2f\t%.2f\t%.2f\t%.2f\n" % r)
        p, fill_snr, seed = first
        with open(o_cells or (o_tab + ".cells"), "w") as fh:
            fh.write("# x, depth: from the first site; lateral: from the probe face; snr: trough in "
                     "measured noise sds; amp in recording units.  population known = a sorted "
                     "unit at its fitted place (cluster in the morphology column's neighbor)\n")
            fh.write("population\tcluster\tmorphology\tx\tdepth\tlateral\tamp\tsnr\n")
            ks_ = mpk.trough_snr(kn["W"], sd)
            for i, c in enumerate(kn["cluster"]):
                fh.write("known\t%d\t%s\t%.1f\t%.1f\t%.1f\t%.1f\t%.2f\n"
                         % (c, rowmorph[int(c)], kpos[i, 0], kpos[i, 1], kpos[i, 2],
                            kn["amp_real"][i], ks_[i]))
            for i in range(len(p["pos"])):
                fh.write("%s\t-1\t%s\t%.1f\t%.1f\t%.1f\t%.1f\t%.2f\n"
                         % (p["population"][i], p["morphology"][i], p["pos"][i, 0], p["pos"][i, 1],
                            p["pos"][i, 2], p["amp"][i] * kn["scale"], fill_snr[i]))
        np.savez_compressed(o_npz or (o_tab + ".npz"), W=(p["W"] * kn["scale"]).astype(np.float32),
                            pos=p["pos"], snr=fill_snr, known_pos=kpos, known_cluster=kn["cluster"],
                            scale=kn["scale"], noise_sd=sd, site_xy=xy)
        print(f"  wrote {o_tab}, {o_cells or (o_tab + '.cells')} and {o_npz or (o_tab + '.npz')} "
              f"(cells of seed {seed}; W in recording units)")
    return 0


def cmd_pack(args):
    """Fill the layer around the shank with cells and say what the probe should record.

    Prints, per random packing and on average: how many cells stand k sds out of the
    background, how many of them have a look-alike, how far away they are, where the
    background comes from, and -- with --cov -- how the model's covariance across
    the sites compares with a measured one.  No verdict is printed.
    """
    _session_fill(args, "pack", 32, filt=True)
    xy, _towards = _orientation(args, "pack")
    print(_orientation_line(args, xy, _towards))
    geo = mau.geometry_report(xy, np.array([0.0]))
    xc = geo["x_centre"]
    if args.layer not in mpk.LAYERS:
        raise SystemExit(f"fiber-morpho pack: unknown --layer {args.layer}; known: {', '.join(mpk.LAYERS)}")
    layer = dict(mpk.LAYERS[args.layer])
    for k in ("density", "thickness", "min_dist", "rate_median", "rate_sigma", "active", "ever"):
        if getattr(args, k) is not None:
            layer[k] = float(getattr(args, k))
    if not (0 < layer["active"] <= 1 and 0 < layer["ever"] <= 1):
        raise UsageError("fiber-morpho pack: --active and --ever-active are shares in (0, 1]")
    if args.layer_from:
        depth, nrow = _layer_from_sidecar(args.layer_from)
        print(f"layer centre {depth:g} um beyond the first site: the median depth of {nrow} "
              f"clusters in {args.layer_from}")
    elif args.layer_depth is not None:
        depth = float(args.layer_depth)
    else:
        raise SystemExit("fiber-morpho pack: give --layer-depth or --layer-from")
    pkinds = {}
    if args.contract:
        rep = mpkg.require(mpkg.check(args.morphologies, args.contract, min_cells=args.min_cells),
                           args.contract_mode, "pack")
        paths, pkinds = list(rep["paths"]), dict(rep["kinds"])
    else:
        paths = _pack_paths(args.morphologies)
    if not paths:
        raise SystemExit(f"fiber-morpho pack: no .swc under {args.morphologies}")
    n_exp = mpk.n_expected(layer["density"], args.radius, layer["thickness"])
    print("pack: %s, %.0f somata/mm3 in a band %g um thick, radius %g um around the shank "
          "(x center %+.0f um) -> %.0f cells; session rates log-normal, median %g Hz; %g %% "
          "of them on at any moment, %g %% ever; filter %g Hz; %d morphologies on preset %s"
          % (args.layer, layer["density"], layer["thickness"], args.radius, xc, n_exp,
             layer["rate_median"], 100 * layer["active"], 100 * layer["ever"], args.lo,
             len(paths), args.kind))
    for w in geo["warnings"]:
        if "upside" in w or "apical" in w:
            print("  [warn] " + w)
    src = _pack_sources(paths, pkinds, args.kind, args.jobs,
                        args.cache + ".pyr.npz" if args.cache else None, "pyramidal")
    isrc = ilayer = None
    if args.inter:
        ipaths = _pack_paths(args.inter)
        ikinds = {}
        if args.inter_contract:
            rep = mpkg.require(mpkg.check(args.inter, args.inter_contract, manifest=args.inter_manifest,
                                          min_cells=args.inter_min_cells),
                               args.contract_mode, "pack")
            ipaths, ikinds = list(rep["paths"]), dict(rep["kinds"])
        elif args.inter_manifest:
            ikinds, unk = mfe.kinds_from_manifest(args.inter_manifest, ipaths, default=None)
            dropped = len(ipaths) - len(ikinds)
            ipaths = [q for q in ipaths if q in ikinds]
            if dropped:
                print(f"  interneurons: {dropped} files are not in the manifest or have a "
                      "cell type without a preset; left out")
        if not ipaths:
            raise SystemExit(f"fiber-morpho pack: no interneuron .swc under {args.inter}")
        ilayer = dict(mpk.LAYERS["ca1-interneurons"])
        for k, a in (("density", "inter_density"), ("thickness", "inter_thickness"),
                     ("rate_median", "inter_rate_median"), ("rate_sigma", "inter_rate_sigma")):
            if getattr(args, a) is not None:
                ilayer[k] = float(getattr(args, a))
        from collections import Counter
        kc = Counter(ikinds.get(q, args.inter_kind) for q in ipaths)
        print("  interneurons: %.0f somata/mm3 in a band %g um thick -> %.0f cells; median %g Hz, "
              "always on; %d morphologies (%s)"
              % (ilayer["density"], ilayer["thickness"],
                 mpk.n_expected(ilayer["density"], args.radius, ilayer["thickness"]),
                 ilayer["rate_median"], len(ipaths),
                 ", ".join(f"{k} {v}" for k, v in kc.most_common())))
        isrc = _pack_sources(ipaths, ikinds, args.inter_kind, args.jobs,
                             args.cache + ".inter.npz" if args.cache else None, "interneurons")
    if args.seed_from:
        return _pack_seeded(args, xy, xc, depth, layer, src, isrc, ilayer,
                            [float(v) for v in args.levels.split(",")])
    match = None
    if args.match:
        try:
            a, b = args.match.split("@")
            match = (int(a), float(b))
        except ValueError:
            raise UsageError("fiber-morpho pack: --match is N@K, e.g. 14@10: N units reach K sds") from None
    Cm = None
    if args.cov:
        Cm = np.load(args.cov)
        if Cm.shape != (len(xy), len(xy)):
            raise SystemExit(f"fiber-morpho pack: --cov is {Cm.shape}, the group has {len(xy)} channels")
    ks = [float(v) for v in args.levels.split(",")]
    cols = (["seed", "cells", "extra_sd", "bg_cell_sd"] + ["n_ge_%g" % k for k in ks]
            + (["inter_ge_%g" % k for k in ks] + ["bg_inter_share"] if isrc is not None else [])
            + ["detectable", "lookalike", "dist_med", "dist_max", "nn_d_med", "snr_max",
               "bg_swing_cv"]
            + (["cov_shape_r", "cov_cell_share", "cov_r2"] if Cm is not None else []))
    rows = []
    for it in range(int(args.seeds)):
        seed = int(args.seed) + it
        p = mpk.pack(src, xy, layer, radius=args.radius, layer_depth=depth, x_centre=xc,
                     rng=np.random.default_rng(seed), sr=args.sr, lo=args.lo, hi=args.hi,
                     nsamp=args.nsamp, peak=args.nsamp // 2 - 3,
                     shank_clear=args.shank_clear, jobs=args.jobs)
        if isrc is not None:
            q = mpk.pack(isrc, xy, ilayer, radius=args.radius, layer_depth=depth, x_centre=xc,
                         rng=np.random.default_rng(seed + 100003), population="interneuron",
                         sr=args.sr, lo=args.lo, hi=args.hi, nsamp=args.nsamp,
                         peak=args.nsamp // 2 - 3, shank_clear=args.shank_clear, jobs=args.jobs)
            p = mpk.join([p, q])
        extra = float(args.extra_sd)
        if match is not None:
            extra = mpk.calibrate_floor(p["W"], p["V"], p["rate"], args.sr, match[0], match[1],
                                        args.k_detect)
            if not np.isfinite(extra):
                print(f"  seed {seed}: fewer than {match[0]} cells reach {match[1]:g} sds even "
                      "without extra noise; skipped")
                continue
        sd, C, det, hit = mpk.solve_noise(p, args.sr, extra, args.k_detect)
        if not np.all(sd > 0):
            print(f"  seed {seed}: no background is left once the detectable cells are taken "
                  "out (every cell is detectable). Independent cells alone do not make the "
                  "background: give --extra-sd, or --match N@K from the recording")
            continue
        cen = mpk.census(p["W"], sd, args.k_detect, args.d_min)
        det = cen["detectable"]
        bg = np.sqrt(np.trace(np.tensordot(p["rate"] * ~det, p["G"], 1)) / len(xy))
        # the background from moment to moment: the cells' part swings, the rest does not
        mom = mpk.moments(p["G"], p["rate"], p["active"], 400, np.random.default_rng(seed), ~det)
        tot = len(xy) * (bg ** 2 + extra ** 2)
        swing = float(np.std(mom) * len(xy) * bg ** 2 / tot) if tot > 0 else float("nan")
        row = dict(seed=seed, cells=len(p["pos"]), extra_sd=extra, bg_cell_sd=bg,
                   detectable=int(det.sum()), lookalike=int((det & ~cen["separable"]).sum()),
                   dist_med=float(np.median(p["dist"][det])) if det.any() else float("nan"),
                   dist_max=float(p["dist"][det].max()) if det.any() else float("nan"),
                   nn_d_med=float(np.nanmedian(cen["nn_d"])) if det.sum() > 1 else float("nan"),
                   snr_max=float(cen["snr"].max()), bg_swing_cv=swing)
        isin = p["population"] == "interneuron"
        for k in ks:
            row["n_ge_%g" % k] = int((cen["snr"] >= k).sum())
            if isrc is not None:
                row["inter_ge_%g" % k] = int(((cen["snr"] >= k) & isin).sum())
        if isrc is not None:
            ti = np.trace(np.tensordot(p["rate"] * ~det * isin, p["G"], 1))
            ta = np.trace(np.tensordot(p["rate"] * ~det, p["G"], 1))
            row["bg_inter_share"] = float(ti / ta) if ta > 0 else float("nan")
        if Cm is not None:
            Call = np.tensordot(p["rate"], p["G"], 1)
            f = mpk.fit_cov(Call, Cm)
            row.update(cov_shape_r=mpk.compare_cov(Call, Cm)["shape_r"],
                       cov_cell_share=f["cell_share"], cov_r2=f["r2"])
        rows.append(row)
        if it == 0:
            for ln in mpk.summarize(p, cen, sd, C, args.sr, args.d_min):
                print("  seed %d: %s" % (seed, ln))
            if _pack_out(args, "cells"):
                mpk.write_cells(_pack_out(args, "cells"), p, cen)
            if _pack_out(args, "npz"):
                np.savez_compressed(_pack_out(args, "npz"), W=p["W"], pos=p["pos"], rate=p["rate"],
                                    snr=cen["snr"], cov=C, site_xy=xy)
                print(f"  wrote {_pack_out(args, 'cells')} and {_pack_out(args, 'npz')} (seed {seed})")
    if not rows:
        return 1
    print("over %d packings (mean +- sd):" % len(rows))
    for c in cols[2:]:
        v = np.array([r[c] for r in rows], float)
        print("  %-16s %8.2f +- %.2f" % (c, np.nanmean(v), np.nanstd(v)))
    args._table_suffix = ".summary.tsv"
    if _pack_out(args, "table"):
        with open(_pack_out(args, "table"), "w") as fh:
            fh.write("# extra_sd, bg_cell_sd: uV of the MODEL; n_ge_K: cells whose trough is at "
                     "least K background sds (inter_ge_K: the interneurons among them); "
                     "lookalike: detectable cells with d' < %g to another\n" % args.d_min)
            fh.write("# bg_swing_cv: sd over moments of the background variance, as a share of "
                     "its mean (cells on and off; the extra noise is taken as steady)\n")
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join(("%.4g" % r[c]) if isinstance(r[c], float) else str(r[c])
                                   for c in cols) + "\n")
        print(f"  wrote {_pack_out(args, 'table')}")
    return 0


def cmd_clu(args):
    """fiber-morpho clu: morpho_clu.run on a localize sidecar."""
    cpos = args.cpos or nio.session_path(args.base, "fk-cpos", args.group, variant=args.variant, tag=args.tag)
    try:
        mcl.run(args.base, args.group, args.variant, args.tag, cpos, args.tol, args.place_amp_tol,
                args.place_max_rmse, args.out)
    except mcl.MorphoCluError as e:
        raise SystemExit(f"fiber-morpho clu: {e}") from None
    return 0


class TooFewUnits(SystemExit):
    """The sort has too few placed units for a drift: nothing is wrong with the files.  fiber-morpho-drift goes on
    without a table where FK_MORPHO_MISSING is skip."""


def cmd_drift(args):
    """fiber-morpho drift: the shank's movement along its axis from the units' fitted cells
    (morpho_drift)."""
    import os
    try:
        from . import morpho_drift as mdr
    except ImportError:                                   # pragma: no cover
        import morpho_drift as mdr
    _session_fill(args, "drift", 32, filt=True)
    if args.lo is None:
        args.lo = 800.0
    if args.hi is None:
        args.hi = 1e9
    if not args.channels or not args.probe:
        raise SystemExit("fiber-morpho drift: no channels or probe: give --channels and --probe, or a <base>.yaml that has them")
    xy, _tw = _orientation(args, "drift")
    print(_orientation_line(args, xy, _tw))
    cpos = args.cpos or nio.session_path(args.base, "fk-cpos", args.group, variant=args.variant, tag=args.tag)
    if not os.path.exists(cpos):
        raise SystemExit(f"fiber-morpho drift: no localize sidecar {cpos}: run fiber-morpho localize first")
    with open(cpos, encoding="utf-8") as fh:
        ln = [x.rstrip("\n").split("\t") for x in fh if not x.startswith("#") and x.strip()]
    rows = [dict(zip(ln[0], x)) for x in ln[1:]]
    rows = [r for r in rows if r.get("atom") == "-1" and r.get("chunk", "-1") == "-1" and "morphology" in r]
    for r in rows:
        for k in ("depth", "lateral", "rmse"):
            r[k] = float(r[k])
        r["x"] = float(r.get("x", 0) or 0); r["rot"] = float(r.get("rot", 0) or 0); r["n"] = int(r["n"])
    cp = nio.session_path(args.base, "clu", args.group, args.variant, args.tag)
    if not os.path.exists(cp):
        raise SystemExit(f"fiber-morpho drift: no .clu at {cp}")
    clu = np.fromfile(cp, dtype=np.int32)[1:]
    rr = nio.resolve_any(args.base, "res", args.group, preferred=args.variant)
    rs = nio.resolve_input(args.base, "spk", args.group, nio.prefer_standard())
    if rr is None or not rr.found or not rs.found:
        raise SystemExit(f"fiber-morpho drift: no .res or raw .spk for group {args.group}")
    res = np.fromfile(rr.path, dtype=np.int64)
    nchan = len(args.channels.split(","))
    spk = np.memmap(rs.path, dtype=np.int16, mode="r").reshape(-1, args.nsamp, nchan)
    if not (len(res) == len(clu) == len(spk)):
        raise SystemExit(f"fiber-morpho drift: .res {len(res)}, .clu {len(clu)}, .spk {len(spk)} rows: not one sort")
    clean = _clean_only(args, clu, res, spk)
    if clean is not None:
        clu = np.where(clean, clu, 0)
    keep = [r for r in rows if int(r["cluster"]) > 1 and r["rmse"] <= args.max_rmse      # 0 / 1: the noise clusters
            and int((clu == int(r["cluster"])).sum()) >= args.min_unit_spikes]
    print(f"drift: {len(keep)} of {len(rows)} fitted units with rmse <= {args.max_rmse:g} and >= "
          f"{args.min_unit_spikes} spikes: {', '.join(r['cluster'] for r in keep)}")
    if len(keep) < 4:
        raise TooFewUnits("fiber-morpho drift: fewer than 4 units to fit: the halves that measure the noise need 2 each")
    cache = fml_names(args)["cache"]
    if args.morphologies:
        src = _pack_sources(_pack_paths(args.morphologies), {}, args.kind, args.jobs, cache + ".pyr.npz", "pyramidal")
        if args.inter:
            src = list(src) + list(_pack_sources(_pack_paths(args.inter), {}, args.inter_kind, args.jobs,
                                                 cache + ".inter.npz", "interneurons"))
    else:
        src = []
        for ext in (".pyr.npz", ".inter.npz"):
            if os.path.exists(cache + ext):
                src += list(mpk.load_sources(cache + ext))
        if not src:
            raise SystemExit(f"fiber-morpho drift: no simulated cells at {cache}.pyr.npz: give --morphologies (as localize "
                             "had them), or run fiber-morpho pack, which keeps them there")
    dgrid = np.arange(-args.range, args.range + args.dstep / 2, args.dstep)
    dM = mdr.model_changes(src, keep, xy, dgrid, args.sr, args.lo, args.hi, args.nsamp)
    miss = [r["cluster"] for r in keep if int(r["cluster"]) not in dM]
    if miss:
        print(f"  [warn] no simulated cell for the morphology of {', '.join(miss)}: left out")
    units = [mdr.Unit(c, res[clu == c] / args.sr, np.flatnonzero(clu == c), spk, dM[c]) for c in sorted(dM)]
    T = float(res.max()) / args.sr
    scales = tuple(float(v) for v in args.scales.split(","))
    try:
        if args.refit > 0:
            grid = mpl.build_grid(src, xy, lo=args.lo, hi=args.hi, jobs=args.jobs)
            print(f"drift: places from all times: {len(grid.entries)} x {len(grid.depths)} places of {len(src)} cells")
            x, sd, q, cnt, noise = mdr.refit(units, grid, spk, T, dgrid, scales, args.min_spikes, args.refit)
        else:
            x, sd, q, cnt, noise = mdr.run(units, T, dgrid, scales, args.min_spikes)
    except mdr.DriftError as e:
        raise SystemExit(f"fiber-morpho drift: {e}") from None
    out = args.out or nio.session_path(args.base, "morpho-drift", args.group, variant=args.variant, tag=args.tag) + ".tsv"
    head = [f"fiber-morpho drift of {os.path.basename(args.base)} group {args.group}, {args.variant}.{args.tag}",
            f"units: {', '.join(str(u.cluster) for u in units)} (sidecar {os.path.basename(cpos)})",
            f"filter {args.lo:g}..{args.hi:g} Hz; shifts {dgrid[0]:g}..{dgrid[-1]:g} um step {args.dstep:g}",
            "scales (s): noise variance of one half of the units, um^2 (median units per window, windows): "
            + "; ".join(f"{s:g}: {noise[s][0]:.2f} ({noise[s][1]:g}, {noise[s][2]})" for s in scales),
            f"random-walk step variance {q:.3g} um^2 per {min(scales):g} s (marginal likelihood)",
            "shift: + = the cells sit further from the first site than on average",
            mdr.SITES_HEAD + ",".join(f"{v:.3f}" for v in xy[:, 1])]
    mdr.write_table(out, x, sd, cnt, min(scales), head)
    mv = mpl.moves_path(out)
    if os.path.exists(mv):                                # an earlier table's
        os.remove(mv)
    if args.refit > 0:                                    # every cluster's own amplitudes at every shift, for fiber-autosort
        edges = np.append(np.arange(0.0, T, 300.0), T + 1.0)
        mid = 0.5 * (edges[:-1] + np.minimum(edges[1:], T))
        d = x[np.minimum((mid // min(scales)).astype(int), len(x) - 1)]
        ids, cn = np.unique(clu, return_counts=True)
        o = np.argsort(clu, kind="stable")
        at = np.searchsorted(clu[o], ids)
        fits = {}
        for c, k, i in zip(ids.tolist(), cn.tolist(), at.tolist()):
            if c < 2 or fch.is_reserved(c) or k < 30:
                continue
            r = np.sort(o[i:i + k])
            amp, n = mpl.amplitudes(spk, r, res[r] / args.sr, edges, min_n=15 if k >= 400 else 5)
            if (n > 0).any():
                f = mpl.fit_place(grid, amp, n, d)
                if f.misfit <= args.max_misfit:
                    fits[c] = f
        if fits:
            mpl.write_moves(mv, fits, dict(zip(ids.tolist(), cn.tolist())))
            print(f"drift: {len(fits)} clusters with a fixed place -> {mv}")
    print(f"drift: {x.min():+.1f}..{x.max():+.1f} um about the mean; posterior sd median {np.median(sd):.2f} um; "
          f"step variance {q:.3g} um^2 per {min(scales):g} s")
    print(f"wrote {out}")
    return 0


def fml_names(args):
    root = nio.parse_signal_base(args.base)[0]
    return dict(cache=nio.session_path(root, "morpho-src", args.group))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="fiber-morpho",
        description="Biophysical modeling of spike-waveform variance across "
                    "hippocampal neuron morphologies.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = _probe(_common(sub.add_parser("variance", help="waveform variance decomposition")))
    v.add_argument("--depths", default="0,40,80",
                   help="soma depth relative to site 0, um")
    v.add_argument("--laterals", default="20,40,70", help="soma distance from shank plane, um")
    v.add_argument("--rotations", default="0,90", help="rotation about the depth axis, deg")
    v.add_argument("--ka-scales", default="0.5,1.0,2.0", dest="ka_scales")
    v.add_argument("--spike-thresh", type=float, default=-10.0, dest="spike_thresh")
    v.set_defaults(func=cmd_variance)

    b = _common(sub.add_parser("bap", help="back-propagation profile"))
    b.add_argument("--ka-scales", default="0.25,1.0,4.0", dest="ka_scales")
    b.set_defaults(func=cmd_bap)

    i = _common(sub.add_parser("input", help="laminar afferent map"))
    i.add_argument("--post", default="pyramidalcell")
    i.add_argument("--bezaire", default=None,
                   help="regenerate from a checkout's datasets/ instead of the shipped table")
    i.set_defaults(func=cmd_input)

    s = _probe(_common(sub.add_parser("state", help="pathway drive vs drift, in cosine units")))
    s.add_argument("--post", default="pyramidalcell")
    s.add_argument("--pathways", default="ca3cell,eccell,olmcell,pvbasketcell")
    s.add_argument("--ka", type=float, default=1.0)
    s.add_argument("--depth", type=float, default=40.0)
    s.add_argument("--lateral", type=float, default=30.0)
    s.add_argument("--syn-time", type=float, default=1.5, dest="syn_time",
                   help="ms; synaptic input precedes the somatic spike")
    s.add_argument("--active-fraction", type=float, default=0.1, dest="active_fraction",
                   help="fraction of a pathway's synapses co-active in one event")
    s.add_argument("--drift", default="2,5,10,20", help="calibration displacements, um")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_state)

    e = _probe(_common(sub.add_parser("envelope",
                                      help="build the physiological merge envelope")))
    e.add_argument("--patterns",
                   default="single,burst4_4,burst4_6,burst3_10,tonic_50_5,recover_4_150",
                   help="ISI patterns to pool")
    e.add_argument("--positions", default="20/25,40/30,60/45",
                   help="probe placements as depth/lateral in um")
    e.add_argument("--na-ar", default="1.0,0.5", dest="na_ar",
                   help="Na slow-inactivation floors to pool")
    e.add_argument("--plateaus", default="0.0,1.0",
                   help="burst plateau currents (nA); a stand-in for dendritic Ca")
    e.add_argument("--detect", type=float, default=50.0,
                   help="detection threshold in uV — this BOUNDS the envelope")
    e.add_argument("--v-thresh", type=float, default=0.0, dest="v_thresh",
                   help="somatic mV a stimulus must reach to count as a spike")
    e.add_argument("--q", type=float, default=0.99, help="envelope quantile")
    e.add_argument("--nbin", type=int, default=8)
    e.set_defaults(func=cmd_envelope, t_stop=None)

    g = sub.add_parser("gate", help="apply an envelope to candidate merge pairs")
    g.add_argument("--envelope", required=True, help="npz written by `envelope`")
    g.add_argument("--templates", required=True,
                   help="npz holding a (nunit, nsamp, nchan) template array")
    g.add_argument("--key", default=None, help="array name inside --templates")
    g.add_argument("--labels", default=None, help="array of unit labels inside --templates")
    g.set_defaults(func=cmd_gate)

    sh = _probe(_common(sub.add_parser("shape",
                                       help="shape-only variance at matched amplitude "
                                            "(the intra-chunk over-merge bound)")))
    sh.add_argument("--types", default="pyramidal,pvbasket,bistratified,ngf",
                    help="CA1 cell types from morpho_chan_ca1.CA1_TYPES")
    sh.add_argument("--patterns", default="single,burst4_4,burst4_6,burst3_10,tonic_50_5")
    sh.add_argument("--positions", default="20/25,40/30,60/45")
    sh.add_argument("--drive-pathways", default="ca3cell,eccell", dest="drive_pathways",
                    help="afferent pathways to vary dendritic state with ('' for none)")
    sh.add_argument("--drive-fractions", default="0.01,0.02", dest="drive_fractions")
    sh.add_argument("--match", type=float, default=1.05,
                    help="max amplitude ratio counted as 'matched amplitude'")
    sh.add_argument("--threshold", type=float, default=0.90,
                    help="the sort's operating cosine threshold, for comparison")
    sh.add_argument("--na-ar", type=float, default=0.5, dest="na_ar")
    sh.add_argument("--detect", type=float, default=50.0)
    sh.add_argument("--v-thresh", type=float, default=0.0, dest="v_thresh")
    sh.set_defaults(func=cmd_shape)

    va = sub.add_parser("validate", help="confront the model with a curated sort")
    va.add_argument("--base", required=True, help="session base path (no extension)")
    va.add_argument("--group", type=int, required=True)
    va.add_argument("--variant", default="", help="method token, e.g. stderiv.C5.D34")
    va.add_argument("--tag", default="", help="fiber stage, e.g. anchor_linked")
    va.add_argument("--nsamp", type=int, default=42)
    va.add_argument("--nchan", type=int, default=8)
    va.add_argument("--sr", type=float, default=32552.0)
    va.add_argument("--main", type=int, default=None,
                    help="the accepted cluster; default is the largest")
    va.add_argument("--fragments", default=None,
                    help="explicit candidate ids; default is neighbors by id")
    va.add_argument("--neighbours", type=int, default=16,
                    help="id distance from --main to sweep when --fragments is absent")
    va.add_argument("--min-spikes", type=int, default=8, dest="min_spikes")
    va.add_argument("--nblock", type=int, default=6, help="time blocks for the budget")
    va.add_argument("--window-ms", type=float, default=10.0, dest="window_ms")
    va.add_argument("--ref-ms", type=float, default=2.0, dest="ref_ms")
    va.add_argument("--recovery", type=int, default=1)
    va.add_argument("--out", default=None)
    va.set_defaults(func=cmd_validate)

    sp = _probe(_common(sub.add_parser("span",
                                       help="model-predicted within-cell span per cell type")))
    sp.add_argument("--pca", required=True, help="the session's PCAE .pca basis")
    sp.add_argument("--patterns", default="single,burst4_4,burst4_6,burst3_10,tonic_50_5")
    sp.add_argument("--drive-pathways", default="ca3cell,eccell", dest="drive_pathways")
    sp.add_argument("--drive-fractions", default="0.01,0.02", dest="drive_fractions")
    sp.add_argument("--depth", type=float, default=40.0)
    sp.add_argument("--lateral", type=float, default=30.0)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_span)

    idf = _common(sub.add_parser("identify",
                                 help="what a probe geometry can tell apart: morphology, orientation and "
                                      "position from an average footprint (Buzsaki64 vs Neuropixels 2.0)"))
    idf.add_argument("--geometries", default="buzsaki64;np2-4shank-96x4;np2-4shank-384",
                     help="';'-separated built-in names (" + ", ".join(mpr.BUILTIN) + ") or .probe paths")
    idf.add_argument("--noise-uv", type=float, default=10.0, dest="noise_uv",
                     help="noise of one spike's window on a site, uV (default 10)")
    idf.add_argument("--n-spikes", type=int, default=2000, dest="n_spikes",
                     help="spikes in the average (default 2000)")
    idf.add_argument("--dprime", type=float, default=3.0,
                     help="two footprints differing by less than this many noise units are indistinguishable")
    idf.add_argument("--model-err", type=float, default=0.0, dest="model_err",
                     help="norm of the model's own mismatch on the normalized profile (default 0 = noise only; "
                          "~0.03 is what morphology.md measures on 8 channels)")
    idf.add_argument("--detect", type=float, default=50.0, help="largest site must reach this, uV (default 50)")
    idf.add_argument("--n-test", type=int, default=300, dest="n_test", help="entries taken as the truth")
    idf.add_argument("--dx", type=float, default=10.0, help="x step of the position grid, um (default 10)")
    idf.add_argument("--dd", type=float, default=10.0, help="depth step, um (default 10)")
    idf.add_argument("--d-span", type=float, default=100.0, dest="d_span",
                     help="depth range around the center, um (default 100)")
    idf.add_argument("--zs", default="10,20,30,40,50,60,70,80,90,100", help="distances from the probe plane, um")
    idf.add_argument("--rots", default="0,90,180,270", help="rotations about the depth axis, deg")
    idf.add_argument("--r-max", type=float, default=350.0, dest="r_max", help="sites farther than this see nothing, um")
    idf.add_argument("--sigma", type=float, default=me.SIGMA_DEFAULT, help="S/m")
    idf.add_argument("--seed", type=int, default=0)
    idf.set_defaults(func=cmd_identify)

    lz = sub.add_parser("localize", help="fit positions to clusters/atoms; write a sidecar")
    lz.add_argument("--base", required=True); lz.add_argument("--group", type=int, required=True)
    lz.add_argument("--variant", default=""); lz.add_argument("--tag", default="")
    lz.add_argument("--probe", default=None,
                    help="probe file; default: the one(s) <base>.yaml names")
    lz.add_argument("--channels", default=None,
                    help="global channel ids of the group; default: from <base>.yaml")
    lz.add_argument("--morphologies", default=None,
                    help="directory, glob, or comma-separated list of .swc files")
    lz.add_argument("--table", default=None, help="cache the position table here (reused)")
    lz.add_argument("--jobs", type=int, default=-1,
                    help="processes for the table build (one per morphology at most) and threads for the "
                         "averages and the fits; -1 = all cores.  The result does not depend on it")
    lz.add_argument("--kind", default="pvbasket",
                    help="fallback preset; --manifest overrides it per morphology")
    lz.add_argument("--manifest", action="append", default=None,
                    help="morphologies.tsv; repeatable, one per morphology directory. "
                         "Biophysics is inferred from its cell_type column")
    lz.add_argument("--allow-unmanifested", action="store_true", dest="allow_unmanifested",
                    help="include .swc files absent from every manifest, on --kind; "
                         "by default they are dropped as fetch-gate rejects")
    lz.add_argument("--strict-kind", action="store_true", dest="strict_kind",
                    help="refuse rather than fall back to --kind for unmapped cells")
    lz.add_argument("--spk-variant", default="standard", dest="spk_variant",
                    help="waveform variant to localize on; MUST be untransformed")
    lz.add_argument("--lineage", default=None,
                    help="cleaning codes of the recording, as the ndm pipeline names it: e = <base>-e "
                         "(EMG removed), es1 = <base>-es1; --base is then the root session")
    lz.add_argument("--contract", default=None,
                    help="hold --morphologies (one package directory with its morphologies.tsv) to a "
                         "contract, e.g. ca1-pyramidal: the manifest's cells and presets are used, a "
                         "mixed or too small package is refused.  Default: none, any files on --kind")
    lz.add_argument("--contract-mode", default="strict", choices=("strict", "warn", "off"),
                    dest="contract_mode", help="a broken contract stops the run, warns, or is not checked")
    lz.add_argument("--min-cells", type=int, default=None, dest="min_cells",
                    help="usable cells the contract asks for (default: the contract's own)")
    lz.add_argument("--apical", choices=("tip", "surface"), default=None,
                    help="where the apical dendrites point along the shank: tip = towards the "
                         "probe tip (dorsal CA1 entered from above), surface = towards the top "
                         "site (neocortex).  For probe files with y as the height above the tip; "
                         "use this instead of --flip-y")
    lz.add_argument("--flip-y", default=None, dest="flip_y",
                    help="probe indices (position in --probe) whose shanks are mirrored top "
                         "to bottom, e.g. 0; default: FIBER_PROBE_FLIP_Y.  Needed for a "
                         ".probe whose y is the height above the tip, top site first: the "
                         "model's apical axis is +y and the soma lies --depth beyond the "
                         "first site")
    lz.add_argument("--audit", default=None,
                    help="write a per-cluster audit here: grid edges, the best other "
                         "morphology, a point source on the same profile, both profiles")
    lz.add_argument("--audit-cells", default=None, dest="audit_cells",
                    help="simulate every morphology once more with the voltage recorded and "
                         "write what the spike is (amplitude, width, sizes, flags); needs "
                         "--morphologies also with a cached table")
    lz.add_argument("--force-table", action="store_true", dest="force_table",
                    help="fit against a cached table built on another site geometry")
    lz.add_argument("--rotations", default="0,90,180,270")
    lz.add_argument("--depth-min", type=float, default=0.0, dest="depth_min")
    lz.add_argument("--depth-max", type=float, default=200.0, dest="depth_max")
    lz.add_argument("--lat-min", type=float, default=2.5, dest="lat_min")
    lz.add_argument("--lat-max", type=float, default=70.0, dest="lat_max")
    lz.add_argument("--step", type=float, default=2.5)
    lz.add_argument("--x-min", type=float, default=0.0, dest="x_min",
                    help="soma offset ACROSS the shank within the probe plane, measured from "
                         "the first site like depth; low end (um)")
    lz.add_argument("--x-max", type=float, default=0.0, dest="x_max",
                    help="high end; default 0 = the first site's column only, as every table "
                         "before 0.117.0.  On a probe with staggered sites give a range around "
                         "the shank's center (printed in the geometry line): the table grows by "
                         "the number of offsets")
    lz.add_argument("--x-step", type=float, default=10.0, dest="x_step")
    lz.add_argument("--amp-fit", action="store_true", dest="amp_fit",
                    help="fit the SIZE of each unit as well as its shape: one scale between "
                         "the model's microvolts and the file's units is found over all "
                         "clusters, and a position must then give the unit's amplitude too. "
                         "Without it (default) only the normalized profile is fitted, and the "
                         "distance from the probe is weakly constrained")
    lz.add_argument("--amp-tol", type=float, default=1.5, dest="amp_tol",
                    help="--amp-fit: a size off by this factor weighs as much as ...")
    lz.add_argument("--amp-rmse-tol", type=float, default=0.03, dest="amp_rmse_tol",
                    help="--amp-fit: ... a shape error of this RMSE")
    lz.add_argument("--amp-min-cluster", type=int, default=2, dest="amp_min_cluster",
                    help="--amp-fit: clusters below this number (0 artifacts, 1 noise) do not "
                         "set the scale; they are still fitted on it")
    lz.add_argument("--nsamp", type=int, default=None,
                    help="samples per spike; default: from <base>.yaml, else 42")
    lz.add_argument("--nchan", type=int, default=None, help="default: the number of --channels")
    lz.add_argument("--sr", type=float, default=None, help="default: from <base>.yaml, else 32552")
    lz.add_argument("--min-spikes", type=int, default=150, dest="min_spikes")
    lz.add_argument("--min-spikes-atom", type=int, default=120, dest="min_spikes_atom")
    lz.add_argument("--n-rep", type=int, default=4, dest="n_rep")
    lz.add_argument("--chunk-min", type=float, default=18.0, dest="chunk_min")
    lz.add_argument("--atoms", type=int, default=1)
    lz.add_argument("--clean", type=int, default=0, help="1 = place a cluster by the spikes of its clean children that no known collision "
                    "holds (atoms by all of theirs)")
    lz.add_argument("--split-scan", type=int, default=1, dest="split_scan")
    lz.add_argument("--split-floor", type=float, default=7.5, dest="split_floor")
    lz.add_argument("--max-rmse", type=float, default=0.06, dest="max_rmse",
                    help="skip the split test where the model does not fit; a large\nseparation between two bad fits means nothing")
    lz.add_argument("--out", default=None,
                    help="default <base>.fk-cpos.<variant>.<group>[.<tag>]")
    lz.set_defaults(func=cmd_localize)

    pk = sub.add_parser("pack", help="fill the layer around the shank with cells: how many "
                                     "are detectable, and what the background is")
    pk.add_argument("--probe", default=None,
                    help="probe file; default: the one(s) <base>.yaml names (needs --base, --group)")
    pk.add_argument("--channels", default=None, help="default: the group's, from <base>.yaml")
    pk.add_argument("--lineage", default=None,
                    help="cleaning codes of the recording, as the ndm pipeline names it: e = <base>-e "
                         "(EMG removed), es1 = <base>-es1; --base is then the root session")
    pk.add_argument("--contract", default=None,
                    help="hold --morphologies (one package directory with its morphologies.tsv) to a "
                         "contract, e.g. ca1-pyramidal: the manifest's cells and presets are used, a "
                         "mixed or too small package is refused.  Default: none, any files on --kind")
    pk.add_argument("--contract-mode", default="strict", choices=("strict", "warn", "off"),
                    dest="contract_mode", help="a broken contract stops the run, warns, or is not checked")
    pk.add_argument("--min-cells", type=int, default=None, dest="min_cells",
                    help="usable cells the contract asks for (default: the contract's own)")
    pk.add_argument("--inter-contract", default=None, dest="inter_contract",
                    help="the same for --inter, e.g. ca1-interneurons")
    pk.add_argument("--inter-min-cells", type=int, default=None, dest="inter_min_cells")
    pk.add_argument("--apical", choices=("tip", "surface"), default=None, help="as in localize")
    pk.add_argument("--flip-y", default=None, dest="flip_y", help="as in localize")
    pk.add_argument("--morphologies", required=True,
                    help="directory, glob, or comma-separated list of .swc files")
    pk.add_argument("--kind", default="pyramidal", help="biophysics preset of every cell")
    pk.add_argument("--layer", default="ca1-pyramidale", help="density, thickness and rates")
    pk.add_argument("--density", type=float, default=None, help="somata per mm3 (overrides the layer)")
    pk.add_argument("--thickness", type=float, default=None, help="of the band of somata, um")
    pk.add_argument("--min-dist", type=float, default=None, dest="min_dist",
                    help="closest two soma centers, um")
    pk.add_argument("--rate-median", type=float, default=None, dest="rate_median", help="Hz")
    pk.add_argument("--rate-sigma", type=float, default=None, dest="rate_sigma",
                    help="width of the log-normal rate distribution (natural log)")
    pk.add_argument("--active", type=float, default=None,
                    help="share of the cells that fire at any one moment (layer default 0.15); "
                         "a cell then fires at its session rate divided by this")
    pk.add_argument("--ever-active", type=float, default=None, dest="ever",
                    help="share of the cells that fire at all in the session (default 1)")
    pk.add_argument("--inter", default=None,
                    help="interneuron morphologies (directory, glob or list): adds a second "
                         "population, layer ca1-interneurons")
    pk.add_argument("--inter-manifest", default=None, dest="inter_manifest",
                    help="morphologies.tsv of --inter: presets from its cell_type column; "
                         "files it does not list are left out")
    pk.add_argument("--inter-kind", default="pvbasket", dest="inter_kind",
                    help="preset of interneurons without a manifest")
    pk.add_argument("--inter-density", type=float, default=None, dest="inter_density")
    pk.add_argument("--inter-thickness", type=float, default=None, dest="inter_thickness")
    pk.add_argument("--inter-rate-median", type=float, default=None, dest="inter_rate_median")
    pk.add_argument("--inter-rate-sigma", type=float, default=None, dest="inter_rate_sigma")
    pk.add_argument("--layer-depth", type=float, default=None, dest="layer_depth",
                    help="center of the band, um beyond the first site (localize's depth)")
    pk.add_argument("--layer-from", default=None, dest="layer_from",
                    help="a localize sidecar: the center is the median depth of its clusters")
    pk.add_argument("--radius", type=float, default=200.0, help="of the packed cylinder, um")
    pk.add_argument("--shank-clear", type=float, default=15.0, dest="shank_clear",
                    help="no soma center nearer than this to the probe face or back, um")
    pk.add_argument("--lo", type=float, default=None,
                    help="the recording's high-pass, Hz; default: ndm_hipass highPassHz in "
                         "<base>.yaml, else 800")
    pk.add_argument("--hi", type=float, default=None,
                    help="low-pass, Hz; default: ndm_hipass lowPassHz, else none")
    pk.add_argument("--sr", type=float, default=None, help="default: from <base>.yaml, else 32552")
    pk.add_argument("--nsamp", type=int, default=None, help="default: from <base>.yaml, else 32")
    pk.add_argument("--extra-sd", type=float, default=0.0, dest="extra_sd",
                    help="noise that is not these cells, uV of the model, per site")
    pk.add_argument("--match", default=None,
                    help="N@K: choose the extra noise so that N cells reach K sds, as N units "
                         "of the recording do (e.g. 14@10); overrides --extra-sd")
    pk.add_argument("--k-detect", type=float, default=4.0, dest="k_detect",
                    help="a cell is detectable when its trough is this many sds deep")
    pk.add_argument("--d-min", type=float, default=4.0, dest="d_min",
                    help="two cells are look-alikes below this d'")
    pk.add_argument("--levels", default="2,3,4,6,10,20", help="sds at which cells are counted")
    pk.add_argument("--cov", default=None,
                    help=".npy, (nchan, nchan): a measured background covariance to compare with")
    pk.add_argument("--seeds", type=int, default=6, help="random packings")
    pk.add_argument("--seed", type=int, default=0)
    pk.add_argument("--jobs", type=int, default=-1,
                    help="processes that simulate the cells and threads for their footprints; -1 = all cores")
    pk.add_argument("--seed-from", default=None, dest="seed_from",
                    help="a localize sidecar: the sorted units are put at their fitted places "
                         "with their real waveforms, the rest of the volume is packed around "
                         "them, and the noise is measured -- no --match.  Needs --base, --group, "
                         "--variant, --tag")
    pk.add_argument("--base", default=None); pk.add_argument("--group", type=int, default=None)
    pk.add_argument("--variant", default=""); pk.add_argument("--tag", default="")
    pk.add_argument("--spk-variant", default="standard", dest="spk_variant")
    pk.add_argument("--k-ref", type=float, default=10.0, dest="k_ref",
                    help="seeded: every cell at or above this many sds is taken as sorted")
    pk.add_argument("--seed-max-rmse", type=float, default=None, dest="seed_max_rmse",
                    help="seeded: do not place units whose localize fit is worse than this")
    pk.add_argument("--seed-min-spikes", type=int, default=20, dest="seed_min_spikes",
                    help="seeded: clusters below this size are not units")
    pk.add_argument("--cache", default=None,
                    help="prefix: keep the simulated cells in PREFIX.pyr.npz / PREFIX.inter.npz "
                         "and read them on the next run (simulating them is most of the time)")
    pk.add_argument("--out", default=None, help="prefix for .cells.tsv, .npz, .summary.tsv")
    pk.add_argument("--out-table", default=None, dest="out_table",
                    help="the table (summary, or the seeded census) at this path instead of <out>.…tsv")
    pk.add_argument("--out-cells", default=None, dest="out_cells", help="the cell list at this path")
    pk.add_argument("--out-npz", default=None, dest="out_npz", help="the waveforms at this path")
    pk.set_defaults(func=cmd_pack)

    cl = sub.add_parser("clu", help="a sort by place: <base>.clu.<variant>.<g>.morpho from a localize sidecar, "
                        "and its intersection with the sort, .morpho-<tag>")
    cl.add_argument("--base", required=True); cl.add_argument("--group", type=int, required=True)
    cl.add_argument("--variant", default="stderiv", help="method of the sort")
    cl.add_argument("--tag", default="fc_cluster", help="stage of the sort that was localized")
    cl.add_argument("--cpos", default=None, help="the sidecar (default: <base>.fk-cpos.<variant>.<group>.<tag>)")
    cl.add_argument("--out", default="morpho", help="tag of the sort by place; the intersection is <out>-<tag>")
    mcl.add_args(cl)
    cl.set_defaults(func=cmd_clu)

    dr = sub.add_parser("drift", help="the shank's movement along its axis, from the units' fitted cells: "
                        "<base>.morpho-drift.<variant>.<g>.<tag>.tsv")
    dr.add_argument("--base", required=True); dr.add_argument("--group", type=int, required=True)
    dr.add_argument("--variant", default="stderiv", help="method of the sort")
    dr.add_argument("--tag", default="fc_cluster", help="stage of the sort that was localized")
    dr.add_argument("--cpos", default=None, help="the localize sidecar (default: <base>.fk-cpos.<variant>.<group>.<tag>)")
    dr.add_argument("--clean", type=int, default=0, help="1 = follow a unit by the spikes of its clean children that no known "
                    "collision holds")
    dr.add_argument("--lineage", default=None, help="cleaning codes of the recording (as localize)")
    dr.add_argument("--probe", default=None, help="default: the one(s) <base>.yaml names")
    dr.add_argument("--channels", default=None, help="default: the group's, from <base>.yaml")
    dr.add_argument("--nsamp", type=int, default=None); dr.add_argument("--sr", type=float, default=None)
    dr.add_argument("--lo", type=float, default=None, help="the recording's high-pass, Hz (default: ndm_hipass's)")
    dr.add_argument("--hi", type=float, default=None, help="its low-pass, Hz (default: none)")
    dr.add_argument("--apical", choices=("tip", "surface"), default=cfgmod.knob_value("FK_MORPHO_APICAL", str, "tip"),
                    help="as in localize, whose stage default is tip (FK_MORPHO_APICAL); the same orientation "
                         "the units were localized with -- the other one gives a wrong, nearly flat trace")
    dr.add_argument("--flip-y", default=None, dest="flip_y", help="as in localize")
    dr.add_argument("--morphologies", default=None,
                    help="the cells localize had (simulated and kept in <root>.morpho-src.<g>.pyr.npz); "
                         "default: that file as fiber-morpho pack left it")
    dr.add_argument("--inter", default=None, help="interneuron morphologies (.inter.npz)")
    dr.add_argument("--kind", default="pyramidal"); dr.add_argument("--inter-kind", default="pvbasket", dest="inter_kind")
    dr.add_argument("--jobs", type=int, default=-1)
    dr.add_argument("--max-rmse", type=float, default=0.07, dest="max_rmse", help="units with a worse fit are not used")
    dr.add_argument("--min-unit-spikes", type=int, default=400, dest="min_unit_spikes")
    dr.add_argument("--min-spikes", type=int, default=20, dest="min_spikes",
                    help="spikes of a unit a window needs to use it")
    dr.add_argument("--scales", default="30,60,120,300,900", help="window lengths, s; the shortest is the bin")
    dr.add_argument("--range", type=float, default=40.0, help="largest shift tried, um")
    dr.add_argument("--refit", type=int, default=12,
                    help="rounds of fitting each unit's fixed place to all times and the drift to the places (0 = the places "
                         "localize fitted to the mean profile, no morpho-moves file)")
    dr.add_argument("--max-misfit", type=float, default=0.25, dest="max_misfit",
                    help="--refit: a cluster whose mean profile no place fits better gets no morpho-moves entry")
    dr.add_argument("--dstep", type=float, default=1.0, help="shift step, um")
    dr.add_argument("--out", default=None, help="the table (default <base>.morpho-drift.<variant>.<g>.<tag>.tsv)")
    dr.set_defaults(func=cmd_drift)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    main()
