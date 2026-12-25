#!/usr/bin/env python3
"""fiber-place-collided -- give the collided spikes back to their units, each fitted as two cells.

fiber-cluster (--collided 1) leaves the spikes with a second spike in their window in the reserved
cluster 16777215 (fiber_collided, fiber_chunks.COLLIDED), so that no template, spread or merge is made
with them.  This stage runs when the units are final:

    fiber-place-collided <session> <group> --clu-stage <tag> [--out-tag <tag>_placed]

Per collided spike, against the units that fire at that time (at least --min-local spikes within
--within-min minutes; each unit's template is the median of its --local-n spikes nearest in time, raw
windows in noise SD):

  1. the --own-top units closest to it about the peak (+- 4 samples, shifted by up to --own-shift);
  2. for each, the best second unit at a lag of 4 samples or more in what is left, or none; the pair with
     the smallest rest over the window is the spike's;
  3. the spike goes to the first unit of its pair if, the partner taken off, it fits that unit about the
     peak as well as the unit's own spikes do (its rest is at most the --accept-q quantile of theirs).

The others stay in the reserved cluster (R99 in Klusters), to be looked at.  Writes the stage <out>:
.clu, .clc/.clp (each unit's placed spikes are one child of it) and <base>.place_collided.<method>.<g>.<out>.tsv
(row, time, unit, partner or -1, its lag, the rest about the peak and the unit's limit, placed or not).

The pairs are also the stage's collision record (--eap 1), in the files Klusters and fiber-spkc read:

  <base>.eap.<g>.<out>   made anew: a spike of a unit names that unit's class at 0; a placed spike names its
                         unit's class at the shift it was fitted with and its partner's class at the lag.  A
                         spike that stays in the reserved cluster names none.  The group's .tcl is shared.
  <base>.spkc.<space>.<g>.<out>   (--spkc 1) per waveform space, the placed spikes with the partner taken off
                         (fiber_spkc: fitted anew within 4 samples of the lag, to a fraction of a sample, and
                         subtracted when it takes off 5 % or more).  The .spk stays as recorded.

A sort without collided spikes is copied; it gets no collision record, and one an earlier run left under <out>
is made anew.  --eap 0 writes and replaces nothing of the record, --spkc 0 no .spkc: what an earlier run left
under <out> then stays.

Not covered: a second spike less than 5 samples away; a partner that is no unit of the sort is not named; the
partner's own spike is no row of its unit.
"""
import argparse
import os
import sys

import numpy as np

try:
    from . import config as cfgmod, fiber_autosort as fas, fiber_chunks as fch, fiber_collided as fcd
    from . import fiber_decollide as fdc, neuro_io as nio, session_yaml as sy
except ImportError:                                       # pragma: no cover - script use
    import config as cfgmod
    import fiber_autosort as fas
    import fiber_chunks as fch
    import fiber_collided as fcd
    import fiber_decollide as fdc
    import neuro_io as nio
    import session_yaml as sy

PROG = "fiber-place-collided"
_KNOBS = {
    "FK_PLACE_COLLIDED_MIN_UNIT": ("min_unit", int), "FK_PLACE_COLLIDED_MIN_LOCAL": ("min_local", int),
    "FK_PLACE_COLLIDED_WITHIN_MIN": ("within_min", float), "FK_PLACE_COLLIDED_LOCAL_N": ("local_n", int),
    "FK_PLACE_COLLIDED_OWN_TOP": ("own_top", int), "FK_PLACE_COLLIDED_OWN_SHIFT": ("own_shift", int),
    "FK_PLACE_COLLIDED_ACCEPT_Q": ("accept_q", float),
    "FK_PLACE_COLLIDED_EAP": ("eap", int), "FK_PLACE_COLLIDED_SPKC": ("spkc", int),
}
NEAR, EDGE, BLOCK_S = 4, 4, 300.0


def shifted(T, s):
    """(..., ns, nchan) moved by s samples, zero filled."""
    out = np.zeros_like(T)
    ns = T.shape[-2]
    if abs(s) >= ns:
        return out
    if s >= 0:
        out[..., s:, :] = T[..., :ns - s, :]
    else:
        out[..., :s, :] = T[..., -s:, :]
    return out


def fit_two(X, T, limits, peak, *, own_shift=1, own_top=8, batch=1000):
    """Each window of X (n, ns, nchan) as one unit of T (K, ns, nchan) at the peak plus another at a lag.
    Returns dict of arrays own, own_shift (the shift of that unit's template, samples later), partner (-1 = none),
    lag, rest (mean square about the peak with both taken off), limit, over the units' indices."""
    n, ns, nc = X.shape
    K = len(T)
    near = slice(max(peak - NEAR, 0), peak + NEAR + 1)
    wt = slice(EDGE, ns - 2)
    shifts = np.arange(-own_shift, own_shift + 1)
    own = np.stack([shifted(T, s) for s in shifts], 1).reshape(K * len(shifts), ns, nc)
    unit_of = np.repeat(np.arange(K), len(shifts))
    lags = np.array([d for d in range(-(peak - 1), ns - peak - 1) if abs(d) >= fcd.GAP - 1])
    bank = np.stack([shifted(T, d) for d in lags], 1)[:, :, wt].reshape(K * len(lags), -1).astype(np.float32)
    bank_unit = np.repeat(np.arange(K), len(lags))
    nb = (bank ** 2).sum(1)
    on = own[:, near].reshape(len(own), -1).astype(np.float32)
    ow = own[:, wt].reshape(len(own), -1).astype(np.float32)
    non = (on ** 2).sum(1)
    out = dict(own=np.zeros(n, int), own_shift=np.zeros(n, int), partner=np.full(n, -1), lag=np.zeros(n, int),
               rest=np.full(n, np.inf), limit=np.zeros(n))
    top = min(own_top, K)
    for a in range(0, n, batch):
        x = X[a:a + batch]
        m = len(x)
        xn, xw = x[:, near].reshape(m, -1), x[:, wt].reshape(m, -1)
        d = (non - 2 * xn @ on.T).reshape(m, K, len(shifts))
        sb = d.argmin(2)
        du = np.take_along_axis(d, sb[:, :, None], 2)[:, :, 0]
        cand = np.argpartition(du, top - 1, axis=1)[:, :top] if top < K else np.tile(np.arange(K), (m, 1))
        best = np.full(m, np.inf)
        r_own, r_par = np.zeros(m, int), np.full(m, -1)
        for c in range(top):
            u = cand[:, c]
            col = u * len(shifts) + sb[np.arange(m), u]
            r = xw - ow[col]
            e = (r ** 2).sum(1)
            g = nb - 2 * r @ bank.T
            g[bank_unit[None, :] == u[:, None]] = np.inf
            j = g.argmin(1)
            gj = g[np.arange(m), j]
            par = np.where(gj < 0, j, -1)                      # a partner only where it lowers the rest
            cost = e + np.minimum(gj, 0)
            b = cost < best
            best[b] = cost[b]; r_own[b] = col[b]; r_par[b] = par[b]
        rest = x - own[r_own]
        h = r_par >= 0
        if h.any():
            for q in np.unique(r_par[h]):
                i = np.flatnonzero(r_par == q)
                rest[i] -= shifted(T[bank_unit[q]], lags[q % len(lags)])
        s = slice(a, a + m)
        out["own"][s] = unit_of[r_own]
        out["own_shift"][s] = shifts[r_own % len(shifts)]
        out["partner"][s] = np.where(h, bank_unit[np.maximum(r_par, 0)], -1)
        out["lag"][s] = np.where(h, lags[np.maximum(r_par, 0) % len(lags)], 0)
        out["rest"][s] = (rest[:, near] ** 2).mean((1, 2))
        out["limit"][s] = np.asarray(limits)[unit_of[r_own]]
    return out


def place(clu, spk, res, sr, peak, *, min_unit=50, min_local=20, within_min=10.0, local_n=300, own_top=8,
          own_shift=1, accept_q=0.99, seed=0, log=None):
    """The fit of every collided row.  Returns dict: rows, unit, own_shift, partner (-1), lag, rest, limit, placed,
    and units: the clusters of min_unit spikes or more, the only ones a spike is given to or named a partner."""
    log = log or (lambda m: None)
    clu, res = np.asarray(clu, np.int64), np.asarray(res, np.int64)
    rows = np.flatnonzero(clu == fch.COLLIDED)
    ids, cnt = np.unique(clu[(clu > 1) & ~fch.is_reserved(clu)], return_counts=True)
    ids = ids[cnt >= min_unit]
    out = dict(rows=rows, unit=np.full(len(rows), -1), own_shift=np.zeros(len(rows), int),
               partner=np.full(len(rows), -1), lag=np.zeros(len(rows), int), rest=np.full(len(rows), np.nan),
               limit=np.full(len(rows), np.nan), placed=np.zeros(len(rows), bool), units=ids)
    if not len(rows) or not len(ids):
        return out
    sd = fcd.noise_sd(spk, np.random.default_rng(seed))
    o = np.argsort(clu, kind="stable")
    st = np.searchsorted(clu[o], ids), np.searchsorted(clu[o], ids, "right")
    of = {}
    for u, a, b in zip(ids.tolist(), *st):
        r = o[a:b]
        r = r[np.argsort(res[r], kind="stable")]
        of[u] = (r, res[r])
    lo = int(res.min())
    blk = ((res[rows] - lo) // int(BLOCK_S * sr)).astype(int)
    half = within_min * 60 * sr
    near = slice(max(peak - NEAR, 0), peak + NEAR + 1)
    blocks = np.unique(blk)
    for b in blocks:
        c = lo + (b + 0.5) * BLOCK_S * sr
        keep, T, lim = [], [], []
        for u in ids.tolist():
            r, t = of[u]
            i, j = np.searchsorted(t, c - half), np.searchsorted(t, c + half)
            if j - i < min_local:
                continue
            if j - i > local_n:                               # the local_n of them nearest to the block
                k = np.sort(np.argpartition(np.abs(t[i:j] - c), local_n - 1)[:local_n]) + i
            else:
                k = np.arange(i, j)
            w = fcd.windows(spk, np.sort(r[k]), sd)
            m = np.median(w, 0)
            e = np.min([((w - shifted(m, s))[:, near] ** 2).mean((1, 2)) for s in range(-own_shift, own_shift + 1)], 0)
            keep.append(u); T.append(m); lim.append(float(np.quantile(e, accept_q)))
        if not keep:
            continue
        q = np.flatnonzero(blk == b)
        f = fit_two(fcd.windows(spk, rows[q], sd), np.stack(T), lim, peak, own_shift=own_shift, own_top=own_top)
        k = np.asarray(keep)
        out["unit"][q] = k[f["own"]]
        out["partner"][q] = np.where(f["partner"] >= 0, k[np.maximum(f["partner"], 0)], -1)
        out["own_shift"][q] = f["own_shift"]
        out["lag"][q], out["rest"][q], out["limit"][q] = f["lag"], f["rest"], f["limit"]
        out["placed"][q] = f["rest"] <= f["limit"]
    log(f"[place-collided] {len(blocks)} blocks of {BLOCK_S:g} s, {len(ids)} units of >= {min_unit} spikes")
    return out


def children(clu, new, clc, clp):
    """(clc, clp) for the placed spikes: one new child per unit that got some, the others as they were."""
    clc, clp = np.asarray(clc, np.int64).copy(), list(np.asarray(clp, np.int64))
    moved = np.flatnonzero(np.asarray(clu) != np.asarray(new))
    for u in np.unique(new[moved]):
        clp.append(int(u))
        clc[moved[new[moved] == u]] = len(clp)
    return clc, np.asarray(clp, np.int64)


def membership(clu, r):
    """What the stage's .eap holds, as fiber_decollide.write_eap_membership takes it: (own, manifest).
    own = (rows, units): the spikes of the units in the sort read, each naming its unit's class at 0.
    manifest: a placed spike names its unit's class at the shift it was fitted with (tau1) and, when the fit has a
    partner, that unit's class at its lag (k2, tau2; k2 = -1 without one)."""
    clu = np.asarray(clu, np.int64)
    rows = np.flatnonzero(np.isin(clu, r["units"]))
    p = r["placed"]
    manifest = [dict(source_idx=i, k1=u, tau1=s, k2=v, tau2=d) for i, u, s, v, d in
                zip(r["rows"][p].tolist(), r["unit"][p].tolist(), r["own_shift"][p].tolist(),
                    r["partner"][p].tolist(), r["lag"][p].tolist())]
    return (rows, clu[rows]), manifest


def write_collision_files(base, elec, clu, new, r, *, method, tag, nsamp, nchan, spkc=True, log=None):
    """The stage's .eap, made anew (the group's .tcl is shared), and with `spkc` its sparse .spkc per waveform
    space: the placed spikes whose partner fiber-spkc's fit takes, less that partner.  clu: the sort read; new: the
    stage's.  Returns the .eap's path, or None when none was written (no unit; a .tcl that is there but not valid)."""
    log = log or (lambda m: None)
    own, manifest = membership(clu, r)
    em = fdc.write_eap_membership(base, elec, parent_tag=tag, n_spikes=len(clu), manifest=manifest, own=own, fresh=True)
    n_own, n_placed, two = len(own[0]), len(manifest), sum(m["k2"] >= 0 for m in manifest)
    del own, manifest                                     # one dict per placed spike: not held while the .spkc is built
    if not em:
        log(f"[place-collided] no .eap written for .{tag}" + ("" if n_own else ": the sort has no unit"))
        return None
    log(f"[place-collided] wrote {os.path.basename(em['eap'])} and {os.path.basename(em['tcl'])}: {n_own:,} "
        f"spikes name their unit, {n_placed:,} placed spikes theirs, {two:,} of them also the partner at its lag")
    if spkc:
        try:
            from . import fiber_unmix as fum
        except ImportError:                               # pragma: no cover
            import fiber_unmix as fum
        fum._write_spkc(base, elec, new, tag, method, nsamp, nchan,
                        lambda m: log(m.replace("[unmix]", "[place-collided]", 1)))
    return em["eap"]


def write_report(path, r, times):
    with nio.atomic_write(path, "w") as fh:
        fh.write("# fiber-place-collided: each collided spike as unit + partner at a lag (samples from the peak; -1 = no "
                 "partner in the sort); rest = mean square about the peak with both taken off, noise SD^2; limit = the "
                 "unit's own spikes' quantile\n")
        fh.write("row\ttime_s\tunit\tpartner\tlag\trest\tlimit\tplaced\n")
        for i in range(len(r["rows"])):
            fh.write(f"{r['rows'][i]}\t{times[r['rows'][i]]:.6f}\t{r['unit'][i]}\t{r['partner'][i]}\t{r['lag'][i]}\t"
                     f"{r['rest'][i]:.3f}\t{r['limit'][i]:.3f}\t{int(r['placed'][i])}\n")
    return path


def build_parser(gcfg=None):
    ap = argparse.ArgumentParser(prog=PROG, description="Give the collided spikes fiber-cluster set aside (the reserved "
                                 "cluster 16777215) back to their units, each fitted as a unit plus a partner at a lag.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", default="fc_cluster", help="the sort: <base>.clu.<method>.<g>.<stage>")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_placed)")
    ap.add_argument("--min-unit", type=int, default=50, help="smallest cluster that is a unit")
    ap.add_argument("--min-local", type=int, default=20, help="fewest spikes of a unit near the time for it to be tried")
    ap.add_argument("--within-min", type=float, default=10.0, help="how near, minutes each side")
    ap.add_argument("--local-n", type=int, default=300, help="spikes per local template, the nearest in time")
    ap.add_argument("--own-top", type=int, default=8, help="units tried as the spike at the peak")
    ap.add_argument("--own-shift", type=int, default=1, help="largest shift of that unit's template, samples")
    ap.add_argument("--accept-q", type=float, default=0.99,
                    help="placed when its rest about the peak is within this quantile of the unit's own spikes (1 = all "
                         "but those worse than the worst)")
    ap.add_argument("--eap", type=int, default=1,
                    help="1 = write the stage's .eap (the group's .tcl is shared): a spike of a unit names its class, a "
                         "placed spike also its partner's at the lag; 0 = neither it nor the .spkc")
    ap.add_argument("--spkc", type=int, default=1,
                    help="1 = with the .eap, write the stage's .spkc: the placed spikes with the partner taken off "
                         "(fiber-spkc); the .spk is not changed")
    ap.add_argument("--seed", type=int, default=0)
    gcfg = cfgmod.load_global_config() if gcfg is None else gcfg
    for name, (dest, typ) in _KNOBS.items():
        act = next(x for x in ap._actions if x.dest == dest)
        act.default = cfgmod.knob_value(name, typ, act.default, gcfg)
        act.help = f"{act.help} [{name}; default {act.default!r}]"
    return ap


def main(argv=None):
    ap = build_parser()
    try:
        from . import stages as _stages
    except ImportError:                                   # pragma: no cover
        import stages as _stages
    _stages.add_io_aliases(ap, PROG)
    a = ap.parse_args(argv)
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    bad = [m for ok, m in ((a.min_unit >= 1 and a.min_local >= 2, "--min-unit >= 1, --min-local >= 2"),
                           (a.within_min > 0 and a.local_n >= 10, "--within-min above 0, --local-n >= 10"),
                           (a.own_top >= 1 and a.own_shift >= 0, "--own-top >= 1, --own-shift >= 0"),
                           (0 < a.accept_q <= 1, "--accept-q above 0, at most 1"),
                           (a.eap in (0, 1) and a.spkc in (0, 1), "--eap and --spkc 0 or 1")) if not ok]
    if bad:
        raise SystemExit(f"{PROG}: " + "; ".join(bad))
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or f"{tag}_placed"
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    p = {k: nio.session_path(a.base, k, a.elec, variant=m, tag=tag) for k in ("clu", "clc", "clp")}
    if not os.path.exists(p["clu"]):
        raise SystemExit(f"{PROG}: no {p['clu']}")
    clu = np.asarray(nio.read_clu_file(p["clu"])[1], np.int64)
    info = sy.resolve_session_params(a.base, a.elec, verbose=False)
    base, sr, peak = info["base"], float(info["sr"]), int(info["peak"])
    res = np.asarray(nio.read_res(base, a.elec), np.int64)
    try:
        spk, rs = nio.open_spk(base, a.elec, int(info["nsamp"]), int(info["nchan"]), prefer=nio.prefer_standard())
    except FileNotFoundError:
        raise SystemExit(f"{PROG}: needs the raw waveforms (.spk.standard.<group>)") from None
    if not len(clu) == len(res) == len(spk):
        raise SystemExit(f"{PROG}: .clu {len(clu):,}, .res {len(res):,}, .spk {len(spk):,} rows: not one sort")
    r = place(clu, spk, res, sr, peak, min_unit=a.min_unit, min_local=a.min_local, within_min=a.within_min,
              local_n=a.local_n, own_top=a.own_top, own_shift=a.own_shift, accept_q=a.accept_q, seed=a.seed, log=log)
    new = clu.copy()
    new[r["rows"][r["placed"]]] = r["unit"][r["placed"]]
    if os.path.exists(p["clc"]) and os.path.exists(p["clp"]):
        clc, clp = (np.asarray(nio.read_clu_file(p[k])[1], np.int64) for k in ("clc", "clp"))
    else:
        clc, clp = fas.hierarchy(clu, clu)
    if len(clc) != len(clu):
        raise SystemExit(f"{PROG}: {os.path.basename(p['clc'])} holds {len(clc):,} rows, the .clu {len(clu):,}")
    clc, clp = children(clu, new, clc, clp)
    path = nio.write_clu(a.base, a.elec, new, variant=m, tag=out)
    nio.write_clu_file(nio.session_path(a.base, "clc", a.elec, variant=m, tag=out), clc)
    nio.write_clu_file(nio.session_path(a.base, "clp", a.elec, variant=m, tag=out), clp)
    n, k = len(r["rows"]), int(r["placed"].sum())
    # the collision record: not for a sort without collided spikes, but one an earlier run left under the tag is
    # made anew (it would name the classes of that run's sort)
    if a.eap and (n or os.path.exists(nio.session_path(a.base, "eap", a.elec, variant="", tag=out))):
        write_collision_files(a.base, a.elec, clu, new, r, method=m, tag=out, nsamp=int(info["nsamp"]),
                              nchan=int(info["nchan"]), spkc=bool(a.spkc), log=log)
    if not n:
        log(f"[place-collided] no spikes in cluster {fch.COLLIDED}: .{tag} copied to .{out}")
        return 0
    rep = write_report(nio.session_path(a.base, "place_collided", a.elec, variant=m, tag=out) + ".tsv", r, res / sr)
    log(f"[place-collided] {n:,} collided spikes: {k:,} placed in {len(np.unique(r['unit'][r['placed']]))} units, "
        f"{int((r['placed'] & (r['partner'] >= 0)).sum()):,} of them with a partner that is a unit; {n - k:,} fit no unit and "
        f"stay in cluster {fch.COLLIDED} (R{fch.COLLIDED - fch.RESERVED_LO} in Klusters)")
    log(f"[place-collided] wrote {os.path.basename(path)} (+ .clc/.clp: the placed spikes are one child of each unit) and "
        f"{os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
