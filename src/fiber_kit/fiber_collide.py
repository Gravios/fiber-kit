#!/usr/bin/env python3
"""fiber-collide -- the collisions inside kept clusters: a spike that is its unit plus another unit's.

Two spikes within a few samples of each other are one detection; the second spike is never a row of
its own, only part of the first one's waveform.  fiber-unmix explains the NOISE cluster's
detections; ndm_decomposecollisions screens the spikes that correlate poorly with their unit's mean.
fiber-collide fits every spike of every kept cluster.

    fiber-collide <session> <group> --clu-stage <tag> [--clu-method stderiv] [--out-tag <tag>_coll]
                  [--drift auto|<table>|none]

Per spike: its own unit's template (shift +-2, `--own-shift`), and then the best other unit at a lag of
-`--lag`..+`--lag` samples fitted to what is left.  Templates are LOCAL: the median of the unit's
`--local-n` spikes nearest to the spike's time block (`--bucket-s`), nearest in the probe's position
when a drift table is given (fiber-morpho drift: <base>.morpho-drift.<method>.<g>.<stage>.tsv, found by
`--drift auto`), else nearest in time.  A collision is accepted when the partner adds `--b-min` ..
`--b-max` of its spike and the joint fit removes at least the larger of `--min-gain` and the gain the
same search reaches, in `--null-q` of the unit's spikes, on a NULL: each spike's residual (after its
unit's template and the unit's own `--own-pcs` modes of variation) played backwards.  The null keeps
the residual's noise, its power and what the window's edges hold; no real spike in it lines up with a
template.  (A bank of channel-permuted templates was tried first: it passed 0.5 % where the real
bank passed 7 % with far more partners than the units' rates allow -- g7 0316, 2026-12-18.)

Writes the stage <out>: its .clu (a copy of the sort; .clc/.clp copied too), its .eap (made anew:
every kept row its own unit's class at its fitted shift, a collision row also the partner's class at
its lag; .tcl classes shared with the session), the sparse .spkc of each waveform space (fiber-spkc:
the collision rows with the partner subtracted; templates from the 300 nearest clean rows), and
<base>.collide.<method>.<g>.<out>.tsv (row, time, unit, partner, lag, amplitudes, gain, threshold).
The partners' hidden spikes are not rows yet (the .eap names them).

Reference: fiber-unmix (noise cluster), fiber-spkc (.spkc), neurosuite-3 formats eap.md, spkc.md.
"""
import argparse
import os
import shutil
import sys

import numpy as np

try:
    from . import neuro_io as nio, fiber_decollide as fdc, morpho_drift as mdr, fiber_chunks as fch
except ImportError:                                   # pragma: no cover - script use
    import neuro_io as nio, fiber_decollide as fdc, morpho_drift as mdr, fiber_chunks as fch


def _shifted(T, shifts):
    """(len(shifts), nsamp * nchan): T moved by s samples (zero fill), flattened."""
    ns = T.shape[0]
    out = np.zeros((len(shifts),) + T.shape, np.float32)
    for k, s in enumerate(shifts):
        if s >= 0:
            out[k, s:] = T[:ns - s]
        else:
            out[k, :s] = T[-s:]
    return out.reshape(len(shifts), -1)


def local_templates(times, clu, spk, units, centres, local_n, shift=None, n_pcs=3):
    """{(unit, block): (median waveform (nsamp, nchan), its n_pcs principal components (n_pcs, D))} of
    each unit's local_n spikes nearest to each block center: by |drift - drift(center)| when `shift` (a
    function of time, um) is given (ties broken by time), else by time.  The components are how the
    unit's own spikes vary there (amplitude, width, burst position): a partner must explain what they
    do not."""
    out = {}
    for u in units:
        rows = np.flatnonzero(clu == u)
        t = times[rows]
        du = shift(t) if shift is not None else None
        for b, tc in enumerate(centres):
            if du is not None:
                key = np.abs(du - float(shift(np.array([tc]))[0])) * 1e6 + np.abs(t - tc)
            else:
                key = np.abs(t - tc)
            k = min(local_n, len(rows))
            sel = rows[np.sort(np.argpartition(key, k - 1)[:k])]
            W = np.asarray(spk[sel], np.float32)
            med = np.median(W, 0)
            pcs = np.zeros((0, med.size), np.float32)
            if n_pcs > 0 and len(sel) > n_pcs + 2:
                # the unit's own variation, from its typical spikes: the 80 % closest to the median, so
                # that the few collisions among them (the largest residuals) do not become a component
                D = (W - med).reshape(len(sel), -1)
                e = (D ** 2).sum(1)
                keep_ = e <= np.quantile(e, 0.8)
                _, _, vt = np.linalg.svd(D[keep_], full_matrices=False)
                pcs = vt[:n_pcs].astype(np.float32)
            out[(u, b)] = (med, pcs)
    return out


def fit_block(Y, own, TO, bank, bank_unit, nshift_p, own_shifts, b_min, b_max, PC=None, reverse=None):
    """Per spike of one block: own fit, best partner (column of `bank`), joint refit.

    Y (n, D) float32; own (n,) unit ids; TO {unit: (n_own_shifts, D)} own templates; PC {unit: (k, D)}
    orthonormal components of the unit's own variation, fitted with it; bank (K, D) the partner
    columns, bank_unit (K,) their unit, nshift_p shifts per unit (column k is shift k % nshift_p - lag).
    Returns dict of arrays: s (own shift index), a, partner column (-1 none), b, gain (share of the
    own fit's residual energy the partner removes)."""
    n = len(Y)
    s_best = np.zeros(n, int); a = np.zeros(n); e1 = np.full(n, np.inf)
    R = np.zeros_like(Y)
    for u in np.unique(own):
        m = np.flatnonzero(own == u)
        S = TO[u]
        coef = (Y[m] @ S.T) / np.maximum((S * S).sum(1), 1e-12)          # (nm, nshift)
        err = (Y[m] ** 2).sum(1)[:, None] - coef ** 2 * (S * S).sum(1)[None, :]
        j = np.argmin(err, 1)
        s_best[m] = j; a[m] = coef[np.arange(len(m)), j]; e1[m] = err[np.arange(len(m)), j]
        R[m] = Y[m] - a[m, None] * S[j]
        if PC is not None and len(PC[u]):
            R[m] -= (R[m] @ PC[u].T) @ PC[u]
            e1[m] = (R[m] ** 2).sum(1)
    if reverse is not None:
        # the NULL: the same residual played backwards -- its noise, its power and whatever the window's
        # edges hold stay, but no real spike in it lines up with a template any more
        ns = reverse
        R = R.reshape(n, ns, -1)[:, ::-1, :].reshape(n, -1).copy()
        Y = None
    nb = np.maximum((bank * bank).sum(1), 1e-12)
    G = R @ bank.T                                                       # (n, K)
    bcoef = G / nb[None, :]
    gain1 = G ** 2 / nb[None, :]
    ok = (bcoef >= b_min) & (bcoef <= b_max) & (bank_unit[None, :] != own[:, None]) & (bank_unit[None, :] != -999)
    gain1 = np.where(ok, gain1, -np.inf)
    col = np.argmax(gain1, 1)
    has = np.isfinite(gain1[np.arange(n), col])
    out = dict(s=s_best, a=a, col=np.where(has, col, -1), b=np.zeros(n), gain=np.zeros(n), a2=a.copy())
    for i in np.flatnonzero(has):                                        # joint refit, own + partner
        cols = [TO[own[i]][s_best[i]]] + ([] if PC is None else list(PC[own[i]])) + [bank[col[i]]]
        X = np.stack(cols, 1)
        yi = Y[i] if Y is not None else (a[i] * TO[own[i]][s_best[i]] + R[i])
        c, *_ = np.linalg.lstsq(X, yi, rcond=None)
        e2 = float(((yi - X @ c) ** 2).sum())
        out["a2"][i], out["b"][i] = c[0], c[-1]
        out["gain"][i] = 1.0 - e2 / max(e1[i], 1e-12)
    bad = (out["b"] < b_min) | (out["b"] > b_max)
    out["gain"][bad] = 0.0
    out["col"][bad] = -1
    return out


def collide(times, clu, spk, *, sr=32552.0, lag=10, own_shift=2, b_min=0.6, b_max=1.5, min_gain=0.2, null_q=0.995,
            min_unit=200, local_n=300, bucket_s=300.0, skip=(0, 1), shift=None, seed=0, n_pcs=3, min_inside=0.8,
            log=None):
    """The collision fit of a sort.  times (s), clu, spk (N, nsamp, nchan) raw.  Returns dict:
    units, rows (kept rows fitted), and per fitted row: own, own_shift, a, partner, lag, b, gain,
    null_gain, threshold (per unit), accepted."""
    log = log or (lambda m: None)
    clu = np.asarray(clu); times = np.asarray(times, float)
    units = [int(u) for u in np.unique(clu) if int(u) not in set(skip) and not fch.is_reserved(u)
             and int((clu == u).sum()) >= min_unit]
    if len(units) < 2:
        raise ValueError("fewer than two units with --min-unit spikes: nothing can collide")
    T = float(times.max()) + 1e-9
    nbk = max(int(np.ceil(T / bucket_s)), 1)
    centres = (np.arange(nbk) + 0.5) * (T / nbk)
    log(f"[collide] {len(units)} units, {nbk} blocks of {T / nbk:.0f} s; templates: median of {local_n} spikes "
        + ("nearest in drift" if shift is not None else "nearest in time"))
    tmpl = local_templates(times, clu, spk, units, centres, local_n, shift, n_pcs)
    lags = np.arange(-lag, lag + 1)
    oshifts = np.arange(-own_shift, own_shift + 1)
    rows = np.flatnonzero(np.isin(clu, units))
    blk = np.minimum((times[rows] / (T / nbk)).astype(int), nbk - 1)
    res = {k: np.zeros(len(rows)) for k in ("a", "b", "gain", "null_gain", "null_b")}
    res.update(own=clu[rows].astype(int), own_shift=np.zeros(len(rows), int), partner=np.full(len(rows), -1),
               lag=np.zeros(len(rows), int))
    for b in range(nbk):
        m = np.flatnonzero(blk == b)
        if not len(m):
            continue
        TO = {u: _shifted(tmpl[(u, b)][0], oshifts) for u in units}
        PC = {u: tmpl[(u, b)][1] for u in units}
        bank = np.concatenate([_shifted(tmpl[(u, b)][0], lags) for u in units])
        bank_unit = np.repeat(units, len(lags))
        # a partner shifted so far that most of its spike lies outside the window is not identifiable: its
        # tail fits whatever the window's edge holds
        full = np.repeat([float((tmpl[(u, b)][0] ** 2).sum()) for u in units], len(lags))
        inside = (bank ** 2).sum(1) / np.maximum(full, 1e-12)
        bank_unit = np.where(inside >= min_inside, bank_unit, -999)
        for c0 in range(0, len(m), 4096):
            mm = m[c0:c0 + 4096]
            Y = np.asarray(spk[rows[mm]], np.float32).reshape(len(mm), -1)
            own = res["own"][mm]
            f = fit_block(Y, own, TO, bank, bank_unit, len(lags), oshifts, b_min, b_max, PC)
            g = fit_block(Y, own, TO, bank, bank_unit, len(lags), oshifts, b_min, b_max, PC,
                          reverse=spk.shape[1])
            res["own_shift"][mm] = oshifts[f["s"]]
            res["a"][mm] = f["a2"]; res["b"][mm] = f["b"]; res["gain"][mm] = f["gain"]
            res["null_gain"][mm] = g["gain"]; res["null_b"][mm] = g["b"]
            hit = f["col"] >= 0
            res["partner"][mm[hit]] = bank_unit[f["col"][hit]]
            res["lag"][mm[hit]] = lags[f["col"][hit] % len(lags)]
    thr = {}
    for u in units:
        m = res["own"] == u
        thr[u] = max(float(np.quantile(res["null_gain"][m], null_q)), float(min_gain))
    threshold = np.array([thr[u] for u in res["own"]])
    accepted = (res["partner"] >= 0) & (res["gain"] >= threshold)
    res.update(rows=rows, units=units, threshold=threshold, accepted=accepted, thr=thr, sr=float(sr),
               null_rate=float(np.mean((res["null_gain"] >= threshold) & (res["null_b"] > 0))))
    return res


def pair_counts(res, times, clu, lag, cap=0.0):
    """Per (unit, partner): collisions accepted, and how many independent firing would give within
    +-lag samples (n_unit x n_partner x (2 lag + 1) / samples).  cap > 0: keep at most cap x that many
    of a pair, the highest gains (res["accepted"] is changed).  Returns [(unit, partner, found,
    expected, kept)]."""
    acc = res["accepted"]
    T = float(times.max() - times.min()) if len(times) > 1 else 1.0
    sr_t = T  # seconds; expected uses rates
    out = []
    pairs = sorted(set(zip(res["own"][acc].tolist(), res["partner"][acc].tolist())))
    for u, p in pairs:
        m = np.flatnonzero(acc & (res["own"] == u) & (res["partner"] == p))
        nu, npar = int((clu == u).sum()), int((clu == p).sum())
        exp = nu * (npar / sr_t) * (2 * lag + 1) / res["sr"]
        kept = len(m)
        if cap > 0 and len(m) > cap * exp:
            keep_n = int(np.ceil(cap * exp))
            drop = m[np.argsort(-res["gain"][m])[keep_n:]]
            acc[drop] = False
            kept = keep_n
        out.append((u, p, len(m), exp, kept))
    return out


def write_table(path, res, times, pairs=()):
    i = np.flatnonzero(res["accepted"])
    with nio.atomic_write(path, "w") as fh:
        for u, p, n, e, k in sorted(pairs, key=lambda x: -x[2]):
            fh.write(f"# pair {u}+{p}: {n} found, {e:.1f} if independent within the lag" + (f", {k} kept\n" if k != n else "\n"))
        fh.write("# fiber-collide: accepted collisions -- a row's unit plus a partner unit at a lag (samples, the "
                 "partner's spike relative to the row's time); a = the unit's amplitude, b = the partner's "
                 "(1 = a whole spike); gain = share of the unit-only residual removed; threshold = the unit's "
                 "(null bank quantile or the minimum)\n")
        fh.write("row\ttime_s\tunit\tpartner\tlag\ta\tb\tgain\tthreshold\n")
        for k in i:
            r = int(res["rows"][k])
            fh.write(f"{r}\t{times[r]:.6f}\t{res['own'][k]}\t{res['partner'][k]}\t{res['lag'][k]}\t"
                     f"{res['a'][k]:.3f}\t{res['b'][k]:.3f}\t{res['gain'][k]:.3f}\t{res['threshold'][k]:.3f}\n")
    return path


def read_table(path):
    """The accepted collisions of a table: dict of arrays row, time_s, unit, partner, lag, a, b, gain, threshold."""
    keys = ("row", "time_s", "unit", "partner", "lag", "a", "b", "gain", "threshold")
    vals = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(("#", "row")) or not ln.strip():
                continue
            vals.append([float(v) for v in ln.split("\t")])
    arr = np.array(vals).reshape(-1, len(keys))
    out = {k: arr[:, i] for i, k in enumerate(keys)}
    for k in ("row", "unit", "partner", "lag"):
        out[k] = out[k].astype(np.int64)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fiber-collide",
                                 description="the collisions inside kept clusters: unit + partner at a lag")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", required=True, help="the sort: <base>.clu.<method>.<g>.<stage>")
    ap.add_argument("--out-tag", "--out", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_coll)")
    ap.add_argument("--drift", default="auto",
                    help="auto = <base>.morpho-drift.<method>.<g>.<clu-stage>.tsv when it is there; a path; none")
    ap.add_argument("--lag", type=int, default=10, help="largest lag of a partner, samples")
    ap.add_argument("--own-shift", type=int, default=2, dest="own_shift", help="largest shift of the row's own template")
    ap.add_argument("--b-min", type=float, default=0.6, dest="b_min", help="smallest partner amplitude (1 = a whole spike)")
    ap.add_argument("--b-max", type=float, default=1.5, dest="b_max", help="largest partner amplitude")
    ap.add_argument("--min-gain", type=float, default=0.2, dest="min_gain",
                    help="least share of the unit-only residual the partner must remove")
    ap.add_argument("--null-q", type=float, default=0.995, dest="null_q",
                    help="quantile of the null bank's gains on a unit's spikes that a collision must beat")
    ap.add_argument("--min-inside", type=float, default=0.8, dest="min_inside",
                    help="least share of a partner's template energy inside the window at its lag")
    ap.add_argument("--min-unit", type=int, default=200, dest="min_unit", help="smallest cluster that is a unit")
    ap.add_argument("--local-n", type=int, default=300, dest="local_n", help="spikes per local template")
    ap.add_argument("--own-pcs", type=int, default=3, dest="own_pcs",
                    help="principal components of the unit's own local spikes fitted with its template: a partner "
                         "must explain what the unit's own variation does not")
    ap.add_argument("--bucket-s", type=float, default=300.0, dest="bucket_s", help="time block of the local templates, s")
    ap.add_argument("--skip", default="0,1", help="clusters that are neither units nor partners (noise)")
    ap.add_argument("--cap", type=float, default=0.0,
                    help="keep at most this many times the collisions independent firing gives a pair (highest "
                         "gains first); 0 = no cap (a pair that locks would be cut)")
    ap.add_argument("--spkc", type=int, default=1, help="1 = write the stage's .spkc (fiber-spkc)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    log = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or f"{tag}_coll"
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    cp = nio.session_path(a.base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp):
        raise SystemExit(f"fiber-collide: no {cp}")
    clu = np.fromfile(cp, np.int32)[1:]
    rr = nio.resolve_any(a.base, "res", a.elec, preferred=m)
    if rr is None or not getattr(rr, "found", False):
        raise SystemExit(f"fiber-collide: no .res for group {a.elec}")
    res_t = np.fromfile(rr.path, np.int64)
    try:
        from . import session_yaml as sy
    except ImportError:                                   # pragma: no cover
        import session_yaml as sy
    info = sy.load_session(a.base, a.elec)
    sr, nsamp, nchan = float(info["sr"]), int(info["nsamp"]), len(info["channels"])
    rs = nio.resolve_input(a.base, "spk", a.elec, nio.prefer_standard())
    if not rs.found:
        raise SystemExit(f"fiber-collide: no raw .spk for group {a.elec}")
    spk = nio.open_spk_file(rs.path, nsamp, nchan)
    if not (len(spk) == len(clu) == len(res_t)):
        raise SystemExit(f"fiber-collide: .res {len(res_t):,}, .clu {len(clu):,}, .spk {len(spk):,} rows: not one sort")
    shift = None
    dp = None
    if a.drift == "auto":
        q = nio.session_path(a.base, "morpho-drift", a.elec, variant=m, tag=tag) + ".tsv"
        dp = q if os.path.exists(q) else None
    elif a.drift not in ("", "none"):
        dp = a.drift
    if dp:
        tab = mdr.read_table(dp)
        shift = lambda t: mdr.shift_at(tab, t)                       # noqa: E731
        log(f"[collide] drift: {os.path.basename(dp)} ({tab[2].min():+.1f}..{tab[2].max():+.1f} um)")
    skip = [int(v) for v in a.skip.split(",") if v.strip()]
    times = res_t / sr
    try:
        r = collide(times, clu, spk, sr=sr, lag=a.lag, own_shift=a.own_shift, b_min=a.b_min, b_max=a.b_max,
                    min_gain=a.min_gain, null_q=a.null_q, min_unit=a.min_unit, local_n=a.local_n,
                    bucket_s=a.bucket_s, skip=skip, shift=shift, seed=a.seed, n_pcs=a.own_pcs, min_inside=a.min_inside, log=log)
    except ValueError as e:
        raise SystemExit(f"fiber-collide: {e}") from None
    pairs = pair_counts(r, times, clu, a.lag, a.cap)
    acc = r["accepted"]
    over = [(u, p, n, e) for u, p, n, e, _ in pairs if n > 3 * e + 5]
    if over:
        log(f"[collide] {len(over)} pairs hold more collisions than 3 x independent firing gives -- locking, or "
            f"false positives of a small partner: " + ", ".join(f"{u}+{p} {n} vs {e:.0f}" for u, p, n, e in
                                                             sorted(over, key=lambda x: -x[2])[:8])
            + ("" if a.cap else " (--cap N keeps at most N x that many)"))
    log(f"[collide] {int(acc.sum()):,} of {len(r['rows']):,} rows of the units are collisions; "
        f"the null passes {100 * r['null_rate']:.2f} % of them")
    for u in r["units"]:
        mu = r["own"] == u
        if (acc & mu).sum():
            ps, cs = np.unique(r["partner"][acc & mu], return_counts=True)
            top = ", ".join(f"{p}: {c}" for p, c in sorted(zip(ps, cs), key=lambda x: -x[1])[:3])
            log(f"[collide]   unit {u}: {int((acc & mu).sum()):,} of {int(mu.sum()):,} (threshold {r['thr'][u]:.2f}; partners {top})")
    # the stage: the sort copied, its .eap made anew
    for typ in ("clu", "clc", "clp"):
        src_p = nio.session_path(a.base, typ, a.elec, variant=m, tag=tag)
        if os.path.exists(src_p):
            shutil.copyfile(src_p, nio.session_path(a.base, typ, a.elec, variant=m, tag=out))
    manifest = [dict(source_idx=int(r["rows"][k]), k1=int(r["own"][k]), tau1=int(r["own_shift"][k]),
                     k2=int(r["partner"][k]), tau2=int(r["lag"][k])) for k in np.flatnonzero(acc)]
    clean = r["rows"][~acc]
    em = fdc.write_eap_membership(a.base, a.elec, parent_tag=out, n_spikes=len(clu), manifest=manifest,
                                  own=(clean, r["own"][~acc]), fresh=True)
    if em:
        log(f"[collide] wrote {os.path.basename(em['eap'])} ({em['cells']:,} cells) and {os.path.basename(em['tcl'])}")
    tp = write_table(nio.session_path(a.base, "collide", a.elec, variant=m, tag=out) + ".tsv", r, times, pairs)
    log(f"[collide] wrote {os.path.basename(tp)}")
    if a.spkc and em:
        try:
            from . import fiber_unmix as fum
        except ImportError:                               # pragma: no cover
            import fiber_unmix as fum
        fum._write_spkc(a.base, a.elec, clu, out, m, nsamp, nchan, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
