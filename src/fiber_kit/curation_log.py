#!/usr/bin/env python3
"""Klusters' curation log (session.cur.<method>.<g>[.<stage>]) and its matrix sidecar (<log>.mat).

    events(path)          every JSON line, as dicts
    pairs(path)           the `pair` ACTION_DETAIL records (merges, CONSIDERED pairs, children leaving), one
                          per pair and action -- the logger writes an entry that leaves its buffer early
                          once provisionally (final: false) and again when it settles (final: true); the
                          final one is kept --
                          each with 'matrices': {name: (nSamples, nChannels) float32 array} when the
                          record points into the sidecar (Klusters with ns-0242), 'merged': True for a
                          GROUP / HIERARCHY_EDIT whose action stayed good, 'role' (filled in for logs
                          older than ns-0243: GROUP / HIERARCHY_EDIT -> merged, CONSIDERED -> considered),
                          'kept' (the action was not undone) and 'together' (see `together`)
                          With Klusters ns-0244 also 'spaces': {space: {name: matrix}} -- the same
                          17 matrices from each feature space's .spk ('shown' is the space on screen,
                          = 'matrices') -- and 'space_info': {space: its mat_spaces entry}
    probe(path)           the log's copy of the probe (SESSION_CONTEXT detail "probe", ns-0244): each
                          channel's probe, shank, site and x / y in um, every site of each probe, the
                          .probe files themselves, and the recording's sampling and gain
    together(role, kept)  the label a "same unit?" model learns from one pair record: True for a merge
                          kept, or a split / recluster undone (its pieces belonged together); False for a
                          pair left apart, a merge undone, or a split / recluster kept; None where the
                          record does not say (a spike move, a piece against a reference)
    merge_shape(A, tA, B, tB, all_t)
                          the same computation as Klusters' compute/mergeshape.h, in numpy: align both
                          clusters' spikes to their pooled median, then the 17 matrices and the scalars

Matrices are sample-major (nSamples x nChannels) as Klusters writes them; names in `MAT_NAMES` order.
"""
import json
import os

import numpy as np

MAT_NAMES = ("median_a", "median_b", "median_ab",
             "resid_mean_a", "resid_var_a", "resid_mean_b", "resid_var_b", "resid_mean_ab", "resid_var_ab",
             "median_a_early", "median_a_late", "median_b_early", "median_b_late",
             "median_a_short_isi", "median_a_long_isi", "median_b_short_isi", "median_b_long_isi")


def events(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


_SPLITS = ("split_off_vs_source", "split_parts", "recluster_pieces")


def together(role, kept):
    """Whether the curator's decision says the pair is one unit (see the module doc)."""
    if role == "merged":
        return bool(kept)
    if role == "considered":
        return False
    if role in _SPLITS:
        return not kept
    return None


def pairs(path, matrices=True):
    """The pair records of one curation log, with their matrices read from the sidecar."""
    ev = events(path)
    status = {}
    for e in ev:
        if "action" in e and "event" not in e:
            status[e.get("action_idx")] = e.get("status")
    out, mm, seen = [], {}, {}
    for e in ev:
        if e.get("event") != "ACTION_DETAIL" or e.get("detail") != "pair":
            continue
        key = (e.get("session_id"), e.get("action_idx"), e.get("cluster_a"), e.get("cluster_b"), e.get("layer"),
               e.get("role"))
        if key in seen:                                 # the provisional copy, then the final one
            if not e.get("final", True):
                continue
            out[seen[key]] = None
        r = dict(e)
        kept = e.get("status", status.get(e.get("action_idx"))) == "good"
        role = e.get("role") or {"GROUP": "merged", "HIERARCHY_EDIT": "merged",
                                 "CONSIDERED": "considered"}.get(e.get("action"))
        r["role"], r["kept"] = role, kept
        r["merged"] = role == "merged" and kept
        r["together"] = together(role, kept)
        if matrices and "mat_offset" in e:
            mf = os.path.join(os.path.dirname(os.path.abspath(path)), e.get("mat_file") or os.path.basename(path) + ".mat")
            if mf not in mm:
                mm[mf] = np.memmap(mf, np.float32, "r") if os.path.exists(mf) else None
            k, ns, nc = e["mat_shape"]
            if mm[mf] is not None:
                a = int(e["mat_offset"]) // 4
                blk = np.asarray(mm[mf][a:a + k * ns * nc]).reshape(k, ns, nc)
                names = e.get("mat_names") or MAT_NAMES
                r["matrices"] = dict(zip(names, blk))
                if e.get("mat_spaces"):
                    r["spaces"], r["space_info"] = {}, {}
                    for sp in e["mat_spaces"]:
                        k2, ns2, nc2 = sp["shape"]
                        a2 = (int(e["mat_offset"]) + int(sp["rel_offset"])) // 4
                        b2 = np.asarray(mm[mf][a2:a2 + k2 * ns2 * nc2])
                        if b2.size == k2 * ns2 * nc2:
                            r["spaces"][sp["space"]] = dict(zip(names, b2.reshape(k2, ns2, nc2)))
                            r["space_info"][sp["space"]] = sp
        seen[key] = len(out)
        out.append(r)
    return [r for r in out if r is not None]


def probe(path):
    """The probe record of a curation log (the last one written), or None for a log without one.

    Returns the record's 'probe' map (per channel, in the group's .spk channel order: 'channels',
    'probe_id', 'shank', 'site', 'x_um', 'y_um' with NaN where unknown; 'probes': each probe's
    'site_channel' / 'site_shank' / 'site_x_um' / 'site_y_um' over all its sites and 'content', the
    .probe file) with 'recording' (n_samples, peak_index, sample_rate, uv_per_unit, ...) added.
    The matrices' columns are 'mat_channels' of each pair record, in this order.
    """
    rec = None
    for e in events(path):
        if e.get("event") == "SESSION_CONTEXT" and e.get("detail") == "probe":
            rec = e
    if rec is None:
        return None
    out = dict(rec.get("probe") or {})
    for k in ("x_um", "y_um"):
        out[k] = [np.nan if v is None else v for v in out.get(k, [])]
    out["recording"] = rec.get("recording") or {}
    out["parameter_file"] = rec.get("parameter_file")
    return out


def _median(X):
    """Per-point upper middle (nth_element at size / 2), as mergeshape.h."""
    return np.partition(X, X.shape[0] // 2, axis=0)[X.shape[0] // 2]


def merge_shape(A, tA, B, tB, all_t, max_shift=4, burst_s=0.020, min_sub=5):
    """compute/mergeshape.h in numpy.  A, B: (n, nSamples, nChannels) waveforms (the .spk layout); tA, tB
    their times (s); all_t every spike time of A u B.  Returns a dict: ok, matrices {name: (nS, nC)},
    aligned_cos, spread_a, spread_b, shift_mean_a / _sd_a / _mean_b / _sd_b, used_a, used_b."""
    A = np.asarray(A, np.float32)
    B = np.asarray(B, np.float32)
    nA, nB = len(A), len(B)
    R = dict(ok=False)
    if nA < min_sub or nB < min_sub or A.shape[1] < 2 * max_shift + 2:
        return R
    X = np.concatenate([A, B]).copy()
    nS, nC = X.shape[1], X.shape[2]
    M = _median(X)
    win = slice(max_shift, nS - max_shift)
    best = np.full(len(X), -np.inf)
    sh = np.zeros(len(X), np.int64)
    for s in range(-max_shift, max_shift + 1):
        v = (X[:, max_shift + s:nS - max_shift + s].astype(np.float64) * M[win]).sum((1, 2))
        b = v > best                                   # strict: ties keep the first (smallest) shift
        best[b] = v[b]
        sh[b] = s
    idx = np.clip(np.arange(nS)[None, :] + sh[:, None], 0, nS - 1)
    X = X[np.arange(len(X))[:, None], idx]
    ia, ib = np.arange(nA), np.arange(nA, nA + nB)
    nan = np.full((nS, nC), np.nan, np.float32)
    def med(r):
        return _median(X[r]) if len(r) >= min_sub else nan

    def rs(r, m):
        if not len(r) or np.isnan(m).any():
            return nan, nan
        d = X[r].astype(np.float64) - m
        mu = d.mean(0)
        return mu.astype(np.float32), np.maximum(0.0, (d * d).mean(0) - mu * mu).astype(np.float32)

    mats = {}
    mats["median_a"], mats["median_b"], mats["median_ab"] = med(ia), med(ib), med(np.r_[ia, ib])
    for k, r in (("a", ia), ("b", ib), ("ab", np.r_[ia, ib])):
        mats[f"resid_mean_{k}"], mats[f"resid_var_{k}"] = rs(r, mats[f"median_{k}"])
    allt = np.sort(np.asarray(all_t, float))
    for k, r, t in (("a", ia, np.asarray(tA, float)), ("b", ib, np.asarray(tB, float))):
        o = r[np.argsort(t, kind="stable")]
        third = len(o) // 3
        mats[f"median_{k}_early"], mats[f"median_{k}_late"] = med(o[:third]), med(o[len(o) - third:])
        pos = np.searchsorted(allt, t, side="left")
        gap = np.where(pos > 0, t - allt[np.maximum(pos - 1, 0)], np.inf)
        mats[f"median_{k}_short_isi"], mats[f"median_{k}_long_isi"] = med(r[gap < burst_s]), med(r[gap >= burst_s])
    m32a, m32b = mats["median_a"], mats["median_b"]
    ma, mb, mab = (mats[n].astype(np.float64) for n in ("median_a", "median_b", "median_ab"))
    # float products summed in double, as the header's loop does
    def f64(x):
        return np.asarray(x, np.float32).astype(np.float64).sum()
    den = np.sqrt(f64(m32a * m32a) * f64(m32b * m32b))

    def spread(m, mu, var):
        mu = mu.astype(np.float64); var = var.astype(np.float64)
        own = (var + mu * mu).sum()
        return float((var + (mu + m - mab) ** 2).sum() / own) if own > 0 else float("nan")

    R.update(ok=True, matrices=mats, aligned_cos=float(f64(m32a * m32b) / den) if den > 0 else float("nan"),
             spread_a=spread(ma, mats["resid_mean_a"], mats["resid_var_a"]),
             spread_b=spread(mb, mats["resid_mean_b"], mats["resid_var_b"]),
             shift_mean_a=float(sh[:nA].mean()), shift_sd_a=float(sh[:nA].std()),
             shift_mean_b=float(sh[nA:].mean()), shift_sd_b=float(sh[nA:].std()), used_a=nA, used_b=nB)
    return R
