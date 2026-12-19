#!/usr/bin/env python3
# ══════════════════════════════════════════════════════════════════════════════
#  fiber_autoclean.py  —  clean the messy children of a sort the way the curator does
#
#  What a curator does by hand on a child whose quality dot is red (Klusters): Split
#  Off Spurious Spikes once, then Strip Residual Outliers once, and looks at what is
#  left.  This stage does those two steps on every messy unit of a stage:
#
#    0. ARTIFACTS   first, over every spike of the group: a spike with a channel that reads
#               zero or near zero (magnitude <= --zero-eps x the channel's noise, 0.05) for
#               --zero-run samples in a row (8) in the RAW window -- a blanked stretch of the
#               recording -- goes to the artifact cluster 0, whatever cluster it was in.
#               --flat-k K (0 = off) sends there too every spike whose largest peak-to-peak over
#               the channels is under K x the channel's noise (1.4826 x MAD of the windows'
#               first four samples): a detection with no signal on it.
#    1. MESSY   a unit of at least --min-n spikes whose quality value
#               (fiber_corecut.residual_variance, the waveform view's quality dot, on the
#               session's method .spk) is at or above --q-dirty (0.52, the red of the dot);
#               --q-dirty 0 takes every unit of that size.
#    2. CORE CUT   fiber_corecut.analyse (Klusters' Split Off Spurious Spikes), --core-cuts
#               times (default 1), on the RAW .spk.standard windows -- the space the
#               curator makes it in -- of what is left each time; units under --cc-min
#               spikes skip it.  What is cut off is the unit's SPURIOUS piece.
#    3. STRIP   fiber_corecut.residual_outliers (Klusters' Strip Residual Outliers, both
#               tails at --strip-k, per --strip-chunk-min minutes), --strips times
#               (default 1), on what is left.  What it flags is the unit's OUTLIER piece.
#    4. (option) --kk-out 1: the spikes taken out (spurious + outliers, pooled) are
#               sorted by the classic KlustaKwik (fiber-kit's klustakwik.py: no time
#               chunks) on the --kk-features leading principal components of their
#               windows about the per-point median -- Klusters' median-waveform residual
#               recluster.  Each of its clusters of at least --kk-min-n spikes is a piece
#               of its own; the rest stay the spurious / outlier pieces.
#
#  The units are the stage's CHILDREN when it has a hierarchy (.clc/.clp beside the .clu),
#  else its clusters.  With --pieces children (the default) the flat .clu is written
#  unchanged and every piece is a new child under the parent of the unit it came out of
#  (a stage without a hierarchy gets one: each cluster its own child).  With --pieces
#  clusters every piece is a new cluster of the flat .clu, listed as doubtful (kind `cut`),
#  and no hierarchy is written -- the form a Klusters recluster plugin reads back.
#
#  No spike is realigned and none goes to the noise cluster; apart from the artifacts of
#  step 0, cluster 0, the noise cluster and the chunks' reserved clusters are left as they
#  are.  With --pieces children the artifacts are one new child of cluster 0.  Writes
#  <base>.autoclean.<method>.<g>.<out>.tsv, one row per unit examined.
#
#  Measured on sirotaA-jg-000005-20120316-e group 7 (fiber-cluster + fiber-lowmix output,
#  Klusters' own code for the two steps; the project's claude/g7-0316-messy-children-
#  cleanup-recipe-rerun-standard-2026-12-15): one core cut and one strip in the standard
#  space take out the spikes the curator took out for 75-92 % of the spikes in five of
#  eight children, and the quality value of what is left falls from 0.8-2.2 to 0.03-0.3
#  in seven of ten.  They take 40-60 % of a messy child.
# ══════════════════════════════════════════════════════════════════════════════
import argparse
import os
import sys

import numpy as np

try:
    from . import fiber_chunks as fch
    from . import fiber_corecut as fcc
    from . import fiber_doubtful as fdb
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:
    import fiber_chunks as fch
    import fiber_corecut as fcc
    import fiber_doubtful as fdb
    import neuro_io as nio
    import session_yaml as sy

REPORT_COLS = ["unit", "parent", "n_in", "quality", "messy", "n_spurious", "n_outlier", "n_kk", "n_kept",
               "quality_kept", "pieces"]
KIND_SPURIOUS, KIND_OUTLIER, KIND_KK0 = 1, 2, 3            # per-spike piece codes; KlustaKwik's pieces from 3 up


def _even(idx, n):
    return idx if len(idx) <= n else idx[(np.arange(n) * len(idx)) // n]


def median_residual_features(W, k):
    """Klusters' median-waveform residual recluster features: the k leading principal components of
    the windows about their per-point median (not centered again), each scaled to its own range."""
    X = np.asarray(W, np.float64).reshape(len(W), -1)
    R = X - np.median(X, axis=0)
    _, _, Vt = np.linalg.svd(R, full_matrices=False)
    P = R @ Vt[:max(1, min(k, Vt.shape[0]))].T
    span = P.max(0) - P.min(0)
    return P / np.where(span > 1e-12, span, 1.0)


def artifact_rows(rawmm, *, zero_run=8, zero_eps=0.05, flat_k=0.0, block=50000):
    """(zero (n,) bool, flat (n,) bool): spikes with a channel at or near zero -- |x| <= zero_eps x the
    channel noise; zero_eps 0 = exactly zero -- for `zero_run` samples in a row, and (flat_k > 0) spikes
    whose largest peak-to-peak over the channels is under flat_k x the channel noise.  The channel noise
    is 1.4826 x the MAD of the first four samples of up to 20,000 evenly spaced windows.
    rawmm: (n, nSamp, nCh), read in blocks."""
    n = rawmm.shape[0]
    zero = np.zeros(n, bool)
    flat = np.zeros(n, bool)
    if n == 0 or (zero_run <= 0 and flat_k <= 0):
        return zero, flat
    nsd = None
    if flat_k > 0 or zero_eps > 0:
        e = np.asarray(rawmm[_even(np.arange(n), 20000)][:, :4, :], np.float64).reshape(-1, rawmm.shape[2])
        nsd = 1.4826 * np.median(np.abs(e - np.median(e, 0)), 0)
    eps = np.floor(zero_eps * nsd) if zero_eps > 0 else np.zeros(rawmm.shape[2])     # per channel, in ADC units
    fsd = np.where(nsd > 0, nsd, np.inf) if nsd is not None else None
    for s0 in range(0, n, block):
        W = np.asarray(rawmm[s0:s0 + block])
        if zero_run > 0:
            z = np.abs(W.astype(np.int32)) <= eps
            run = np.zeros((W.shape[0], W.shape[2]), np.int32)
            best = np.zeros_like(run)
            for t in range(W.shape[1]):
                run = np.where(z[:, t, :], run + 1, 0)
                np.maximum(best, run, out=best)
            zero[s0:s0 + block] = best.max(1) >= zero_run
        if flat_k > 0:
            ptp = (W.max(1).astype(np.float64) - W.min(1)) / fsd
            flat[s0:s0 + block] = ptp.max(1) < flat_k
    return zero, flat & ~zero


def clean_unit(raw, res, sr, *, core_cuts=1, strips=1, cc_min=200, cc_max=40000, strip_k=3.0,
               strip_chunk=0, kk_out=False, kk_features=5, kk_min_n=20, seed=0):
    """The clean-up of ONE unit.  raw: (n, nSamp, nCh) RAW windows, res: (n,) sample times.
    Returns (code (n,) int8, counts): code 0 = kept, 1 = spurious (past a core cut), 2 = a residual
    outlier, 3.. = a KlustaKwik piece of the taken-out spikes (--kk-out)."""
    n = len(raw)
    code = np.zeros(n, np.int8)
    left = np.arange(n)
    for _ in range(max(0, int(core_cuts))):
        if len(left) < cc_min:
            break
        r = fcc.analyse(raw[left], sr, min_spikes=cc_min, max_ordered=cc_max)
        if not r["ok"] or r["keep"].all():
            break
        code[left[~r["keep"]]] = KIND_SPURIOUS
        left = left[r["keep"]]
    for _ in range(max(0, int(strips))):
        if len(left) < fcc.RESIDUAL_DEFAULTS["min_spikes"]:
            break
        chunk = (res[left] // strip_chunk) if strip_chunk > 0 else None
        flag, _cnt = fcc.residual_outliers(raw[left], chunk=chunk, k_on=strip_k, k_off=strip_k)
        if not flag.any():
            break
        code[left[flag]] = KIND_OUTLIER
        left = left[~flag]
    n_spur, n_outl, n_kk = int((code == KIND_SPURIOUS).sum()), int((code == KIND_OUTLIER).sum()), 0
    out = np.flatnonzero(code > 0)
    if kk_out and len(out) >= max(2 * kk_min_n, kk_features + 2):
        try:
            from .klustakwik import klustakwik as kk_run
        except ImportError:
            from klustakwik import klustakwik as kk_run
        lab = kk_run(median_residual_features(raw[out], kk_features), max_clusters=12, min_clusters=2, seed=seed)
        nxt = KIND_KK0
        for q in np.unique(lab[lab > 0]):                     # label 0 is KlustaKwik's own noise: stays as it was
            m = lab == q
            if m.sum() >= kk_min_n and nxt < 127:
                code[out[m]] = nxt
                nxt += 1
                n_kk += int(m.sum())
    return code, dict(n_spurious=n_spur, n_outlier=n_outl, n_kk=n_kk, n_kept=int((code == 0).sum()))


def autoclean(clu, clc, clp, raw, qual, res, sr, *, noise_id=1, q_dirty=0.52, q_spikes=1000, min_n=100,
              pieces="children", artifacts=None, log=None, **unit_kw):
    """The stage's pass.  clu (n,) clusters; clc (n,) children and clp (child -> cluster table, entry
    i = the cluster of child i + 1), or None, None for a stage without a hierarchy.  raw(ix) / qual(ix)
    -> windows for the cuts / for the quality value.  Returns (clu, clc, clp, rows, doubtful): the
    flat labels (changed only with pieces="clusters"), the child layer (None with pieces="clusters"),
    one dict (REPORT_COLS) per unit examined, and the doubtful entries of the new clusters.
    artifacts: (n,) bool or None -- spikes sent to cluster 0 first (one new child of cluster 0 with
    pieces="children"); they are in no unit afterwards."""
    log = log or (lambda s: None)
    if pieces not in ("children", "clusters"):
        raise ValueError(f"pieces: 'children' or 'clusters', not {pieces!r}")
    clu = np.asarray(clu, np.int64).copy()
    res = np.asarray(res, np.int64)
    art = np.zeros(len(clu), bool) if artifacts is None else (np.asarray(artifacts, bool) & ~fch.is_reserved(clu)
                                                              & (clu != 0))
    clu[art] = 0
    real = (clu > 1) & (clu != noise_id) & ~fch.is_reserved(clu)
    hier = clc is not None and clp is not None
    if hier:
        clc = np.asarray(clc, np.int64).copy()
        clp = np.asarray(clp, np.int64).copy()
        unit = clc
    else:                                                     # each cluster its own child
        clc = np.where(real, clu, 1).astype(np.int64)
        clp = np.zeros(int(clc.max()), np.int64)
        clp[0] = noise_id
        for c in np.unique(clu[real]):
            clp[int(c) - 1] = int(c)
        unit = clc
    out_clu = clu.copy()
    rows, doubtful = [], []
    nxt_child = int(clc.max()) + 1
    new_parents = []
    if art.any() and pieces == "children":                    # the artifacts: one new child of cluster 0
        clc[art] = nxt_child
        new_parents.append(0)
        nxt_child += 1
    nxt_clu = fch.next_free_id(clu)
    ids, cnt = np.unique(unit[real], return_counts=True)
    for u, c in zip(ids, cnt):
        u, c = int(u), int(c)
        if u <= 1 or c < min_n:
            continue
        j = np.flatnonzero((unit == u) & real)
        par = np.unique(clu[j])
        if len(par) != 1:
            raise ValueError(f"child {u} lies in clusters {par.tolist()}: the hierarchy does not nest")
        par = int(par[0])
        q = float(fcc.residual_variance(qual(_even(j, q_spikes))))
        messy = (q_dirty <= 0) or not (q < q_dirty)           # NaN (no value) counts as messy
        row = dict(unit=u, parent=par, n_in=c, quality=q, messy=int(messy), n_spurious=0, n_outlier=0, n_kk=0,
                   n_kept=c, quality_kept=q, pieces="")
        rows.append(row)
        if not messy:
            continue
        code, counts = clean_unit(raw(j), res[j], sr, **unit_kw)
        row.update(counts)
        if not code.any():
            continue
        kept = j[code == 0]
        row["quality_kept"] = float(fcc.residual_variance(qual(_even(kept, q_spikes)))) if len(kept) else float("nan")
        made = []
        for k in np.unique(code[code > 0]):
            rk = j[code == k]
            kind = {KIND_SPURIOUS: "spurious", KIND_OUTLIER: "outlier"}.get(int(k), "kk")
            if pieces == "children":
                clc[rk] = nxt_child
                new_parents.append(par)
                made.append(f"{nxt_child}:{kind}:{len(rk)}")
                nxt_child += 1
            else:
                if nxt_clu >= fch.RESERVED_LO:
                    raise ValueError("autoclean: the new clusters' ids would enter the reserved block")
                out_clu[rk] = nxt_clu
                doubtful.append(dict(cluster=nxt_clu, kind="cut", source=par, n=int(len(rk))))
                made.append(f"{nxt_clu}:{kind}:{len(rk)}")
                nxt_clu += 1
        row["pieces"] = " ".join(made)
    if pieces == "clusters":
        return out_clu, None, None, rows, doubtful
    if new_parents:
        clp = np.concatenate([clp, np.asarray(new_parents, np.int64)])
    return out_clu, clc, clp, rows, doubtful


def write_report(path, rows):
    with open(path, "w") as f:
        f.write("\t".join(REPORT_COLS) + "\n")
        for r in rows:
            f.write("\t".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in REPORT_COLS) + "\n")
    return path


def read_hierarchy(base, elec, method, stage, n):
    """(clc, clp) of the stage, or (None, None) when it has none (or one of another length)."""
    pc = nio.session_path(base, "clc", elec, variant=method, tag=stage)
    pp = nio.session_path(base, "clp", elec, variant=method, tag=stage)
    if not (os.path.exists(pc) and os.path.exists(pp)):
        return None, None
    _, clc = nio.read_clu_file(pc)
    _, clp = nio.read_clu_file(pp)
    clc = np.asarray(clc, np.int64)
    if len(clc) != n or clc.max() > len(clp):
        return None, None
    return clc, np.asarray(clp, np.int64)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="fiber-autoclean",
        description="Clean the messy units of a sort as a curator does in Klusters: on every child (or cluster) "
                    "whose quality value is at or above --q-dirty, one Split Off Spurious Spikes (core cut) and "
                    "one Strip Residual Outliers.  What is taken out stays beside what is kept, as new children "
                    "of the same cluster (or as new clusters); nothing goes to the noise cluster.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    nio.add_clu_args(ap, method_default="stderiv", stage_default="fc_cluster", stage_dest="clu_stage",
                     stage_alias=None)
    ap.add_argument("--res-variant", default="", help="pin the .res variant ('' = the shared .res)")
    ap.add_argument("--noise-id", type=int, default=1, help="the noise cluster (default 1)")
    ap.add_argument("--zero-run", type=int, default=8,
                    help="a spike with a channel reading exactly zero for this many samples in a row (RAW window) "
                         "goes to the artifact cluster 0 (default 8; 0 = off)")
    ap.add_argument("--zero-eps", type=float, default=0.05,
                    help="--zero-run counts a sample as zero when its magnitude is at most this fraction of the "
                         "channel noise (default 0.05; 0 = exactly zero)")
    ap.add_argument("--flat-k", type=float, default=0.0,
                    help="a spike whose largest peak-to-peak over the channels is under this many times the "
                         "channel noise goes to the artifact cluster 0 too (default 0 = off)")
    ap.add_argument("--q-dirty", type=float, default=0.52,
                    help="a unit whose quality value is at or above this is messy and is cleaned (default 0.52, "
                         "the red of Klusters' quality dot; 0 = every unit of at least --min-n spikes)")
    ap.add_argument("--q-spikes", type=int, default=1000, help="spikes per unit the quality value is taken on")
    ap.add_argument("--min-n", type=int, default=100, help="smallest unit examined (default 100)")
    ap.add_argument("--core-cuts", type=int, default=1,
                    help="Split Off Spurious Spikes this many times on what is left (default 1; 0 = none)")
    ap.add_argument("--strips", type=int, default=1,
                    help="Strip Residual Outliers this many times on what is left (default 1; 0 = none)")
    ap.add_argument("--cc-min", type=int, default=200, help="smallest unit the core cut runs on (default 200)")
    ap.add_argument("--cc-max", type=int, default=40000,
                    help="most spikes of a unit that are ordered; above it an evenly spaced subset (default 40000)")
    ap.add_argument("--strip-k", type=float, default=3.0,
                    help="the strip's tails: median + k x 1.4826 MAD (Klusters' default 3)")
    ap.add_argument("--strip-chunk-min", type=float, default=12.0,
                    help="the strip scores a unit per this many minutes (Klusters' 12; 0 = the whole session)")
    ap.add_argument("--kk-out", type=int, default=0,
                    help="1 = sort the taken-out spikes of a unit with the classic KlustaKwik (no time chunks) on "
                         "their median-waveform residual; its clusters become pieces of their own (default 0)")
    ap.add_argument("--kk-features", type=int, default=5, help="--kk-out: residual components (default 5)")
    ap.add_argument("--kk-min-n", type=int, default=20, help="--kk-out: smallest piece kept apart (default 20)")
    ap.add_argument("--pieces", default="children", choices=("children", "clusters"),
                    help="children (default): the flat .clu is unchanged and every piece is a new child of the "
                         "cluster it came out of; clusters: every piece is a new cluster of the flat .clu, listed "
                         "as doubtful, and no hierarchy is written")
    ap.add_argument("--seed", type=int, default=0, help="random seed of --kk-out")
    ap.add_argument("--out-tag", default=None, help="output stage tag (default <clu-stage>_autoclean)")
    ap.add_argument("--final-clu", default=None, metavar="PATH",
                    help="Klusters plugin mode (a sub-session, klusters/fiber-autoclean.yaml): the input is the "
                         "sub-session's seed .clu (no stage tag), the pieces are clusters, and the result is also "
                         "written to PATH with the artifacts as one cluster of their own instead of cluster 0 "
                         "(Klusters gives every id it reads back a new cluster)")
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-autoclean")
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    bad = [m for ok, m in ((a.min_n >= 1, "--min-n >= 1"), (a.zero_run >= 0 and a.flat_k >= 0 and a.zero_eps >= 0, "--zero-run, "
                           "--zero-eps and --flat-k >= 0"), (a.core_cuts >= 0 and a.strips >= 0, "--core-cuts and "
                           "--strips >= 0"), (a.strip_k > 0, "--strip-k > 0"), (a.q_dirty >= 0, "--q-dirty >= 0"),
                           (a.kk_features >= 1 and a.kk_min_n >= 1, "--kk-features and --kk-min-n >= 1")) if not ok]
    if bad:
        raise SystemExit("fiber-autoclean: " + "; ".join(bad))

    if a.final_clu:
        a.clu_stage, a.pieces = "", "clusters"
    cfg = sy.resolve_session_params(a.base, a.elec, verbose=False)
    base = cfg["base"]; NS, NC = int(cfg["nsamp"]), int(cfg["nchan"]); sr = float(cfg["sr"])
    res = nio.read_res_at(base, a.elec, variant=a.res_variant) if a.res_variant else nio.read_res(base, a.elec)
    res = np.asarray(res, np.int64)
    n = len(res)
    _, clu = nio.resolve_clu(a, base, a.elec, n_spikes=n, stage_dest="clu_stage")
    clu = np.asarray(clu, np.int64)
    try:
        rawmm, rs = nio.open_spk(base, a.elec, NS, NC, prefer=nio.prefer_standard())
    except FileNotFoundError:
        raise SystemExit("fiber-autoclean: needs the RAW waveforms (.spk.standard.<group>): the cuts are made "
                         "on them") from None
    if rawmm.shape[0] != n:
        raise SystemExit(f"fiber-autoclean: {os.path.basename(rs.path)} holds {rawmm.shape[0]:,} spikes, the .res {n:,}")
    qmm, qname = rawmm, os.path.basename(rs.path)
    mpath, _ = nio.method_spk_path(base, a.elec, a.clu_method)
    if mpath:
        m = nio.open_spk_file(mpath, NS, NC)
        if m.shape[0] != n:
            raise SystemExit(f"fiber-autoclean: {os.path.basename(mpath)} holds {m.shape[0]:,} spikes, the .res {n:,}")
        qmm, qname = m, os.path.basename(mpath)
    if a.q_dirty > 0 and qmm is rawmm and nio.parse_variant_token(a.clu_method).family != "standard":
        log(f"[autoclean] no .spk of method {a.clu_method}: the quality value is taken on the raw windows, where "
            f"it reads lower (--q-dirty {a.q_dirty} was set on stderiv waveforms)")
    raw = lambda ix: np.asarray(rawmm[np.asarray(ix)], np.float32)   # noqa: E731
    qual = lambda ix: np.asarray(qmm[np.asarray(ix)], np.float32)    # noqa: E731
    clc, clp = read_hierarchy(base, a.elec, a.clu_method, a.clu_stage, n) if a.clu_stage else (None, None)
    zero, flat = artifact_rows(rawmm, zero_run=a.zero_run, zero_eps=a.zero_eps, flat_k=a.flat_k)
    art = (zero | flat) & (clu != 0) & ~fch.is_reserved(clu)
    if a.zero_run > 0 or a.flat_k > 0:
        log(f"[autoclean] artifacts -> cluster 0: {int((zero & art).sum()):,} spikes with a channel at or near zero for "
            f">= {a.zero_run} samples" + (f", {int((flat & art).sum()):,} with no signal (peak-to-peak < "
            f"{a.flat_k:g} x noise on every channel)" if a.flat_k > 0 else "")
            + f" ({int((art & (clu > 1)).sum()):,} of them were in a cluster, {int((art & (clu == 1)).sum()):,} in the noise)")
    log(f"[autoclean] {os.path.basename(base)} group {a.elec}: {n:,} spikes, stage '{a.clu_stage}' "
        f"({'its children' if clc is not None else 'its clusters: no hierarchy'}) | messy at quality >= "
        f"{a.q_dirty:g} ({qname}), units >= {a.min_n} | core cut x{a.core_cuts}, strip x{a.strips}"
        + (", KlustaKwik on what is taken out" if a.kk_out else "") + f" | pieces as {a.pieces}")
    try:
        new, nclc, nclp, rows, doubtful = autoclean(
            clu, clc, clp, raw, qual, res, sr, noise_id=a.noise_id, q_dirty=a.q_dirty, q_spikes=a.q_spikes,
            min_n=a.min_n, pieces=a.pieces, artifacts=art, log=log, core_cuts=a.core_cuts, strips=a.strips, cc_min=a.cc_min,
            cc_max=a.cc_max, strip_k=a.strip_k, strip_chunk=int(round(a.strip_chunk_min * 60.0 * sr)),
            kk_out=bool(a.kk_out), kk_features=a.kk_features, kk_min_n=a.kk_min_n, seed=a.seed)
    except ValueError as e:
        raise SystemExit(f"fiber-autoclean: {e}") from None
    tag = a.out_tag or (f"{a.clu_stage}_autoclean" if a.clu_stage else "autoclean")
    path = nio.write_clu(base, a.elec, new, variant=a.clu_method, tag=tag)
    hpaths = [nio.session_path(base, k, a.elec, variant=a.clu_method, tag=tag) for k in ("clc", "clp")]
    if nclc is not None:
        nio.write_clu_file(hpaths[0], nclc)
        nio.write_clu_file(hpaths[1], nclp)
    else:                                    # an earlier run's pair would no longer match this .clu
        for hp in hpaths:
            if os.path.exists(hp):
                os.remove(hp)
                log(f"[autoclean] removed {os.path.basename(hp)}: an earlier run's hierarchy, not this .clu's")
    rep = write_report(nio.session_path(base, "autoclean", a.elec, variant=a.clu_method, tag=tag) + ".tsv", rows)
    if a.pieces == "clusters":
        fdb.write(base, a.elec, a.clu_method, tag, doubtful)
    if a.final_clu:
        lab = new.copy()
        if art.any():
            lab[art] = int(lab[~fch.is_reserved(lab)].max()) + 1
        nio.write_clu_file(a.final_clu, lab)
        log(f"[autoclean] --final-clu: {os.path.basename(a.final_clu)} ({len(np.unique(lab))} clusters"
            + (f", the {int(art.sum()):,} artifact spikes as cluster {int(lab[art][0])}" if art.any() else "") + ")")
    messy = [r for r in rows if r["messy"]]
    done = [r for r in messy if r["n_kept"] < r["n_in"]]
    taken = sum(r["n_in"] - r["n_kept"] for r in done)
    log(f"[autoclean] {len(rows)} units examined, {len(messy)} messy ({sum(r['n_in'] for r in messy):,} spikes); "
        f"{len(done)} cleaned: {sum(r['n_spurious'] for r in done):,} spurious and "
        f"{sum(r['n_outlier'] for r in done):,} outlier spikes taken out"
        + (f", {sum(r['n_kk'] for r in done):,} of them in KlustaKwik pieces" if a.kk_out else "")
        + f" ({taken / max(1, sum(r['n_in'] for r in done)):.1%} of those units)")
    log(f"[autoclean] wrote {os.path.basename(path)}"
        + ((" (unchanged)" if not art.any() else " (the artifacts in cluster 0, else unchanged)")
           + " + .clc/.clp with the pieces as children" if nclc is not None else " with the pieces as "
           "clusters (doubtful: cut)") + f", {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
