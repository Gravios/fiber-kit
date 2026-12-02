#!/usr/bin/env python3
# ══════════════════════════════════════════════════════════════════════════════
#  fiber_recluster.py  —  Klusters' Recluster Against References, as a stage
#
#  In Klusters (Actions > Recluster > Recluster Against References, Data::
#  createFeatureFileAgainst / integrateReclusteredClusters(.., against)) the
#  curator selects a MIXED cluster and the clean clusters of the cells mixed into
#  it (the REFERENCES).  The mixed cluster is sorted pooled with them, and only
#  the mixed cluster changes:
#    1. THE POOL.  The mixed cluster whole; each reference up to max(1000, 3 x
#       the mixed cluster) spikes -- those inside the mixed cluster's time span,
#       evenly thinned, or, if too few, widened to the nearest outside it on
#       either side in turn.  (--ref-cap overrides the cap.)
#    2. THE SORTER.  KiloKlustaKwik on every column of the space's features,
#       the time column last, with Klusters' default arguments: -MinClusters 2
#       -MaxClusters 12, in KiloKlustaKwik's CLASSIC two-phase pass by default
#       (--kk-chunk-min classic = -ChunkMinutes 0).  The binary's own default
#       (and Klusters' default preference, which passes no flag) is 7-minute
#       chunks (`sorter`; `one` = one chunk of the chunked pass): on 0312 group 8 the
#       7-minute chunks cut each mixed cluster into pieces per chunk.  Without
#       the binary, fiber-kit's klustakwik.py (classic, no time column).
#    3. THE RESULT.  Each sorter cluster that holds spikes of the mixed cluster
#       is a piece; the references keep their spikes and ids.
#
#  What the stage adds, since nobody selects, and the checks after the sort:
#    * WHICH CLUSTERS are mixed: every cluster of --min-size (100) to --max-size
#      (5000) spikes, or --clusters, or the input stage's doubtful list
#      (--doubtful).  Larger clusters are left to the core and noise strips (they
#      can still be references).  Each is reclustered against the labels at the
#      start of the round, so the runs are independent (--jobs).
#    * GOOD clusters: >= --good-min-n (50) spikes and a residual variance around
#      the median waveform of <= --good-resid (1.5) x the noise on EVERY channel
#      (standard .spk; noise from the window's edge samples, as Klusters'
#      waveform quality dot, but per channel), on the labels at the start of
#      the round.  Only good clusters are references or take a folded piece.
#    * ITS REFERENCES: good clusters that OVERLAP it -- each spike of the mixed
#      cluster votes for its nearest other cluster (Mahalanobis distance, time
#      left out), and a cluster with >= --ref-min-share of the votes overlaps --
#      of which --refs (3) are drawn at random (--ref-pick nearest: the 3 with
#      most votes).  --pairs names them by hand.  The references come out exactly
#      as they went in.
#    * THE NEW CLUSTERS: the largest piece keeps the mixed cluster's id; pieces
#      under --min-piece (25) spikes, too few to judge, become one doubtful
#      `small` cluster per mixed cluster; every other piece is a new cluster,
#      checked by a WINDOWED WAVEFORM XCORR:
#      its median waveform (standard .spk) against every cluster's, the best
#      cosine over +-6 sample shifts (--xcorr-shift; 4 before 0.87.6) under Klusters'
#      Hamming correlation window (+-0.3 ms around the peak), DC removed per channel;
#      non-circular since 0.87.6: the shifted window is cut from the template's own
#      samples (fiber_lib.wcos_*), never wrapped round by np.roll.  The best match at or
#      above --xcorr-thr (0.98) whose refractory CCG with the piece is not a veto:
#        - the mixed cluster's kept part, or another new cluster of the round ->
#          the piece JOINS it (the sorter over-split one cell);
#        - an existing good cluster (a reference or any other) -> the piece is
#          FOLDED into it, after
#          every check of the round (--no-fold: it stays a cluster of its own,
#          the match reported, doubtful `cut`).  The sort and the checks see the
#          references as they went in; only the fold adds to them;
#        - none -> it stays a cluster of its own.
#      A messy target's (a group's) kept part is folded the same way; any other
#      kept part is checked for the report only.
#    * MESSY clusters (not good) are GROUPED before each round: the pairs at a
#      windowed xcorr >= --group-thr (0.95), best first, join while both groups
#      are under --group-size (300) spikes, and each group is reclustered as one
#      cluster (a messy cluster with no partner, by itself).  Round 1 looks at
#      every cluster up to --max-size (or the ones named); every later round at
#      what the round before touched that is still messy (--rounds 2), and after
#      the last round the messy ones are grouped once more and left so.  At the
#      end every cluster the stage made, and every group, is doubtful: `cut`
#      when good, `small` under --good-min-n spikes, `dirty` otherwise.
#    * THE POOL is capped at --pool-max (6000) spikes: past it each reference's
#      share is cut evenly below Klusters' cap (the mixed cluster always whole).
#
#  Writes .clu + .clc + .clp (<in>_recluster; --no-emit-hierarchy: the .clu only), with a child per
#  (input child, recluster piece) -- the input's .clc when it has one, else its clusters -- so a folded or
#  joined piece is a child of its own under the cluster it went into; <base>.recluster.<method>.<g>.<stage>.tsv
#  (one row per piece and round: the references with their vote shares, the
#  spikes pooled per reference, the reference it sorted with, the xcorr match,
#  its score and CCG verdict, what was done) and the doubtful list (the input's,
#  carried, plus the new clusters).  Cluster 0, the noise cluster, the reserved
#  chunk clusters and --keep-ids are never mixed and never references.
# ══════════════════════════════════════════════════════════════════════════════
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

try:
    from . import fiber_ccg as fcg
    from . import fiber_chunks as fch
    from . import fiber_doubtful as fdb
    from . import fiber_lib as fl
    from . import fiber_pca as fpca
    from .fiber_refiberize import FiberHierarchy
    from .klustakwik import klustakwik as kk_classic     # the module name is shadowed in the package
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:
    import fiber_ccg as fcg
    import fiber_chunks as fch
    import fiber_doubtful as fdb
    import fiber_lib as fl
    import fiber_pca as fpca
    from fiber_refiberize import FiberHierarchy
    from klustakwik import klustakwik as kk_classic
    import neuro_io as nio
    import session_yaml as sy

REPORT_COLS = ["round", "mixed", "n_mixed", "references", "pooled", "piece", "n", "sorted_with", "ref_share", "match",
               "xcorr", "ccg", "action"]


# ── the sorter ──────────────────────────────────────────────────────────────────────────────────────
def find_kk(choice):
    """The KlustaKwik to run: `python` (klustakwik.py), a path, or `auto` -- $FK_KK_BIN, then
    KiloKlustaKwik_cpu on the PATH, else python."""
    if choice and choice != "auto":
        if choice == "python":
            return "python"
        p = shutil.which(choice) or (choice if os.path.isfile(choice) else None)
        if not p:
            raise SystemExit(f"fiber-recluster --kk {choice}: not found")
        return p
    for c in (os.environ.get("FK_KK_BIN", ""), "KiloKlustaKwik_cpu"):
        p = shutil.which(c) if c else None
        if p:
            return p
    return "python"


def run_kk(F, kk, kmin, kmax, sr, chunk_min=None, max_possible=0, max_iter=0):
    """Labels of the pool's features F (time column last), as Klusters' recluster runs the sorter:
    `<exe> <base> 1 -MinClusters kmin -MaxClusters kmax -UseFeatures 1..1` (+ -ChunkMinutes if
    chunk_min is not None).  kk == "python": klustakwik.py on the columns without the time."""
    F = np.asarray(F)
    if kk == "python":
        return np.asarray(kk_classic(np.asarray(F[:, :-1], np.float64), max_clusters=kmax, min_clusters=kmin),
                          np.int64)
    yaml = (f"acquisitionSystem: {{nBits: 16, nChannels: 1, samplingRate: {float(sr):g}, voltageRange: 20, "
            "amplification: 1000, offset: 0}\nspikeDetection:\n  channelGroups:\n    - channels: [0]\n"
            "      nSamples: 32\n      peakSampleIndex: 16\n      nFeatures: 3\n")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "k.yaml"), "w") as fh:
            fh.write(yaml)
        with open(os.path.join(d, "k.fet.standard.1"), "wb") as fh:
            np.array([F.shape[1]], np.int32).tofile(fh)
            np.rint(F).astype("<i8").tofile(fh)
        cmd = [kk, "k", "1", "-Method", "standard", "-MinClusters", str(kmin), "-MaxClusters", str(kmax),
               "-UseFeatures", "1" * F.shape[1]]
        if os.path.basename(kk).startswith("KiloKlustaKwik"):
            if chunk_min is not None:
                cmd += ["-ChunkMinutes", f"{float(chunk_min):g}"]
            if int(max_iter) > 0:
                cmd += ["-MaxIter", str(int(max_iter))]
            if int(max_possible) > 0:                     # the cluster-id space every array is sized by (500 by
                cmd += ["-MaxPossibleClusters", str(int(max_possible))]   # default; cleared on every split try)
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=7200)
        out = sorted(glob.glob(os.path.join(d, "k.clu.*")))
        if r.returncode != 0 or not out:
            raise RuntimeError(f"{os.path.basename(kk)} failed (rc {r.returncode}): {(r.stdout + r.stderr)[-300:]}")
        lab = np.fromfile(out[0], dtype=np.int32)[1:].astype(np.int64)
    if lab.size != len(F):
        raise RuntimeError(f"{os.path.basename(kk)} returned {lab.size} labels for {len(F)} spikes")
    return lab


def run_rkk(W, rows, p):
    """fiber-session's rkk on the pool: its per-cluster realign loop (fiber_session._rkk_realign) --
    fiber-kit's CEM with the noise cluster on the top --rkk-dims PCs of the masked waveforms, then
    {realign each cluster to its own median, re-featurize, re-cluster} --rkk-iters times -- starting
    at --max-clusters.  Its reserve (the noise cluster and clusters under --min-piece) is a label of
    its own."""
    try:
        from . import fiber_session as fs
    except ImportError:
        import fiber_session as fs
    waves = np.asarray(W[rows], np.float64)
    lab = np.asarray(fs._rkk_realign(waves, p["mask"], int(p["rkk_dims"]), int(p["kmax"]), int(p["min_piece"]),
                                     iters=int(p["rkk_iters"]), delete=True, basis=None), np.int64)
    lab[lab < 0] = int(lab.max()) + 1 if (lab >= 0).any() else 0
    return lab


# ── the pool (Data::createFeatureFileAgainst) ───────────────────────────────────────────────────────
def reference_cap(n_mixed):
    """KlustersDoc::reclusterReferenceCap: three times the mixed cluster, at least 1000."""
    return max(1000, 3 * int(n_mixed))


def take_reference(rt, t_first, t_last, cap):
    """Offsets into a reference's time-sorted spike times `rt` that go into the pool: all of them
    up to `cap`; else those inside [t_first, t_last] thinned evenly to `cap`; else that span widened
    to the nearest outside it, one spike at a time on the nearer-widened side."""
    n = len(rt)
    if cap < 1 or n <= cap:
        return np.arange(n)
    lo = int(np.searchsorted(rt, t_first, "left"))
    hi = int(np.searchsorted(rt, t_last, "right"))
    inside = hi - lo
    if inside >= cap:
        return lo + (np.arange(cap) * inside) // cap
    a, b = lo, hi
    while b - a < cap:                                    # Klusters' loop: left when (lo - a) <= (b - hi)
        can_l, can_r = a > 0, b < n
        if not can_l and not can_r:
            break
        if can_l and (not can_r or (lo - a) <= (b - hi)):
            a -= 1
        else:
            b += 1
    return np.arange(a, b)


# ── references, chosen ──────────────────────────────────────────────────────────────────────────────
def _gauss(X, cap, rng):
    if len(X) > cap:
        X = X[np.sort(rng.choice(len(X), cap, replace=False))]
    mu = X.mean(0)
    C = np.cov(X, rowvar=False)
    C = C + np.eye(len(mu)) * 1e-6 * max(float(np.trace(C)), 1e-12)
    return mu, np.linalg.cholesky(C)


def pick_references(Fs, clu, mixed, candidates, nrefs, min_share, gauss, cap=2000):
    """The --refs candidates nearest to the mixed cluster's spikes: (ids, vote shares).  Fs: spatial
    features (no time); gauss: a cache {cluster: (mean, cholesky)}."""
    ix = np.flatnonzero(clu == mixed)
    if len(ix) > cap:
        ix = ix[np.linspace(0, len(ix) - 1, cap).round().astype(np.int64)]
    X = Fs[ix]
    cands = [c for c in candidates if c != mixed and c in gauss]
    if not cands:
        return [], []
    d2 = np.empty((len(X), len(cands)))
    for j, c in enumerate(cands):
        mu, L = gauss[c]
        z = np.linalg.solve(L, (X - mu).T)
        d2[:, j] = (z * z).sum(0)
    votes = np.bincount(np.argmin(d2, 1), minlength=len(cands)) / float(len(X))
    order = np.argsort(-votes)[:int(nrefs)]
    keep = [k for k in order if votes[k] >= float(min_share)]
    return [int(cands[k]) for k in keep], [float(votes[k]) for k in keep]


# ── one mixed cluster ───────────────────────────────────────────────────────────────────────────────
def recluster_against(F, clu, res, mixed, refs, p):
    """Recluster the mixed cluster against `refs` (input labels).  Returns pieces: a list of dicts
    {rows, sorted_with (reference id or -1), ref_share}, largest first, plus the pooled counts."""
    order_of = lambda u: np.flatnonzero(clu == u)        # noqa: E731  -- rows ascending = time order
    mix = order_of(mixed)
    t0, t1 = res[mix[0]], res[mix[-1]]
    cap = int(p["ref_cap"]) if int(p["ref_cap"]) > 0 else reference_cap(len(mix))
    if int(p.get("pool_max", 0)) > 0 and refs:          # the pool's size cap: each reference's share cut evenly
        room = max(int(p["pool_max"]) - len(mix), 0)
        cap = max(min(cap, room // len(refs)), 1)
    rows, origin, pooled = [mix], [np.full(len(mix), mixed)], {}
    for r in refs:
        rr = order_of(r)
        take = rr[take_reference(res[rr], t0, t1, cap)]
        pooled[r] = len(take)
        rows.append(take); origin.append(np.full(len(take), r))
    rows = np.concatenate(rows); origin = np.concatenate(origin)
    srt = np.argsort(rows, kind="stable")                # the sorter sees the pool in time order
    rows, origin = rows[srt], origin[srt]
    if p.get("sorter") == "rkk":
        lab = run_rkk(p["W"], rows, p)
    else:
        lab = run_kk(F[rows], p["kk"], p["kmin"], p["kmax"], p["sr"], p["chunk_min"], p.get("max_possible", 0),
                     p.get("max_iter", 0))
    pieces = []
    for s in np.unique(lab[origin == mixed]):
        in_s = lab == s
        n_ref = {r: int((in_s & (origin == r)).sum()) for r in refs}
        tot = int(in_s.sum())
        best = max(n_ref, key=n_ref.get) if n_ref else -1
        share = (n_ref[best] / tot) if n_ref else 0.0
        sw = best if (n_ref and share >= float(p["ref_hold"])) else -1
        pieces.append(dict(rows=rows[in_s & (origin == mixed)], sorted_with=int(sw), ref_share=float(share)))
    pieces.sort(key=lambda q: -len(q["rows"]))
    return pieces, pooled


_PP = None                        # (features, labels, times, parameters), inherited by forked workers


def _pool_one(task):
    import time as _t
    mixed, refs = task
    F, clu, res, p = _PP
    t0 = _t.time()
    pieces, pooled = recluster_against(F, clu, res, mixed, refs, p)
    pooled["_secs"] = _t.time() - t0
    return mixed, (pieces, pooled)


def _pool_init():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


# ── the windowed xcorr ──────────────────────────────────────────────────────────────────────────────
def hamming_window(nsamp, peak, half_width):
    """Klusters' correlation window (fiber_realign.realign_kernel_weights 'hamming'): 0.54 + 0.46 cos
    over peak +- half_width samples, 0 outside."""
    d = np.arange(nsamp, dtype=np.float64) - float(peak)
    hw = float(max(1, int(half_width)))
    return np.where(np.abs(d) <= hw, 0.54 + 0.46 * np.cos(np.pi * d / hw), 0.0)


def template(Wt, rows, cap, rng):
    if len(rows) > cap:
        rows = np.sort(rng.choice(rows, cap, replace=False))
    return np.median(np.asarray(Wt[rows], np.float64), 0)


def windowed_xcorr(t, Ts, wx):
    """The windowed xcorr of template t with each of Ts: Klusters' Hamming correlation window over the
    peak +- half-width, the best cosine over shifts of up to +-shift samples (fiber_lib.wcos_row:
    non-circular, DC removed per channel).  wx = (peak, half_width, shift) -> (m,)."""
    return fl.wcos_row(t, np.stack(Ts), *wx)


def check_piece(rows, cur, res, Wt, piece_id, cand_ids, p, rng, tcache):
    """The piece's best match among the clusters `cand_ids` of the labels `cur`: (id, xcorr, ccg verdict)
    for the highest windowed xcorr >= thr whose refractory CCG with the piece is not a veto; (-1, best
    xcorr, '') when none."""
    t = template(p["Wt"], rows, p["tcap"], rng)
    ids = [k for k in cand_ids if k != piece_id]
    for k in ids:
        if k not in tcache:
            tcache[k] = template(p["Wt"], np.flatnonzero(cur == k), p["tcap"], rng)
    if not ids:
        return -1, float("nan"), ""
    sc = windowed_xcorr(t, [tcache[k] for k in ids], p["wx"])
    tp = res[rows]
    dur = float(res[-1] - res[0]) if len(res) > 1 else 1.0
    best_any = float(sc.max())
    for j in np.argsort(-sc):
        if sc[j] < p["xthr"]:
            break
        g = fcg.refractory_gate(tp, res[cur == ids[j]], dur, p["refrac"], thr=0.3, min_exp=5.0)
        if g["verdict"] != "veto":
            return int(ids[j]), float(sc[j]), g["verdict"]
    return -1, best_any, ""


def channel_residual_variance(Wt, rows, rng, cap=1000):
    """Per channel, the residual variance of the spikes around their median waveform over the window
    without its edges, over the channel's noise -- the mean square of the edge samples (the first and
    last tenth), as Klusters' waveform quality dot (fiber_corecut.residual_variance) takes it, but
    per channel and as a ratio: 1 = the background only.  On <= cap spikes; NaN under 5 samples."""
    if len(rows) > cap:
        rows = np.sort(rng.choice(rows, cap, replace=False))
    W = np.asarray(Wt[rows], np.float64)
    ns = W.shape[1]
    e = max(2, ns // 10)
    if ns - 2 * e < 1 or len(W) < 2:
        return np.full(W.shape[2], np.nan)
    ed = np.r_[0:e, ns - e:ns]
    noise = (W[:, ed, :] ** 2).mean((0, 1))
    med = np.median(W, 0)
    v = ((W - med) ** 2)[:, e:ns - e, :].mean((0, 1))
    return np.where(noise > 0, v / np.where(noise > 0, noise, 1.0), np.nan)


def group_messy(cur, ids, size, Wt, p, rng, thr, target):
    """Fold messy clusters that correlate into groups of about `target` spikes: the pairs at a windowed
    xcorr >= thr (the check's window and shifts), best first, join while both groups are under
    `target`.  Returns the groups as lists of ids, the largest member first (it names the group);
    a cluster with no partner is a group of its own."""
    ids = [int(u) for u in ids]
    if len(ids) < 2:
        return [[u] for u in ids]
    T = [template(Wt, np.flatnonzero(cur == u), p["tcap"], rng) for u in ids]
    S = fl.wcos_matrix(np.stack(T), *p["wx"])
    np.fill_diagonal(S, -1.0)
    root = list(range(len(ids)))
    tot = [int(size[u]) for u in ids]

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    iu, ju = np.triu_indices(len(ids), 1)
    sc = S[iu, ju]
    for k in np.argsort(-sc):
        if sc[k] < float(thr):
            break
        a, b = find(int(iu[k])), find(int(ju[k]))
        if a == b or tot[a] >= int(target) or tot[b] >= int(target):
            continue
        root[b] = a
        tot[a] += tot[b]
    out = {}
    for k, u in enumerate(ids):
        out.setdefault(find(k), []).append(u)
    return [sorted(g, key=lambda u: (-size[u], u)) for g in out.values()]


# ── collisions: residual concentrated at the spike centre ──────────────────────────────────────────
def channel_noise(Wt, rows, rng, cap=5000):
    """Per-channel noise variance: the mean square of the window's edge samples (first and last tenth)
    of up to `cap` of `rows` -- the noise the residual-variance measure takes."""
    if len(rows) > cap:
        rows = np.sort(rng.choice(rows, cap, replace=False))
    W = np.asarray(Wt[rows], np.float64)
    e = max(2, W.shape[1] // 10)
    return (W[:, np.r_[0:e, W.shape[1] - e:W.shape[1]], :] ** 2).mean((0, 1))


def _shift0(T, s):
    """T (nsamp, nch) moved by s samples along time, zeros shifted in (not np.roll: no wrap-round)."""
    out = np.zeros_like(T)
    if s > 0:
        out[s:] = T[:-s]
    elif s < 0:
        out[:s] = T[-s:]
    else:
        out[:] = T
    return out


def center_scores(W, cands, templates, noise, peak, half_width, shift=2):
    """Per spike: fit a * T shifted by s (zeros shifted in, no wrap-round) for T in its candidate templates and |s| <= shift (least squares over
    the whole window), keep the best fit, and score its residual R in noise units (R^2 / noise per
    channel): `center` = the Hamming-weighted mean over peak +- half_width, `outer` = the mean outside it,
    score = center - outer.  A spike that is one cell's scores ~0; a second spike landing on its centre
    leaves residual there.  W: (n, nsamp, nch); cands: (n, k) indices into `templates` (-1 = none).
    Returns score, center, outer, best template index, gain, shift."""
    W = np.asarray(W, np.float64)
    n, ns, nch = W.shape
    h = hamming_window(ns, peak, half_width)
    out_m = h == 0
    inv = 1.0 / np.maximum(np.asarray(noise, np.float64), 1e-12)
    TT = np.stack([_shift0(np.asarray(t, np.float64), s_) for t in templates for s_ in range(-shift, shift + 1)])
    ns_ = 2 * shift + 1
    best = np.full(n, np.inf); bi = np.full(n, -1); bg = np.zeros(n); bs = np.zeros(n, int)
    bR = np.zeros_like(W)
    for j in range(cands.shape[1]):
        k = cands[:, j]
        ok = k >= 0
        for s_ in range(ns_):
            T = TT[np.where(ok, k, 0) * ns_ + s_]
            a = (W * T).sum((1, 2)) / np.maximum((T * T).sum((1, 2)), 1e-12)
            R = W - a[:, None, None] * T
            e = (R * R * inv).sum((1, 2))
            better = ok & (e < best)
            best[better] = e[better]; bi[better] = k[better]; bg[better] = a[better]; bs[better] = s_ - shift
            bR[better] = R[better]
    Z = bR * bR * inv                                          # residual^2 in noise units
    center = (Z * h[None, :, None]).sum((1, 2)) / (h.sum() * nch)
    outer = Z[:, out_m, :].mean((1, 2)) if out_m.any() else np.zeros(n)
    return center, center, outer, bi, bg, bs


def nearest_good(Tq, Tgood, wx, k):
    """Indices of the k good templates with the highest windowed xcorr to each query template."""
    if not len(Tgood):
        return np.full((len(Tq), 0), -1)
    sc = fl.wcos_cross(np.stack(Tq), np.stack(Tgood), *wx)
    return np.argsort(-sc, axis=1)[:, :k]


def recluster(clu, F, res, sr, *, Wt, peak, clusters=None, pairs=None, doubtful=(), doubtful_only=False, keep_ids=(),
              noise_id=1, min_size=100, max_size=5000, min_piece=25, nrefs=3, ref_pick="random", ref_min_share=0.05, ref_cap=0,
              ref_hold=0.5, kk="python", kmin=2, kmax=12, chunk_min=0.0, xcorr_thr=0.98, xcorr_window_ms=0.3,
              xcorr_shift=6, refrac_ms=2.0, rounds=2, fold=True, good_min_n=50, good_resid=1.5, group_thr=0.95,
              group_size=300, pool_max=6000, max_possible=None, max_iter=0, collision_q=0.99,
              collision_min_rounds=None, collisions_out=None, sorter="kk", W=None, rkk_dims=6, rkk_iters=2, seed=0, jobs=1,
              log=None, pieces_out=None):
    """Recluster Against References on the clusters of a flat .clu, in rounds.

    F: (n, d+1) features, the time column last; res: spike times (samples); Wt: (n, nsamp, nch)
    waveforms for the templates of the windowed xcorr, peak at sample `peak`; doubtful: the input
    stage's doubtful ids (with doubtful_only the only clusters reclustered).  A GOOD cluster -- a
    reference, or a cluster a piece can be folded into -- has >= good_min_n spikes and a residual
    variance around its median waveform <= good_resid x the noise on every channel
    (channel_residual_variance), on the labels at the start of the round.
    pieces_out: a list that receives, per spike, the piece it ended in before any join or fold (its
    input cluster when it was never reclustered) -- the child layer of the hierarchy.

    Round 1 reclusters the chosen clusters (`min_size`..`max_size` spikes) against their references;
    the references come out of the sort and the checks as they went in.  The largest piece keeps the mixed cluster's id; pieces
    under `min_piece` spikes become one doubtful `small` cluster per mixed cluster.  Each other piece is checked by the windowed xcorr
    against every cluster: matched to its own mixed cluster's kept part or to another new cluster of
    the round, it joins it; matched to an existing good cluster (a reference or any other), it is folded into it after the round's checks (fold=False: it
    stays a cluster of its own, the match reported); matched to none, it stays.  Messy clusters (not good)
    are grouped before each round (group_messy: windowed xcorr >= group_thr, groups of about group_size
    spikes) and each group reclustered as one cluster, its kept part folded into a good cluster it matches;
    each later round takes what the one before touched that is still messy, and a last pass only groups.
    Returns (labels, report rows, doubtful entries of the clusters the stage made and the groups)."""
    log = log or (lambda s: None)
    cur = np.asarray(clu, np.int64).copy()
    piece_of = cur.copy()
    res = np.asarray(res, np.int64)
    F = np.asarray(F, np.float64)
    Fs = F[:, :-1]
    keep = set(int(k) for k in keep_ids)
    doubt = set(int(d) for d in doubtful)
    nxt = int(cur.max()) + 1
    report = []
    p = dict(kk=kk, kmin=int(kmin), kmax=int(kmax), sr=float(sr), chunk_min=chunk_min, ref_cap=int(ref_cap),
             max_possible=(int(kmax) + 3) if max_possible is None else int(max_possible), max_iter=int(max_iter),
             pool_max=int(pool_max), sorter=str(sorter), W=W if W is not None else Wt, rkk_dims=int(rkk_dims),
             rkk_iters=int(rkk_iters), min_piece=int(min_piece),
             mask=fl.build_masks((W if W is not None else Wt).shape[1], peak).full,
             ref_hold=float(ref_hold), Wt=Wt, tcap=800, wx=(int(peak), max(1, int(round(float(xcorr_window_ms) * float(sr) / 1000.0))),
                                         int(xcorr_shift)),
             xthr=float(xcorr_thr), refrac=fcg.refrac_samples(refrac_ms, sr))

    def sizes(lab):
        real = (lab > 1) & (lab != int(noise_id)) & ~fch.is_reserved(lab)
        u, c = np.unique(lab[real], return_counts=True)
        return {int(a): int(b) for a, b in zip(u, c)}

    size = sizes(cur)
    ok = {u for u, c in size.items() if u not in keep and int(min_size) <= c <= int(max_size)}
    if pairs:
        targets = [int(m) for m in pairs if int(m) in size and int(m) not in keep]
    elif clusters:
        targets = [int(c) for c in clusters if int(c) in ok]
    elif doubtful_only:
        targets = sorted(ok & doubt)
    else:
        targets = sorted(ok)
    skipped_big = sum(1 for u, c in size.items() if c > int(max_size) and u not in keep)
    if skipped_big and not pairs:
        log(f"[recluster] {skipped_big} clusters over {int(max_size):,} spikes left out (--max-size)")
    explicit = bool(pairs or clusters or doubtful_only)
    import time as _time
    t_start, rstats, first, slow = _time.time(), [], None, []
    clu_in = cur.copy()
    rounds_in = np.zeros(cur.size, np.int16)              # rounds a spike's cluster was reclustered in
    touched, src, grouped_into = set(), {}, {}
    final_good = set()
    for rnd in range(1, int(rounds) + 2):              # the extra pass only groups the messy clusters
        last = rnd == int(rounds) + 1
        size = sizes(cur)
        rng = np.random.default_rng([int(seed), rnd])
        rvs = {u: channel_residual_variance(Wt, np.flatnonzero(cur == u), rng) for u, c in size.items()
               if c >= int(good_min_n) and u not in keep}
        good = {u for u, r in rvs.items() if np.isfinite(r).all() and float(np.max(r)) <= float(good_resid)}
        final_good = good
        t_round = _time.time()
        if first is None:
            first = dict(good=len(good), judged=len(rvs),
                         messy=sum(1 for u, c in size.items() if u not in keep and c <= int(max_size) and u not in good),
                         messy_n=sum(c for u, c in size.items() if u not in keep and c <= int(max_size) and u not in good))
        # the clusters this pass looks at: round 1 the targets (every cluster up to --max-size when none
        # are named); later, what the previous round touched
        if rnd == 1:
            pool = set(targets) if explicit else {u for u, c in size.items() if u not in keep and c <= int(max_size)}
        else:
            pool = {u for u in touched if u in size and u not in keep}
        messy = sorted(u for u in pool if u not in good and size[u] <= int(max_size))
        if not last:
            log(f"[recluster] round {rnd}: {len(good)} good clusters (>= {int(good_min_n)} spikes, residual "
                f"variance <= {float(good_resid):g} x noise on every channel) of {len(rvs)}; {len(messy)} messy")
        # fold the messy clusters that correlate into groups of about --group-size spikes
        groups = group_messy(cur, messy, size, Wt, p, rng, group_thr, group_size) if int(group_size) > 0 else \
            [[u] for u in messy]
        for g in groups:
            if len(g) > 1:
                lab = g[0]
                tot = sum(size[u] for u in g)
                for u in g[1:]:
                    report.append(dict(round=rnd, mixed=lab, n_mixed=tot, references="", pooled="", piece=u,
                                       n=size[u], sorted_with="", ref_share="", match=lab, xcorr="", ccg="",
                                       action=f"grouped into {lab}"))
                    grouped_into[u] = lab
                cur[np.isin(cur, g[1:])] = lab
                size[lab] = tot
                for u in g[1:]:
                    size.pop(u, None)
                touched.add(lab)
        if groups:
            ng = sum(1 for g in groups if len(g) > 1)
            log(f"[recluster] round {rnd}: {ng} groups of messy clusters (windowed xcorr >= {float(group_thr):g}, up "
                f"to ~{int(group_size)} spikes) from {sum(len(g) for g in groups if len(g) > 1)} clusters"
                + (" -- the last pass, left as they are" if last else ""))
        if last:
            break
        glabels = [g[0] for g in groups]
        messy_targets = set(glabels)
        if rnd == 1:
            todo_ids = sorted({u for u in targets if u in good} | {u for u in glabels if size.get(u, 0) >= int(min_size)})
        else:
            todo_ids = sorted(u for u in glabels if size.get(u, 0) >= int(min_size))
        if not todo_ids:
            touched = set()
            continue
        cand = sorted(good)
        gauss = {}
        for c in cand:
            X = Fs[cur == c]
            if len(X) > X.shape[1] + 1:
                gauss[c] = _gauss(X, 2000, rng)
        todo, shares = [], {}
        for m in todo_ids:
            if pairs and rnd == 1 and m in pairs:
                refs = [int(r) for r in pairs[m] if int(r) in size and int(r) != m and int(r) not in keep]
                sh = [float("nan")] * len(refs)
            else:
                pool_n = int(nrefs) if ref_pick == "nearest" else 10 ** 6
                refs, sh = pick_references(Fs, cur, m, cand, pool_n, ref_min_share, gauss)
                if ref_pick == "random" and len(refs) > int(nrefs):
                    pick = np.sort(np.random.default_rng([int(seed), rnd, m]).choice(len(refs), int(nrefs),
                                                                                     replace=False))
                    refs, sh = [refs[k] for k in pick], [sh[k] for k in pick]
            if refs:
                todo.append((m, refs)); shares[m] = sh
            else:
                log(f"[recluster] round {rnd}, cluster {m}: no reference -- left as it is")
        for m, _ in todo:
            rounds_in[cur == m] += 1
        n = min(len(todo), (os.cpu_count() or 1) if int(jobs) <= 0 else int(jobs))
        global _PP
        _PP = (F, cur, res, p)
        try:
            if n <= 1:
                results = dict(map(_pool_one, todo))
            else:
                import multiprocessing as mp
                from concurrent.futures import ProcessPoolExecutor
                log(f"[recluster] round {rnd}: {len(todo)} clusters on {n} processes")
                order = sorted(todo, key=lambda t: -size[t[0]])
                with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("fork"),
                                         initializer=_pool_init) as ex:
                    results = dict(ex.map(_pool_one, order))
        finally:
            _PP = None
        # the pieces: the largest keeps the mixed cluster's id, the others get new ids
        new = cur.copy()
        newp = []
        touched = set()
        crumb_of = {}
        for m, refs in todo:
            pieces, pooled = results[m]
            stay = pieces[0]
            crumbs = None
            for q in pieces:
                if q is stay:
                    q.update(id=m, action="kept")
                elif len(q["rows"]) < int(min_piece):     # too few spikes to judge: one `small` cluster per mixed one
                    if crumbs is None:
                        crumbs = nxt; nxt += 1
                        src[crumbs] = m
                        crumb_of[crumbs] = []
                    q.update(id=crumbs, action="small")
                    new[q["rows"]] = crumbs
                    crumb_of[crumbs].append(q)
                else:
                    q.update(id=nxt, action=None)
                    new[q["rows"]] = nxt
                    src[nxt] = m
                    newp.append(q)
                    nxt += 1
                touched.add(q["id"])
            for q in pieces:
                q.update(mixed=m, refs=refs, pooled=pooled)
            results[m] = pieces
        for m, _ in todo:
            for q in results[m]:
                piece_of[q["rows"]] = q["id"]
        # a mixed cluster's crumbs, together, are judged like a piece once they reach --min-piece spikes
        for cid, qs in crumb_of.items():
            rows = np.sort(np.concatenate([q["rows"] for q in qs]))
            if len(rows) >= int(min_piece):
                newp.append(dict(rows=rows, id=cid, mixed=qs[0]["mixed"], sorted_with=-1, ref_share=0.0,
                                 action=None, crumbs=qs))
        # the windowed xcorr, largest new piece first: it joins its own cluster's kept part or another new
        # piece of the round; matching a good existing cluster it is folded into it after every check
        round_new = {q["id"] for q in newp}
        size_new = sizes(new)
        cmp_ids = [u for u, c in size_new.items() if c >= 40 and u not in keep]
        tcache = {}
        folds = []
        for q in sorted(newp, key=lambda q: -len(q["rows"])):
            k, sc, verdict = check_piece(q["rows"], new, res, Wt, q["id"], cmp_ids, p, rng, tcache)
            q.update(match=k, xcorr=sc, ccg=verdict)
            if k >= 0 and (k == q["mixed"] or k in round_new):
                new[q["rows"]] = k
                tcache.pop(k, None)
                q["action"] = f"joined {k}"
                round_new.discard(q["id"])
                if q["id"] in cmp_ids:
                    cmp_ids.remove(q["id"])
            elif k >= 0:
                q["action"] = f"matches {k}"
                if fold and k in good:
                    folds.append((q, k))
            else:
                q["action"] = "unmatched"
        for q, k in folds:
            new[q["rows"]] = k
            q["action"] = f"folded into {k}"
            touched.add(k)
        for q in newp:                                    # the crumbs' outcome on their report rows
            if q.get("crumbs") and q["action"] != "unmatched":
                for c in q["crumbs"]:
                    c["action"] = f"{q['action']} (small)"
                    c.update(match=q.get("match", ""), xcorr=q.get("xcorr", float("nan")), ccg=q.get("ccg", ""))
        # the kept parts: a messy cluster's (a group's) is folded into the good cluster it matches -- what
        # the grouping is for; any other's is reported only (a merge of two kept clusters is the merge step's)
        for m, _ in todo:
            q = results[m][0]
            if len(results[m]) > 1 or m in messy_targets:
                k, sc, verdict = check_piece(np.flatnonzero(new == m), new, res, Wt, m, cmp_ids, p, rng, tcache)
                q.update(match=k, xcorr=sc, ccg=verdict)
                if m in messy_targets and fold and k >= 0 and k in good and k != m:
                    new[new == m] = k
                    q["action"] = f"folded into {k}"
                    touched.discard(m); touched.add(k)
        for m, refs in todo:
            pieces = results[m]
            sh = shares[m]
            refs_txt = ",".join(f"{r}:{x:.2f}" if np.isfinite(x) else str(r) for r, x in zip(refs, sh))
            pool_txt = ",".join(f"{r}:{pieces[0]['pooled'][r]}" for r in refs)
            slow.append((float(pieces[0]["pooled"].get("_secs", 0.0)), m, size[m] + sum(pieces[0]["pooled"][r] for r in refs), rnd))
            for q in pieces:
                report.append(dict(round=rnd, mixed=m, n_mixed=size[m], references=refs_txt, pooled=pool_txt,
                                   piece=q["id"], n=len(q["rows"]), sorted_with=q["sorted_with"],
                                   ref_share=f"{q['ref_share']:.2f}", match=q.get("match", ""),
                                   xcorr=("" if "xcorr" not in q or not np.isfinite(q["xcorr"]) else f"{q['xcorr']:.4f}"),
                                   ccg=q.get("ccg", ""), action=q["action"]))
            log(f"[recluster] round {rnd}, cluster {m} ({size[m]:,}) against {refs_txt}: "
                + " ".join(f"{len(q['rows'])}:{q['action']}" for q in pieces[:8]) + (" ..." if len(pieces) > 8 else ""))
        cur = new
        rstats.append(dict(rnd=rnd, s=_time.time() - t_round, targets=len(todo),
                           groups=sum(1 for g in groups if len(g) > 1), grouped=sum(len(g) for g in groups if len(g) > 1)))
    # collisions: the spikes still in a messy cluster after every round, ranked by the residual left at
    # their centre once fitted to the nearest good clusters; those above the clean spikes' q-quantile go
    # to one collision cluster (doubtful `collision`), for a de-collision against the good clusters
    coll_id = None
    if float(collision_q) > 0 and final_good:
        rng = np.random.default_rng([int(seed), 99])
        need = int(rounds) if collision_min_rounds is None else int(collision_min_rounds)
        lab_ok = (cur > 1) & (cur != int(noise_id)) & ~fch.is_reserved(cur) & ~np.isin(cur, list(keep))
        cand = np.flatnonzero(lab_ok & ~np.isin(cur, list(final_good)) & (rounds_in >= need))
        gl = sorted(final_good)
        Tg = [template(Wt, np.flatnonzero(cur == k), p["tcap"], rng) for k in gl]
        noise = channel_noise(Wt, np.flatnonzero(np.isin(cur, gl)), rng)
        hw = max(1, int(round(float(xcorr_window_ms) * float(sr) / 1000.0)))
        nn_g = nearest_good(Tg, Tg, p["wx"], 5)
        gi = {k: i for i, k in enumerate(gl)}
        cal = np.flatnonzero(np.isin(cur, gl))
        cal = np.sort(rng.choice(cal, min(cal.size, 3000), replace=False))
        sc_cal = center_scores(np.asarray(Wt[cal], np.float64), nn_g[[gi[int(k)] for k in cur[cal]]], Tg, noise,
                               peak, hw)[0]
        thr = float(np.quantile(sc_cal, float(collision_q)))
        rows_out = []
        if cand.size:
            cl = sorted(set(cur[cand].tolist()))
            Tc = [template(Wt, np.flatnonzero(cur == k), p["tcap"], rng) for k in cl]
            # a candidate's own cluster median and its 5 nearest good ones: non-standard means against both,
            # so a real cell left messy (no good cluster of its own) is not taken for collisions whole
            nn_c = np.concatenate([np.arange(len(gl), len(gl) + len(cl))[:, None],
                                   nearest_good(Tc, Tg, p["wx"], 5)], 1)
            Tall = Tg + Tc
            ci = {k: i for i, k in enumerate(cl)}
            sc = np.empty(cand.size); ctr = np.empty(cand.size); out_ = np.empty(cand.size)
            bi = np.empty(cand.size, int); bg = np.empty(cand.size); bs = np.empty(cand.size, int)
            for b0 in range(0, cand.size, 4096):
                b = cand[b0:b0 + 4096]
                r_ = center_scores(np.asarray(Wt[b], np.float64), nn_c[[ci[int(k)] for k in cur[b]]], Tall, noise, peak, hw)
                sc[b0:b0 + b.size], ctr[b0:b0 + b.size], out_[b0:b0 + b.size] = r_[0], r_[1], r_[2]
                bi[b0:b0 + b.size], bg[b0:b0 + b.size], bs[b0:b0 + b.size] = r_[3], r_[4], r_[5]
            hit = sc >= thr
            if hit.any():
                coll_id = nxt; nxt += 1
                src[coll_id] = coll_id
            order = np.argsort(-sc)
            for rk, j in enumerate(order, 1):
                i = int(cand[j])
                rows_out.append(dict(rank=rk, row=i, time=int(res[i]), cluster=int(cur[i]), rounds=int(rounds_in[i]),
                                     score=f"{sc[j]:.3f}", center=f"{ctr[j]:.3f}", outer=f"{out_[j]:.3f}",
                                     partner=(int(gl[bi[j]]) if 0 <= bi[j] < len(gl) else
                                              int(cl[bi[j] - len(gl)]) if bi[j] >= len(gl) else -1), gain=f"{bg[j]:.3f}",
                                     shift=int(bs[j]), collision=int(hit[j])))
            if coll_id is not None:
                cur[cand[hit]] = coll_id
                piece_of[cand[hit]] = coll_id
        log(f"[recluster] collisions: {cand.size:,} spikes in messy clusters after {need} round(s); threshold "
            f"{thr:.2f} (the {float(collision_q):g} quantile of the centre residual of {cal.size:,} spikes of good "
            f"clusters); {sum(r['collision'] for r in rows_out):,} to collision cluster {coll_id}")
        if collisions_out is not None:
            collisions_out.append(dict(threshold=thr, rows=rows_out, cluster=coll_id))
    # the doubtful list: every cluster the stage made, and every group, as it ends: cut when good, small
    # under --good-min-n spikes, dirty otherwise; the collision cluster `collision`
    size = sizes(cur)
    dbt = []
    for u in sorted((set(src) | set(grouped_into.values())) & set(size)):
        kind = ("collision" if u == coll_id else "cut" if u in final_good else
                "small" if size[u] < int(good_min_n) else "dirty")
        if u in final_good and u not in src:
            continue                                      # a group that came out good is an ordinary cluster
        dbt.append(dict(cluster=u, kind=kind, source=int(src.get(u, u)), n=int(size[u])))
    # the summary
    acts = {}
    for r in report:
        k = r["action"].split()[0]
        a_ = acts.setdefault(k, [0, 0]); a_[0] += 1; a_[1] += int(r["n"])
    moved = cur != clu_in
    real = (clu_in > 1) & (clu_in != int(noise_id)) & ~fch.is_reserved(clu_in)
    into_good = moved & np.isin(cur, list(final_good))
    m_after = {u: c for u, c in size.items() if u not in keep and c <= int(max_size) and u not in final_good}
    log(f"[recluster] summary ({_time.time() - t_start:.1f} s, sorter {sorter}):")
    for r in rstats:
        log(f"[recluster]   round {r['rnd']}: {r['targets']} clusters reclustered, {r['groups']} groups from "
            f"{r['grouped']} messy clusters, {r['s']:.1f} s")
    if slow:
        st = sorted(slow, reverse=True)
        tot = sum(x[0] for x in st)
        log(f"[recluster]   sorter time: {tot:.1f} s over {len(st)} pools (median {np.median([x[0] for x in st]):.2f} s); "
            "slowest: " + ", ".join(f"{m} ({n:,} pooled, round {r}) {t:.1f} s" for t, m, n, r in st[:3]))
    log("[recluster]   pieces: " + ", ".join(f"{k} {v[0]} ({v[1]:,} spikes)" for k, v in
                                             sorted(acts.items(), key=lambda kv: -kv[1][1])))
    log(f"[recluster]   spikes that changed cluster: {int(moved.sum()):,} of {int(real.sum()):,} "
        f"({moved.sum() / max(real.sum(), 1):.1%}); into a good cluster: {int(into_good.sum()):,}")
    if first:
        log(f"[recluster]   good clusters: {first['good']} of {first['judged']} judged -> {len(final_good)}; messy "
            f"clusters (<= {int(max_size):,} spikes): {first['messy']} ({first['messy_n']:,} spikes) -> "
            f"{len(m_after)} ({sum(m_after.values()):,} spikes)")
    if pieces_out is not None:
        pieces_out.append(piece_of)
    return cur, report, dbt


def hierarchy(base_child, pieces, labels):
    """The output's child layer: one child per (input child, piece) among the spikes not in cluster 0,
    parented to the cluster the piece ended in.  A piece folded into a reference or joined to its
    cluster is a child of its own under it.  Returns (child per spike, {child: parent})."""
    labels = np.asarray(labels, np.int64)
    keep = labels != 0
    child = np.zeros(labels.size, np.int64)
    if not keep.any():
        return child, {}
    pairs = np.stack([np.asarray(base_child, np.int64)[keep], np.asarray(pieces, np.int64)[keep]], 1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    child[keep] = inv.ravel() + 1
    first = np.zeros(len(uniq), np.int64)
    first[inv.ravel()[::-1]] = np.flatnonzero(keep)[::-1]
    parent = {int(c) + 1: int(labels[first[c]]) for c in range(len(uniq))}
    return child, parent


def write_report(path, rows):
    with nio.atomic_write(path, "w") as f:
        f.write("\t".join(REPORT_COLS) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in REPORT_COLS) + "\n")
    return path


# ── features ────────────────────────────────────────────────────────────────────────────────────────
def space_features(base, elec, method, res, W=None, nsamp=None, log=None):
    """The features Klusters would recluster on, time column last: <base>.fet.<method>.<g> when it
    holds a row per spike; else the waveforms projected on <base>.pca.<method>.<g>; else on a
    per-channel 3-component basis fitted here (on <= 20000 spikes)."""
    log = log or (lambda s: None)
    n = len(res)
    fp = nio.session_path(base, "fet", elec, variant=method)
    if os.path.exists(fp):
        f = nio.read_fet_file(fp)
        if f.ok and f.n_spikes == n:
            log(f"[recluster] features: {os.path.basename(fp)} ({f.n_features} columns)")
            return np.asarray(f.values, np.float64)
    if W is None:
        raise SystemExit(f"fiber-recluster: no {os.path.basename(fp)} and no waveforms to make features from")
    pp = nio.session_path(base, "pca", elec, variant=method)
    if os.path.exists(pp):
        basis = fpca.read_pcad(pp)
        src = os.path.basename(pp)
    else:
        rng = np.random.default_rng(0)
        sub = np.sort(rng.choice(n, min(n, 20000), replace=False))
        Wf = np.asarray(W[sub], np.float64)
        means, evec = fpca.fit_basis(Wf, 3)
        basis = dict(means=means, evec=evec, centered=1, recShift=0, data2use=Wf.shape[1])
        src = "a 3-component basis per channel fitted here"
    out = np.empty((n, basis["evec"].shape[0] * basis["evec"].shape[1] + 1))
    for b0 in range(0, n, 50000):
        b1 = min(n, b0 + 50000)
        win = fpca.extract_windows(np.asarray(W[b0:b1], np.float64), basis["recShift"], basis["data2use"])
        out[b0:b1, :-1] = fpca.project(win, basis)
    out[:, -1] = res
    log(f"[recluster] features: the waveforms on {src} ({out.shape[1]} columns)")
    return out


def chunk_arg(text):
    """--kk-chunk-min: 'classic' -> 0 (KiloKlustaKwik's classic two-phase pass), 'one' -> 1e6 minutes (one
    chunk of the chunked pass), 'sorter' -> None (no flag: the sorter's own default), else minutes."""
    t = str(text).strip().lower()
    if t == "classic":
        return 0.0
    if t == "one":
        return 1e6
    if t == "sorter":
        return None
    try:
        return float(t)
    except ValueError:
        raise SystemExit(f"fiber-recluster --kk-chunk-min {text}: classic, one, sorter or minutes") from None


def _ids(text):
    return tuple(int(x) for x in str(text).replace(",", " ").split())


def _pairs(text):
    """'5:3,7;9:2' -> {5: [3, 7], 9: [2]}."""
    out = {}
    for part in str(text).split(";"):
        if part.strip():
            m, _, rs = part.partition(":")
            out[int(m)] = list(_ids(rs))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Klusters' Recluster Against References on every cluster (or the ones named), in rounds: the cluster "
                    "is sorted by KlustaKwik pooled with a few random good clusters that overlap it (the references, "
                    "which come out as they went in); its largest own piece keeps its id, and each new cluster is "
                    "checked by a windowed waveform xcorr: matching its own cluster or another new one it joins it, "
                    "matching a good existing cluster it is folded into it after the round (--no-fold: it stays, "
                    "reported), matching none it goes round again.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    nio.add_clu_args(ap, method_default="stderiv", stage_default="fiber_session", stage_dest="clu_stage",
                     stage_alias=None)
    ap.add_argument("--clusters", default="", help="recluster only these clusters (ids; default every cluster)")
    ap.add_argument("--doubtful", action="store_true",
                    help="recluster only the clusters of the input stage's doubtful list")
    ap.add_argument("--pairs", default="",
                    help="mixed clusters and their references by hand: '5:3,7;9:2' (in place of --clusters and the "
                         "chosen references)")
    ap.add_argument("--keep-ids", default="", help="clusters never reclustered and never references")
    ap.add_argument("--noise-id", type=int, default=1, help="the noise cluster (default 1)")
    ap.add_argument("--min-size", type=int, default=100,
                    help="a cluster under this many spikes is not reclustered (default 100)")
    ap.add_argument("--good-min-n", type=int, default=50,
                    help="a GOOD cluster (a reference, a cluster a piece can be folded into) has at least this many "
                         "spikes (default 50) ...")
    ap.add_argument("--good-resid", type=float, default=1.5,
                    help="... and a residual variance around its median waveform of at most this many times the "
                         "noise on EVERY channel (default 1.5; standard .spk, the noise from the window's edge samples "
                         "as Klusters' quality dot).  On 0312 g8 stage X: 85 %% of the clusters not on the doubtful "
                         "list pass, 23 %% of the doubtful ones")
    ap.add_argument("--max-size", type=int, default=5000,
                    help="a cluster over this many spikes is not reclustered (left to the core and noise strips; "
                         "default 5000); it can still be a reference")
    ap.add_argument("--min-piece", type=int, default=25,
                    help="a piece under this many spikes is not checked: the small pieces of a mixed cluster become one "
                         "doubtful `small` cluster (default 25)")
    ap.add_argument("--refs", type=int, default=3, help="references per mixed cluster (default 3)")
    ap.add_argument("--ref-pick", choices=["random", "nearest"], default="random",
                    help="random (default): --refs drawn at random among the good clusters that overlap the mixed one "
                         "(>= --ref-min-share of its nearest-cluster votes); nearest: the --refs with the most votes")
    ap.add_argument("--ref-min-share", type=float, default=0.05,
                    help="a cluster overlaps the mixed one when it gets at least this share of the mixed cluster's "
                         "nearest-cluster votes (default 0.05)")
    ap.add_argument("--ref-cap", type=int, default=0,
                    help="most spikes pooled per reference (default 0 = Klusters' rule: max(1000, 3 x the mixed cluster))")
    ap.add_argument("--pool-max", type=int, default=6000,
                    help="most spikes in a pool: past it each reference's share is cut evenly below Klusters' cap, the "
                         "mixed cluster always whole (default 6000; 0 = Klusters' cap only).  One KiloKlustaKwik pass "
                         "on a pool of ~16,000 spikes took 158 s on 0312 g8, another over 18 minutes")
    ap.add_argument("--ref-hold", type=float, default=0.5,
                    help="report a piece as 'sorted with' a reference when that reference's spikes are at least this "
                         "share of its sorter cluster (default 0.5)")
    ap.add_argument("--xcorr-thr", type=float, default=0.98,
                    help="windowed waveform xcorr at which a new cluster matches another (default 0.98)")
    ap.add_argument("--xcorr-window-ms", type=float, default=0.3,
                    help="half-width of the Hamming correlation window around the peak sample, in ms (default 0.3)")
    ap.add_argument("--xcorr-shift", type=int, default=6,
                    help="largest shift of the xcorr, in samples (default 6; 4 before 0.87.6).  Non-circular: the other "
                         "template's window is taken at peak + shift from its own samples, and the shift is cut so the "
                         "window stays inside the record")
    ap.add_argument("--refrac-ms", type=float, default=2.0,
                    help="refractory window of the CCG veto on a match (default 2.0 ms)")
    ap.add_argument("--fold", dest="fold", action=argparse.BooleanOptionalAction, default=True,
                    help="fold a new cluster that matches a good existing cluster (a reference or any other) into it, "
                         "after the round's sort and checks (default on; --no-fold: it stays a cluster of its own, the "
                         "match reported)")
    ap.add_argument("--group-thr", type=float, default=0.95,
                    help="before each round, and once after the last, messy clusters (not good) whose windowed xcorr "
                         "is at least this are folded together, best pair first, into groups of about --group-size "
                         "spikes; a group is reclustered as one cluster (default 0.95; a messy cluster's best partner "
                         "on 0312 g8 stage X: median 0.98, 10th percentile 0.96)")
    ap.add_argument("--group-size", type=int, default=300,
                    help="a group of messy clusters stops growing at this many spikes (default 300; 0 = no grouping)")
    ap.add_argument("--collision-q", type=float, default=0.99,
                    help="collisions: the spikes still in a messy cluster after --collision-min-rounds rounds are fitted "
                         "to their cluster's 5 nearest good clusters and ranked by the residual left at their centre "
                         "(Hamming +- --xcorr-window-ms around the peak, in noise units); those at or above this quantile "
                         "of the same score on spikes of good clusters go to one collision cluster (doubtful "
                         "`collision`, for fiber-unmix to explain against the good clusters).  Default 0.99 (about 1 "
                         "%% of clean spikes would pass); 0 = off.  All are ranked in <base>.collisions.<method>.<g>.<out>.tsv")
    ap.add_argument("--collision-min-rounds", type=int, default=-1,
                    help="rounds a spike's cluster must have been reclustered in (default -1 = --rounds: all of them)")
    ap.add_argument("--emit-hierarchy", dest="emit_hierarchy", action=argparse.BooleanOptionalAction, default=True,
                    help="write the output as .clu + .clc + .clp (default on): a child per (input child, recluster "
                         "piece) -- the input's .clc when it has one, else its clusters -- so a folded or joined piece "
                         "is a child of its own under the cluster it went into; the next stage (fiber-xcorr-merge) "
                         "carries it")
    ap.add_argument("--rounds", type=int, default=2,
                    help="rounds: a new cluster that matches no cluster is reclustered again against references of its "
                         "own, up to this many rounds in all (default 2)")
    ap.add_argument("--sorter", choices=["kk", "rkk"], default="kk",
                    help="the pool's sorter: kk (default: KlustaKwik on the space's features, as Klusters) or rkk "
                         "(fiber-session's fine splitter: fiber-kit's CEM with a noise cluster on the top --rkk-dims "
                         "PCs of the masked waveforms of the clu's space, each cluster realigned to its own median and "
                         "the pool re-clustered --rkk-iters times; its reserve is a piece of its own)")
    ap.add_argument("--rkk-dims", type=int, default=6, help="rkk: PCs (default 6, fiber-session's)")
    ap.add_argument("--rkk-iters", type=int, default=2, help="rkk: realign-and-recluster passes (default 2)")
    ap.add_argument("--kk", default="auto",
                    help="the KlustaKwik: auto (default: $FK_KK_BIN, else KiloKlustaKwik_cpu on the PATH, else python), "
                         "python (fiber-kit's klustakwik.py), or a path")
    ap.add_argument("--min-clusters", type=int, default=2, help="KlustaKwik -MinClusters (default 2, as Klusters)")
    ap.add_argument("--max-clusters", type=int, default=12, help="KlustaKwik -MaxClusters (default 12, as Klusters)")
    ap.add_argument("--kk-chunk-min", default="classic",
                    help="KiloKlustaKwik's mode: classic (default: -ChunkMinutes 0, the classic two-phase KlustaKwik "
                         "pass), one (the pool as one chunk of the chunked pass, -ChunkMinutes 1000000), sorter (no "
                         "flag: the binary's own default, 7-minute chunks in neurosuite-3 main, which is also Klusters' "
                         "default preference), or minutes.  On 0312 group 8 the 7-minute chunks cut the mixed clusters "
                         "into pieces per chunk")
    ap.add_argument("--kk-max-possible", type=int, default=-1,
                    help="KiloKlustaKwik -MaxPossibleClusters (default -1 = --max-clusters + 3; 0 = the binary's own, "
                         "500).  Every array of the sorter is sized by it and cleared on each split it tries; its splits "
                         "stop at -MaxClusters, so the cap never binds.  On 16 pools of 0312 g8 the classic pass gave "
                         "the same labels at 15 as at 500, 2.0-2.8 times faster")
    ap.add_argument("--kk-max-iter", type=int, default=0,
                    help="KiloKlustaKwik -MaxIter (default 0 = the binary's, 500).  It caps the main CEM and every "
                         "sub-CEM of a split try, so a CEM that cycles (a start collapsing to one cluster, split and "
                         "deleted again) costs up to 500 x 500 iterations: one pool of 0312 g8 took 278 s, 4 s at 50, "
                         "the same labels (and on 16 other pools).  A cap can change a CEM that needs the iterations")
    ap.add_argument("--spk-method", default="",
                    help="the space whose .fet / .pca / waveforms give the features (default the .clu's method)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=0,
                    help="worker processes, one mixed cluster each (default 0 = one per core; 1 = in this process).  "
                         "The labels do not depend on it")
    ap.add_argument("--out-tag", default=None, help="output stage tag (default <clu-stage>_recluster)")
    try:
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-recluster")
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731

    cfg = sy.resolve_session_params(a.base, a.elec, verbose=False)
    base = cfg["base"]; NS, NC = int(cfg["nsamp"]), int(cfg["nchan"]); sr = float(cfg["sr"])
    res = np.asarray(nio.read_res(base, a.elec), np.int64)
    n = len(res)
    _, clu = nio.resolve_clu(a, base, a.elec, n_spikes=n, stage_dest="clu_stage")
    meth = a.spk_method or a.clu_method
    path, _ = nio.method_spk_path(base, a.elec, meth)
    W = nio.open_spk_file(path, NS, NC) if path else None
    if W is not None and W.shape[0] != n:
        raise SystemExit(f"{os.path.basename(path)} holds {W.shape[0]:,} spikes, the .res {n:,}")
    F = space_features(base, a.elec, meth, res, W, log=log)
    sp = nio.session_path(base, "spk", a.elec, variant="standard")      # the raw windows (curation axis)
    if os.path.exists(sp):
        Wt = nio.open_spk_file(sp, NS, NC)
    else:
        sp, Wt = path, W
        log(f"[recluster] no {os.path.basename(nio.session_path(base, 'spk', a.elec, variant='standard'))}: the "
            f"templates and the residual variance on {os.path.basename(path) if path else '?'} -- the thresholds were "
            f"set on the standard windows")
    if Wt is None or Wt.shape[0] != n:
        raise SystemExit("fiber-recluster: no .spk with a window per spike for the xcorr templates")
    log(f"[recluster] templates, residual variance: {os.path.basename(sp)}")
    old_doubt = fdb.read(base, a.elec, a.clu_method, a.clu_stage) or {}
    kk = find_kk(a.kk)
    log(f"[recluster] {os.path.basename(base)} group {a.elec}: {n:,} spikes, stage '{a.clu_stage}' | against up to "
        f"{a.refs} references, {os.path.basename(kk)} {a.min_clusters}..{a.max_clusters}"
        + f", chunks: {a.kk_chunk_min}, {a.rounds} rounds, xcorr >= {a.xcorr_thr:g}")
    try:
        pieces, coll = [], []
        new, rows, doubtful = recluster(
            clu, F, res, sr, Wt=Wt, peak=int(cfg["peak"]), clusters=_ids(a.clusters) or None,
            pairs=_pairs(a.pairs) or None, doubtful=list(old_doubt), doubtful_only=a.doubtful,
            keep_ids=_ids(a.keep_ids), noise_id=a.noise_id, min_size=a.min_size, good_min_n=a.good_min_n, good_resid=a.good_resid, max_size=a.max_size, min_piece=a.min_piece, nrefs=a.refs,
            ref_pick=a.ref_pick, ref_min_share=a.ref_min_share, ref_cap=a.ref_cap, ref_hold=a.ref_hold, kk=kk,
            kmin=a.min_clusters, kmax=a.max_clusters, chunk_min=chunk_arg(a.kk_chunk_min), xcorr_thr=a.xcorr_thr,
            xcorr_window_ms=a.xcorr_window_ms, xcorr_shift=a.xcorr_shift, refrac_ms=a.refrac_ms, rounds=a.rounds, fold=a.fold, group_thr=a.group_thr, group_size=a.group_size, pool_max=a.pool_max, sorter=a.sorter, W=W,
            max_possible=None if a.kk_max_possible < 0 else a.kk_max_possible, max_iter=a.kk_max_iter,
            collision_q=a.collision_q, collision_min_rounds=None if a.collision_min_rounds < 0 else a.collision_min_rounds,
            collisions_out=coll,
            rkk_dims=a.rkk_dims, rkk_iters=a.rkk_iters,
            seed=a.seed, jobs=a.jobs, log=log, pieces_out=pieces)
    except RuntimeError as e:
        raise SystemExit(f"fiber-recluster: {e}") from None
    tag = a.out_tag or (f"{a.clu_stage}_recluster" if a.clu_stage else "recluster")
    if a.emit_hierarchy:
        base_child = clu
        if a.clu_stage:
            try:
                hin = FiberHierarchy.load(base, a.elec, variant=a.clu_method, tag=a.clu_stage)
                if hin.child.size == n:
                    base_child = hin.child
                    log(f"[recluster] children: the input's .clc ({len(hin.parent):,} children) x the recluster pieces")
            except (FileNotFoundError, OSError):
                pass
        child, parent = hierarchy(base_child, pieces[0], new)
        written = FiberHierarchy(child, parent).save(base, a.elec, variant=a.clu_method, tag=tag, renumber=False,
                                                     backup=False)
        out = written["clu"]
        log(f"[recluster] hierarchy: {len(parent):,} children under {len(set(parent.values())):,} clusters")
    else:
        out = nio.write_clu(base, a.elec, new, variant=a.clu_method, tag=tag)
    if coll:
        cp = nio.session_path(base, "collisions", a.elec, variant=a.clu_method, tag=tag) + ".tsv"
        with nio.atomic_write(cp, "w") as fh:
            cols = ["rank", "row", "time", "cluster", "rounds", "score", "center", "outer", "partner", "gain", "shift",
                    "collision"]
            fh.write(f"# threshold {coll[0]['threshold']:.4f}  collision cluster {coll[0]['cluster']}\n")
            fh.write("\t".join(cols) + "\n")
            for r in coll[0]["rows"]:
                fh.write("\t".join(str(r[c]) for c in cols) + "\n")
        log(f"[recluster] wrote {os.path.basename(cp)} ({len(coll[0]['rows']):,} ranked spikes)")
    rep = write_report(nio.session_path(base, "recluster", a.elec, variant=a.clu_method, tag=tag) + ".tsv", rows)
    mine = {d["cluster"] for d in doubtful}            # the stage's own entry wins over a carried one
    dbt = fdb.write(base, a.elec, a.clu_method, tag,
                    [d for d in fdb.carry(old_doubt, new) if int(d["cluster"]) not in mine] + doubtful)
    acts = [r["action"].split()[0] for r in rows]
    log(f"[recluster] wrote {os.path.basename(out)}: {sum(1 for r in rows if r['round'] == 1 and r['action'] == 'kept')} "
        f"clusters reclustered; pieces " + ", ".join(f"{k} {acts.count(k)}" for k in
                                                    ("kept", "joined", "folded", "matches", "unmatched", "small", "grouped") if k in acts)
        + f"; {len(doubtful)} new doubtful clusters" + (" (.clu/.clc/.clp)" if a.emit_hierarchy else " (flat .clu)"))
    log(f"[recluster] wrote {os.path.basename(rep)}, {os.path.basename(dbt)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
