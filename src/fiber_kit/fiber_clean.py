#!/usr/bin/env python3
# ══════════════════════════════════════════════════════════════════════════════
#  fiber_clean.py  —  separate the clean part of a sort from what it does not trust
#
#  The two Klusters tools of 2026-11-20..22 as one pass over a flat .clu:
#    1. CORE CUT (fiber_corecut, Klusters' "Split Off Spurious Spikes") on every
#       cluster of at least --cc-min spikes, on the RAW .spk.standard windows:
#       the spikes past the cut become a CUT cluster of their own, one per source.
#    2. QUALITY of what is left (fiber_corecut.residual_variance, the waveform
#       view's quality dot; the session's method .spk, up to --q-spikes evenly
#       spaced spikes): a cluster at or above --q-dirty is DIRTY.
#    3. A cluster left with fewer than --min-keep spikes is SMALL; the clusters
#       named in --junk (fiber-polish's residue cluster) are JUNK.
#  Since 0.78.0 none of these goes to the noise cluster by default: each stays a
#  cluster (dirty, small and junk keep their id) and is listed in the stage's
#  doubtful list (fiber_doubtful), which the merge, fiber-unmix and the hierarchy
#  step read.  On group 8 the old behaviour left 170,063 spikes in the noise after
#  fiber-unmix, and the curator found nearly all of them to be real units' spikes.
#  --to-noise cut,dirty,small,junk restores it, per kind.
#  Cluster 0 (artefacts), the noise cluster itself and the chunks' reserved
#  clusters are left as they are.  Writes a flat .clu (the .clc/.clp hierarchy is
#  not rebuilt), <base>.clean.<method>.<g>.<stage>.tsv with one row per input
#  cluster and <base>.doubtful.<method>.<g>.<stage>.tsv.
#
#  What it buys and costs, measured on sirotaA-jg-000005-20120312 group 8
#  (fs_polish, against the curated file, time-local purity; analysis/
#  fs-polish-clean-resort): purity 93.0 -> 95.8 %, clusters >= 90 % pure 57 -> 66 %,
#  curated spikes held 77.1 -> 53.7 %.  The cut errs on the side of splitting: it
#  took 29 % of the kept clusters' spikes, most of them spikes of the same unit
#  (which is what fiber-unmix then puts back).  The quality value is a weak
#  indicator on its own (AUC 0.71-0.74 for < 90 % against >= 98 % pure).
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
try:
    from .usage import UsageError
except ImportError:                                   # run as a script
    from usage import UsageError

REPORT_COLS = ["cluster", "n_in", "n_kept", "cut_channel", "quality", "kind", "cut_cluster"]


def _even(idx, n):
    return idx if len(idx) <= n else idx[(np.arange(n) * len(idx)) // n]


def clean(clu, raw, qual, sr, *, noise_id=1, junk=(), keep_ids=(), core_cut=True, cc_min=200,
          cc_max=40000, q_dirty=0.52, q_spikes=1000, min_keep=50, to_noise=(), log=None, jobs=1,
          readmit_q=0.0):
    """One cleaning pass (see the header).

    clu: labels.  raw(ix) -> (len(ix), nSamp, nCh) RAW waveforms for the core cut;
    qual(ix) -> the waveforms the quality value is taken on.  to_noise: the kinds
    (cut, dirty, small, junk) that go to `noise_id` as before 0.78.0; every other
    kind stays a cluster -- cut spikes in a new cluster per source, the rest under
    their own id.  Returns (labels, rows, doubtful): rows = one dict (REPORT_COLS)
    per input cluster, kind kept | passed | dirty | small | junk; doubtful = the
    fiber_doubtful entries (cluster, kind, source, n) for what stayed a cluster.

    jobs: the core cuts (one per cluster, independent and deterministic) run in that many forked
    worker processes first (1 = in this process, 0 = one per core); the labels do not depend on it.

    readmit_q > 0: after a cluster's core cut, a cut spike goes back when it fits the kept spikes' median
    as well as the kept spikes' own readmit_q-th percentile does (readmit, below).  0 = off."""
    log = log or (lambda s: None)
    to_noise = {str(k) for k in to_noise}
    bad = to_noise - set(fdb.KINDS)
    if bad:
        raise ValueError(f"to_noise: unknown kind(s) {sorted(bad)}; known: {', '.join(fdb.KINDS)}")
    clu = np.asarray(clu, np.int64)
    out = clu.copy()
    real = (clu > 1) & (clu != noise_id) & ~fch.is_reserved(clu)
    junk = {int(x) for x in junk}; keep_ids = {int(x) for x in keep_ids}
    rows, doubtful = [], []
    nxt = fch.next_free_id(clu)
    ids, cnt = np.unique(clu[real], return_counts=True)
    cuts = {}
    n_back = 0
    if core_cut:
        todo = [int(u) for u, c in zip(ids, cnt) if c >= cc_min and int(u) not in keep_ids and int(u) not in junk]
        cuts = _core_cuts(clu, todo, raw, sr, cc_min, cc_max, jobs, log)
    for u, c in zip(ids, cnt):
        u, c = int(u), int(c)
        j = np.flatnonzero(clu == u)
        row = dict(cluster=u, n_in=c, n_kept=c, cut_channel=-1, quality=float("nan"), kind="kept", cut_cluster=-1)
        rows.append(row)
        if u in keep_ids:
            row["kind"] = "passed"; continue
        if u in junk:
            row.update(n_kept=0, kind="junk")
            if "junk" in to_noise:
                out[j] = noise_id
            else:
                doubtful.append(dict(cluster=u, kind="junk", source=u, n=c))
            continue
        keep = np.ones(c, bool)
        if u in cuts:
            ok, kp, cch = cuts[u]
            if ok:
                keep = kp; row["cut_channel"] = cch
        if readmit_q > 0 and not keep.all() and keep.sum() >= 20:
            back = readmit(raw(j), keep, readmit_q)
            keep = keep | back
            n_back += int(back.sum())
        jk, jc = j[keep], j[~keep]
        if jc.size:
            if "cut" in to_noise:
                out[jc] = noise_id
            else:
                if nxt >= fch.RESERVED_LO:
                    raise ValueError("clean: the cut clusters' ids would enter the reserved block")
                out[jc] = nxt; row["cut_cluster"] = nxt
                doubtful.append(dict(cluster=nxt, kind="cut", source=u, n=int(jc.size)))
                nxt += 1
        if len(jk) < min_keep:
            row.update(n_kept=0, kind="small")
            if "small" in to_noise:
                out[jk] = noise_id
            elif jk.size:
                doubtful.append(dict(cluster=u, kind="small", source=u, n=int(jk.size)))
            continue
        q = fcc.residual_variance(qual(_even(jk, q_spikes))) if q_dirty > 0 else float("nan")
        row["quality"] = q
        if q_dirty > 0 and not (q < q_dirty):                    # NaN (no value) counts as dirty
            row.update(n_kept=0, kind="dirty")
            if "dirty" in to_noise:
                out[jk] = noise_id
            else:
                doubtful.append(dict(cluster=u, kind="dirty", source=u, n=int(jk.size)))
            continue
        row["n_kept"] = int(len(jk))
    if readmit_q > 0:
        log(f"[clean] re-admitted {n_back:,} cut spikes that fit their source's median within the kept "
            f"spikes' {readmit_q:g}th percentile")
    return out, rows, doubtful


def readmit(W, keep, q=90.0, chunk=8192):
    """(n,) bool: the cut spikes (keep False) of one cluster's windows W (n, nSamp, nCh) that fit the kept
    spikes' median as well as the kept spikes do.  Each spike is scaled to the median by its own gain
    (least squares); its misfit is the mean over samples and channels of the squared residual, each
    channel in units of the kept spikes' residual spread there (1.4826 MAD).  A cut spike goes back when
    its misfit is at or below the kept spikes' q-th percentile and its gain is within their 1st-99th
    percentile.  The kept spikes are untouched (False)."""
    W = np.asarray(W, np.float32)
    keep = np.asarray(keep, bool)
    k = np.flatnonzero(keep)
    T = np.median(W[k[:: max(1, k.size // 4000)]].astype(np.float64), 0)
    tt = float((T * T).sum())
    back = np.zeros(W.shape[0], bool)
    if not tt > 0:
        return back

    def fit(ix):
        X = W[ix].astype(np.float64)
        a = (X * T[None]).sum((1, 2)) / tt
        return a, X - a[:, None, None] * T[None]
    a_k, r_k = fit(k[:: max(1, k.size // 4000)])
    sd = 1.4826 * np.median(np.abs(r_k - np.median(r_k, (0, 1))), (0, 1))
    sd = np.where(sd > 0, sd, 1.0)
    e_k = ((r_k / sd) ** 2).mean((1, 2))
    lim = float(np.percentile(e_k, q))
    g_lo, g_hi = np.percentile(a_k, [1, 99])
    c = np.flatnonzero(~keep)
    for i in range(0, c.size, chunk):
        ix = c[i:i + chunk]
        a, r = fit(ix)
        back[ix] = (((r / sd) ** 2).mean((1, 2)) <= lim) & (a >= g_lo) & (a <= g_hi)
    return back


_CC = None                         # (clu, raw, sr, cc_min, cc_max), inherited by forked workers


def _core_cut_one(u):
    clu, raw, sr, cc_min, cc_max = _CC
    r = fcc.analyse(raw(np.flatnonzero(clu == u)), sr, min_spikes=cc_min, max_ordered=cc_max)
    return u, (bool(r["ok"]), r["keep"], int(r["cut_channel"]))


def _cc_init():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def _core_cuts(clu, ids, raw, sr, cc_min, cc_max, jobs, log):
    """{cluster: (ok, keep, cut_channel)} for the clusters `ids`, largest first over the workers."""
    global _CC
    _CC = (clu, raw, sr, cc_min, cc_max)
    try:
        n = min(len(ids), (os.cpu_count() or 1) if int(jobs) <= 0 else int(jobs))
        if n <= 1:
            return dict(_core_cut_one(u) for u in ids)
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        size = {u: int((clu == u).sum()) for u in ids}
        big = sorted(ids, key=lambda u: -size[u])
        log(f"[clean] core cut of {len(ids)} clusters on {n} processes")
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("fork"), initializer=_cc_init) as ex:
            return dict(ex.map(_core_cut_one, big))
    finally:
        _CC = None


def write_report(path, rows):
    with nio.atomic_write(path, "w") as f:
        f.write("\t".join(REPORT_COLS) + "\n")
        for r in rows:
            q = "" if not np.isfinite(r["quality"]) else f"{r['quality']:.4f}"
            f.write(f"{r['cluster']}\t{r['n_in']}\t{r['n_kept']}\t{r['cut_channel']}\t{q}\t{r['kind']}\t"
                    f"{r.get('cut_cluster', -1)}\n")
    return path


def _id_list(text):
    return tuple(int(x) for x in str(text).replace(",", " ").split())


# ── fiber-polish's residue cluster, handed on without a human reading a log ──────────────────
# fiber-polish parks what it could not place in a "residue" cluster whose id is only known when
# it has run.  It records the id beside its .clu, and `--junk residue` here reads it back, so a
# plan can run polish and clean in one go.
def residue_record_path(base, elec, method, stage):
    return nio.session_path(base, "polish", elec, variant=method, tag=stage) + ".tsv"


def write_residue_record(base, elec, method, stage, residue, n_spikes, source=""):
    """<base>.polish.<method>.<group>.<stage>.tsv: the residue cluster of that polish output."""
    path = residue_record_path(base, elec, method, stage)
    with nio.atomic_write(path, "w") as f:
        f.write("key\tvalue\n")
        f.write(f"residue\t{'' if residue is None else int(residue)}\n")
        f.write(f"residue_spikes\t{int(n_spikes)}\n")
        f.write(f"from_stage\t{source}\n")
    return path


def read_residue_record(base, elec, method, stage):
    """The residue cluster id recorded for `stage`: an int, None when that polish made no residue
    cluster.  FileNotFoundError when the stage has no record (not a polish output, or one written
    before 0.71.10)."""
    path = residue_record_path(base, elec, method, stage)
    with open(path) as f:
        rows = dict(line.rstrip("\n").split("\t", 1) for line in f if "\t" in line)
    v = rows.get("residue", "").strip()
    return int(v) if v else None


def junk_ids(text, base, elec, method, stage):
    """--junk: cluster ids, and the word `residue` for the residue cluster fiber-polish recorded
    for the input stage."""
    out = []
    for tok in str(text).replace(",", " ").split():
        if tok.lower() == "residue":
            if not stage:
                raise UsageError("fiber-clean: --junk residue needs the input given as a stage (--clu-stage)")
            try:
                r = read_residue_record(base, elec, method, stage)
            except FileNotFoundError:
                raise SystemExit(
                    f"fiber-clean --junk residue: no {os.path.basename(residue_record_path(base, elec, method, stage))} "
                    f"-- stage '{stage}' is not a fiber-polish output of 0.71.10 or later.  Give the id "
                    f"fiber-polish printed (\"residue cluster N\") instead.") from None
            if r is not None:
                out.append(r)
        else:
            out.append(int(tok))
    return tuple(out)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Separate the clean part of a sort: core cut per cluster (Klusters' Split Off Spurious "
                    "Spikes), then the quality value of what is left.  Cut-off spikes (a cluster per source), dirty "
                    "clusters and clusters left too small stay clusters and are listed as doubtful; --to-noise "
                    "sends kinds of them to the noise cluster instead.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    nio.add_clu_args(ap, method_default="stderiv", stage_default="fiber_session", stage_dest="clu_stage",
                     stage_alias=None)
    ap.add_argument("--res-variant", default="", help="pin the .res variant ('' = the shared .res)")
    ap.add_argument("--noise-id", type=int, default=1, help="the noise cluster (default 1)")
    ap.add_argument("--to-noise", default="",
                    help="kinds sent to the noise cluster instead of staying doubtful clusters: any of cut, dirty, "
                         "small, junk, comma-separated (default none; 'cut,dirty,small,junk' is the behaviour before "
                         "0.78.0)")
    ap.add_argument("--junk", default="", help="clusters marked junk whole (doubtful, or the noise with --to-noise junk): "
                                                "ids, and/or the word `residue` for the residue cluster fiber-polish "
                                                "recorded for the input stage")
    ap.add_argument("--keep-ids", default="", help="clusters passed through untouched")
    ap.add_argument("--core-cut", type=int, default=1, help="1 = core cut per cluster (default), 0 = quality only")
    ap.add_argument("--cc-min", type=int, default=200, help="smallest cluster the core cut runs on (default 200)")
    ap.add_argument("--cc-max", type=int, default=40000,
                    help="most spikes of a cluster that are ordered; above it an evenly spaced subset (default 40000)")
    ap.add_argument("--q-dirty", type=float, default=0.52,
                    help="a cluster whose quality value is at or above this is dirty (default 0.52, the red of "
                         "Klusters' quality dot; 0 = no quality test)")
    ap.add_argument("--q-spikes", type=int, default=1000, help="spikes per cluster the quality value is taken on")
    ap.add_argument("--min-keep", type=int, default=50, help="a cluster left with fewer spikes is small (doubtful)")
    ap.add_argument("--out-tag", default=None, help="output stage tag (default <clu-stage>_clean)")
    ap.add_argument("--readmit", type=float, default=0.0,
                    help="after the core cut, return the cut spikes that fit their source's median as well as "
                         "the kept spikes' Nth percentile does (e.g. 90; default 0 = off)")
    ap.add_argument("--jobs", type=int, default=0,
                    help="worker processes for the core cuts (default 0 = one per core; 1 = in this process).  "
                         "The labels do not depend on it")
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-clean")
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731

    cfg = sy.resolve_session_params(a.base, a.elec, verbose=False)
    base = cfg["base"]; NS, NC = int(cfg["nsamp"]), int(cfg["nchan"]); sr = float(cfg["sr"])
    res = nio.read_res_at(base, a.elec, variant=a.res_variant) if a.res_variant else nio.read_res(base, a.elec)
    n = len(res)
    _, clu = nio.resolve_clu(a, base, a.elec, n_spikes=n, stage_dest="clu_stage")
    clu = np.asarray(clu, np.int64)
    try:
        rawmm, rs = nio.open_spk(base, a.elec, NS, NC, prefer=nio.prefer_standard())
    except FileNotFoundError:
        raise SystemExit("fiber-clean: needs the RAW waveforms (.spk.standard.<group>): the core cut is "
                         "made on them") from None
    if rawmm.shape[0] != n:
        raise SystemExit(f"fiber-clean: {os.path.basename(rs.path)} holds {rawmm.shape[0]:,} spikes, the .res {n:,}")
    qmm, qname = rawmm, os.path.basename(rs.path)
    mpath, _ = nio.method_spk_path(base, a.elec, a.clu_method)       # a _D token's waveforms are its waveform token's
    if mpath:
        m = nio.open_spk_file(mpath, NS, NC)
        if m.shape[0] != n:
            raise SystemExit(f"fiber-clean: {os.path.basename(mpath)} holds {m.shape[0]:,} spikes, the .res {n:,}")
        qmm, qname = m, os.path.basename(mpath)
    if a.q_dirty > 0 and qmm is rawmm and nio.parse_variant_token(a.clu_method).family != "standard":
        log(f"[clean] no .spk of method {a.clu_method}: the quality value is taken on the raw windows, where "
            f"it reads lower (--q-dirty {a.q_dirty} was set on stderiv waveforms)")
    raw = lambda ix: np.asarray(rawmm[np.asarray(ix)], np.float32)   # noqa: E731
    qual = lambda ix: np.asarray(qmm[np.asarray(ix)], np.float32)    # noqa: E731

    log(f"[clean] {os.path.basename(base)} group {a.elec}: {n:,} spikes, stage '{a.clu_stage}' | core cut "
        f"{'on >= ' + str(a.cc_min) if a.core_cut else 'off'}, dirty at quality >= {a.q_dirty:g} ({qname}), "
        f"kept >= {a.min_keep}")
    junk = junk_ids(a.junk, base, a.elec, a.clu_method, a.clu_stage)
    if "residue" in str(a.junk).lower():
        log(f"[clean] --junk residue: {'cluster ' + str(junk[-1]) if junk else 'the polish made no residue cluster'}"
            if len(junk) <= 1 else f"[clean] --junk: clusters {list(junk)}")
    to_noise = [k for k in str(a.to_noise).replace(",", " ").split() if k]
    try:
        new, rows, doubtful = clean(clu, raw, qual, sr, noise_id=a.noise_id, junk=junk,
                                    keep_ids=_id_list(a.keep_ids), core_cut=bool(a.core_cut), cc_min=a.cc_min,
                                    cc_max=a.cc_max, q_dirty=a.q_dirty, q_spikes=a.q_spikes, min_keep=a.min_keep,
                                    to_noise=to_noise, log=log, jobs=a.jobs, readmit_q=a.readmit)
    except ValueError as e:
        raise SystemExit(f"fiber-clean: {e}") from None
    for kind in ("kept", "passed", "dirty", "small", "junk"):
        rr = [r for r in rows if r["kind"] == kind]
        if not rr:
            continue
        nin = sum(r["n_in"] for r in rr); nk = sum(r["n_kept"] for r in rr)
        log(f"[clean]   {kind:<6} {len(rr):>5} clusters, {nin:>9,} spikes in"
            + (f", {nk:,} kept after the cut ({1 - nk / max(nin, 1):.1%} cut off)" if kind == "kept" else ""))
    tag = a.out_tag or (f"{a.clu_stage}_clean" if a.clu_stage else "clean")
    path = nio.write_clu(base, a.elec, new, variant=a.clu_method, tag=tag)
    rep = write_report(nio.session_path(base, "clean", a.elec, variant=a.clu_method, tag=tag) + ".tsv", rows)
    dbt = fdb.write(base, a.elec, a.clu_method, tag, doubtful)
    nkept = sum(1 for r in rows if r["kind"] in ("kept", "passed"))
    to_n = int(((new == a.noise_id) & (clu != a.noise_id)).sum())
    log(f"[clean] wrote {os.path.basename(path)}: {nkept} clean clusters; doubtful: "
        + ", ".join(f"{k} {sum(1 for d in doubtful if d['kind'] == k)} ({sum(d['n'] for d in doubtful if d['kind'] == k):,} spikes)"
                    for k in fdb.KINDS)
        + f"; {to_n:,} spikes to cluster {a.noise_id}" + (f" (--to-noise {','.join(to_noise)})" if to_noise else "")
        + " -- flat .clu; the .clc/.clp hierarchy is not rebuilt")
    log(f"[clean] wrote {os.path.basename(rep)}, {os.path.basename(dbt)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
