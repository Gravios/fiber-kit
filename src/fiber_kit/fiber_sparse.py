#!/usr/bin/env python3
# ================================================================================================
#  fiber-sparse  --  recover sparse, high-amplitude units that a sort swallowed
#
#  A cell that fires rarely and large leaves a few dozen spikes.  The mixture gives them no component
#  of their own: they end as the outliers of a large cluster (1 % of it), or -- in pieces of under 20
#  spikes -- in the noise.  A template match cannot find them, as they have no template; and extending
#  the HOST's template or its amplitude curve to them does not work either (their residual on it is
#  2-4 noise sd).  The fit has to start from the outliers themselves:
#
#    1. CANDIDATES  spikes whose amplitude (largest peak-to-peak over the channels, in units of the
#                   channel noise) is at least --amp-min and that are UNLIKE their cluster: at least
#                   --rel times its median amplitude, or a cosine under --cos to its template; and
#                   the noise cluster's spikes of that amplitude.
#    2. SEEDS       the candidates grouped by SHAPE alone -- each window centered and scaled to unit
#                   norm, average linkage, cosine distance --seed-dist (0.2: tight; at 0.45 different
#                   cells run together).  A group of at least --seed-min spikes is a seed.
#    3. GROW        each seed gets a LINE IN AMPLITUDE on its --channels strongest channels: the
#                   waveform there as a polynomial of order --order in the spike's amplitude on the
#                   seed's median.  Every spike of amplitude >= --grow-amp is measured against every
#                   seed and joins the best one when
#                     * its amplitude is in the seeds' range (x 0.7 .. x 1.3),
#                     * its residual is within the --accept-q quantile of the seeds' own, and
#                     * it fits the seed's line BETTER than its present cluster's template with a free
#                       amplitude, on the same channels (the host gate; a noise spike has no host).
#    4. GATES       a seed whose spikes fit their host cluster's template, with a free amplitude,
#                   nearly as well as their own line (less than --host-fit times farther) is the host
#                   at another amplitude, not a cell: dropped.  A seed whose grown set is more than --grow-max times its seeds ran away: it keeps
#                   its seeds only.  A unit with more than --isi-max of its intervals under
#                   --refrac-ms, or under --min-n spikes, or firing faster than --max-rate, or taking
#                   more than --host-share of the cluster most of its spikes are in (a part of a
#                   cluster, not a cell swallowed by it) is dropped: its spikes stay where they were.
#
#  Each unit kept is a new cluster with one child of its own; nothing else changes.  NOT every new
#  cluster is a cell: besides sparse cells the stage splits off groups of odd spikes of large units --
#  collisions, another shape at large amplitude -- which it cannot tell from a cell.  They are small,
#  and the report names the clusters each came from.  Cluster 0 and
#  reserved clusters are neither searched nor given to.  Writes .clu (+ .clc/.clp when the input has
#  them) at --out-tag and <base>.sparse.<method>.<g>.<out>.tsv.
#
#  Usage:
#    fiber-sparse BASE GROUP [--method stderiv] [--in fc_cluster] [--out fc_cluster_sparse]
# ================================================================================================
import argparse
import csv
import os
import sys

import numpy as np

try:
    from . import fiber_autoclean as fac
    from . import fiber_chunks as fch
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fiber_autoclean as fac
    import fiber_chunks as fch
    import neuro_io as nio
    import session_yaml as sy

REPORT_COLS = ("unit", "cluster", "n_seed", "n_grown", "n", "kept", "why", "peak_channel", "amplitude", "amplitude_cv",
               "rate_hz", "isi_viol", "host_fit", "hosts")


def channel_noise(rawmm):
    """Per channel, 1.4826 x the MAD of the first four samples of up to 20,000 evenly spaced windows."""
    n = rawmm.shape[0]
    e = np.asarray(rawmm[fac._even(np.arange(n), 20000)][:, :4, :], np.float64).reshape(-1, rawmm.shape[2])
    nsd = 1.4826 * np.median(np.abs(e - np.median(e, 0)), 0)
    return np.where(nsd > 0, nsd, 1.0)


def amplitudes(rawmm, nsd, block=50000):
    """(n,) the largest peak-to-peak over the channels, in units of the channel noise."""
    out = np.empty(rawmm.shape[0], np.float32)
    for a in range(0, rawmm.shape[0], block):
        x = np.asarray(rawmm[a:a + block], np.float32)
        out[a:a + block] = ((x.max(1) - x.min(1)) / nsd).max(1)
    return out


def _centred(rawmm, rows):
    x = np.asarray(rawmm[np.asarray(rows)], np.float32)
    return x - x.mean(1, keepdims=True)


def candidates(rawmm, clu, amp, *, amp_min=18.0, rel=1.5, cos=0.8, noise_id=1, rng=None):
    """(n,) bool: spikes of amplitude >= amp_min that are unlike their cluster (>= rel x its median amplitude,
    or cosine < cos to its median template), and the noise cluster's spikes of that amplitude."""
    rng = np.random.default_rng(0) if rng is None else rng
    hi = (amp >= amp_min) & (clu > 0) & ~fch.is_reserved(clu)
    out = hi & (clu == noise_id)
    for c in np.unique(clu[hi & (clu != noise_id)]):
        ix = np.flatnonzero(clu == c)
        h = ix[hi[ix]]
        s = ix if len(ix) <= 1500 else np.sort(rng.choice(ix, 1500, replace=False))
        T = np.median(_centred(rawmm, s), 0)
        x = _centred(rawmm, h)
        cv = (x * T).sum((1, 2)) / (np.sqrt((x * x).sum((1, 2))) * np.sqrt((T * T).sum()) + 1e-9)
        out[h] = (amp[h] >= rel * np.median(amp[ix])) | (cv < cos)
    return out


def seed_groups(rawmm, rows, *, dist=0.2, min_n=15):
    """The candidates grouped by shape alone (unit-norm centered windows, average linkage, cosine distance
    `dist`).  Returns the groups of at least min_n spikes, largest first, as arrays of rows."""
    from sklearn.cluster import AgglomerativeClustering
    if len(rows) < max(2, min_n):
        return []
    X = _centred(rawmm, rows).reshape(len(rows), -1)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    z = AgglomerativeClustering(n_clusters=None, distance_threshold=dist, metric="cosine",
                                linkage="average").fit_predict(X)
    g = [rows[z == k] for k in np.unique(z) if (z == k).sum() >= min_n]
    return sorted(g, key=lambda r: -len(r))


class Line:
    """A seed's line in amplitude: on its `channels` strongest channels the waveform is a polynomial of order
    `order` in the spike's amplitude on the seed's median template."""

    def __init__(self, S, nsd, channels=3, order=1, accept_q=0.9):
        S = np.asarray(S, np.float64)
        self.T = np.median(S, 0)
        self.ch = np.sort(np.argsort(-np.abs(self.T).max(0))[:channels])
        self.nsd = nsd[self.ch]
        self.den = float((self.T[:, self.ch] ** 2).sum()) + 1e-12
        a = self.amp(S)
        self.order = int(min(order, max(0, len(S) - 2)))
        self.coef = np.linalg.lstsq(np.vander(a, self.order + 1), S[:, :, self.ch].reshape(len(S), -1), rcond=None)[0]
        self.lo, self.hi = 0.7 * float(np.quantile(a, 0.05)), 1.3 * float(np.quantile(a, 0.95))
        self.thr = float(np.quantile(self.residual(S, a), accept_q))

    def amp(self, X):
        return (X[:, :, self.ch] * self.T[:, self.ch]).sum((1, 2)) / self.den

    def residual(self, X, a=None):
        """rms distance to the line on the seed's channels, in noise sd."""
        a = self.amp(X) if a is None else a
        pred = (np.vander(a, self.order + 1) @ self.coef).reshape(len(X), X.shape[1], len(self.ch))
        return np.sqrt((((X[:, :, self.ch] - pred) / self.nsd) ** 2).mean((1, 2)))

    def host_residual(self, X, Th):
        """rms distance to a host template Th with a free amplitude, on the seed's channels, in noise sd."""
        t = Th[:, self.ch]
        a = (X[:, :, self.ch] * t).sum((1, 2)) / (float((t ** 2).sum()) + 1e-12)
        return np.sqrt((((X[:, :, self.ch] - a[:, None, None] * t) / self.nsd) ** 2).mean((1, 2)))


def isi_fraction(times, refrac):
    t = np.sort(times)
    return float((np.diff(t) < refrac).mean()) if len(t) > 1 else 0.0


def recover(rawmm, clu, res, sr, *, amp_min=18.0, rel=1.5, cos=0.8, seed_dist=0.2, seed_min=15, max_candidates=8000,
            channels=3, order=1, accept_q=0.9, grow_amp=12.0, grow_max=10.0, min_n=15, refrac_ms=2.0, isi_max=0.02,
            host_gate=True, host_fit=1.6, max_rate=0.2, host_share=0.05, noise_id=1, seed=0, log=None):
    """Find the sparse high-amplitude units of a sort (module docstring).
    Returns (unit (n,) int -- 0 none, else the unit number 1.. --, rows [dict per seed, REPORT_COLS], amp)."""
    log = log or (lambda s: None)
    rng = np.random.default_rng(seed)
    n = len(clu)
    unit = np.zeros(n, np.int64)
    nsd = channel_noise(rawmm)
    amp = amplitudes(rawmm, nsd)
    cand = np.flatnonzero(candidates(rawmm, clu, amp, amp_min=amp_min, rel=rel, cos=cos, noise_id=noise_id, rng=rng))
    if len(cand) > max_candidates:                         # the grouping is quadratic: keep the largest
        cand = np.sort(cand[np.argsort(-amp[cand], kind="stable")[:max_candidates]])
        log(f"[sparse] more candidates than --max-candidates: the {max_candidates:,} of largest amplitude are grouped")
    seeds = seed_groups(rawmm, cand, dist=seed_dist, min_n=seed_min)
    log(f"[sparse] {len(cand):,} candidates (amplitude >= {amp_min:g} x noise, unlike their cluster or in the "
        f"noise) -> {len(seeds)} seed groups of >= {seed_min} spikes ({sum(len(s) for s in seeds):,} spikes)")
    if not seeds:
        return unit, [], amp
    lines = [Line(_centred(rawmm, s), nsd, channels=channels, order=order, accept_q=accept_q) for s in seeds]
    pool = np.flatnonzero((amp >= grow_amp) & (clu > 0) & ~fch.is_reserved(clu))
    templ = {}

    def host_template(c):
        if c not in templ:
            ix = np.flatnonzero(clu == c)
            s = ix if len(ix) <= 1500 else np.sort(rng.choice(ix, 1500, replace=False))
            templ[c] = np.median(_centred(rawmm, s), 0).astype(np.float64)
        return templ[c]
    best = np.full(len(pool), np.inf)                      # residual / the seed's threshold, of the best seed
    who = np.full(len(pool), -1, np.int64)
    for a0 in range(0, len(pool), 40000):
        q = pool[a0:a0 + 40000]
        X = _centred(rawmm, q).astype(np.float64)
        for j, ln in enumerate(lines):
            a = ln.amp(X)
            r = ln.residual(X, a)
            ok = (a >= ln.lo) & (a <= ln.hi) & (r <= ln.thr)
            if host_gate and ok.any():                     # better on the seed's line than on its own cluster
                for c in np.unique(clu[q[ok]]):
                    if c == noise_id:
                        continue
                    m = ok & (clu[q] == c)
                    ok[m] = r[m] < ln.host_residual(X[m], host_template(c))
            score = np.where(ok, r / ln.thr, np.inf)
            better = score < best[a0:a0 + 40000]
            best[a0:a0 + 40000][better] = score[better]
            who[a0:a0 + 40000][better] = j
    rows = []
    size_of = dict(zip(*[x.tolist() for x in np.unique(clu, return_counts=True)]))
    refrac = refrac_ms * sr / 1000.0
    dur = (float(res.max()) - float(res.min())) / sr if n > 1 else 1.0
    k = 0
    for j, s in enumerate(seeds):
        grown = np.union1d(pool[who == j], s)
        why, mine = "", grown
        if len(grown) > grow_max * len(s):
            why, mine = "ran away: seeds only", s
        viol = isi_fraction(res[mine], refrac)
        kept = True
        if len(mine) < min_n:
            kept, why = False, "too few"
        elif viol > isi_max:
            if mine is not s and isi_fraction(res[s], refrac) <= isi_max and len(s) >= min_n:
                why, mine = "refractory: seeds only", s
                viol = isi_fraction(res[mine], refrac)
            else:
                kept, why = False, "refractory"
        if kept and max_rate > 0 and len(mine) / max(dur, 1e-9) > max_rate:
            kept, why = False, "not sparse"
        if kept and host_share < 1:                         # a swallowed cell is a sliver of its host, not a part
            hc_, hn_ = np.unique(clu[mine][clu[mine] != noise_id], return_counts=True)
            if len(hc_):
                h_ = int(hc_[hn_.argmax()])
                if hn_.max() > host_share * size_of[h_]:
                    kept, why = False, "splits its host"
        mine = mine[unit[mine] == 0]                       # an earlier (larger) seed's unit keeps its spikes
        if kept and len(mine) < min_n:
            kept, why = False, "too few"
        hosts = np.unique(clu[mine], return_counts=True)
        hf = float("nan")                                   # the seeds on their main host's template, free amplitude,
        sh = np.unique(clu[s][clu[s] != noise_id], return_counts=True)   # against the seeds on their own line
        if len(sh[0]):
            Xs = _centred(rawmm, s).astype(np.float64)
            hf = float(np.median(lines[j].host_residual(Xs, host_template(int(sh[0][sh[1].argmax()]))))
                       / (np.median(lines[j].residual(Xs)) + 1e-9))
            if kept and hf < host_fit:                      # its host at another amplitude, not a cell of its own
                kept, why = False, "its host's shape"
        row = dict(unit=0, cluster=0, n_seed=len(s), n_grown=len(grown), n=len(mine), kept=int(kept), why=why,
                   peak_channel=int(np.abs(lines[j].T).max(0).argmax()), amplitude=round(float(np.median(amp[mine])), 1)
                   if len(mine) else 0.0, amplitude_cv=round(float(amp[mine].std() / (amp[mine].mean() + 1e-9)), 2)
                   if len(mine) else 0.0, rate_hz=round(len(mine) / max(dur, 1e-9), 4), isi_viol=round(viol, 4), host_fit=round(hf, 2),
                   hosts=" ".join(f"{int(c)}:{int(m)}" for c, m in sorted(zip(*hosts), key=lambda t: -t[1])[:5]))
        if kept:
            k += 1
            unit[mine] = k
            row["unit"] = k
        rows.append(row)
    return unit, rows, amp


def apply_units(clu, clc, clp, unit, rows):
    """The units as new clusters, each with one new child.  Returns (clu, clc, clp) -- clc/clp None when the
    input had none; `rows` get their cluster id."""
    new = clu.copy()
    nclc = None if clc is None else clc.copy()
    nclp = None if clp is None else list(clp)
    real = clu[~fch.is_reserved(clu)]
    nxt = int(real.max()) + 1 if len(real) else 2
    for r in rows:
        if not r["kept"]:
            continue
        while fch.is_reserved(np.array([nxt]))[0]:
            nxt += 1
        m = unit == r["unit"]
        new[m] = nxt
        r["cluster"] = nxt
        if nclc is not None:
            nclp.append(nxt)
            nclc[m] = len(nclp)
        nxt += 1
    return new, nclc, (None if nclp is None else np.asarray(nclp, np.int64))


def write_report(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_COLS, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in REPORT_COLS})
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="fiber-sparse",
        description="Recover sparse, high-amplitude units that a sort swallowed: the large spikes that are unlike "
                    "their cluster (and those in the noise) are grouped by shape alone, each group gets a line in "
                    "amplitude on its strongest channels, and the spikes that fit it better than their own cluster "
                    "join it.  Each unit found is a new cluster; nothing else changes.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    nio.add_clu_args(ap, method_default="stderiv", stage_default="fc_cluster", stage_dest="clu_stage",
                     stage_alias=None)
    ap.add_argument("--res-variant", default="", help="pin the .res variant ('' = the shared .res)")
    ap.add_argument("--amp-min", type=float, default=18.0,
                    help="candidates: smallest amplitude -- the largest peak-to-peak over the channels, in units of "
                         "the channel noise (default 18)")
    ap.add_argument("--rel", type=float, default=1.5,
                    help="candidates: unlike its cluster when at least this many times its median amplitude (1.5)")
    ap.add_argument("--cos", type=float, default=0.8,
                    help="candidates: ... or when the cosine to its cluster's template is under this (0.8)")
    ap.add_argument("--seed-dist", type=float, default=0.2,
                    help="seeds: cosine distance of the shape grouping (average linkage, unit-norm windows; 0.2)")
    ap.add_argument("--seed-min", type=int, default=15, help="seeds: smallest group that is a seed (15)")
    ap.add_argument("--max-candidates", type=int, default=8000,
                    help="seeds: at most this many candidates are grouped, the largest first (8000)")
    ap.add_argument("--channels", type=int, default=3, help="grow: the seed's strongest channels the line lives on (3)")
    ap.add_argument("--order", type=int, default=1,
                    help="grow: order of the polynomial in amplitude (1 = a line; 0 = the seed's template with a "
                         "fixed amplitude)")
    ap.add_argument("--accept-q", type=float, default=0.9,
                    help="grow: a spike joins when its residual is within this quantile of the seeds' own (0.9)")
    ap.add_argument("--grow-amp", type=float, default=12.0, help="grow: smallest amplitude of a spike that may join (12)")
    ap.add_argument("--grow-max", type=float, default=10.0,
                    help="gate: a seed that grows beyond this many times its seeds ran away and keeps its seeds only (10)")
    ap.add_argument("--host-gate", type=int, default=1,
                    help="grow: 1 = a spike joins only when it fits the seed's line better than its present cluster's "
                         "template with a free amplitude (0 = off)")
    ap.add_argument("--max-rate", type=float, default=0.2,
                    help="gate: a unit that fires faster than this (Hz, over the recording) is not sparse -- a part "
                         "of a larger cluster with another shape -- and is dropped (0.2; 0 = no limit)")
    ap.add_argument("--host-fit", type=float, default=1.6,
                    help="gate: a seed is a cell of its own only when its spikes lie at least this many times farther "
                         "from their host cluster's template (free amplitude) than from their own line; under it the "
                         "seed is the host at another amplitude and is dropped (1.6; 0 = off)")
    ap.add_argument("--host-share", type=float, default=0.05,
                    help="gate: a unit that would take more than this share of the cluster most of its spikes are in "
                         "splits that cluster and is dropped -- a swallowed cell is a sliver of its host (0.05; 1 = off)")
    ap.add_argument("--min-n", type=int, default=15, help="gate: smallest unit kept (15)")
    ap.add_argument("--refrac-ms", type=float, default=2.0, help="gate: the refractory interval, ms (2)")
    ap.add_argument("--isi-max", type=float, default=0.02,
                    help="gate: largest fraction of a unit's intervals under --refrac-ms (0.02)")
    ap.add_argument("--noise-id", type=int, default=1, help="the noise cluster (1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-tag", default=None, help="output stage tag (default <clu-stage>_sparse)")
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-sparse")
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    bad = [m for ok, m in (
        (a.amp_min > 0 and a.grow_amp > 0 and a.rel > 0, "--amp-min, --grow-amp and --rel > 0"),
        (0 < a.seed_dist < 2 and a.seed_min >= 2 and a.max_candidates >= a.seed_min,
         "--seed-dist in (0, 2), --seed-min >= 2, --max-candidates >= --seed-min"),
        (a.channels >= 1 and a.order >= 0 and 0 < a.accept_q <= 1, "--channels >= 1, --order >= 0, --accept-q in (0, 1]"),
        (a.grow_max >= 1 and a.min_n >= 2 and a.refrac_ms > 0 and 0 <= a.isi_max <= 1 and a.host_gate in (0, 1),
         "--grow-max >= 1, --min-n >= 2, --refrac-ms > 0, --isi-max in [0, 1], --host-gate 0 or 1"),
        (a.max_rate >= 0 and 0 < a.host_share <= 1, "--max-rate >= 0, --host-share in (0, 1]")) if not ok]
    if bad:
        raise SystemExit("fiber-sparse: " + "; ".join(bad))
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
        raise SystemExit("fiber-sparse: needs the RAW waveforms (.spk.standard.<group>): amplitude and shape are "
                         "taken on them") from None
    if rawmm.shape[0] != n:
        raise SystemExit(f"fiber-sparse: {os.path.basename(rs.path)} holds {rawmm.shape[0]:,} spikes, the .res {n:,}")
    clc, clp = fac.read_hierarchy(base, a.elec, a.clu_method, a.clu_stage, n) if a.clu_stage else (None, None)
    log(f"[sparse] {os.path.basename(base)} group {a.elec}: {n:,} spikes, stage '{a.clu_stage}' | seeds at cosine "
        f"distance {a.seed_dist:g}, >= {a.seed_min} spikes | line of order {a.order} on {a.channels} channels, "
        f"spikes >= {a.grow_amp:g} x noise" + ("" if a.host_gate else " | host gate OFF"))
    unit, rows, _ = recover(rawmm, clu, res, sr, amp_min=a.amp_min, rel=a.rel, cos=a.cos, seed_dist=a.seed_dist,
                            seed_min=a.seed_min, max_candidates=a.max_candidates, channels=a.channels, order=a.order,
                            accept_q=a.accept_q, grow_amp=a.grow_amp, grow_max=a.grow_max, min_n=a.min_n,
                            refrac_ms=a.refrac_ms, isi_max=a.isi_max, host_gate=bool(a.host_gate), host_fit=a.host_fit, max_rate=a.max_rate, host_share=a.host_share,
                            noise_id=a.noise_id, seed=a.seed, log=log)
    new, nclc, nclp = apply_units(clu, clc, clp, unit, rows)
    tag = a.out_tag or (f"{a.clu_stage}_sparse" if a.clu_stage else "sparse")
    path = nio.write_clu(base, a.elec, new, variant=a.clu_method, tag=tag)
    hpaths = [nio.session_path(base, k, a.elec, variant=a.clu_method, tag=tag) for k in ("clc", "clp")]
    if nclc is not None:
        nio.write_clu_file(hpaths[0], nclc)
        nio.write_clu_file(hpaths[1], nclp)
    else:                                    # an earlier run's pair would no longer match this .clu
        for hp in hpaths:
            if os.path.exists(hp):
                os.remove(hp)
                log(f"[sparse] removed {os.path.basename(hp)}: an earlier run's hierarchy, not this .clu's")
    rep = write_report(nio.session_path(base, "sparse", a.elec, variant=a.clu_method, tag=tag) + ".tsv", rows)
    kept = [r for r in rows if r["kept"]]
    for r in kept:
        log(f"[sparse]   cluster {r['cluster']}: {r['n']} spikes ({r['n_seed']} seeds), channel {r['peak_channel']}, "
            f"amplitude {r['amplitude']:g} (cv {r['amplitude_cv']:g}), {r['rate_hz']:g} Hz, from {r['hosts']}"
            + (f" [{r['why']}]" if r["why"] else ""))
    log(f"[sparse] {len(kept)} units kept of {len(rows)} seeds: {sum(r['n'] for r in kept):,} spikes moved to new "
        f"clusters ({int(((unit > 0) & (clu == a.noise_id)).sum()):,} of them from the noise); "
        f"dropped: {', '.join(sorted({r['why'] for r in rows if not r['kept']})) or 'none'}")
    log(f"[sparse] wrote {os.path.basename(path)}" + (" + .clc/.clp" if nclc is not None else "")
        + f", {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
