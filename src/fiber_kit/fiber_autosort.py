"""fiber-autosort — group the small fragments of a sort whose median waveforms agree (0.137.0).

The curator's loop on low-amplitude units, automated: take the small clusters a sort split a
low-amplitude cell into, realign each one's spikes to its own median, prune the spikes that do not
fit (for the median only; no spike is dropped), and merge the two fragments whose medians agree best
-- after the best sub-sample shift and an amplitude scale near 1 -- on the channels where the spike
is (the deepest --top-ch of the larger one, or --channels).  The merged group is realigned and pruned
again and the comparison goes on until no pair agrees within --thr.

Agreement is RELATIVE: the residual energy of one median fitted by the other, over its own energy,
taken both ways (the larger).  A measure scaled by the noise of a median stops merging as a group
grows (its median becomes precise, any real drift or burst variation then looks significant), so it
is not used.  The channels outside the comparison can VETO a merge: when the two medians differ
there by more than --veto-k standard errors of a median difference and by more than --veto-frac of
the larger trough, they are two cells that look alike where the spike is largest.

Measured on g7 0316 `-e` (a lowmix sort, the 168 clusters of >= 10 spikes in the amplitude range of
four units the curator then built by hand from 20 of them): pairs of those 20 are grouped with
precision 1.00 / recall 0.49 at --thr 0.12 (0.66 at 0.16, 0.79 at 0.20), joining 11 / 27 / 53 other
clusters the curator had kept apart or not reached.  Without the veto (--veto-k 0) the same --thr
gives precision 0.62 / recall 0.34 and joins 27.

Writes (standalone) the stage <out> (default <clu-stage>_autosort): the .clu with each group under the
smallest id of its members, the .clc kept (its children stay under their clusters; with no hierarchy,
one child per original cluster), the .clp rebuilt, and <base>.autosort.<method>.<g>.<out>.tsv (the
groups and the merges in order).  As a Klusters plugin (--final-clu; klusters/fiber-autosort.yaml)
it runs on the sub-session of the selected clusters and writes %final (one id per group, from 2)
with a .clc beside it whose children are the selected clusters, so the merged ones come back with
their origins as children.
"""
import argparse
import os
import sys

import numpy as np

try:
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:                                       # pragma: no cover
    import neuro_io as nio
    import session_yaml as sy


# ── waveforms ────────────────────────────────────────────────────────────────────────────────────────
def shifted(W, shifts, centre, half):
    """W (n, nsamp, nchan) -> (nshift, n, 2*half+1, nchan): each spike moved by every shift (samples,
    sub-sample by the Fourier shift on the mirror-padded window), the baseline (the window's first 3
    samples) subtracted, cut to centre +- half."""
    W = np.asarray(W, np.float64)
    ns = W.shape[1]
    W = W - W[:, :3].mean(1, keepdims=True)
    F = np.fft.rfft(np.concatenate([W, W[:, ::-1]], axis=1), axis=1)
    f = np.fft.rfftfreq(2 * ns)[None, :, None]
    lo, hi = centre - half, centre + half + 1
    out = np.empty((len(shifts), len(W), hi - lo, W.shape[2]))
    for k, s in enumerate(shifts):
        out[k] = np.fft.irfft(F * np.exp(-2j * np.pi * f * s), axis=1)[:, :ns][:, lo:hi]
    return out


def realign(S, amp=(0.8, 1.25), iters=3):
    """S from shifted().  Each spike takes the shift at which a scaled copy of the group's median fits it
    best; the median is taken again (iters times).  Returns (aligned (n, L, C), residual per spike)."""
    k0 = S.shape[0] // 2
    m = np.median(S[k0], 0)
    X, r = S[k0], None
    for _ in range(iters):
        mm = (m * m).sum()
        a = np.clip(np.einsum("knlc,lc->kn", S, m) / max(mm, 1e-9), *amp)
        r = ((S - a[..., None, None] * m) ** 2).sum((2, 3))
        k = r.argmin(0)
        X = S[k, np.arange(S.shape[1])]
        m = np.median(X, 0)
    return X, r.min(0)


def prune(r, k):
    """Spikes whose residual is within median + k x 1.4826 MAD (k <= 0: all)."""
    if k <= 0 or len(r) < 5:
        return np.ones(len(r), bool)
    med = np.median(r)
    return r <= med + k * 1.4826 * np.median(np.abs(r - med))


def fshift(m, s):
    """A median (L, C) moved by s samples (Fourier shift, mirror-padded)."""
    F = np.fft.rfft(np.concatenate([m, m[::-1]], axis=0), axis=0)
    f = np.fft.rfftfreq(2 * len(m))[:, None]
    return np.fft.irfft(F * np.exp(-2j * np.pi * f * s), axis=0)[:len(m)]


class Group:
    """A group of clusters: its members, its pruned aligned spikes' median, that median at every shift."""

    def __init__(self, members, rows, X, n, shifts):
        self.members, self.rows, self.n = list(members), rows, int(n)
        self.m = np.median(X, 0)
        self.sh = np.stack([fshift(self.m, s) for s in shifts])
        self.depth = -self.m.min(0)                       # trough depth per channel


def compare(g, h, chans, amp, sig2, veto_k, veto_frac):
    """(relative difference, amplitude ratio, vetoed) of two groups.  The difference is the residual energy
    of one median fitted by the other (best shift, scale in amp) over its own energy, on `chans`, the
    larger of the two ways.  Vetoed when, at the best fit, another channel differs by more than veto_k
    standard errors of a median difference and more than veto_frac of the larger trough."""
    best = []
    for a_, b_ in ((g, h), (h, g)):
        ma = a_.m[:, chans]
        X = b_.sh[:, :, chans]
        sc = np.clip(np.einsum("klc,lc->k", X, ma) / np.maximum((X * X).sum((1, 2)), 1e-9), *amp)
        d = ((ma - sc[:, None, None] * X) ** 2).sum((1, 2))
        k = int(d.argmin())
        best.append((d[k] / max((ma * ma).sum(), 1e-9), k, sc[k], a_, b_))
    rel = max(b[0] for b in best)
    pa, pb = g.depth[chans].max(), h.depth[chans].max()
    ratio = min(pa, pb) / max(pa, pb, 1e-9)
    veto = False
    other = [c for c in range(g.m.shape[1]) if c not in set(chans)]
    if veto_k > 0 and other:
        _, k, sc, a_, b_ = min(best, key=lambda b: b[0])
        diff = np.abs(a_.m[:, other] - sc * b_.sh[k][:, other]).max()
        se = np.sqrt(sig2 * 1.57 * (1.0 / g.n + 1.0 / h.n))
        top = max(np.abs(g.m).max(), np.abs(h.m).max())
        veto = bool(diff > veto_k * se and diff > veto_frac * top)
    return rel, ratio, veto


def autosort(clu, spk, *, units=None, min_n=10, max_depth=0.0, channels=None, top_ch=3, half=8, max_shift=2.0,
             shift_step=0.25, amp=(0.8, 1.25), prune_k=3.0, thr=0.12, min_ratio=0.75, veto_k=4.0, veto_frac=0.25,
             max_spikes=3000, skip=(0, 1), seed=0, log=None):
    """Group the clusters of `clu` (spk (n, nsamp, nchan) rows in the same order).  Returns
    dict(groups=[sorted member lists], merges=[(rel, ratio, a members, b members)], units, vetoed pairs)."""
    log = log or (lambda m: None)
    rng = np.random.default_rng(seed)
    clu = np.asarray(clu)
    ids, cnt = np.unique(clu, return_counts=True)
    cand = [int(c) for c, k in zip(ids, cnt) if k >= min_n and int(c) not in set(skip)]
    if units is not None:
        cand = [c for c in cand if c in set(units)]
    if len(cand) < 2:
        return dict(groups=[[c] for c in cand], merges=[], units=cand, vetoed=0, depth={})
    ns = spk.shape[1]
    shifts = np.arange(-max_shift, max_shift + 1e-9, shift_step)
    rows_of = {c: np.flatnonzero(clu == c) for c in cand}

    def sample(r):
        return np.sort(rng.choice(r, max_spikes, replace=False)) if len(r) > max_spikes else r
    # the window centre: the median trough sample of the units' deepest channel
    tr = []
    for c in cand:
        m = np.median(np.asarray(spk[sample(rows_of[c])[:500]], np.float64), 0)
        tr.append(int(np.abs(m).max(1).argmax()))
    centre = int(np.clip(np.median(tr), half + 1, ns - half - 2))
    groups, sse = {}, []
    for c in cand:
        r = sample(rows_of[c])
        X, res = realign(shifted(spk[r], shifts, centre, half), amp)
        keep = prune(res, prune_k)
        groups[c] = Group([c], r[keep], X[keep], len(rows_of[c]), shifts)
        sse.append(((X[keep] - groups[c].m) ** 2).ravel())
    sig2 = float(np.median(np.concatenate(sse))) / 0.4549 if sse else 1.0      # median of chi2(1) = 0.4549
    depth = {c: float(groups[c].depth.max()) for c in cand}
    if max_depth > 0:
        out = [c for c in cand if depth[c] > max_depth]
        for c in out:
            del groups[c]
        if out:
            log(f"[autosort] {len(out)} clusters deeper than --max-depth {max_depth:g} left as they are")
    keys = sorted(groups)
    nchan = spk.shape[2]

    def chans_of(g, h):
        if channels:
            return [c for c in channels if c < nchan]
        deep = g if g.depth.max() >= h.depth.max() else h
        return sorted(np.argsort(-deep.depth)[:max(1, top_ch)].tolist())
    D = {}
    vetoed = 0
    for i, a_ in enumerate(keys):
        for b_ in keys[i + 1:]:
            D[(a_, b_)] = compare(groups[a_], groups[b_], chans_of(groups[a_], groups[b_]), amp, sig2, veto_k, veto_frac)
    vetoed = sum(v[2] for v in D.values())
    log(f"[autosort] {len(keys)} clusters (>= {min_n} spikes), window {centre - half}..{centre + half} of {ns} "
        f"samples, shifts +-{max_shift:g}, noise sd {np.sqrt(sig2):.0f}; {vetoed} pairs vetoed by another channel")
    merges = []
    while True:
        ok = [(v[0], k) for k, v in D.items() if v[1] >= min_ratio and not v[2] and v[0] < thr]
        if not ok:
            break
        rel, (x, y) = min(ok)
        gx, gy = groups[x], groups[y]
        r = sample(np.concatenate([rows_of[m] for m in gx.members + gy.members]))
        X, res = realign(shifted(spk[r], shifts, centre, half), amp)
        keep = prune(res, prune_k)
        g = Group(gx.members + gy.members, r[keep], X[keep], gx.n + gy.n, shifts)
        merges.append((float(rel), float(D[(x, y)][1]), sorted(gx.members), sorted(gy.members)))
        del groups[y]
        groups[x] = g
        D = {k: v for k, v in D.items() if x not in k and y not in k}
        for z in groups:
            if z != x:
                k = (min(x, z), max(x, z))
                D[k] = compare(groups[k[0]], groups[k[1]], chans_of(groups[k[0]], groups[k[1]]), amp, sig2,
                               veto_k, veto_frac)
    out = [sorted(g.members) for g in groups.values()]
    out += [[c] for c in cand if c not in {m for g in out for m in g}]
    return dict(groups=sorted(out), merges=merges, units=cand, vetoed=int(vetoed), depth=depth)


def relabel(clu, groups):
    """Every member of a group takes the group's smallest id."""
    new = np.asarray(clu).copy()
    for g in groups:
        for m in g[1:]:
            new[clu == m] = g[0]
    return new


def hierarchy(clu, new, clc=None):
    """(clc, clp) for the relabelled .clu: the given .clc kept (whole clusters were merged, so its atoms
    stay nested), or without one a child per original cluster -- id + 10000 for the cluster whose id the
    group kept, 20000 + id for the others (the numbering of neurosuite-3's clc.md)."""
    clu = np.asarray(clu, np.int64)
    new = np.asarray(new, np.int64)
    if clc is None:
        clc = np.where(clu == new, clu + 10000, clu + 20000)
        clc[clu <= 1] = clu[clu <= 1]
    clc = np.asarray(clc, np.int64)
    a2f = {}
    for a_, f in zip(clc, new):
        if a2f.setdefault(int(a_), int(f)) != int(f):
            raise ValueError(f"atom {a_} would be under two clusters")
    clp = np.zeros(int(clc.max()), np.int64)
    for a_, f in a2f.items():
        if a_ > 0:
            clp[a_ - 1] = f
    return clc, clp


def write_report(path, res, clu):
    ids, cnt = np.unique(clu, return_counts=True)
    n = dict(zip(ids.tolist(), cnt.tolist()))
    with open(path, "w") as fh:
        fh.write("# fiber-autosort: groups of clusters whose median waveforms agree, and the merges in order\n")
        fh.write("kind\tcluster\tmembers\tspikes\trel_diff\tamp_ratio\n")
        for g in res["groups"]:
            if len(g) > 1:
                fh.write(f"group\t{g[0]}\t{','.join(map(str, g))}\t{sum(n.get(m, 0) for m in g)}\t\t\n")
        for rel, ratio, a_, b_ in res["merges"]:
            fh.write(f"merge\t{min(a_ + b_)}\t{','.join(map(str, a_))}+{','.join(map(str, b_))}\t"
                     f"{sum(n.get(m, 0) for m in a_ + b_)}\t{rel:.4f}\t{ratio:.3f}\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="fiber-autosort",
        description="Group the small fragments of a sort whose median waveforms agree where the spike is: each "
                    "realigned to its own median and pruned, then merged greedily (best sub-sample shift, scale "
                    "near 1) while the relative difference stays under --thr; a channel outside the comparison "
                    "that differs vetoes a merge.  Writes <clu-stage>_autosort, or %%final as a Klusters plugin.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", default="", help="the sort: <base>.clu.<method>.<g>.<stage> ('' = no stage tag)")
    ap.add_argument("--out-tag", "--out", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_autosort)")
    ap.add_argument("--final-clu", default=None, metavar="PATH",
                    help="Klusters plugin mode (klusters/fiber-autosort.yaml): the input is the sub-session's seed "
                         ".clu; the groups are written to PATH (one id per group, from 2) with a .clc beside it whose "
                         "children are the selected clusters")
    ap.add_argument("--min-n", type=int, default=10, help="smallest cluster that is compared")
    ap.add_argument("--max-depth", type=float, default=0.0,
                    help="clusters whose median trough is deeper than this (ADC units) are left as they are; 0 = all")
    ap.add_argument("--channels", default="",
                    help="channels compared, 1-based within the group ('1,2,3'); '' = the --top-ch deepest of the larger median")
    ap.add_argument("--top-ch", type=int, default=3, help="channels compared when --channels is not given")
    ap.add_argument("--half-win", type=int, default=8, help="samples each side of the trough compared")
    ap.add_argument("--max-shift", type=float, default=2.0, help="largest realignment shift, samples")
    ap.add_argument("--shift-step", type=float, default=0.25, help="shift step, samples")
    ap.add_argument("--amp-lo", type=float, default=0.8, help="smallest amplitude scale of a fit")
    ap.add_argument("--amp-hi", type=float, default=1.25, help="largest amplitude scale of a fit")
    ap.add_argument("--prune-k", type=float, default=3.0,
                    help="spikes beyond median + k x 1.4826 MAD of the realignment residual are left out of the median (0 = none)")
    ap.add_argument("--thr", type=float, default=0.12, help="largest relative difference of two medians that merge")
    ap.add_argument("--min-ratio", type=float, default=0.75, help="smallest trough ratio of two medians that merge")
    ap.add_argument("--veto-k", type=float, default=4.0,
                    help="a channel outside the comparison vetoes a merge above this many standard errors (0 = no veto)")
    ap.add_argument("--veto-frac", type=float, default=0.25,
                    help="... and above this fraction of the larger trough")
    ap.add_argument("--max-spikes", type=int, default=3000, help="spikes per cluster or group its median is taken on")
    ap.add_argument("--skip", default="0,1", help="clusters left as they are (noise)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    log = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    bad = [m for ok, m in ((a.min_n >= 2, "--min-n >= 2"), (a.half_win >= 2, "--half-win >= 2"),
                           (a.max_shift >= 0 and a.shift_step > 0, "--max-shift >= 0, --shift-step > 0"),
                           (0 < a.amp_lo <= 1 <= a.amp_hi, "--amp-lo <= 1 <= --amp-hi"), (a.thr > 0, "--thr > 0"),
                           (0 <= a.min_ratio <= 1, "0 <= --min-ratio <= 1"), (a.top_ch >= 1, "--top-ch >= 1"),
                           (a.max_spikes >= 20, "--max-spikes >= 20")) if not ok]
    if bad:
        raise SystemExit("fiber-autosort: " + "; ".join(bad))
    m = a.clu_method
    tag = a.clu_stage
    cp = nio.session_path(a.base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp) and a.final_clu and tag:             # a sub-session's seed has no stage tag
        tag = ""
        cp = nio.session_path(a.base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp):
        raise SystemExit(f"fiber-autosort: no {cp}")
    out = a.out_tag or (f"{tag}_autosort" if tag else "autosort")
    if out == tag:
        raise SystemExit("fiber-autosort: --out-tag must differ from --clu-stage")
    clu = np.asarray(nio.read_clu_file(cp)[1], np.int64)
    info = sy.load_session(a.base, a.elec)
    nsamp, nchan = int(info["nsamp"]), len(info["channels"])
    rs = nio.resolve_input(a.base, "spk", a.elec, nio.prefer_standard())
    if not rs.found:
        raise SystemExit(f"fiber-autosort: no raw .spk for group {a.elec} (the medians are taken on the raw waveforms)")
    spk = nio.open_spk_file(rs.path, nsamp, nchan)
    if len(spk) != len(clu):
        raise SystemExit(f"fiber-autosort: .clu {len(clu):,} and {os.path.basename(rs.path)} {len(spk):,} rows: not one sort")
    chans = [int(v) - 1 for v in a.channels.split(",") if v.strip()] if a.channels else None
    if chans and not all(0 <= c < nchan for c in chans):
        raise SystemExit(f"fiber-autosort: --channels must be within 1..{nchan}")
    skip = [int(v) for v in a.skip.split(",") if v.strip()]
    log(f"[autosort] {os.path.basename(cp)}: {len(clu):,} spikes, {len(np.unique(clu))} clusters; "
        f"{os.path.basename(rs.path)}")
    r = autosort(clu, spk, min_n=a.min_n, max_depth=a.max_depth, channels=chans, top_ch=a.top_ch, half=a.half_win,
                 max_shift=a.max_shift, shift_step=a.shift_step, amp=(a.amp_lo, a.amp_hi), prune_k=a.prune_k,
                 thr=a.thr, min_ratio=a.min_ratio, veto_k=a.veto_k, veto_frac=a.veto_frac, max_spikes=a.max_spikes,
                 skip=skip, seed=a.seed, log=log)
    multi = [g for g in r["groups"] if len(g) > 1]
    log(f"[autosort] {len(r['merges'])} merges: {len(multi)} groups of {sum(len(g) for g in multi)} clusters")
    new = relabel(clu, r["groups"])
    if a.final_clu:
        ids = sorted(np.unique(new).tolist())
        lab = np.searchsorted(ids, new) + 2                        # Klusters makes a cluster of every id; 0/1 not used
        nio.write_clu_file(a.final_clu, lab)
        origin = np.searchsorted(sorted(np.unique(clu).tolist()), clu) + 20000
        clc, clp = hierarchy(clu, lab, origin)
        if ".clu." in os.path.basename(a.final_clu):
            d, b = os.path.split(a.final_clu)
            for kind, arr in (("clc", clc), ("clp", clp)):
                nio.write_clu_file(os.path.join(d, b.replace(".clu.", f".{kind}.", 1)), arr)
        log(f"[autosort] --final-clu: {os.path.basename(a.final_clu)} ({len(ids)} clusters; the selected clusters "
            f"as their children)")
        return 0
    pc = nio.session_path(a.base, "clc", a.elec, variant=m, tag=tag)
    pp = nio.session_path(a.base, "clp", a.elec, variant=m, tag=tag)
    old_clc = np.asarray(nio.read_clu_file(pc)[1], np.int64) if os.path.exists(pc) and os.path.exists(pp) else None
    if old_clc is not None and len(old_clc) != len(clu):
        old_clc = None
    clc, clp = hierarchy(clu, new, old_clc)
    path = nio.write_clu(a.base, a.elec, new, variant=m, tag=out)
    nio.write_clu_file(nio.session_path(a.base, "clc", a.elec, variant=m, tag=out), clc)
    nio.write_clu_file(nio.session_path(a.base, "clp", a.elec, variant=m, tag=out), clp)
    rep = write_report(nio.session_path(a.base, "autosort", a.elec, variant=m, tag=out) + ".tsv", r, clu)
    log(f"[autosort] wrote {os.path.basename(path)} (+ .clc/.clp: "
        f"{'the sort children kept' if old_clc is not None else 'a child per original cluster'}) and {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
