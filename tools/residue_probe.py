#!/usr/bin/env python3
"""
residue_probe.py — what is in fiber-polish's residue cluster, and how much of it the clusters
already found could take back.

Read-only (writes nothing but the optional --tsv).  On a polish output, e.g.

    python3 tools/residue_probe.py sirotaA-jg-000005-20120312 8 \\
        --method stderiv_C5_D34 --stage fc_polish --tsv residue_probe.tsv

Per time block (--block-min, default 20 min; units drift, so everything is fitted per block):

  * TEMPLATES: per kept cluster (not 0, 1, the residue or a reserved id; >= --min-n spikes in the
    block), up to --cap spikes split in two -- half A gives the median waveform, half B is held
    out.  Waveforms: the standard .spk when there is one (Klusters' axis), else the method's;
    samples of fiber-session's feature mask (fiber_lib.build_masks(nsamp, peak).full), every
    channel, each channel in units of its noise (the MAD of the windows' first samples).
  * GROUPS: clusters whose templates have a cosine >= --equiv (0.95) are one group (connected
    components).  The polish output is over-split: on the 0312 g8 slice 9-14 template pairs per
    5-minute block were >= 0.95, and a held-out spike's best template was its own cluster's only
    about half the time but its own or such a twin's 79-85 %.  A spike landing on a twin is not
    an error, so a group is the unit everything below is judged in.
  * SCORE: each spike against each template with its gain fitted (x ~ g * T): the squared
    residual.  Its group is the group of its best template; its MARGIN is the best residual of any
    OTHER group minus its best.  A single spike is close to the noise (a spike's cosine to its own
    median is 0.6-0.7 there), so an absolute "fits" says little; the margin separates.
  * CALIBRATION, on the held-out spikes: the block's margin threshold is the one at which they go
    to their own group --precision (95 %) of the time; and a spike FITS NOTHING when even its best
    residual is above the held-out spikes' own-group --fit-q (99th) percentile.

Reported:
  ENERGY            the residue's peak amplitude (noise units, largest channel) against the kept
                    spikes'
  POSITIVE CONTROL  held-out kept spikes: share whose best group is their own; share confident
  NEGATIVE CONTROL  held-out kept spikes with their OWN group left out: the share still confident
                    is how often a spike of a cell without a cluster would be given to a wrong
                    one.  The residue's confident share means something only well above it
  RESIDUE           confident / fits nothing / in between, overall and by amplitude tercile
  RECEIVERS         the groups that would take most, with a refractory check: the share of what
                    they would take within 2 ms of one of their own spikes, against their own
  --tsv             one row per residue spike: row, block, amplitude, best cluster, its group's
                    first cluster, margin, confident, fits nothing

No realignment: fiber-session's end-of-run realign (FK_SESSION_REALIGN) already rewrote the
windows at corrected times; polish realigns per cluster in memory only, and the residue has no
template to realign to.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fiber_kit import fiber_chunks as fch          # noqa: E402
from fiber_kit import fiber_clean as fcl           # noqa: E402
from fiber_kit import fiber_lib as fl              # noqa: E402
from fiber_kit import neuro_io as nio              # noqa: E402
from fiber_kit import session_yaml as sy           # noqa: E402


def pct(a, ps=(5, 25, 50, 75, 95)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return "n/a" if not a.size else " / ".join(f"{v:.1f}" for v in np.percentile(a, ps))


def share(x):
    x = np.asarray(x, bool)
    return f"{x.mean():6.1%}" if x.size else "   n/a"


def windows(W, rows, mask, sig):
    """(len(rows), len(mask) * nch) masked windows in noise units, row order kept."""
    o = np.argsort(rows)
    w = np.asarray(W[rows[o]], np.float64)[:, mask, :] / sig
    X = np.empty((len(rows), w.shape[1] * w.shape[2]))
    X[o] = w.reshape(len(rows), -1)
    return X


def groups_of(T, equiv):
    """Connected components of the template cosine >= equiv: an int label per template."""
    Tn = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    A = (Tn @ Tn.T) >= float(equiv)
    lab = -np.ones(len(T), int)
    g = 0
    for i in range(len(T)):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = g
        while stack:
            j = stack.pop()
            for k in np.flatnonzero(A[j] & (lab < 0)):
                lab[k] = g
                stack.append(k)
        g += 1
    return lab


def resid(X, T, chunk=2000):
    """(n, K) squared residual of each row of X to each template, gain fitted."""
    tt = (T * T).sum(1)
    out = np.empty((len(X), len(T)))
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        g = (x @ T.T) / tt
        out[i:i + chunk] = (x * x).sum(1)[:, None] - g * g * tt          # ||x - gT||^2
    return out


def by_group(E, glab, ng):
    """(n, ng) best residual within each group, and the best template index overall."""
    G = np.full((len(E), ng), np.inf)
    for g in range(ng):
        G[:, g] = E[:, glab == g].min(1)
    return G, E.argmin(1)


def best_other(G, own):
    H = G.copy()
    H[np.arange(len(G)), own] = np.inf
    return H.min(1)


def margin_threshold(margin, correct, precision):
    """Smallest margin m such that held-out spikes with margin >= m go to their own group at least
    `precision` of the time (inf when none does, on at least 50 spikes)."""
    o = np.argsort(-margin)
    prec = np.cumsum(correct[o]) / np.arange(1, len(o) + 1)
    ok = np.flatnonzero(prec >= precision)
    ok = ok[ok >= 49]
    return float(margin[o][ok[-1]]) if ok.size else float("inf")


def near_own(t_new, t_own, ref):
    """Whether each of t_new lies within `ref` samples of one of t_own (sorted)."""
    if not len(t_new) or not len(t_own):
        return np.zeros(len(t_new), bool)
    j = np.searchsorted(t_own, t_new)
    lo = np.abs(t_new - t_own[np.clip(j - 1, 0, len(t_own) - 1)])
    hi = np.abs(t_own[np.clip(j, 0, len(t_own) - 1)] - t_new)
    return np.minimum(lo, hi) <= ref


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("elec", type=int)
    ap.add_argument("--method", required=True, help="the .clu's method, e.g. stderiv_C5_D34")
    ap.add_argument("--stage", default="fc_polish", help="the polish output stage tag (default fc_polish)")
    ap.add_argument("--residue", type=int, default=None,
                    help="the residue cluster (default: the id fiber-polish recorded for --stage)")
    ap.add_argument("--spk", default="auto",
                    help="waveforms: auto (default: the standard .spk if present, else the method's), standard, method")
    ap.add_argument("--block-min", type=float, default=20.0, help="minutes per block (default 20)")
    ap.add_argument("--min-n", type=int, default=60, help="a cluster needs this many spikes in a block (default 60)")
    ap.add_argument("--cap", type=int, default=800, help="spikes per cluster and block, split in two (default 800)")
    ap.add_argument("--equiv", type=float, default=0.95,
                    help="templates with a cosine at or above this are one group (default 0.95)")
    ap.add_argument("--precision", type=float, default=0.95,
                    help="confident = a margin at which held-out kept spikes go to their own group this often "
                         "(default 0.95)")
    ap.add_argument("--fit-q", type=float, default=0.99,
                    help="a spike fits nothing when its best residual is above this quantile of the held-out spikes' "
                         "residual to their own group (default 0.99)")
    ap.add_argument("--max-residue", type=int, default=0,
                    help="score at most this many residue spikes, evenly spaced (default 0 = all)")
    ap.add_argument("--top", type=int, default=15, help="receiving groups listed (default 15)")
    ap.add_argument("--tsv", default="", help="write one row per scored residue spike here")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)

    cfg = sy.resolve_session_params(a.base, a.elec, verbose=False)
    base = cfg["base"]
    NS, NC, sr, peak = int(cfg["nsamp"]), int(cfg["nchan"]), float(cfg["sr"]), int(cfg["peak"])
    res = np.asarray(nio.read_res(base, a.elec), np.int64)
    n = len(res)
    _, clu = nio.read_clu_at(base, a.elec, variant=a.method, tag=a.stage, n_spikes=n)
    clu = np.asarray(clu, np.int64)
    std = nio.session_path(base, "spk", a.elec, variant="standard")
    mpath, _ = nio.method_spk_path(base, a.elec, a.method)
    if a.spk == "standard" or (a.spk == "auto" and os.path.exists(std)):
        path = std
    else:
        path = mpath
    if not path or not os.path.exists(path):
        raise SystemExit("no .spk to score on (--spk)")
    W = nio.open_spk_file(path, NS, NC)
    if W.shape[0] != n:
        raise SystemExit(f"{os.path.basename(path)} holds {W.shape[0]:,} windows, the .res {n:,}")
    resid_id = a.residue
    if resid_id is None:
        try:
            resid_id = fcl.read_residue_record(base, a.elec, a.method, a.stage)
        except FileNotFoundError:
            raise SystemExit(f"no residue record for '{a.stage}': give --residue <id>") from None
        if resid_id is None:
            raise SystemExit(f"'{a.stage}': the polish recorded no residue cluster")
    mask = fl.build_masks(NS, peak).full
    head = max(4, min(int(mask[0]) - 4, NS // 4))                 # samples well before the mask: noise
    REF = int(round(0.002 * sr))
    kept_ok = (clu > 1) & (clu != resid_id) & ~fch.is_reserved(clu)
    n_res = int((clu == resid_id).sum())
    print(f"{os.path.basename(base)} group {a.elec}, stage {a.stage} ({a.method}); waveforms {os.path.basename(path)}")
    print(f"  {n:,} spikes: residue cluster {resid_id} {n_res:,} ({n_res / n:.1%}), {len(np.unique(clu[kept_ok]))} "
          f"kept clusters with {int(kept_ok.sum()):,}, cluster 0 {int((clu == 0).sum()):,}, "
          f"cluster 1 {int((clu == 1).sum()):,}")
    score = np.flatnonzero(clu == resid_id)
    if a.max_residue and len(score) > a.max_residue:
        score = score[np.linspace(0, len(score) - 1, a.max_residue).round().astype(np.int64)]

    blk = res // max(int(round(a.block_min * 60 * sr)), 1)
    rows_out, kept_amp, ctl_own, ctl_conf, ctl_loo = [], [], [], [], []
    unfit = 0
    recv = {}                          # first cluster of a group -> (members, residue rows it would take)
    for bi in np.unique(blk[score]):
        inb = blk == bi
        rs = score[blk[score] == bi]
        ks, cs = np.unique(clu[inb & kept_ok], return_counts=True)
        by = {int(k): np.flatnonzero(inb & (clu == k)) for k, c in zip(ks, cs) if c >= a.min_n}
        allb = np.flatnonzero(inb)
        nsel = allb if len(allb) <= 5000 else np.sort(rng.choice(allb, 5000, replace=False))
        hw = np.asarray(W[nsel], np.float64)[:, :head, :]
        sig = 1.4826 * np.median(np.abs(hw - np.median(hw, (0, 1))), (0, 1))
        sig = np.maximum(sig, 1e-6)
        keys, T, held = [], [], []
        for k, rows in sorted(by.items()):
            s = rows if len(rows) <= a.cap else np.sort(rng.choice(rows, a.cap, replace=False))
            p = rng.permutation(len(s))
            A, B = np.sort(s[p[: len(s) // 2]]), np.sort(s[p[len(s) // 2:]])
            if len(A) < 20 or len(B) < 20:
                continue
            keys.append(k)
            T.append(np.median(windows(W, A, mask, sig), 0))
            held.append(B)
        if len(keys) < 2:
            unfit += len(rs)
            continue
        T = np.stack(T)
        glab = groups_of(T, a.equiv)
        ng = int(glab.max()) + 1
        if ng < 2:
            unfit += len(rs)
            continue
        # controls on the held-out halves
        hm, hc, hl, hown = [], [], [], []
        for j, B in enumerate(held):
            X = windows(W, B, mask, sig)
            kept_amp.append(np.abs(X).max(1))
            G, _ = by_group(resid(X, T), glab, ng)
            own = np.full(len(B), glab[j])
            bg = G.argmin(1)
            e1 = G.min(1)
            hm.append(best_other(G, bg) - e1)
            hc.append(bg == own)
            hown.append(G[np.arange(len(B)), own])
            Gl = G.copy()
            Gl[:, glab[j]] = np.inf                              # its own group left out
            if ng > 2:
                bl = Gl.argmin(1)
                hl.append((best_other(Gl, bl) - Gl.min(1), Gl.min(1)))
        hm, hc, hown = np.concatenate(hm), np.concatenate(hc), np.concatenate(hown)
        tau = margin_threshold(hm, hc, a.precision)
        e99 = float(np.quantile(hown, a.fit_q))
        ctl_own.append(hc)
        ctl_conf.append((hm >= tau) & (hown <= e99))
        if hl:
            ctl_loo.append(np.concatenate([(m >= tau) & (e <= e99) for m, e in hl]))
        # the residue
        X = windows(W, rs, mask, sig)
        amp = np.abs(X).max(1)
        E = resid(X, T)
        G, bt = by_group(E, glab, ng)
        bg = G.argmin(1)
        e1 = G.min(1)
        mg = best_other(G, bg) - e1
        conf = (mg >= tau) & (e1 <= e99)
        none = e1 > e99
        first = {g: int(keys[np.flatnonzero(glab == g)[0]]) for g in range(ng)}
        for i in range(len(rs)):
            g = int(bg[i])
            rows_out.append((int(rs[i]), int(bi), float(amp[i]), int(keys[bt[i]]), first[g], float(mg[i]),
                             int(conf[i]), int(none[i])))
            if conf[i]:
                m = [int(keys[t]) for t in np.flatnonzero(glab == g)]
                recv.setdefault(first[g], (m, []))[1].append(int(rs[i]))
        print(f"  block {int(bi)}: {len(keys)} clusters in {ng} groups; held-out to own group {hc.mean():.0%}, margin "
              f"for {a.precision:.0%} {tau:.0f}; residue {len(rs):,}: confident {conf.mean():.1%}, "
              f"fits nothing {none.mean():.1%}", flush=True)

    if not rows_out:
        raise SystemExit("no residue spike could be scored (no block with two groups of kept clusters)")
    T_ = np.array(rows_out, dtype=float)
    amp, conf, none = T_[:, 2], T_[:, 6].astype(bool), T_[:, 7].astype(bool)
    ka = np.concatenate(kept_amp)
    print()
    print(f"scored {len(T_):,} of {n_res:,} residue spikes" + (f"; {unfit:,} more in blocks with fewer than two groups"
                                                             if unfit else ""))
    print()
    print("ENERGY (peak |amplitude|, noise units, largest channel; 5/25/50/75/95 %)")
    print(f"  residue {pct(amp)}")
    print(f"  kept    {pct(ka)}")
    print(f"  residue below the kept spikes' 5th percentile: {float((amp < np.percentile(ka, 5)).mean()):.1%}")
    print()
    print(f"ASSIGNMENT (confident: margin to the next group at or above the block's {a.precision:.0%}-precision "
          f"threshold, and a residual within the held-out spikes' {a.fit_q:g} quantile)")
    print(f"  POSITIVE CONTROL  held-out kept spikes in their own group: {share(np.concatenate(ctl_own))}; "
          f"confident {share(np.concatenate(ctl_conf))}")
    loo = np.concatenate(ctl_loo) if ctl_loo else np.array([], bool)
    print(f"  NEGATIVE CONTROL  held-out kept spikes, own group left out, confident anyway: {share(loo)}")
    print(f"  RESIDUE           confident {share(conf)}   fits nothing {share(none)}   in between {share(~conf & ~none)}")
    e = np.quantile(amp, [1 / 3, 2 / 3])
    for name, m in (("low", amp <= e[0]), ("mid", (amp > e[0]) & (amp <= e[1])), ("high", amp > e[1])):
        print(f"     {name:4s} amplitude tercile   confident {share(conf[m])}   fits nothing {share(none[m])}")
    print()
    print(f"RECEIVERS (top {a.top} groups by confident residue spikes; refractory: share within 2 ms of one of "
          f"the group's own spikes)")
    print(f"  {'group (clusters)':30s} {'kept':>8s} {'would take':>10s} {'taken <2ms':>11s} {'own <2ms':>9s}")
    for g, (members, taken) in sorted(recv.items(), key=lambda kv: -len(kv[1][1]))[:a.top]:
        own = np.sort(res[np.isin(clu, members)])
        tk = res[np.asarray(taken, np.int64)]
        d = np.diff(own)
        own_v = float((d <= REF).mean()) if d.size else 0.0
        name = ",".join(str(m) for m in members[:4]) + (f",+{len(members) - 4}" if len(members) > 4 else "")
        print(f"  {name:30s} {len(own):8,} {len(taken):10,} {float(near_own(tk, own, REF).mean()):11.2%} {own_v:9.2%}")
    if a.tsv:
        with open(a.tsv, "w") as f:
            f.write("row\tblock\tamplitude\tbest\tgroup\tmargin\tconfident\tfits_nothing\n")
            for row in rows_out:
                f.write("%d\t%d\t%.2f\t%d\t%d\t%.2f\t%d\t%d\n" % row)
        print(f"\nwrote {a.tsv} ({len(rows_out):,} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
