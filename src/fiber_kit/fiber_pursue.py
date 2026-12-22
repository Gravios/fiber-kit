#!/usr/bin/env python3
"""fiber-pursue -- the spikes the detector missed, found with each cluster's own median waveform (0.162.0).

Klusters' Template Pursuit takes a spike clicked in the trace view as a template and searches the recording
for more of the same.  This stage does it for a finished sort: in every time chunk, each cluster's median
waveform THERE is the template (so it follows the drift), the chunk's core is searched in the continuous
.fil, and the spikes found that no row holds become rows of that cluster.

One correlation does not fit every cluster: a unit alone at its place can be followed down to 0.6 of its
template's shape, another at 0.7 collects its neighbors, and a noise-like template matches anything.  So
each cluster gets a cut-off of its own, tested on the data, and a cluster that passes no test gets nothing.

THE SEARCH.  On a template's peak channel, every local minimum at least --detect of the template's trough
deep is a candidate.  Its window is compared with the template on the template's channels (peak-to-peak at
least --channel-fraction of the largest): correlation at least --min-corr, size (projection on the template)
within --min-scale and --max-scale.  Where several clusters match within a window's reach of each other, the
one whose template explains most of the window's energy on all channels wins; the others lose the event (an
event the detector has goes to its best match too, and is then dropped).  An event with another row of the
group (of any cluster, the noise too) within --collision samples is a collision and is left out.

THE CUT-OFF, per cluster over the whole recording, from --max-corr down in steps of 0.05, until a test fails:
  * DECOY: the same search with every template reversed in time.  Reversed, a template keeps its channels,
    its size and its frequencies, and matches no spike of its cell: what it finds is what chance finds.  Its
    count must stay at or below --max-decoy of the template's.
  * REFRACTORY: pairs of a new spike and a spike of the cluster, and pairs of two new ones, --refrac-lo-ms to
    --refrac-ms apart, against the count their 10-50 ms level predicts: at most --refrac-ratio of it.
  * POWER: where neither count is expected to reach --refrac-min-exp the refractory test says nothing, and
    the cut-off stops at --blind-corr.
Then the matches under their cluster's cut-off are dropped and the rest compete again.

THE OUTPUT is a stage of its own that KEEPS ONLY THE ROWS IT ADDS (neurosuite-3's added-rows format,
formats/addedrows.md, as Klusters' Add Residual Spikes writes them): the .clu of all rows, the .clc with the
new spikes of each cluster as ONE CHILD of its own (so a curator sees them, and can take them out again) and
the .clp; <base>.addrows.<g>.<out> with their places among the group's rows; and a delta beside each of the
group's .res, .spk and .fet (.resadd, .spkadd, .fetadd).  The group's own files and every other stage stay
as they are, and Klusters opens the stage.  No other fiber-kit stage reads such a stage, so this is a plan's
last step.  Report: <base>.pursue.<method>.<g>.<out>.tsv, a row per cluster: its cut-off, the spikes added,
the decoy's count, the refractory counts, and why it stopped.

Not FK_CHUNKS-aware (those are reserved-cluster chunk runs, another thing).
"""
import argparse
import glob
import os
import sys

import numpy as np

try:
    from . import config as cfgmod
    from . import fiber_autosort as fas
    from . import fiber_chunks as fch
    from . import fiber_cluster as fcl
    from . import fiber_pca as fpca
    from . import fiber_realign as fr
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:                                       # pragma: no cover
    import config as cfgmod
    import fiber_autosort as fas
    import fiber_chunks as fch
    import fiber_cluster as fcl
    import fiber_pca as fpca
    import fiber_realign as fr
    import neuro_io as nio
    import session_yaml as sy

PROG = "fiber-pursue"
# FK_* knobs (CLI > env > $FK_CONFIG > default).
_KNOBS = {
    "FK_PURSUE_SIGNAL": ("signal", str), "FK_PURSUE_SIGNAL_MISSING": ("signal_missing", str),
    "FK_PURSUE_CHUNK_MIN": ("chunk_min", float), "FK_PURSUE_CHUNK_OVERLAP_MIN": ("chunk_overlap_min", float),
    "FK_PURSUE_JOBS": ("jobs", int), "FK_PURSUE_MIN_SPIKES": ("min_spikes", int),
    "FK_PURSUE_DETECT": ("detect", float), "FK_PURSUE_CHANNEL_FRACTION": ("channel_fraction", float),
    "FK_PURSUE_MIN_SCALE": ("min_scale", float), "FK_PURSUE_MAX_SCALE": ("max_scale", float),
    "FK_PURSUE_COLLISION": ("collision", int), "FK_PURSUE_MIN_CORR": ("min_corr", float),
    "FK_PURSUE_MAX_CORR": ("max_corr", float), "FK_PURSUE_BLIND_CORR": ("blind_corr", float),
    "FK_PURSUE_MAX_DECOY": ("max_decoy", float), "FK_PURSUE_REFRAC_LO_MS": ("refrac_lo_ms", float),
    "FK_PURSUE_REFRAC_MS": ("refrac_ms", float), "FK_PURSUE_REFRAC_RATIO": ("refrac_ratio", float),
    "FK_PURSUE_REFRAC_MIN_EXP": ("refrac_min_exp", float), "FK_PURSUE_MIN_NEW": ("min_new", int),
}
CORR_STEP = 0.05
FLANK_MS = (10.0, 50.0)                                   # the level a refractory count is held against
MARGIN = 8                                                # samples a template's trough may sit off the time
MATCH = np.dtype([("time", "<i8"), ("cluster", "<i8"), ("decoy", "?"), ("corr", "<f4"), ("gain", "<f4")])
ADDROWS_MAGIC = b"NSAR"


# ── the templates and the search ─────────────────────────────────────────────────────────────────────
def cut(sig, gch, times, before, length):
    """(n, length, channels) float32 windows starting `before` samples before each time, zeros outside the
    recording."""
    idx = np.asarray(times, np.int64)[:, None] - int(before) + np.arange(int(length))[None]
    bad = (idx < 0) | (idx >= len(sig))
    w = np.asarray(sig[np.clip(idx, 0, len(sig) - 1)])[:, :, np.asarray(gch, int)].astype(np.float32)
    w[bad] = 0.0
    return w


def templates(sig, gch, times, labels, nsamp, idx, *, min_spikes=50, cap=600, rng=None):
    """The median waveform of every cluster with at least min_spikes of these spikes, cut from the signal.

    {cluster: (median, reversed, channel, lag)}: `median` (nsamp, channels) with its trough on sample `idx` of
    its peak channel `channel`; `reversed` the same median backwards in time, its trough on `idx` too; `lag` how
    far that trough lies after the cluster's spike time (a new spike's time is its trough's minus the lag)."""
    rng = rng or np.random.default_rng(0)
    half = max(idx, nsamp - 1 - idx) + MARGIN
    out = {}
    for c in np.unique(labels):
        t = times[labels == c]
        if len(t) < min_spikes:
            continue
        if len(t) > cap:
            t = np.sort(rng.choice(t, cap, replace=False))
        md = np.median(cut(sig, gch, t, half + MARGIN, 2 * (half + MARGIN) + 1), 0)      # the time at half + MARGIN
        near = md[half:half + 2 * MARGIN + 1]
        ch = int(near.min(0).argmin())
        lag = int(near[:, ch].argmin()) - MARGIN
        if near[lag + MARGIN, ch] >= 0:
            continue
        w = md[MARGIN + lag:MARGIN + lag + 2 * half + 1]                                # the trough in the middle
        a = half - idx
        out[int(c)] = (w[a:a + nsamp].astype(np.float32), w[::-1][a:a + nsamp].astype(np.float32), ch, lag)
    return out


def search(sig, gch, lo, hi, tmpl, nsamp, idx, *, detect=0.5, channel_fraction=0.3, min_corr=0.6, min_scale=0.6,
           max_scale=1.6, block=1 << 20):
    """Every candidate in [lo, hi) that matches a template, and every one that matches a reversed template
    (decoy), as a MATCH array: the spike's time, the cluster, decoy, the correlation on the template's
    channels, and the energy the template explains on all channels."""
    ids = np.array(sorted(tmpl), np.int64)
    if not len(ids):
        return np.zeros(0, MATCH)
    fwd = np.stack([tmpl[c][0] for c in ids])
    rev = np.stack([tmpl[c][1] for c in ids])
    chan = np.array([tmpl[c][2] for c in ids])
    lag = np.array([tmpl[c][3] for c in ids])
    ptp = np.ptp(fwd, 1)
    mask = ptp >= channel_fraction * ptp.max(1, keepdims=True)
    full = (fwd ** 2).sum((1, 2))
    pad = nsamp + 2
    out = []
    for s in range(int(lo), int(hi), block):
        e = min(int(hi), s + block)
        a, b = max(0, s - pad), min(len(sig), e + pad)
        x = np.asarray(sig[a:b])[:, np.asarray(gch, int)].astype(np.float32)
        for ch in np.unique(chan):
            k = np.flatnonzero(chan == ch)
            y = x[:, ch]
            cand = np.flatnonzero((y[1:-1] <= y[:-2]) & (y[1:-1] < y[2:])
                                  & (y[1:-1] <= detect * fwd[k, idx, ch].max())) + 1
            cand = cand[(cand + a >= s) & (cand + a < e) & (cand >= idx) & (cand - idx + nsamp <= len(x))]
            if not len(cand):
                continue
            w = x[cand[:, None] - idx + np.arange(nsamp)[None]]
            en = (w ** 2).sum(1) @ mask[k].T.astype(np.float32)
            w = w.reshape(len(w), -1)
            for decoy, tt in ((False, fwd), (True, rev)):
                m = (tt[k] * mask[k][:, None, :]).reshape(len(k), -1)
                mm = (m ** 2).sum(1)
                dot = w @ m.T
                corr = dot / np.sqrt(np.maximum(en * mm, 1e-6))
                scale = dot / np.maximum(mm, 1e-6)
                ok = (corr >= min_corr) & (scale >= min_scale) & (scale <= max_scale) \
                    & (y[cand][:, None] <= detect * tt[k, idx, ch][None])
                i, j = np.nonzero(ok)
                if not len(i):
                    continue
                whole = np.einsum("ij,ij->i", w[i], tt[k[j]].reshape(len(j), -1))
                r = np.empty(len(i), MATCH)
                r["time"], r["cluster"], r["decoy"] = cand[i] + a - lag[k[j]], ids[k[j]], decoy
                r["corr"], r["gain"] = corr[i, j], np.maximum(whole, 0) ** 2 / full[k[j]]
                out.append(r)
    return np.concatenate(out) if out else np.zeros(0, MATCH)


def _chunk_job(args):
    """One time chunk (in a process of its own with --jobs): its templates, and the matches in its core."""
    path, ntotal, gch, times, labels, span, nsamp, idx, tkw, skw, seed, threads = args
    try:
        from threadpoolctl import threadpool_limits
        lim = threadpool_limits(limits=threads)
    except ImportError:                                  # pragma: no cover - comes with scikit-learn
        lim = None
    try:
        sig = nio.open_signal(path, ntotal)
        tm = templates(sig, gch, times, labels, nsamp, idx, rng=np.random.default_rng(seed), **tkw)
        return search(sig, gch, span[0], span[1], tm, nsamp, idx, **skw), sorted(tm)
    finally:
        if lim is not None:
            lim.restore_original_limits()


# ── who gets an event, and the cut-offs ──────────────────────────────────────────────────────────────
def compete(m, reach):
    """Indices of the matches that win: the best explained first, each taking its reach (samples) either
    side.  Ties go to the earlier time, then the lower cluster."""
    if not len(m):
        return np.zeros(0, np.int64)
    o = np.lexsort((m["cluster"], m["time"]))
    t, g = m["time"][o], m["gain"][o]
    lo, hi = np.searchsorted(t, t - reach), np.searchsorted(t, t + reach, "right")
    used = np.zeros(len(o), bool)
    keep = np.zeros(len(o), bool)
    for k in np.argsort(-g, kind="stable"):
        if not used[k]:
            keep[k] = True
            used[lo[k]:hi[k]] = True
    return o[keep]


def distance_to(t, ref):
    """Samples from each time to the nearest of ref (sorted)."""
    t = np.asarray(t, np.int64)
    if not len(ref):
        return np.full(len(t), np.iinfo(np.int64).max)
    i = np.searchsorted(ref, t)
    return np.minimum(np.abs(t - ref[np.maximum(i - 1, 0)]), np.abs(ref[np.minimum(i, len(ref) - 1)] - t))


def pairs(a, b, sr, lo_ms, hi_ms):
    """(observed, expected) pairs of a spike of a and one of b, lo_ms to hi_ms apart either way; expected from
    their count at FLANK_MS.  With a and b one train every pair is counted once."""
    a, b = np.sort(np.asarray(a, np.int64)), np.sort(np.asarray(b, np.int64))
    if not len(a) or not len(b):
        return 0.0, 0.0
    n = lambda ms: int(np.searchsorted(b, a + ms * sr / 1000.0).sum())        # noqa: E731
    two = lambda p, q: (n(q) - n(p)) + (n(-p) - n(-q))                        # noqa: E731
    half = 0.5 if np.array_equal(a, b) else 1.0
    exp = two(*FLANK_MS) * (hi_ms - lo_ms) / (FLANK_MS[1] - FLANK_MS[0])
    return half * two(lo_ms, hi_ms), half * exp


def judge(new, own, n_decoy, sr, *, corr, max_decoy, refrac, ratio, min_exp, blind_corr):
    """(passes, why not, the numbers) for one cluster's new spikes at one cut-off."""
    q = dict(decoy=int(n_decoy))
    q["own_obs"], q["own_exp"] = pairs(new, own, sr, *refrac)
    q["new_obs"], q["new_exp"] = pairs(new, new, sr, *refrac)
    if n_decoy > max_decoy * len(new):
        return False, "decoy", q
    powered = False
    for obs, exp in ((q["own_obs"], q["own_exp"]), (q["new_obs"], q["new_exp"])):
        if exp >= min_exp:
            powered = True
            if obs > ratio * exp:
                return False, "refractory", q
    if not powered and corr < blind_corr - 1e-6:
        return False, "no power", q
    return True, "", q


def cutoffs(m, win, dec, own_of, sr, *, min_corr, max_corr, min_new, **kw):
    """{cluster: (cut-off or None, why it stopped)} -- from max_corr down in CORR_STEP, while the test passes."""
    out = {}
    grid = np.arange(max_corr, min_corr - 1e-6, -CORR_STEP)
    for c in np.unique(m["cluster"][np.concatenate([win, dec])]) if len(win) or len(dec) else []:
        w, d = win[m["cluster"][win] == c], dec[m["cluster"][dec] == c]
        cut_at, why = None, "too few"
        for r in grid:
            f = w[m["corr"][w] >= r - 1e-6]
            if len(f) < min_new:
                continue
            ok, no, _ = judge(m["time"][f], own_of[int(c)], (m["corr"][d] >= r - 1e-6).sum(), sr, corr=r, **kw)
            if not ok:
                why = no
                break
            cut_at, why = float(r), "lowest tried"
        out[int(c)] = (cut_at, why)
    return out


def pursue(m, clu, res, sr, reach, *, collision, min_corr=0.6, max_corr=0.95, min_new=20, **kw):
    """The new spikes from the matches of the whole recording: (times, clusters, rows of the report)."""
    clu, res = np.asarray(clu, np.int64), np.asarray(res, np.int64)
    every = np.sort(res)
    own_of = {int(c): np.sort(res[clu == c]) for c in np.unique(m["cluster"])}
    free = distance_to(m["time"], every) > collision
    f, d = np.flatnonzero(~m["decoy"]), np.flatnonzero(m["decoy"])
    # the matches at a row the group has keep their event through the competition and go after it: what the
    # detector found is not handed to the next best cluster
    win, dec = f[compete(m[f], reach)], d[compete(m[d], reach)]
    win, dec = win[free[win]], dec[free[dec]]
    cuts = cutoffs(m, win, dec, own_of, sr, min_corr=min_corr, max_corr=max_corr, min_new=min_new, **kw)
    got = {}
    for _ in range(3):                                   # the rest compete again; who then fails is out
        lim = np.full(len(m), np.inf)
        for c, (r, _why) in cuts.items():
            if r is not None:
                lim[m["cluster"] == c] = r
        k = f[m["corr"][f] >= lim[f] - 1e-6]
        k = k[compete(m[k], reach)]
        k = k[free[k]]
        got, failed = {}, False
        for c, (r, _why) in list(cuts.items()):
            n = k[m["cluster"][k] == c]
            if r is None:
                continue
            nd = int((m["corr"][dec[m["cluster"][dec] == c]] >= r - 1e-6).sum())
            if len(n):
                ok, no, q = judge(m["time"][n], own_of[c], nd, sr, corr=r, **kw)
            else:
                ok, no, q = False, "too few", {}
            if not ok:
                cuts[c] = (None, no)
                failed = True
            else:
                got[c] = q
        if not failed:
            break
    k = k[np.isin(m["cluster"][k], [c for c, (r, _w) in cuts.items() if r is not None])]
    k = k[np.lexsort((m["cluster"][k], m["time"][k]))]
    rows = []
    for c in sorted(cuts):
        r, why = cuts[c]
        q = got.get(c, {})
        rows.append(dict(cluster=c, spikes=len(own_of[c]), cutoff=r, added=int((m["cluster"][k] == c).sum()),
                         stopped=why, **{x: q.get(x, float("nan")) for x in ("decoy", "own_obs", "own_exp", "new_obs", "new_exp")}))
    return m["time"][k].astype(np.int64), m["cluster"][k].astype(np.int64), rows


# ── the added-rows stage (neurosuite-3 formats/addedrows.md) ─────────────────────────────────────────
def addrows_path(base, elec, stage):
    return nio.session_path(nio.layout_base(base, "clu", elec), "addrows", elec, tag=stage)


def delta_path(shared, stage):
    """<dir>/<base>.<type>add[.<method>].<g>.<stage> for the group file <dir>/<base>.<type>[.<method>].<g>."""
    d, name = os.path.split(shared)
    for typ in ("res", "spk", "fet"):
        head, dot, tail = name.rpartition(f".{typ}.")
        if dot:
            return os.path.join(d, f"{head}.{typ}add.{tail}.{stage}")
    raise ValueError(f"{shared}: not a .res, .spk or .fet of a group")


def write_addrows(path, n_shared, positions):
    pos = np.asarray(positions, "<i8")
    if len(pos) and (np.any(np.diff(pos) <= 0) or pos[0] < 0 or pos[-1] >= n_shared + len(pos)):
        raise ValueError("write_addrows: positions must ascend, each below n_shared + n_added")
    with nio.atomic_write(path) as fh:
        fh.write(ADDROWS_MAGIC + np.uint32(1).tobytes() + np.array([n_shared, len(pos)], "<i8").tobytes() + pos.tobytes())
    return path


def read_addrows(path):
    """(rows of the group, positions of the added rows among the stage's)."""
    with open(path, "rb") as fh:
        b = fh.read()
    if b[:4] != ADDROWS_MAGIC or len(b) < 24 or int(np.frombuffer(b, "<u4", 1, 4)[0]) != 1:
        raise ValueError(f"{path}: not an added-rows index of version 1")
    n, k = (int(v) for v in np.frombuffer(b, "<i8", 2, 8))
    if len(b) != 24 + 8 * k:
        raise ValueError(f"{path}: holds {len(b)} bytes, its header says {k} added rows")
    return n, np.frombuffer(b, "<i8", k, 24).copy()


def places_among(res, times):
    """Positions of the added rows (`times` ascending) among the stage's: each after the group's last row at
    or before its time."""
    before = np.searchsorted(np.maximum.accumulate(np.asarray(res, np.int64)), np.asarray(times, np.int64), "right")
    return before + np.arange(len(before))


def interleave(shared, added, positions):
    out = np.empty(len(shared) + len(added), np.asarray(shared).dtype)
    is_new = np.zeros(len(out), bool)
    is_new[positions] = True
    out[is_new], out[~is_new] = added, shared
    return out


def clear_stage(base, elec, stage):
    """Remove the index and the deltas an earlier run left at this stage (they would describe other rows)."""
    ix = addrows_path(base, elec, stage)
    gone = [ix] if os.path.exists(ix) else []
    for typ in ("res", "spk", "fet"):
        b = nio.layout_base(base, typ, elec)
        gone += glob.glob(f"{glob.escape(b)}.{typ}add.{elec}.{stage}") + glob.glob(f"{glob.escape(b)}.{typ}add.*.{elec}.{stage}")
    for p in gone:
        os.remove(p)
    return len(gone)


def write_deltas(base, elec, stage, times, sig, cfg, index, log):
    """The delta of the group's .res and of each .spk and .fet the .fil and a basis can give a row to.
    Returns (written, skipped) names."""
    n = len(times)
    rr = nio.resolve_any(base, "res", elec)
    done, left = [], []
    with nio.atomic_write(delta_path(rr.path, stage)) as fh:
        fh.write(np.asarray(times, "<i8").tobytes())
    done.append(os.path.basename(rr.path))
    raw = fr.reextract_from_fil(sig, cfg["channels"], times, cfg["nsamp"] + 1, index + 1)     # + the sample before
    waves = {}
    for v in fr._variants_on_disk(base, elec):
        p = nio.session_path(base, "spk", elec, variant=v)
        if not os.path.exists(p):
            continue
        w = fr._derive_from_fil(v, raw, cfg, elec)
        if w is None:
            left.append(os.path.basename(p))
            continue
        waves[v] = np.asarray(w, "<i2")
        with nio.atomic_write(delta_path(p, stage)) as fh:
            fh.write(waves[v].tobytes())
        done.append(os.path.basename(p))
    stem = f"{nio.layout_base(base, 'fet', elec)}.fet."
    for p in sorted(glob.glob(f"{glob.escape(stem)}*.{elec}")):
        tok = p[len(stem):-len(f".{elec}")]
        if not tok or "." in tok:
            continue
        spec = nio.parse_variant_token(tok)
        # a lag space (stderivex) is a projection of its method's waveform, whichever way that token is written
        src = tok
        if spec.lag:
            of = {v: nio.parse_variant_token(v) for v in waves}
            src = next((v for v, q in of.items() if not q.lag and q[:3] == spec[:3]), "")
        pca = nio.session_path(base, "pca", elec, variant=tok)
        with open(p, "rb") as fh:
            nd = int(np.frombuffer(fh.read(4), "<i4")[0])
        fet = None
        if spec.supersample <= 1 and src in waves and os.path.exists(pca):
            b = fpca.read_pcad(pca)
            if int(b["recShift"]) >= 0 and int(b["recShift"]) + int(b["data2use"]) <= cfg["nsamp"]:
                fet = fr.refeaturize(waves[src], times, b)
        if fet is None or fet.shape != (n, nd):
            left.append(os.path.basename(p))
            continue
        with nio.atomic_write(delta_path(p, stage)) as fh:
            fh.write(np.int32(nd).tobytes() + np.asarray(fet, "<i8").tobytes())
        done.append(os.path.basename(p))
    return done, left


def add_children(clu, clc, clusters):
    """Each cluster's new spikes as one new child: (labels of the added rows, atoms of the added rows, .clp of
    all atoms) on the sort's own .clc (None: a child per cluster)."""
    clc, clp = fas.hierarchy(clu, clu, clc)
    nxt = max(int(clc.max()), len(clp)) + 1
    ids = np.unique(clusters)
    atom = {int(c): nxt + i for i, c in enumerate(ids)}
    clp = np.concatenate([clp, np.zeros(nxt - 1 - len(clp), np.int64), ids.astype(np.int64)])
    return clc, np.array([atom[int(c)] for c in clusters], np.int64), clp


def write_report(path, rows, a, spans):
    with nio.atomic_write(path, "w") as fh:
        fh.write(f"# fiber-pursue: spikes no row held, found with each cluster's median waveform in {len(spans)} time chunk(s); "
                 f"cut-off = lowest correlation whose finds pass the tests (decoy <= {a.max_decoy:g}, refractory <= "
                 f"{a.refrac_ratio:g} of the expected pairs {a.refrac_lo_ms:g}-{a.refrac_ms:g} ms apart)\n")
        fh.write("cluster\tspikes\tcutoff\tadded\tdecoy\town_pairs\town_expected\tnew_pairs\tnew_expected\tstopped_by\n")
        for r in rows:
            cut_at = "" if r["cutoff"] is None else f"{r['cutoff']:.2f}"
            fh.write(f"{r['cluster']}\t{r['spikes']}\t{cut_at}\t{r['added']}\t{r['decoy']:g}\t{r['own_obs']:g}\t{r['own_exp']:.1f}\t"
                     f"{r['new_obs']:g}\t{r['new_exp']:.1f}\t{r['stopped']}\n")
    return path


def build_parser(gcfg=None):
    ap = argparse.ArgumentParser(
        prog=PROG,
        description="Find the spikes the detector missed: in each time chunk every cluster's median waveform is the "
                    "template of a search of the .fil, with a cut-off per cluster tested against reversed templates "
                    "and the refractory period.  Writes <clu-stage>_pursue as an added-rows stage (the group's files "
                    "stay as they are) and a report.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", default="fc_cluster_final", help="the sort: <base>.clu.<method>.<g>.<stage>")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_pursue)")
    ap.add_argument("--signal", default="", help="continuous filtered int16 file the spikes were cut from ('' = <base>.fil)")
    ap.add_argument("--signal-missing", default="error", choices=("error", "skip"),
                    help="no such file: stop, or write nothing")
    ap.add_argument("--chunk-min", type=float, default=30.0, help="time chunks, min: a template is a chunk's median (0 = the whole recording)")
    ap.add_argument("--chunk-overlap-min", type=float, default=10.0,
                    help="minutes two neighboring chunks share: each searches its own half, its template takes all")
    ap.add_argument("--jobs", type=int, default=0, help="chunks at once, a process each (0 = one per core)")
    ap.add_argument("--min-spikes", type=int, default=50, help="template: fewest spikes a cluster has in the chunk")
    ap.add_argument("--detect", type=float, default=0.5, help="search: a candidate's depth, of the template's trough")
    ap.add_argument("--channel-fraction", type=float, default=0.3,
                    help="search: the template's channels, peak-to-peak at least this part of its largest")
    ap.add_argument("--min-scale", type=float, default=0.6, help="search: smallest size, of the template's")
    ap.add_argument("--max-scale", type=float, default=1.6, help="search: largest size")
    ap.add_argument("--collision", type=int, default=-1,
                    help="samples within which another row makes a match a collision, left out (-1 = the window's longer side)")
    ap.add_argument("--min-corr", type=float, default=0.6, help="cut-off: lowest correlation tried")
    ap.add_argument("--max-corr", type=float, default=0.95, help="cut-off: highest correlation tried")
    ap.add_argument("--blind-corr", type=float, default=0.8,
                    help="cut-off: lowest one where the refractory test has too few expected pairs to judge")
    ap.add_argument("--max-decoy", type=float, default=0.05, help="cut-off: most matches of the reversed template, of the template's")
    ap.add_argument("--refrac-lo-ms", type=float, default=1.3,
                    help="refractory: pairs from here (nearer, two windows overlap and spoil each other's match)")
    ap.add_argument("--refrac-ms", type=float, default=2.5, help="refractory: pairs up to here")
    ap.add_argument("--refrac-ratio", type=float, default=0.25, help="refractory: most pairs, of the expected")
    ap.add_argument("--refrac-min-exp", type=float, default=5.0, help="refractory: fewest expected pairs to judge")
    ap.add_argument("--min-new", type=int, default=20, help="fewest new spikes a cluster is given")
    ap.add_argument("--seed", type=int, default=0,
                    help="picks the spikes a template's median is made of, in a cluster with more than 600 in the chunk")
    gcfg = cfgmod.load_global_config() if gcfg is None else gcfg
    for name, (dest, typ) in _KNOBS.items():
        act = next(x for x in ap._actions if x.dest == dest)
        act.default = cfgmod.knob_value(name, typ, act.default, gcfg, choices=act.choices) \
            if act.choices and typ is str else cfgmod.knob_value(name, typ, act.default, gcfg)
        act.help = f"{act.help} [{name}; default {act.default!r}]"
    cfgmod.check_choice_defaults(ap)
    return ap


def main(argv=None):
    ap = build_parser()
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:                                  # pragma: no cover
        import stages as _stages
    _stages.add_io_aliases(ap, PROG)
    a = ap.parse_args(argv)
    log = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    bad = [m for ok, m in (
        (a.min_spikes >= 10, "--min-spikes >= 10"), (0 < a.detect <= 1, "0 < --detect <= 1"),
        (0 <= a.channel_fraction <= 1, "0 <= --channel-fraction <= 1"),
        (0 < a.min_scale <= 1 <= a.max_scale, "0 < --min-scale <= 1 <= --max-scale"),
        (0 < a.min_corr <= a.max_corr < 1, "0 < --min-corr <= --max-corr < 1"), (a.max_decoy >= 0, "--max-decoy >= 0"),
        (0 < a.refrac_lo_ms < a.refrac_ms < FLANK_MS[0], f"0 < --refrac-lo-ms < --refrac-ms < {FLANK_MS[0]:g}"),
        (a.refrac_ratio >= 0 and a.refrac_min_exp > 0, "--refrac-ratio >= 0, --refrac-min-exp above 0"),
        (a.min_new >= 1, "--min-new >= 1"), (a.jobs >= 0, "--jobs >= 0"), (a.collision >= -1, "--collision >= -1")) if not ok]
    if bad:
        raise SystemExit(f"{PROG}: " + "; ".join(bad))
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or (f"{tag}_pursue" if tag else "pursue")
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    cfg = sy.resolve_session_params(a.base, a.elec, require=("channels", "ntotal", "nsamp", "peak", "sr"), verbose=False)
    base, nsamp, sr = cfg["base"], int(cfg["nsamp"]), float(cfg["sr"])
    path = a.signal or f"{base}.fil"
    if not os.path.exists(path):
        msg = f"no {path}: the search reads the continuous signal the spikes were cut from"
        if a.signal_missing == "skip":
            log(f"[pursue] {msg}; nothing written (--signal-missing skip)")
            return 0
        raise SystemExit(f"{PROG}: {msg}")
    cp = nio.session_path(base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp):
        raise SystemExit(f"{PROG}: no {cp}")
    if os.path.exists(addrows_path(base, a.elec, tag)):
        raise SystemExit(f"{PROG}: .{tag} is an added-rows stage: its rows are not the group's (pursue the sort before it)")
    clu = np.asarray(nio.read_clu_file(cp)[1], np.int64)
    rr = nio.resolve_any(base, "res", a.elec, preferred=m)
    if rr is None or not rr.found:
        raise SystemExit(f"{PROG}: no .res for group {a.elec}")
    res = np.asarray(nio.read_res_file(rr.path), np.int64)
    if len(res) != len(clu):
        raise SystemExit(f"{PROG}: .clu {len(clu):,} and .res {len(res):,} rows: not one sort (a stage with rows of its own?)")
    own = [p for v in ("", ".*") for p in glob.glob(f"{glob.escape(nio.layout_base(base, 'res', a.elec))}.res{v}.{a.elec}.{tag}")] if tag else []
    if own:
        raise SystemExit(f"{PROG}: .{tag} has spike times of its own ({os.path.basename(own[0])}): added rows go among the group's")
    sig = nio.open_signal(path, cfg["ntotal"])
    idx = fr.timestamp_index(cfg["peak"])
    index = idx
    wi = fr.window_index(sig, cfg, a.elec, res, nsamp, cfg["nchan"], base, tokens=("standard",))
    if wi is None:
        log(f"[pursue] WARNING: the group's .spk.standard was not cut from {os.path.basename(path)} (or not located in it): "
            "the added rows' waveforms come from another signal than the others'")
    else:
        index = wi.index                                 # the added rows are cut as the group's are
    reach = max(idx, nsamp - 1 - idx)
    collision = reach if a.collision < 0 else a.collision
    real = (clu > 1) & ~fch.is_reserved(clu)
    if not real.any():
        raise SystemExit(f"{PROG}: .{tag} has no cluster above 1")
    try:
        spans = fcl.chunk_spans(res, sr, a.chunk_min, a.chunk_overlap_min)
    except ValueError as e:
        raise SystemExit(f"{PROG}: {e}") from None
    # the cores cover the recording, not only the first to the last detected spike
    cores = [[clo, chi] for _lo, _hi, clo, chi in spans]
    cores[0][0], cores[-1][1] = 0, len(sig)
    jobs = min(len(spans), (os.cpu_count() or 1) if a.jobs == 0 else a.jobs)
    threads = max(1, (os.cpu_count() or 1) // jobs)
    log(f"[pursue] {os.path.basename(cp)}: {len(clu):,} spikes, {len(np.unique(clu[real]))} clusters; {len(spans)} time chunk(s) of "
        f"{os.path.basename(path)}" + (f", {jobs} at a time" if jobs > 1 else ""))
    todo = []
    for k, (lo, hi, _clo, _chi) in enumerate(spans):
        s = real & (res >= lo) & (res < hi)
        todo.append((path, cfg["ntotal"], cfg["channels"], res[s], clu[s], cores[k], nsamp, idx,
                     dict(min_spikes=a.min_spikes),
                     dict(detect=a.detect, channel_fraction=a.channel_fraction, min_corr=a.min_corr,
                          min_scale=a.min_scale, max_scale=a.max_scale), [a.seed, k], threads))
    parts = []
    if jobs > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        try:                                             # by the package's name, so a worker can import it
            from fiber_kit.fiber_pursue import _chunk_job as job
        except ImportError:                              # pragma: no cover
            job = _chunk_job
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
            parts = list(pool.map(job, todo))
    else:
        parts = [_chunk_job(t) for t in todo]
    for k, (mt, ids) in enumerate(parts):
        log(f"[pursue] chunk {k + 1}/{len(spans)}: {len(ids)} templates, {int((~mt['decoy']).sum()):,} matches at {a.min_corr:g} "
            f"or above (reversed templates: {int(mt['decoy'].sum()):,})")
    mt = np.concatenate([p for p, _ in parts])
    ok = (mt["time"] - index - 1 >= 0) & (mt["time"] - index + nsamp <= len(sig))
    t, c, rows = pursue(mt[ok], clu, res, sr, reach, collision=collision, min_corr=a.min_corr, max_corr=a.max_corr,
                        min_new=a.min_new, max_decoy=a.max_decoy, refrac=(a.refrac_lo_ms, a.refrac_ms),
                        ratio=a.refrac_ratio, min_exp=a.refrac_min_exp, blind_corr=a.blind_corr)
    clear_stage(base, a.elec, out)
    pc, ppth = (nio.session_path(base, x, a.elec, variant=m, tag=tag) for x in ("clc", "clp"))
    old = np.asarray(nio.read_clu_file(pc)[1], np.int64) if os.path.exists(pc) and os.path.exists(ppth) else None
    if old is not None and len(old) != len(clu):
        old = None
    clc, atoms, clp = add_children(clu, old, c)
    new_clu, new_clc = clu, clc
    if len(t):
        pos = places_among(res, t)
        done, left = write_deltas(base, a.elec, out, t, sig, cfg, index, log)
        write_addrows(addrows_path(base, a.elec, out), len(res), pos)
        new_clu, new_clc = interleave(clu, c, pos), interleave(clc, atoms, pos)
        log(f"[pursue] added rows for {', '.join(done)}")
        if left:
            log(f"[pursue] no added rows for {', '.join(left)} (the .fil or the space's basis cannot give them): Klusters "
                "cannot show those spaces in this stage")
    nio.write_clu_file(nio.session_path(base, "clc", a.elec, variant=m, tag=out), new_clc)
    nio.write_clu_file(nio.session_path(base, "clp", a.elec, variant=m, tag=out), clp)
    wrote = nio.write_clu(base, a.elec, new_clu, variant=m, tag=out)
    rep = write_report(nio.session_path(base, "pursue", a.elec, variant=m, tag=out) + ".tsv", rows, a, spans)
    took = sum(r["added"] > 0 for r in rows)
    log(f"[pursue] {len(t):,} spikes added to {took} of {len(np.unique(clu[real]))} clusters (+{len(t) / max(1, len(clu)):.1%}); "
        f"wrote {os.path.basename(wrote)} (+ .clc/.clp, a child of new spikes per cluster) and {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
