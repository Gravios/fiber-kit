# ════════════════════════════════════════════════════════════════════════════
#  fiber_lib.py  —  validated primitives for CA1 fiber reorganization
#  (neurosuite-3, session 2026-06-03; group 5 = Buzsaki64L shank 5, ch 32-39)
#
#  Every function here was empirically validated on real chunk data this
#  session.  See HANDOFF.md for the validation evidence behind each constant.
# ════════════════════════════════════════════════════════════════════════════
import numpy as np
import os as _os
from collections import namedtuple as _namedtuple
from sklearn.covariance import LedoitWolf
try:
    from . import backend as _bk
except ImportError:
    import backend as _bk

SR = 32552.0
MASK_FULL  = np.arange(11, 26)   # WIDE trough+rebound+shoulders (tracking/morph); default.
                                 #   empirically best for whiteness assignment across energy bands;
                                 #   at low energy fiber discrimination lives in the broad shape, not
                                 #   the (converged) trough core, so DO NOT narrow at low E.
MASK_NARROW = np.arange(13, 24)  # former default (13-23); ~0.01 worse at low/mid energy
MASK_CORE  = np.arange(13, 17)   # tight core; WORST for assignment in every band — seeds only, with care
EXTRACT_OFFSET = 15              # .spkD window = [res-15, res+17]; detection peak at sample 15

# The masks above and realign's lo/hi window are calibrated for the 32-sample/peak-15 window.
# Their spans are physical (fixed in SAMPLES, since the sampling rate is constant), so for any
# other window they should sit at the SAME sample offsets relative to the detection peak.
# build_masks rebuilds them peak-relative for an arbitrary (nsamp, peak); at (32, 15) it returns
# byte-identical masks/offsets to the constants above, so 32-sample sessions are unchanged.

Masks = _namedtuple("Masks", "full narrow core offset realign_lo realign_hi")

_FULL_REL    = (-4, 11)    # MASK_FULL   = arange(peak-4,  peak+11)  -> arange(11, 26) at peak 15
_NARROW_REL  = (-2, 9)     # MASK_NARROW = arange(peak-2,  peak+9)   -> arange(13, 24)
_CORE_REL    = (-2, 2)     # MASK_CORE   = arange(peak-2,  peak+2)   -> arange(13, 17)
_REALIGN_REL = (-9, 11)    # realign search window lo/hi             -> (6, 26)


def build_masks(nsamp, peak=None):
    """Build the feature masks + extraction offset + realign window for a spike window of `nsamp`
    samples whose detection peak sits at index `peak` (the YAML spikeDetection peak / fiber-session
    'peak').  Reproduces the historical 32-sample/peak-15 constants exactly when (nsamp, peak) ==
    (32, 15); otherwise it shifts the same physical spans onto the new peak so non-32 windows get a
    correct mask instead of the mis-placed 32-sample default.

    If `peak` is None it is inferred (15 for nsamp 32, else round(nsamp * 15/32)).  Returns a
    Masks namedtuple: (full, narrow, core, offset, realign_lo, realign_hi).  Every span is clipped
    to the valid [0, nsamp) range, so a window too short to hold the full span degrades gracefully
    rather than indexing out of bounds."""
    if peak is None:
        peak = EXTRACT_OFFSET if int(nsamp) == 32 else int(round(int(nsamp) * EXTRACT_OFFSET / 32.0))
    peak = int(peak); nsamp = int(nsamp)
    if not (0 <= peak < nsamp):
        raise ValueError(f"build_masks: peak {peak} outside the window [0, {nsamp})")

    def span(lohi):
        lo, hi = lohi
        return np.arange(max(0, peak + lo), min(nsamp, peak + hi))

    return Masks(span(_FULL_REL), span(_NARROW_REL), span(_CORE_REL), peak,
                 max(0, peak + _REALIGN_REL[0]), min(nsamp, peak + _REALIGN_REL[1]))

# ── confirmed transform: spkD = Δt(ALLPAIRS(fil)), verified cos 0.997 ───────
def fil_to_spkD_space(fil_trace):
    """fil_trace (T, nCh) raw voltage -> detection/spkD space (T, nCh).
    T1 = n*x - sum_ch(x)  (ALLPAIRS common-mode rejection, n=nCh)
    then temporal first-difference along time."""
    n = fil_trace.shape[1]
    T1 = n * fil_trace - fil_trace.sum(1, keepdims=True)
    T2 = np.empty_like(T1); T2[1:] = T1[1:] - T1[:-1]; T2[0] = 0
    return T2


def allpairs_spkD(raw_ext):
    """fil_to_spkD_space for a batch of windows that carry ONE extra leading sample: (n, L+1, C) raw
    -> (n, L, C) float32, all-pairs + temporal difference, unrounded.  The chunk whitener's historical
    noise space, kept bit for bit as the default of chunk_whitener / chunk_whitener_mm.  On .fil
    samples (integers) it equals fiber_stderiv.space_transform('stderiv') unless the extractor's int16
    clamp bites."""
    x = np.asarray(raw_ext, dtype=np.float32)
    T1 = x.shape[2] * x - x.sum(2, keepdims=True)
    return T1[:, 1:] - T1[:, :-1]

# ── per-chunk whitener from occupancy-masked .fil baseline ───────────────────
# The noise model must be in the SAME waveform space as the spikes it whitens.  A model in another
# space is not white for them: all-pairs noise has no per-sample common mode, so whitening a
# stderiv_C5 .spk with it blows up exactly the common-mode-like directions C5 keeps (on a real C5
# session 80% of the whitened noise and ~93% of each spike's whitened energy sat in 15 such
# directions).  Hence the `transform` argument below: the space of the .spk being whitened.
def _fit_whitener(base, mask):
    """Fit the masked-space mean + ZCA whitener from collected baseline snippets."""
    if len(base) == 0:
        raise RuntimeError("chunk_whitener: no off-spike baseline snippets found "
                           "(span too short, or spikes cover it). Lower n_base/guard or widen the span.")
    bm = np.asarray(base)[:, mask, :].reshape(len(base), -1).astype(np.float64)
    nmean = bm.mean(0)
    C = LedoitWolf().fit(bm - nmean).covariance_
    ev, Vv = np.linalg.eigh(C); ev = np.maximum(ev, 1e-9)
    W = Vv @ np.diag(1.0 / np.sqrt(ev)) @ Vv.T
    return W, nmean, len(base)


def _baseline_win(mask, win=None):
    """Length of the baseline snippets: the spike window (`win`, i.e. nSamples) when known, else just
    long enough for the mask.  A fixed 32 broke every session whose mask reaches past sample 31
    (nSamples 64 / peak 33: MASK_FULL = 29..43 -> IndexError in _fit_whitener)."""
    m = np.asarray(mask)
    need = int(m.size if m.dtype == bool else (int(m.max()) + 1 if m.size else 0))
    return max(int(win) if win else 32, need)


def _collect_baseline(read_window, T, spike_rel, n_base, guard, seed, win=32, transform=allpairs_spkD):
    """Draw up to n_base off-spike `win`-sample snippets WITHOUT materializing the whole span and
    return them in the waveform space `transform` builds ((n, win+1, C) raw -> (n, win, C); None =
    raw).  `read_window(r0, r1)` returns the raw (rows, nCh) window; each snippet is read with ONE
    extra leading row so the temporal difference at t = 0 uses the true previous sample (a snippet at
    the very start of the span repeats its first row: a zero first difference, as before).
    Forbidden zones are tested by searchsorted on the sorted spike times (no T-length mask)."""
    sp = np.sort(np.asarray(spike_rel, dtype=np.int64))
    rng = np.random.default_rng(seed)
    raws = []; tries = 0; maxtries = 50 * n_base
    hi_start = max(1, T - win)
    while len(raws) < n_base and tries < maxtries:
        tries += 1
        start = int(rng.integers(0, hi_start))
        # reject if any spike falls in [start-guard, start+win+guard)
        i = np.searchsorted(sp, start - guard, "left")
        j = np.searchsorted(sp, start + win + guard, "right")
        if j > i:
            continue
        seg = np.asarray(read_window(max(0, start - 1), start + win), dtype=np.float32)
        if seg.shape[0] < win:
            continue
        if seg.shape[0] == win:                  # no row before the span: repeat the first
            seg = np.concatenate([seg[:1], seg])
        raws.append(seg[-(win + 1):])
    if not raws:
        return []
    R = np.stack(raws)
    return R[:, 1:] if transform is None else np.asarray(transform(R), dtype=np.float32)


def chunk_whitener(fil_trace, spike_samples_rel, mask=MASK_FULL, n_base=6000, guard=24, seed=0, win=None,
                   transform=allpairs_spkD):
    """Noise whitener + mean in the masked waveform space `transform` builds from the .fil
    ((n, L+1, C) raw -> (n, L, C), e.g. fiber_stderiv.space_transform(token, sdiffPairs); None =
    raw), from off-spike baseline.  The default is the historical all-pairs spkD space -- right only
    for an all-pairs stderiv .spk.  fil_trace: (T,nCh) raw voltage (already restricted to the
    group's channels); spike_samples_rel: spike times relative to trace start.  Memory-frugal: only
    the sampled snippets are transformed, never the whole trace."""
    fil_trace = np.asarray(fil_trace)
    T = fil_trace.shape[0]

    def read_window(r0, r1):
        return fil_trace[r0:r1]

    base = _collect_baseline(read_window, T, spike_samples_rel, n_base, guard, seed,
                             win=_baseline_win(mask, win), transform=transform)
    return _fit_whitener(base, mask)


def chunk_whitener_mm(filmm, gch, s0, s1, spike_abs, mask=MASK_FULL, n_base=6000, guard=24, seed=0, win=None,
                      transform=allpairs_spkD):
    """Memmap whitener: identical statistics to chunk_whitener but reads ONLY the
    sampled baseline windows from `filmm` (shape (Ttot, nTotalCh)), so peak memory
    is O(n_base * 32 * nGroupCh) regardless of span length.  Contiguous channel
    groups are sliced as a view; non-contiguous fall back to per-window fancy index.
    `transform`: the waveform space, as in chunk_whitener."""
    s0 = max(0, int(s0)); s1 = min(filmm.shape[0], int(s1)); T = s1 - s0
    gch = np.asarray(gch, dtype=np.int64)
    contiguous = gch.size > 0 and bool((np.diff(gch) == 1).all())
    lo, hi = int(gch[0]), int(gch[-1]) + 1
    spike_rel = np.asarray(spike_abs, dtype=np.int64) - s0

    def read_window(r0, r1):
        if contiguous:
            return filmm[s0 + r0: s0 + r1, lo:hi]
        return filmm[s0 + r0: s0 + r1, :][:, gch]

    base = _collect_baseline(read_window, T, spike_rel, n_base, guard, seed,
                             win=_baseline_win(mask, win), transform=transform)
    return _fit_whitener(base, mask)

# ── per-chunk whitener from the snippets' own pre-peak samples (no .fil) ─────
def spk_chunk_whitener(waves, res, mask, peak, pre_guard=10, iso_guard=None, max_seg=20000, seed=0):
    """Noise whitener + mean in the masked space of the SNIPPETS THEMSELVES, from their pre-peak
    samples [0, peak - pre_guard).  For when the .fil is not at hand, and for any waveform variant
    the .fil transform does not reproduce (fil_to_spkD_space is the all-pairs stderiv, so it is the
    wrong noise model for standard / stderiv_C<n> / per-spike filtered variants).

    The pre-peak segment (16 samples at nsamp 52 / peak 26) is shorter than the mask (15 samples
    wide, so up to lag 14), so the covariance is estimated as STATIONARY: one (nch x nch)
    cross-covariance per lag l = 0..len(mask)-1, averaged over every in-segment sample pair at that
    lag, assembled block-Toeplitz in the feature layout (sample-major: t*nch + c).  Snippets whose
    previous detection sits within `iso_guard` samples (default: the window length) are skipped, so
    a preceding spike's tail does not enter the noise estimate.  Returns (W, nmean, nseg) like
    chunk_whitener."""
    waves = np.asarray(waves); res = np.asarray(res, np.int64)
    n, T, C = waves.shape
    m = np.asarray(mask); L = int(m.size); P = int(peak) - int(pre_guard)
    if L < 1 or P < 2:
        raise ValueError(f"spk_chunk_whitener: pre-peak segment of {P} samples is too short")
    iso_guard = T if iso_guard is None else int(iso_guard)
    o = np.argsort(res, kind="stable"); gap = np.empty(n, np.int64)
    gap[o[0]] = np.iinfo(np.int64).max; gap[o[1:]] = np.diff(res[o])
    cand = np.flatnonzero(gap > iso_guard)
    if cand.size < 50:
        cand = np.arange(n)                                    # sparse chunk: keep every snippet
    if cand.size > max_seg:
        cand = np.sort(np.random.default_rng(seed).choice(cand, max_seg, replace=False))
    seg = waves[cand, :P, :].astype(np.float64)
    mu = seg.mean((0, 1))                                      # per-channel noise mean
    seg = seg - mu
    nl = min(L, P)
    lagc = np.zeros((L, C, C))
    for l in range(nl):                                        # E[x(t) x(t+l)^T], stationary
        a = seg[:, :P - l, :].reshape(-1, C); b = seg[:, l:, :].reshape(-1, C)
        lagc[l] = a.T @ b / a.shape[0]
    # lags the segment cannot reach (mask wider than the pre-peak span) are left at zero
    Cf = np.empty((L * C, L * C))
    for i in range(L):
        for j in range(L):
            d = j - i
            Cf[i * C:(i + 1) * C, j * C:(j + 1) * C] = lagc[d] if d >= 0 else lagc[-d].T
    Cf = 0.5 * (Cf + Cf.T)
    ev, Vv = np.linalg.eigh(Cf)
    ev = np.maximum(ev, 1e-6 * max(float(ev.max()), 1e-12))   # block-Toeplitz is PSD only up to estimation noise
    W = Vv @ np.diag(1.0 / np.sqrt(ev)) @ Vv.T
    nmean = np.tile(mu, L)
    return W, nmean, int(cand.size)


# ── whitener from the extractor's noise statistics (.nst) ────────────────────
def nst_whitener(stats, mask):
    """Noise whitener + mean in the masked space from a .nst (neuro_io.read_nst): the noise
    statistics ndm_extractspikes measured in the .spk's own transform, on random spike-free
    windows with outliers rejected.  The feature vector is waves[:, mask, :] flattened sample-
    major (t*nch + c), the .nst layout too, so the whitener is the mask's sub-block.  One
    whitener for the session (the .fil source is per chunk).  Returns (W, nmean, n_kept)."""
    m = np.asarray(mask)
    if m.dtype == bool:
        m = np.flatnonzero(m)
    C = int(stats["nchan"])
    if m.size == 0 or int(m.max()) >= int(stats["nsamp"]):
        raise ValueError(f"nst_whitener: mask {m.min() if m.size else '-'}..{m.max() if m.size else '-'} "
                         f"outside the .nst window of {stats['nsamp']} samples")
    idx = (m[:, None] * C + np.arange(C)[None, :]).ravel()
    Cf = np.asarray(stats["cov"], np.float64)[np.ix_(idx, idx)]
    Cf = 0.5 * (Cf + Cf.T)
    ev, Vv = np.linalg.eigh(Cf)
    ev = np.maximum(ev, 1e-6 * max(float(ev.max()), 1e-12))
    W = Vv @ np.diag(1.0 / np.sqrt(ev)) @ Vv.T
    nmean = np.asarray(stats["mean"], np.float64)[m, :].ravel()
    return W, nmean, int(stats.get("n_kept", 0))


# ── per-spike trough realignment (mandatory: ~3.5-sample jitter) ────────────
# ── feature-alignment mode switch (A/B lever for the centroid hypothesis) ────
# "xcorr"    : centroid-seed + iterated xcorr refine (converges to the trough/template alignment).
# "centroid" : PURE centroid, no refine -> keeps trough-position-vs-asymmetry structure in the
#              feature space.  realign() and every splitter that calls align_xcorr respect this; the
#              committing aligners (klusters_offsets/template_offsets) do NOT use align_xcorr and are
#              unaffected (they must keep the trough on Klusters' canonical sample).
# Initial value is read from the FIBER_ALIGN env var so it reaches forked/spawned pool workers; the
# fiber-session / fiber-refine --feature-align flag sets both the env var and set_feature_align().
_FEATURE_ALIGN = _os.environ.get("FIBER_ALIGN", "xcorr")
if _FEATURE_ALIGN not in ("xcorr", "centroid", "off"):     # ignore a malformed env value
    _FEATURE_ALIGN = "xcorr"


def set_feature_align(mode):
    """Select the feature-building alignment: 'xcorr' (default), 'centroid' (pure, no refine), or
    'off' (skip the sub-sample align entirely -- features built from the windows as extracted)."""
    global _FEATURE_ALIGN
    if mode not in ("xcorr", "centroid", "off"):
        raise ValueError("feature align mode must be 'xcorr', 'centroid', or 'off'")
    _FEATURE_ALIGN = mode


def get_feature_align():
    return _FEATURE_ALIGN


# Per-spike SUB-SAMPLE refine for realign().  align_xcorr already estimates a 3-pt parabolic
# sub-sample lag on top of its integer xcorr peak; realign() historically discarded it
# (subsample=False), snapping every spike to the integer sample grid.  That quantization is a
# per-spike ~+-0.5-sample jitter that inflates within-unit residual variance.  Because
# mutual_center applies a single COMMON roll to the whole population, the per-spike sub-sample
# refine survives it -- so enabling it tightens the features at native sample count, no upsampling.
# Default ON (validated: pooled cosine AUC 0.971 -> 0.985 on real g5, best-or-tied in 4/5 windows).
# Turn OFF for the legacy integer-grid behavior with FIBER_SUBSAMPLE=0 (reaches forked/spawned pool
# workers), set_realign_subsample(False), or realign(..., subsample=False).
_REALIGN_SUBSAMPLE = _os.environ.get("FIBER_SUBSAMPLE", "1").strip().lower() in ("1", "true", "yes", "on")


def set_realign_subsample(on):
    """Enable/disable realign()'s per-spike sub-sample (parabolic) refine.  See _REALIGN_SUBSAMPLE."""
    global _REALIGN_SUBSAMPLE
    _REALIGN_SUBSAMPLE = bool(on)


def content_rng(idx, salt=0):
    """A Generator seeded by the CONTENT of a spike set (its sorted indices), not by a shared stream.

    Every stage that subsamples a cluster for its template used one np.random.default_rng(seed) for the
    whole run, so which spikes a cluster got depended on how many draws came before it -- on every other
    cluster of the partition.  Two identical clusters in two sorts then got different templates, and a
    borderline merge flipped with changes elsewhere (g6 0316 chunks 2-3: units 34+32+33 fused by
    fiber-xcorr-merge in one run and kept apart in another from spike-identical inputs, 0.036 of the
    tune objective).  Seeded from the spike set itself, a cluster's sample is a function of the cluster
    alone, whatever else the sort holds."""
    a = np.ascontiguousarray(np.sort(np.asarray(idx, np.int64)))
    import hashlib
    h = hashlib.blake2b(a.tobytes(), digest_size=8, person=b"fk-sample")
    return np.random.default_rng(int.from_bytes(h.digest(), "little") ^ (int(salt) & 0xFFFFFFFF))


def subsample(idx, cap, rng=None, keyed=True, salt=0):
    """`cap` spikes of `idx` without replacement, sorted; all of them when idx.size <= cap.  keyed (the
    default): drawn with content_rng(idx) -- the same set for the same cluster in any run; else with
    `rng` (the stage's shared stream, the pre-0.67.4 behavior)."""
    idx = np.sort(np.asarray(idx))
    if cap is None or idx.size <= cap:
        return idx
    g = content_rng(idx, salt) if keyed or rng is None else rng
    return np.sort(g.choice(idx, int(cap), replace=False))


def realign_subsample():
    return _REALIGN_SUBSAMPLE


# ALIGNMENT CHANNELS: the number of leading channels the aligner's cross-correlation and centroid
# seed sum over; the shift found is applied to EVERY channel.  0 (default) = all channels.  Set by
# fiber-session's hybrid feature space, which carries the paired raw (.spk.standard) windows as
# trailing channels of the stderiv array so that one realign shifts both blocks identically; the
# raw block must not vote in the alignment (the stderiv alignment is the one the pipeline is tuned
# on).  FIBER_ALIGN_CHANNELS reaches forked/spawned pool workers.
def _env_align_channels():
    try:
        return max(0, int(_os.environ.get("FIBER_ALIGN_CHANNELS", "0") or 0))
    except ValueError:
        return 0


_ALIGN_CHANNELS = _env_align_channels()


def set_align_channels(n):
    """Restrict the aligner's channel sum to the first `n` channels (0 = all).  See _ALIGN_CHANNELS."""
    global _ALIGN_CHANNELS
    _ALIGN_CHANNELS = max(0, int(n or 0))


def _align_view(W):
    """The channels the aligner measures on: all of W, or its first _ALIGN_CHANNELS."""
    n = _ALIGN_CHANNELS
    return W if (n <= 0 or n >= W.shape[2]) else W[:, :, :n]


def realign(waveforms, lo=6, hi=26, maxlag=4, iters=6, ref="median", subsample=None):
    """Realign each (nSamp,nCh) spike to a robust cluster reference.

    Thin wrapper over align_xcorr (the shared aligner core): FULL multichannel channel-summed
    cross-correlation against the cluster MEDIAN.  Inherits align_xcorr's default init='centroid', so
    each spike is first seeded by its reference-free circular centroid and then refined by the xcorr --
    fast (the seed needs only one or two refine passes) and robust to large initial jitter.  This
    replaces the former dominant-channel single-pass trough lock.

    Honors set_feature_align('centroid') -> pure centroid, no refine.  set_feature_align('off') ->
    NO alignment: the windows are returned exactly as extracted (the sub-sample align is the #1 feature
    lever, so 'off' is a deliberate A/B / diagnostic, not a normal operating point).  Because the centroid
    seed is
    sub-sample, the returned waveforms are sub-sample (Fourier) aligned rather than exact integer rolls
    -- which is what the feature/template builders that call realign want anyway.  For an exact integer
    roll use align_xcorr(..., init='cold', subsample=False).  `lo`/`hi` are retained for signature
    compatibility and unused; `maxlag` bounds the refine search.

    subsample selects whether the xcorr refine keeps its 3-pt parabolic sub-sample lag (True) or
    snaps to the integer grid (False).  None (the default) follows the FIBER_SUBSAMPLE module lever
    (set_realign_subsample); that lever now defaults to True (sub-sample on) -- set FIBER_SUBSAMPLE=0
    or realign(subsample=False) for the legacy integer-grid behavior.  On real g5 across the session,
    sub-sample alignment lifts the split-half
    same/different cosine AUC ~0.97 -> ~0.985 (pooled) at native sample count -- matching or beating
    2x Fourier upsampling without doubling the feature length."""
    sub = _REALIGN_SUBSAMPLE if subsample is None else bool(subsample)
    if _FEATURE_ALIGN == "off":                          # off: skip the sub-sample align; windows as extracted
        return np.asarray(waveforms, float)
    return align_xcorr(waveforms, ref=ref, iters=iters, maxlag=maxlag, subsample=sub)


def template_offsets(spk, labels, max_shift=5, iters=2, min_n=20,
                     subsample=True, noise_label=0):
    """Compute per-spike sub-sample offsets aligning each spike to its unit's
    multichannel template.

    spk     : (N, T, C) float/int waveforms (sample-major, peak near T//2)
    labels  : (N,) per-spike unit id (noise_label is left at offset 0)
    returns : off (N,) float32 sub-sample offset, ioff (N,) int32 rounded offset.
    res_corrected = res + ioff.
    """
    spk = np.asarray(spk, np.float32)
    N, T, C = spk.shape
    ms = int(max_shift)
    off = np.zeros(N, np.float32)
    Tcore = T - 2 * ms
    lags = np.arange(-ms, ms + 1)

    by = {}
    for i, l in enumerate(labels):
        by.setdefault(int(l), []).append(i)

    for u, rows in by.items():
        if u == noise_label or len(rows) < min_n:
            continue
        idx = np.asarray(rows)
        W = spk[idx]                                     # (n,T,C)
        cur = np.zeros(len(idx), int)                    # current integer lag
        corr = None
        for _ in range(max(1, iters)):
            # template from currently-aligned spikes (robust median), core region.
            # Vectorized gather of each spike's lag-shifted core (was a per-spike
            # Python loop); identical result, O(n) interpreter calls removed.
            gidx = np.arange(Tcore)[None, :] + (ms + cur)[:, None]   # (n, Tcore)
            al = np.take_along_axis(W, gidx[:, :, None], axis=1).astype(np.float32)
            templ = np.median(al, axis=0)                # (Tcore,C)
            tc = templ - templ.mean(axis=0, keepdims=True)
            # correlation at every lag (n, nLags)
            corr = np.empty((len(idx), len(lags)), np.float32)
            for k, L in enumerate(lags):
                seg = W[:, ms + L:T - ms + L, :]
                seg = seg - seg.mean(axis=1, keepdims=True)
                corr[:, k] = np.einsum('ntc,tc->n', seg, tc)
            cur = lags[np.argmax(corr, axis=1)]
        # sub-sample refinement: parabola through (k-1,k,k+1) of the correlation
        kbest = np.argmax(corr, axis=1)
        frac = np.zeros(len(idx), np.float32)
        if subsample:
            ok = (kbest > 0) & (kbest < len(lags) - 1)
            a = corr[np.arange(len(idx)), np.clip(kbest - 1, 0, len(lags) - 1)]
            b = corr[np.arange(len(idx)), kbest]
            c = corr[np.arange(len(idx)), np.clip(kbest + 1, 0, len(lags) - 1)]
            den = (a - 2 * b + c)
            good = ok & (np.abs(den) > 1e-6)
            frac[good] = 0.5 * (a[good] - c[good]) / den[good]
            frac = np.clip(frac, -0.5, 0.5)
        off[idx] = lags[kbest] + frac
    ioff = np.rint(off).astype(np.int32)
    return off, ioff


def legendre_coeffs(waves, deg=4, lo=None, hi=None):
    """Per-channel Legendre polynomial coefficients of a spike window -- the noise-robust SHAPE
    representation.

    `waves` is (n, T, C), already realigned; the fit runs over samples [lo, hi) mapped onto [-1, 1]
    and returns (n, deg+1, C).  Fitting a smooth low-order polynomial per channel averages the
    per-sample noise into a few stable coefficients, which is why it beats raw per-sample shape
    comparisons on the stderiv axis, where the ~0.6 self-correlation drowns a per-sample signal
    (the finding that motivated the contamination strip).  deg=4 is the validated operating point:
    3 under-fits, 5 starts tracking noise.

    Shared so the strip and any other consumer fit the SAME basis -- a locally re-expressed
    legvander/pinv is exactly the kind of copy that goes stale.
    """
    W = np.asarray(waves, float)
    lo = 0 if lo is None else int(lo)
    hi = W.shape[1] if hi is None else int(hi)
    W = W[:, lo:hi, :]
    vp = np.linalg.pinv(np.polynomial.legendre.legvander(
        np.linspace(-1.0, 1.0, W.shape[1]), int(deg)))
    return np.matmul(vp, W)          # (deg+1,S) @ (n,S,C) -> (n,deg+1,C); bit-identical to a per-spike loop


def centroid_shift(waves, peak, weight="energy"):
    """Reference-free per-spike alignment shift via the circular centroid of the energy envelope.

    Treat each channel's per-sample energy e[t] (W**2 for weight='energy', |W| for 'abs') as a mass
    distribution on the circle theta_t = 2*pi*t/T.  The first DFT bin Z = sum_t e[t] exp(i theta_t) is
    the complex resultant: its angle is the circular center-of-mass (sub-sample), its magnitude the
    resultant length (concentration).  Summing Z over channels weights each channel by its own
    resultant length, so sharply-peaked channels dominate and energy-spread channels contribute little.
    The shift is the signed circular distance from that centroid to `peak`.  Closed-form, single pass,
    template-free, sub-sample, and -- unlike a template xcorr -- invariant to how large the initial
    jitter is (no reference to blur).  Note it centers the ENERGY CENTROID, which for asymmetric
    waveforms sits a constant offset from the trough; that offset is uniform across a consistent shape
    so it tightens cleanly, but a committing aligner that must hit the trough sample should calibrate it.

    Returns sh (N,) float32 signed shift in samples; applying a circular roll of -sh lands the centroid
    on `peak`.  Backend-aware: runs on GPU when backend.gpu_enabled() (CuPy), numpy otherwise."""
    W = _bk.asarray(np.asarray(waves, float)); T = W.shape[1]
    pos = _centroid_pos(W, weight)                            # backend array, centroid sample in [0,T)
    sh = peak - pos
    return _bk.asnumpy((sh + T / 2.0) % T - T / 2.0).astype(np.float32)   # signed circular distance


def _centroid_pos(W, weight="energy"):
    """Per-spike circular-centroid sample position in [0,T) on the active backend.  `W` is an xp array
    (n,T,C); see centroid_shift for the math.  Shared by centroid_shift and align_xcorr's centroid init
    so the GPU path avoids a host round-trip."""
    xp = _bk.xp(); T = W.shape[1]
    th = 2.0 * np.pi * xp.arange(T) / T
    e = (W * W) if weight == "energy" else xp.abs(W)
    Z = (e * xp.exp(1j * th)[None, :, None]).sum(1).sum(1)     # (n,) channel-summed complex resultant
    return (xp.angle(Z) % (2.0 * np.pi)) * T / (2.0 * np.pi)


def align_xcorr(waves, ref="median", iters=6, maxlag=6, subsample=True, tol=1e-3,
                return_shifts=False, init="centroid", peak=None):
    """Circularly align each (nSamp,nCh) spike to the cluster mean/median waveform
    by FULL channel-summed cross-correlation, ITERATING until the residual
    variance stops dropping -- so the variance that remains is the shape variance.

    This is the single shared alignment core for fiber-kit: realign() wraps it with
    subsample=False, the session/refine splitters call it directly.  Median reference by default:
    robust to the sub-units we are about to split.  The cross-correlation is the RAW channel-summed
    correlation (a matched filter) -- argmax over |lag|<=maxlag, no per-lag normalization -- so there
    is no large-lag bias.  Circular (Fourier) shifts are exact and harmless because the spkD/.fil
    waveforms are high-pass filtered (window edges ~zero).  Runs on GPU when backend.gpu_enabled().

    init='centroid' (DEFAULT) seeds the per-spike shift from the reference-free circular centroid
    (_centroid_pos) before the xcorr refinement.  Because that seed is invariant to the initial jitter
    magnitude, the refinement converges in one or two passes (tol early-stop) even on heavily-jittered
    data where a cold mean/median template would be blurred -- so it is both faster and at least as tight
    as a cold start.  When `peak` is None the seed targets the population's CIRCULAR-MEAN centroid, i.e.
    a pure relative de-jitter that leaves the population's absolute position where a cold start would
    converge (so masked features are unchanged, only the convergence path is shorter).  Pass peak to
    target an absolute sample, or iters=0 for the pure centroid alignment with no xcorr refinement.
    init='cold' starts at zero shift and is BIT-IDENTICAL to the pre-centroid implementation.

    Returns aligned waves (+ per-spike shifts if return_shifts)."""
    xp = _bk.xp()
    W = _bk.asarray(np.asarray(waves, float)); n, T, C = W.shape
    if n < 3:
        out = _bk.asnumpy(W)
        return (out, np.zeros(n)) if return_shifts else out
    FW = xp.fft.fft(W, axis=1); f = xp.fft.fftfreq(T)
    if _FEATURE_ALIGN == "centroid":
        # A/B lever: PURE centroid alignment, no xcorr refinement, to a FIXED reference (peak if
        # given else T//2) so different fragments' direction profiles are positioned comparably --
        # this preserves the trough-position-vs-asymmetry structure the refine would erase.
        pos = _centroid_pos(_align_view(W)); tgt = float(peak) if peak is not None else float(T // 2)
        total = ((pos - tgt + T / 2.0) % T - T / 2.0)
        cur = xp.fft.ifft(FW * xp.exp(2j * np.pi * f[None, :, None] * total[:, None, None]), axis=1).real
        out = _bk.asnumpy(cur)
        return (out, _bk.asnumpy(total)) if return_shifts else out
    lag = ((xp.arange(T) + T // 2) % T) - T // 2          # signed circular lags
    inwin = xp.abs(lag) <= maxlag
    if init == "centroid":
        pos = _centroid_pos(_align_view(W))                            # centroid sample in [0,T)
        if peak is not None:
            target = float(peak)
        else:
            # circular-mean centroid: relative de-jitter that preserves the population's absolute
            # position (the basin a cold start converges to), so masked features are unchanged
            ang = xp.angle((xp.exp(2j * np.pi * pos / T)).mean())
            target = (float(ang) % (2.0 * np.pi)) * T / (2.0 * np.pi)
        # cur = ifft(FW exp(2pi i f total)) == roll(W, -total); to move pos -> target, total = pos - target
        total = ((pos - target + T / 2.0) % T - T / 2.0)              # shortest signed circular shift
        cur = xp.fft.ifft(FW * xp.exp(2j * np.pi * f[None, :, None] * total[:, None, None]), axis=1).real
    else:
        total = xp.zeros(n); cur = W.copy()
    prev = float("inf")
    for it in range(iters):
        curv = _align_view(cur)                                       # the channels that vote
        templ = xp.median(curv, 0) if ref == "median" else curv.mean(0)
        rv = float(((curv - templ) ** 2).mean())
        if it > 0 and prev - rv < tol * prev:
            break
        prev = rv
        Ft = xp.fft.fft(templ, axis=0)
        xc = xp.fft.ifft(xp.fft.fft(curv, axis=1) * xp.conj(Ft)[None], axis=1).real.sum(2)  # (n,T)
        xcm = xp.where(inwin[None, :], xc, -np.inf); k = xcm.argmax(1); d = lag[k].astype(float)
        if subsample:
            r = xp.arange(n); km = (k - 1) % T; kp = (k + 1) % T
            y0 = xc[r, km]; y1 = xc[r, k]; y2 = xc[r, kp]; den = y0 - 2 * y1 + y2
            ok = xp.abs(den) > 1e-9                       # parabolic vertex only where the peak is curved
            dsafe = xp.where(ok, den, 1.0)                # keep the divide finite: where() evaluates both arms,
            d += xp.where(ok, 0.5 * (y0 - y2) / dsafe, 0.0).clip(-0.5, 0.5)   # so /den would warn on flat triples
        total += d
        cur = xp.fft.ifft(FW * xp.exp(2j * np.pi * f[None, :, None] * total[:, None, None]), axis=1).real
    cur = _bk.asnumpy(cur); total = _bk.asnumpy(total)
    return (cur, total) if return_shifts else cur

# ── feature pipeline: realign -> mask -> whiten -> polar (radius, direction) ─
def features(waveforms, W, nmean, mask=MASK_FULL):
    W_al = realign(waveforms)
    xp = _bk.xp()
    Xd = (_bk.asarray(W_al[:, mask, :].reshape(len(W_al), -1)) - _bk.asarray(nmean)) \
        @ _bk.asarray(W)
    X = _bk.asnumpy(Xd); r = _bk.asnumpy(xp.linalg.norm(Xd, axis=1))
    return X, r, X / r[:, None]

# ── chunk whitener, memmap path ──────────────────────────────────────────────
# Moved out of fiber_session: it is an adapter over chunk_whitener_mm just below,
# so its home is here rather than in a CLI stage that four other modules had to
# import to reach it.  `nsamp` sets the baseline snippet length (the spike window), so a mask built
# for a non-32 window (build_masks) indexes inside it.
def fil_chunk_whitener(filmm, gch, s0, s1, spike_abs, nsamp, mask, *, transform):
    """The stages' chunk whitener (memmap path: reads only sampled baseline windows, never the whole
    span).  `transform` is REQUIRED: the waveform space of the spikes it will whiten,
    fiber_stderiv.space_transform(neuro_io.spk_variant(spk_path, base, group), sdiffPairs) -- None
    for a raw .spk.standard.  There is no default because the one there was (all-pairs stderiv)
    silently whitened stderiv_C5 and standard sessions in the wrong space."""
    return chunk_whitener_mm(filmm, gch, s0, s1, spike_abs, mask=mask, win=nsamp, transform=transform)


# ── windowed shift cosine between templates (non-circular) ───────────────────
# Klusters' correlation window: a Hamming weight over peak +- half_width, 0 outside.  A template is
# compared with another SHIFTED by up to +-shift samples by taking the other's window at peak + s
# out of its own samples -- never np.roll: a circular roll carries the window's far end round to
# its start, so a large shift compares a template with samples it does not have.  The shift is
# clipped so the shifted window stays inside the record (the half-width first: the window is never
# cut).  Each channel's mean over the whole record is removed first (DC, as fiber-recluster's
# xcorr was calibrated with: its thresholds 0.98 / 0.95 stand), the segment weighted and scaled to
# unit length, so the score is the cosine of the windowed shapes.  With a shift whose window never
# reaches the record's ends this is exactly the former np.roll score.
def hamming_weights(half_width):
    """0.54 + 0.46 cos(pi d / hw) for d = -hw..hw (Klusters' realign kernel 'hamming')."""
    hw = max(1, int(half_width))
    d = np.arange(-hw, hw + 1, dtype=np.float64)
    return 0.54 + 0.46 * np.cos(np.pi * d / hw)


def wcos_shifts(nsamp, peak, half_width, shift):
    """(half_width, shift) that fit a record of nsamp samples around `peak`: the half-width is cut
    to the record first, then the shift to what is left.  Raises when not even a 3-sample window fits."""
    room = min(int(peak), int(nsamp) - 1 - int(peak))
    if room < 1:
        raise ValueError(f"wcos: peak {peak} at the edge of a {nsamp}-sample record")
    hw = max(1, min(int(half_width), room))
    return hw, max(0, min(int(shift), room - hw))


def wcos_bank(T, peak, half_width, shift):
    """(K, 2*shift+1, (2*hw+1)*nch) unit vectors: each template's (DC of the record removed) Hamming-windowed segment
    centered at peak + s, s = -shift..shift (index shift + s).  T: (K, nsamp, nch) or (nsamp, nch).
    Uses wcos_shifts' clipped half-width and shift."""
    T = np.asarray(T, np.float64)
    if T.ndim == 2:
        T = T[None]
    K, ns, nc = T.shape
    hw, sh = wcos_shifts(ns, peak, half_width, shift)
    w = hamming_weights(hw)
    rows = int(peak) + np.arange(-sh, sh + 1)[:, None] + np.arange(-hw, hw + 1)[None, :]   # (2sh+1, L)
    X = (T - T.mean(axis=1, keepdims=True))[:, rows, :]           # (K, 2sh+1, L, nc), DC of the record
    X = (X * w[None, None, :, None]).reshape(K, 2 * sh + 1, -1)
    return X / np.maximum(np.linalg.norm(X, axis=2, keepdims=True), 1e-12)


def wcos_cross(Tq, T, peak, half_width, shift):
    """(m, K): the best over s of the cosine of a query's window at the peak and T_k's at peak + s, or
    of T_k's at the peak and the query's at peak + s (so wcos_cross(T, T) is symmetric)."""
    A = wcos_bank(Tq, peak, half_width, shift)                   # (m, S, d)
    B = wcos_bank(T, peak, half_width, shift)                    # (K, S, d)
    s0 = A.shape[1] // 2
    m, S = A.shape[0], A.shape[1]
    K = B.shape[0]
    one = (A[:, s0, :] @ B.reshape(K * S, -1).T).reshape(m, K, S).max(2)     # one BLAS product each way
    two = (A.reshape(m * S, -1) @ B[:, s0, :].T).reshape(m, S, K).max(1)
    return np.maximum(one, two)


def wcos_matrix(T, peak, half_width, shift):
    """Symmetric (K, K) windowed shift cosine of the templates T with each other."""
    C = wcos_cross(T, T, peak, half_width, shift)
    return np.maximum(C, C.T)


def size_of(T):
    """(size, size) of a median waveform (samples, channels): its largest peak-to-peak on a channel, as the span of a group
    of one.  Not its norm: the slow baseline of a raw window is in that, and makes a small spike's ratio to a large one of
    2.35 one of 1.8 (g6 0312)."""
    return (float(np.ptp(T, axis=0).max()),) * 2


def size_span(*spans):
    """(smallest, largest) size over several (smallest, largest): what a merged group would hold."""
    return min(s[0] for s in spans), max(s[1] for s in spans)


def span_ok(limit, *spans):
    """May groups of these (smallest, largest) sizes (size_of) be one cell: does the whole range stay within the factor
    `limit` (0 = any)?  A cosine is blind to size, and a limit on the two medians compared lets a group climb from
    small to large in steps that each pass; this one holds for the group."""
    lo, hi = size_span(*spans)
    return not limit > 0 or hi <= limit * max(lo, 1e-9)


def wcos_row(t, T, peak, half_width, shift):
    """(K,): the windowed shift cosine of template t with each of T (wcos_matrix's row)."""
    return wcos_cross(np.asarray(t)[None], T, peak, half_width, shift)[0]

def roll_stack(T, ml, axis=0):
    """np.roll(T, L, axis) for L = -ml..ml, stacked on a new first axis: (2*ml+1,) + T.shape.  One
    gather instead of a Python loop of rolls; element for element what the loop gives (circular, as
    np.roll -- the callers that keep a circular shift keep their scores)."""
    T = np.asarray(T)
    n = T.shape[axis]
    L = np.arange(-int(ml), int(ml) + 1)
    idx = (np.arange(n)[None, :] - L[:, None]) % n               # roll by L: out[i] = T[i - L]
    out = np.take(T, idx, axis=axis)                              # axis replaced by (2ml+1, n)
    return np.moveaxis(out, axis, 0)


# ── per-cluster waveform measures shared by fiber-recluster, fiber-consensus and fiber-cluster ─────────
def median_template(W, rows, cap, rng):
    """The median waveform of `rows` of W (n, nsamp, nchan), on <= cap of them drawn by `rng`."""
    if len(rows) > cap:
        rows = np.sort(rng.choice(rows, cap, replace=False))
    return np.median(np.asarray(W[rows], np.float64), 0)


def channel_residual_variance(W, rows, rng, cap=1000):
    """Per channel, the residual variance of the spikes around their median waveform over the window
    without its edges, over the channel's noise -- the mean square of the edge samples (the first and
    last tenth), as Klusters' waveform quality dot (fiber_corecut.residual_variance) takes it, but
    per channel and as a ratio: 1 = the background only.  On <= cap spikes; NaN under 5 samples."""
    if len(rows) > cap:
        rows = np.sort(rng.choice(rows, cap, replace=False))
    X = np.asarray(W[rows], np.float64)
    ns = X.shape[1]
    e = max(2, ns // 10)
    if ns - 2 * e < 1 or len(X) < 2:
        return np.full(X.shape[2], np.nan)
    ed = np.r_[0:e, ns - e:ns]
    noise = (X[:, ed, :] ** 2).mean((0, 1))
    v = ((X - np.median(X, 0)) ** 2)[:, e:ns - e, :].mean((0, 1))
    return np.where(noise > 0, v / np.where(noise > 0, noise, 1.0), np.nan)


def channel_noise(W, rows, rng, cap=5000):
    """Per-channel noise variance: the mean square of the window's edge samples (first and last tenth)
    of up to `cap` of `rows` -- the noise the residual-variance measure takes."""
    if len(rows) > cap:
        rows = np.sort(rng.choice(rows, cap, replace=False))
    X = np.asarray(W[rows], np.float64)
    e = max(2, X.shape[1] // 10)
    return (X[:, np.r_[0:e, X.shape[1] - e:X.shape[1]], :] ** 2).mean((0, 1))


def looks_like_time_column(values, monotone=0.9):
    """True when a .fet's LAST column is the spike time rather than a feature.

    Not every .fet in a session carries one.  fiber-session, fiber-realign and fiber-manifold
    write the time last because Klusters' data.cpp requires the timestamp there (and because
    KlustaKwik's `useFeatures` default masks that one column off) -- but fiber-decollide's .fet
    is `cluster_features` alone, with no time column, so dropping its last column would throw
    away a real PCA component.  The time column is the one that RISES over the spikes in detection
    order; a PCA component does not.

    `monotone` is a FRACTION of non-decreasing steps, not all of them, because a committed realign
    reorders spikes: `res_corr = res + ioff` with integer shifts of up to 10 samples a pass can
    make two neighbors cross.  Measured on a 30-min g6 subsession after the plan's realigns --
    5 backward steps in 113,515 gaps (0.004 %), the worst -14 samples, and 121 exact duplicates.
    Requiring every step to be non-decreasing (0.67.27) therefore read a real time column as a
    feature on exactly the files the flag exists for.  A PCA component sits near 0.5 on this
    measure, so anything from ~0.9 up separates the two cleanly.
    """
    V = np.asarray(values)
    if V.ndim != 2 or V.shape[1] < 2 or V.shape[0] < 3:
        return False
    c = np.asarray(V[:, -1], float)
    return bool(float((np.diff(c) >= 0).mean()) >= float(monotone) and c[-1] > c[0])
