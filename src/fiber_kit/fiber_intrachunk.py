#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  fiber_intrachunk.py — collapse over-split fragments WITHIN a chunk into units.
#
#  The over-split sort (deliberately many small clusters) fragments one neuron two
#  ways inside a single 12-min chunk:
#    * energy ladder    — one unit split across amplitude levels (the spatial fiber:
#                         different A, depth spread ~30um, scattered x0/z0).
#    * time-shifted dup — one unit split into copies offset by a few samples
#                         (zero-lag cosine can read negative; see mutual_center).
#  Both must collapse to one unit; genuinely different units at the same depth must
#  stay apart.  This is the INTRA-chunk stage; cross-chunk tracking is fiber_link.
#
#  Matching space is STDERIV — the space the sort ran in (raw .spk is only for the
#  monopole position inverse in fiber-cpos, not for shape).  Three signals, all from
#  fiber_geometry, after mutual-centering the templates:
#    1. template cosine        >= cos_thr (0.85)  — shape; energy-invariant once centered.
#    2. inter-channel offsets  RMS <= off_thr (1.0) — the drift-robust differentiator:
#                              separates same depth-but-different units where cosine
#                              alone overlaps (same-unit ~0.4 vs different ~1.15).
#    3. depth |dy0|            <= depth_gate (35um) — the reliable position axis intra
#                              chunk (x0/z0 scatter with energy, so they are NOT gated
#                              here; the full x0,y0,z0,A fingerprint is fiber_link's job).
#  Grouping is COMPLETE-LINKAGE (a fragment joins a unit only if it agrees with EVERY
#  member, not just one) — the anti-chaining guard that stops an energy ladder from
#  walking into a neighbor.
#
#  Validated on real g5 (sirotaA-jg-000005-20120312, 350 min, 30 chunks): 4781
#  fragments -> 1706 per-chunk units; curated over-splits 343-347 and 553/557 each
#  collapse to one (488, the bent energy-extreme, links at cosine 0.94-0.98 once
#  centered — it was a time-shift, not a shape difference); largest units <=44 frags,
#  depth span <=34um, A span <=3x, max internal offset <=0.84 (coherent, not over-
#  merged).  Same neuron in different chunks keeps DIFFERENT ids here by design.
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import os
import numpy as np

_LP = "\u25b8 fiber-intrachunk"
def _log(m=""): print(f"{_LP} \u00b7 {m}" if m else _LP)
def _det(k, v, w=10): print(f"{' ' * (len(_LP) + 3)}{k:<{w}} {v}")

try:
    from . import fiber_geometry as fg, fiber_lib as fl, neuro_io as nio, session_yaml as sy
    from . import fiber_consolidate as fcons
    from . import config as cfgmod
    from .config import IntrachunkConfig, load_global_config as _load_gcfg
    from . import npz_safe
except ImportError:
    import fiber_geometry as fg, fiber_lib as fl, neuro_io as nio, session_yaml as sy
    import fiber_consolidate as fcons
    import config as cfgmod
    from config import IntrachunkConfig, load_global_config as _load_gcfg
    import npz_safe

try:
    from .fiber_cfiber import channel_angles as _cf_angles, complex_loop as _cf_loop, shape_descriptor as _cf_shape
except ImportError:
    from fiber_cfiber import channel_angles as _cf_angles, complex_loop as _cf_loop, shape_descriptor as _cf_shape

# cfiber shape gate: affine-invariant (rotation+scale+translation invariant) Fourier
# descriptors of the per-cluster template's complex channel-loop.  Used by gate='cfiber'
# as the SHAPE term in place of mutual-centred template cosine — invariant by construction
# rather than only after centering, so it merges cross-energy-band fragments (the bent
# energy-extreme case) without loosening anything.  Offset + depth gates still apply.
_CFIBER_MODES = (2, 3, 4, -1, -2, -3)
_CFIBER_PRE, _CFIBER_POST = 10, 12


def _cfiber_win(nsamp, peak):
    p = int(peak) if peak is not None else nsamp // 2
    return slice(max(0, p - _CFIBER_PRE), min(nsamp, p + _CFIBER_POST))


def _cfiber_shapes(templates, win):
    """templates (M,nsamp,nchan) -> (M,ndesc) affine-invariant shape descriptors."""
    t = np.asarray(templates, float)
    if t.ndim == 2:
        t = t[None]
    nch = t.shape[2]
    Z = _cf_loop(t, _cf_angles(nch), win)
    S, _, _, _ = _cf_shape(Z, _CFIBER_MODES)
    return np.asarray(S, float)

DEFAULT_COS_THR = 0.85
DEFAULT_OFF_THR = 1.0
DEFAULT_OFF_NREF = None   # SNR-adaptive offset gate: spike count at which off_thr applies as-is
DEFAULT_OFF_CEIL = 2.0    #   (None -> flat off_thr).  See _off_thr_eff / the g5 offset<->CCG calibration.
DEFAULT_DEPTH_GATE = 35.0   # um; the energy ladder's depth spread (spatial fiber)
DEFAULT_MIN_N = 12          # fragments below this are too noisy to sign reliably
_SIG_CAP_DEFAULT = None     # --sig-cap: subsample spikes for the MEAN template (memory) if set;
                            #   None = use every spike (original behavior, unchanged for the giants)


def _offset_rms(o1, o2):
    m = ~np.isnan(o1) & ~np.isnan(o2)
    return float(np.sqrt(np.nanmean((o1[m] - o2[m]) ** 2))) if m.sum() >= 2 else np.inf



def _off_thr_eff(off_thr, n_i, n_j, n_ref, ceil):
    """SNR-adaptive inter-channel offset tolerance.  The offset-RMS between two fragments of the
    SAME neuron carries an estimation-noise floor that scales ~1/sqrt(n) (validated on g5: median
    same-neuron offset 0.25 at n>=300 rises to 0.77 at n<75), so a flat off_thr over-splits small
    fragments.  This loosens the gate for low-count pairs: off_thr * sqrt(n_ref / min(n_i,n_j)),
    clamped to [off_thr, ceil] -- never tighter than the base, never looser than `ceil`.  n_ref=None
    disables adaptation (returns off_thr).  NOTE the offset still carries identity signal at all n
    (P(diff|offset) is ~n-independent on g5), so this is a recall/precision knob, not free recall:
    raising `ceil` past ~2.0 admits a rising different-neuron fraction.  The principled fix for the
    low-n regime is to re-estimate the offset after fragments are pooled (cross-chunk link /
    iterative cluster merge), where the higher spike count makes the offset reliable."""
    if n_ref is None:
        return off_thr
    f = (n_ref / max(min(int(n_i), int(n_j)), 1)) ** 0.5
    return min(ceil, off_thr * max(1.0, f))


def kernel_twosample(Xp, Xq, kind="kcov"):
    """Kernel two-sample divergence between two feature-sample sets (rows = samples).

    kind='mmd'  : squared MMD with a Gaussian kernel (median-heuristic bandwidth) --
                  the kernel MEAN embedding distance (sensitive to any difference).
    kind='kcov' : the same with the SQUARED kernel (half the bandwidth), i.e. the
                  Hilbert-Schmidt distance between the kernel COVARIANCE embeddings
                  N(0,S_P), N(0,S_Q) -- the separation-of-measure statistic, strongest
                  on hard high-similarity pairs.
    Returns a non-negative divergence (0 = identical distributions); caller gates on
    a calibrated upper threshold."""
    Xp = np.asarray(Xp, float); Xq = np.asarray(Xq, float)
    Z = np.vstack([Xp, Xq]); n = len(Xp)
    G = Z @ Z.T                                            # Gram (no 3-D broadcast tensor)
    sq = np.diag(G)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0)
    iu = np.triu_indices(len(Z), 1)
    nz = d2[iu][d2[iu] > 0]
    if nz.size == 0:
        return 0.0
    bw = np.median(nz) * (1.0 if kind == "mmd" else 0.5)
    K = np.exp(-d2 / bw)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())


def build_signatures(spkD, clu, t_mid_s, pos, *, chunk_min=12.0, min_n=DEFAULT_MIN_N,
                     reserve=(0, 1), sigma=fg.DEFAULT_SMOOTH_SIGMA,
                     feats=None, feat_dim=12, feat_n=80, feat_seed=0, realign_lohi=None,
                     peak=None, sig_cap=_SIG_CAP_DEFAULT, cfiber_null="order", celltype=None):
    """Per-cluster stderiv signature for matching.

    spkD     : (nspk, nsamp, nchan) int16 stderiv waveforms (array or memmap).
    clu      : (nspk,) source cluster id per spike.
    t_mid_s  : (nspk,) spike time in seconds (from .res / sampling rate) — its
               per-cluster mean places the cluster in a chunk.
    pos      : {clu_id: (x0, y0, z0, A)} from the fiber-cpos cluster table.

    feats    : if 'wave', also attach a per-cluster sample of up to feat_n spikes
               projected onto a global PCA(feat_dim) of the stderiv waveforms, for the
               kernel two-sample co-gate (group_intrachunk gate='mmd'/'kcov').  Default
               None keeps the old behavior (cosine gate only).

    Returns a dict of per-cluster arrays keyed by cluster id order in `ids`:
      ids, template (nclu,nsamp,nchan, mutual-centred mean), offset (nclu,nchan),
      x0,y0,z0,A, chunk, t_mid, n[, feat].  Clusters in `reserve`, below min_n, or
      absent from `pos` are skipped (they stay singletons downstream)."""
    order = np.argsort(clu, kind="stable")
    cs = clu[order]
    uq, st = np.unique(cs, return_index=True)
    en = np.r_[st[1:], len(cs)]
    Vt = mu_w = None
    if feats == "wave":                                   # global PCA basis for the gate
        rng = np.random.default_rng(feat_seed)
        Wf = np.asarray(spkD, np.float32).reshape(len(spkD), -1)
        Wf = Wf / (np.linalg.norm(Wf, axis=1, keepdims=True) + 1e-9)   # SHAPE space: unit-norm each
        s = rng.choice(len(Wf), min(len(Wf), 100000), replace=False)   # spike (drop the energy axis the
        mu_w = Wf[s].mean(0)                                            # cosine gate also discards), so an
        Vt = np.linalg.svd(Wf[s] - mu_w, full_matrices=False)[2][:feat_dim]   # energy ladder stays one unit
    ids, T, O, X, Y, Z, A, CH, TM, NS, FT, NULL, VAR, TIMES, SIG = ([] for _ in range(15))
    for k, c in enumerate(uq):
        c = int(c)
        if c in reserve or c not in pos:
            continue
        idx_full = order[st[k]:en[k]]
        n_true = len(idx_full)
        if n_true < min_n:
            continue
        idx = idx_full
        if sig_cap and n_true > sig_cap:   # subsample for the MEAN template/offset only; mean unchanged within noise
            idx = np.random.default_rng(feat_seed + c).choice(idx_full, sig_cap, replace=False)
        al = fg.mutual_center_spikes(fg.denoise(fl.realign(spkD[idx].astype(float), *(realign_lohi or ())), sigma))
        tmpl = al.mean(0)
        sd_tmpl = al.std(0)                                        # per-sample sigma for the median+/-sigma band gate
        _af = al.reshape(len(al), -1)                              # within-fragment spread (stderiv, flattened)
        _var = float(((_af - tmpl.reshape(-1)) ** 2).sum(1).mean())
        x0, y0, z0, amp = pos[c]
        tm = float(np.mean(t_mid_s[idx]))
        ids.append(c); T.append(tmpl); SIG.append(sd_tmpl); O.append(fg.interchannel_offsets(tmpl))
        X.append(x0); Y.append(y0); Z.append(z0); A.append(abs(amp))
        CH.append(int(tm / 60.0 // chunk_min)); TM.append(tm); NS.append(n_true)
        VAR.append(_var); TIMES.append(np.sort(np.asarray(t_mid_s[idx_full], float)))
        if feats == "cfiber":                  # self-calibration: same-fragment split-half shape distance
            _w = _cfiber_win(al.shape[1], peak); _h = len(al) // 2
            if _h >= 6:
                if cfiber_null == "energy":    # stratify the halves by spike energy so the null reflects the
                    _e = (al.reshape(len(al), -1).astype(float) ** 2).sum(1)   # within-unit shape change ACROSS
                    _o = np.argsort(_e)                                        # energy (the variation an across-
                    _sa = _cfiber_shapes(al[_o[:_h]].mean(0), _w)[0]           # band same-unit merge must tolerate),
                    _sb = _cfiber_shapes(al[_o[_h:]].mean(0), _w)[0]           # not just within-band read-order noise
                else:                          # 'order' (default): first vs second half in read order
                    _sa = _cfiber_shapes(al[:_h].mean(0), _w)[0]
                    _sb = _cfiber_shapes(al[_h:].mean(0), _w)[0]
                NULL.append(float(np.linalg.norm(_sa - _sb)))
            else:
                NULL.append(np.nan)
        if Vt is not None:
            ridx = idx if len(idx) <= feat_n else np.random.default_rng(feat_seed + c).choice(idx, feat_n, replace=False)
            sp = np.asarray(spkD[ridx], np.float32).reshape(len(ridx), -1)
            sp = sp / (np.linalg.norm(sp, axis=1, keepdims=True) + 1e-9)
            FT.append((sp - mu_w) @ Vt.T)
    out = dict(ids=np.array(ids, int), template=np.array(T, np.float32),
               sigma=np.array(SIG, np.float32), offset=np.array(O, np.float32), x0=np.array(X), y0=np.array(Y),
               z0=np.array(Z), A=np.array(A), chunk=np.array(CH, int),
               t_mid=np.array(TM), n=np.array(NS, int), var=np.array(VAR, float),
               times=np.array(TIMES, dtype=object))
    if celltype is not None:                 # dual-gate cell type per surviving fragment (0=pyr,1=int)
        out["celltype"] = np.array([int(celltype.get(int(c), 0)) for c in ids], int)
    if Vt is not None:
        out["feat"] = np.array(FT, dtype=object)
    if feats == "cfiber":
        out["shape_null"] = np.array(NULL, float)
    return out


def _isi_viol_union(ta, tb, win_ms=2.0):
    """Refractory-violation %% of the COMBINED spike train of two fragments (times in seconds):
    fraction of consecutive inter-spike intervals shorter than win_ms.  Two over-split fragments
    of ONE neuron form a refractory train when merged (low violation); two DISTINCT cells fire
    independently, so their union has coincident <win_ms pairs (higher violation).  This is the
    curator's merge-ACCEPTANCE bar (accepted g5 merges keep this <~0.2%% p90 / <~0.9%% p99).
    NOTE: blind to sparse pairs that never coincide within win_ms -- complementary to, not a
    replacement for, the inter-channel offset gate."""
    t = np.sort(np.concatenate([np.asarray(ta, float), np.asarray(tb, float)]))
    if len(t) < 3:
        return 0.0
    return 100.0 * float(np.mean(np.diff(t) < win_ms / 1000.0))


DEFAULT_ALIGN_LAG = 6        # native-sample lag search half-window for merge-time re-registration
                             # (align_xcorr / interchannel_offsets convention); scaled by --align-upsample


def _register(Ti, Tj, maxlag, upsample=1):
    """Best-lag registration of template Tj onto Ti (both (nsamp,nchan)).

    Channel-summed matched-filter lag (the raw-correlation criterion align_xcorr's per-spike aligner
    uses) over |lag| <= maxlag NATIVE samples -- searched on an `upsample`x cubic-spline grid
    (window = maxlag*upsample interpolated bins, mirroring interchannel_offsets' maxlag*up) when
    upsample>1, else native samples with a 3-point parabolic sub-sample refine.  The detected lag is
    undone by an exact circular Fourier shift of the native Tj.  Returns (Tj_registered, lag_native,
    cos_at_lag): cos_at_lag is the lag-tolerant template cosine, recovering same-unit pairs whose
    medians sit at slightly different absolute sample positions -- the per-fragment-independent aligner
    registers each fragment to ITS OWN median, leaving a residual inter-template offset the zero-lag
    cosine cannot see (a 2-sample residual drops a self-cosine to ~0.57)."""
    ns = Ti.shape[0]
    if upsample > 1:
        try:
            from .fiber_realign import _upsample_spline
        except ImportError:
            from fiber_realign import _upsample_spline
        Ai = _upsample_spline(Ti[None], upsample)[0]; Aj = _upsample_spline(Tj[None], upsample)[0]
        L = Ai.shape[0]; ml = int(round(maxlag * upsample))
    else:
        Ai = Ti; Aj = Tj; L = ns; ml = int(round(maxlag))
    xc = np.fft.irfft(np.fft.rfft(Aj, axis=0) * np.conj(np.fft.rfft(Ai, axis=0)), n=L, axis=0).real.sum(1)
    lagax = ((np.arange(L) + L // 2) % L) - L // 2
    k = int(np.argmax(np.where(np.abs(lagax) <= ml, xc, -np.inf))); d = float(lagax[k])
    y0, y1, y2 = xc[(k - 1) % L], xc[k], xc[(k + 1) % L]; den = y0 - 2 * y1 + y2
    if abs(den) > 1e-9:
        d += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    lag = d / upsample
    f = np.fft.fftfreq(ns)
    Tjs = np.fft.ifft(np.fft.fft(Tj, axis=0) * np.exp(2j * np.pi * f[:, None] * lag), axis=0).real
    a = Ti.ravel(); b = Tjs.ravel()
    return Tjs, lag, float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def group_intrachunk(sig, *, cos_thr=DEFAULT_COS_THR, off_thr=DEFAULT_OFF_THR,
                     depth_gate=DEFAULT_DEPTH_GATE, gate="cosine", feat_q=0.90,
                     off_n_ref=DEFAULT_OFF_NREF, off_ceil=DEFAULT_OFF_CEIL,
                     cfiber_thr=None, cfiber_win=None, refrac_ceiling=None, warp_thr=None,
                     warp_resid_thr=None, off_thr_int=None, off_thr_pyr=None,
                     align_lag=0, align_upsample=1, amp_gate=0.0, band_thr=None):
    """Per-chunk complete-linkage clique on (similarity, offset, depth).  Returns a
    per-cluster integer label (dense, 0-based) — one label per per-chunk unit.

    gate : 'cosine' (default) tests mean-template cosine >= cos_thr.  'mmd'/'kcov' instead
           run a kernel two-sample test on each fragment's attached shape features
           (sig['feat']; build_signatures(..., feats='wave')), applied only to cosine-passing
           pairs as a precision filter, with a threshold self-calibrated from per-fragment
           split-half nulls at feat_q.  'kcov' is the covariance-embedding (separation-of-
           measure) statistic.

           CAUTION: as a *grouping* gate the kernel tests OVER-SPLIT -- they are powerful
           enough to separate a single neuron's own sub-populations (energy ladder, SNR
           bands), which the cosine gate is intentionally blunt enough to merge.  On g5 they
           raise the per-chunk unit count ~1.6x and do not reduce downstream conflicts (those
           are a link-stage phenomenon; see fiber_trajectory).  Their validated use is
           discriminating already-formed *units* (e.g. same-chunk conflict pairs, AUC ~0.99),
           not collapsing fragments.  Left available and off by default for that experiment;
           do not enable for routine grouping.  Depth and offset gates apply in every mode."""
    T = sig["template"].reshape(len(sig["ids"]), -1)
    GD = [fg.group_delay_profile(sig["template"][k]) for k in range(len(sig["ids"]))] if (warp_thr is not None or warp_resid_thr is not None) else None
    Tn = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
    off, Y, chunk = sig["offset"], sig["y0"], sig["chunk"]
    CTtype = sig.get("celltype")                         # dual-gate cell type (0=pyr,1=int) or None
    logA = np.log(np.clip(sig["A"], 1, None))           # absolute log-amplitude gate (energy distance)
    use_kernel = gate in ("mmd", "kcov")
    use_cfiber = gate == "cfiber"
    use_band = gate == "band"
    if use_band and band_thr is None:
        band_thr = 0.5
    if use_cfiber:
        Scf = _cfiber_shapes(sig["template"], cfiber_win)   # (M,ndesc) affine-invariant
        cthr = float(cfiber_thr) if cfiber_thr is not None else np.inf
    if use_kernel:
        if "feat" not in sig:
            raise ValueError("gate='%s' needs sig['feat'] -- call build_signatures(..., feats='wave')" % gate)
        feat = sig["feat"]
        rng = np.random.default_rng(0); nulls = []          # self-calibrate from split-half nulls
        cal = range(len(feat)) if len(feat) <= 500 else rng.choice(len(feat), 500, replace=False)
        for fi in cal:
            f = feat[fi]
            if len(f) >= 8:
                r = rng.permutation(len(f)); h = len(r) // 2
                nulls.append(kernel_twosample(f[r[:h]], f[r[h:]], gate))
        thr = float(np.quantile(nulls, feat_q)) if nulls else np.inf
    Ncnt = sig.get("n")
    TIMESarr = sig.get("times")
    label = np.full(len(sig["ids"]), -1, int); nxt = 0
    for ch in np.unique(chunk):
        ix = np.flatnonzero(chunk == ch); n = len(ix)
        C = Tn[ix] @ Tn[ix].T
        edges = []
        for a in range(n):
            for b in range(a + 1, n):
                i, j = ix[a], ix[b]
                if abs(Y[i] - Y[j]) > depth_gate:           # depth gate first (cheap prefilter)
                    continue
                if amp_gate > 0 and abs(logA[i] - logA[j]) > amp_gate:   # absolute energy gate: same shape
                    continue                                # but too far apart in amplitude => not one unit
                ceff = C[a, b]                              # zero-lag cosine; if it falls short only
                if ceff < cos_thr and align_lag > 0:        # because the two medians sit at slightly
                    _, _, ceff = _register(sig["template"][i], sig["template"][j],   # different absolute
                                           align_lag, align_upsample)                # sample positions,
                if use_cfiber:                              # recover it at best lag (|lag|<=align_lag*up)
                    if ceff < cos_thr:                      # cosine recall prefilter: combine the
                        continue                            # fiber (centred-cosine) and cfiber
                    sd = float(np.linalg.norm(Scf[i] - Scf[j]))   # (affine-invariant) shape signals --
                    if sd > cthr:                           # both must agree (precision), plus offset+depth
                        continue
                    strength = cthr - sd
                elif use_kernel:
                    if ceff < cos_thr:                      # cosine is the cheap recall prefilter;
                        continue                            # the kernel test is the precision filter
                    s = kernel_twosample(feat[i], feat[j], gate)
                    if s > thr:
                        continue
                    strength = thr - s                      # smaller divergence -> stronger
                elif use_band:                              # median+/-sigma band-overlap (backbone-link method)
                    bov = fg.band_overlap(sig["template"][i], sig["sigma"][i],
                                          sig["template"][j], sig["sigma"][j])
                    if not np.isfinite(bov) or bov < band_thr:
                        continue
                    strength = bov
                else:
                    if ceff < cos_thr:
                        continue
                    strength = ceff
                if warp_thr is not None and fg.warp_correlation(GD[i], GD[j]) < warp_thr:
                    continue          # group-delay (warp) coherence gate: reject incoherent inter-channel timing
                if warp_resid_thr is not None and fg.warp_channel_incongruity(GD[i], GD[j]) > warp_resid_thr:
                    continue          # single-channel warp-incongruity sub-gate: a high-warp pair with one
                                      # incongruous centroid-range channel is a different co-located source
                base_ot = off_thr
                if CTtype is not None and (off_thr_int is not None or off_thr_pyr is not None):
                    ti, tj = int(CTtype[i]), int(CTtype[j])  # cell-type-aware (dual) offset gate
                    oi = off_thr_int if off_thr_int is not None else off_thr
                    op = off_thr_pyr if off_thr_pyr is not None else off_thr
                    base_ot = oi if (ti == 1 and tj == 1) else op if (ti == 0 and tj == 0) else min(oi, op)
                o = _offset_rms(off[i], off[j])
                ot = base_ot if (Ncnt is None or off_n_ref is None) else _off_thr_eff(base_ot, Ncnt[i], Ncnt[j], off_n_ref, off_ceil)
                if o <= ot:
                    if (refrac_ceiling is not None and TIMESarr is not None and
                            _isi_viol_union(TIMESarr[i], TIMESarr[j]) > refrac_ceiling):
                        continue       # post-merge refractory ceiling (curator merge-accept bar)
                    edges.append((strength - o, a, b))      # strongest agreement first
        edges.sort(reverse=True)
        par = list(range(n)); mem = {k: [k] for k in range(n)}
        def root(x, par=par):                 # this chunk's forest, bound
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        es = {(a, b) for _, a, b in edges} | {(b, a) for _, a, b in edges}
        for _, a, b in edges:
            ra, rb = root(a), root(b)
            if ra == rb:
                continue
            Ma, Mb = mem[ra], mem[rb]
            if all((p, q) in es for p in Ma for q in Mb):   # clique: agree with ALL
                par[rb] = ra; mem[ra] = Ma + Mb; del mem[rb]
        loc = np.array([root(k) for k in range(n)])
        for L in np.unique(loc):
            label[ix[loc == L]] = nxt; nxt += 1
    return label


def _ccg_refrac(ta, tb, sr, win_ms=2.0, base_ms=25.0):
    """Cross-correlogram refractory ratio: count of b-spikes within +-win_ms of each a-spike,
    normalized by the expectation from the +-base_ms window.  <1 => refractory dip (the union is
    consistent with ONE neuron); ~1 flat (independent trains); >1 zero-lag peak.  The TEMPORAL
    admission term: two fragments of one neuron keep a refractory-clean cross-correlogram."""
    if len(ta) == 0 or len(tb) == 0:
        return 1.0
    w = win_ms / 1000.0 * sr; bw = base_ms / 1000.0 * sr
    cross = int((np.searchsorted(tb, ta + w) - np.searchsorted(tb, ta - w)).sum())
    base = int((np.searchsorted(tb, ta + bw) - np.searchsorted(tb, ta - bw)).sum())
    return float(cross / (base * (win_ms / base_ms) + 1e-9))


def _merge_var(flat_i, vi, ni, flat_j, vj, nj):
    """Exact within-cluster variance (mean over spikes of ||x-mean||^2, flattened) of the union
    from per-node (mean, var, count) -- no spike re-pooling.  Returns (merged_var, merged_mean)."""
    w = ni + nj
    m = (flat_i * ni + flat_j * nj) / w
    vi2 = vi + float(((flat_i - m) ** 2).sum())
    vj2 = vj + float(((flat_j - m) ** 2).sum())
    return (ni * vi2 + nj * vj2) / w, m


def pre_merge_obvious(sig, *, pre_cos=0.97, off_thr=DEFAULT_OFF_THR, depth_gate=DEFAULT_DEPTH_GATE,
                      off_n_ref=DEFAULT_OFF_NREF, off_ceil=DEFAULT_OFF_CEIL, sr=32552.0,
                      var_env_mult=3.0, ccg_thr=1e9, ccg_win_ms=2.0):
    """Collapse the UNAMBIGUOUS fragment pairs before the dynamic-graph agglomeration.

    Only MUTUAL nearest-neighbour pairs (each is the other's top-cosine partner) at template cosine
    >= pre_cos -- well above the agglomeration cos_thr -- that also pass the depth and offset gates
    are merged.  Mutual-NN makes the accepted pairs a disjoint MATCHING (each node has at most one
    partner), so there is no chaining and no clique handling: every collapsed group is a single pair.
    Each candidate is then verified against the variance envelope and the CCG temporal veto, the same
    bar the dynamic edge() applies, so the pre-pass never commits a merge the careful method would
    reject -- it just front-loads the trivial cases to shrink the node set and stabilize templates
    before merge-time recompute runs.  Commits without recompute (safe because pre_cos is tight).

    Returns a dense 0-based label over fragment rows (compose with the agglomeration's label)."""
    M = len(sig["ids"])
    if M < 2:
        return np.zeros(M, int)
    flat = sig["template"].astype(float).reshape(M, -1)
    var = sig["var"].astype(float); nn = sig["n"].astype(float)
    yy = sig["y0"].astype(float); off = sig["offset"].astype(float)
    times = [np.asarray(t, float) for t in sig["times"]]
    norm = np.linalg.norm(flat, axis=1) + 1e-9
    C = (flat @ flat.T) / np.outer(norm, norm); np.fill_diagonal(C, -1.0)
    nbest = np.argmax(C, axis=1)
    var_env = var_env_mult * float(np.median(var)) if M else np.inf
    label = np.arange(M); used = np.zeros(M, bool)
    for i in range(M):
        if used[i]:
            continue
        j = int(nbest[i])
        if j == i or used[j] or int(nbest[j]) != i:        # mutual-NN -> disjoint matching, no chains
            continue
        if C[i, j] < pre_cos or abs(yy[i] - yy[j]) > depth_gate:
            continue
        ot = off_thr if (off_n_ref is None) else _off_thr_eff(off_thr, nn[i], nn[j], off_n_ref, off_ceil)
        if _offset_rms(off[i], off[j]) > ot:
            continue
        mv, _ = _merge_var(flat[i], var[i], nn[i], flat[j], var[j], nn[j])
        if mv > var_env:                                   # same variance envelope as edge()
            continue
        if _ccg_refrac(times[i], times[j], sr, ccg_win_ms) > ccg_thr:   # same temporal veto
            continue
        label[j] = label[i]; used[i] = used[j] = True
    _, label = np.unique(label, return_inverse=True)
    return label


def _collapse_sig(sig, label):
    """Merge fragments sharing a label into super-nodes so the agglomeration can re-run on a reduced
    node set: n-weighted mean template/offset/position, exact pooled variance via _merge_var, summed
    counts, unioned spike trains.  Returns a dict of the same shape as build_signatures' output
    (singleton groups pass through unchanged)."""
    label = np.asarray(label, int); G = int(label.max()) + 1 if len(label) else 0
    flat = sig["template"].astype(float).reshape(len(label), -1)
    tshape = sig["template"].shape[1:]; nall = sig["n"].astype(float)
    wmean_keys = [k for k in ("offset", "x0", "y0", "z0", "A", "t_mid", "feat") if k in sig]
    out = {k: [] for k in sig}
    for g in range(G):
        mem = np.where(label == g)[0]
        ns = nall[mem]; ntot = float(ns.sum()); w = ns / ntot
        cf = flat[mem[0]].copy(); cv = float(sig["var"][mem[0]]); cn = float(ns[0])
        for m in mem[1:]:
            cv, cf = _merge_var(cf, cv, cn, flat[m], float(sig["var"][m]), float(nall[m])); cn += float(nall[m])
        for k in out:
            if k == "template":   out[k].append(cf.reshape(tshape))
            elif k == "var":      out[k].append(cv)
            elif k == "n":        out[k].append(ntot)
            elif k == "times":    out[k].append(np.sort(np.concatenate([np.asarray(sig["times"][m], float) for m in mem])))
            elif k == "sigma":    out[k].append(_pooled_sigma(sig, mem, w))   # band gate: pooled, not representative
            elif k == "celltype": out[k].append(int((np.asarray(sig["celltype"], float)[mem] * w).sum() >= 0.5))
            elif k in wmean_keys:
                arr = np.asarray(sig[k], float)[mem]
                out[k].append((arr * w.reshape(-1, *([1] * (arr.ndim - 1)))).sum(0))
            else:                 out[k].append(sig[k][mem[0]])   # ids / chunk / shape_null: representative
    res = {}
    for k in sig:
        if k == "times":
            res[k] = np.array(out[k], dtype=object)
        else:
            try:    res[k] = np.array(out[k], dtype=np.asarray(sig[k]).dtype)
            except Exception:    res[k] = np.array(out[k])
    return res


def group_intrachunk_dynamic(sig, *, cos_thr=DEFAULT_COS_THR, off_thr=DEFAULT_OFF_THR,
                             depth_gate=DEFAULT_DEPTH_GATE, gate="cosine",
                             cfiber_thr=None, cfiber_win=None,
                             off_n_ref=DEFAULT_OFF_NREF, off_ceil=DEFAULT_OFF_CEIL,
                             sr=32552.0, var_env_mult=3.0, ccg_thr=1e9, ccg_win_ms=2.0,
                             align_lag=0, align_upsample=1, amp_gate=0.0):
    """Dynamic-graph agglomeration (priority queue with merge-time recompute), the alternative to
    the one-shot static-edge complete-linkage in group_intrachunk.  Candidate merges are scored by
    spatial agreement, but every candidate is RE-EVALUATED against the CURRENT (possibly already
    merged) node signatures when popped, and after each merge the merged node's edges to its
    neighbors are re-scored and re-pushed.  As a node grows its template / variance / spike-train
    update, so a once-valid merge can later be rejected -- this is the fix for the static-graph
    over-merge (edges scored once from fragment signatures, never refreshed within a pass).

    Admission = SPATIAL and a variance ENVELOPE and TEMPORAL, all on the current node state:
      spatial : template cosine >= cos_thr (or affine-invariant cfiber shape <= cfiber_thr),
                inter-channel offset RMS <= off_thr (SNR-adaptive), depth |dy0| <= depth_gate.
      variance: merged within-cluster spread <= var_env (= var_env_mult * median fragment variance,
                a FIXED single-unit envelope).  De-fragmentation NECESSARILY grows variance (over-
                split pieces are tight); the envelope PERMITS growth up to the single-unit scale but
                blocks over-growth, and because the ceiling is absolute it self-limits as a node fills.
      temporal: cross-CCG refractory ratio of the two spike trains <= ccg_thr (union stays refractory-
                consistent with one neuron -- catches co-located different cells the shape gate merges).
    Returns a dense 0-based label over fragment rows (one label per per-chunk unit)."""
    import heapq
    M = len(sig["ids"])
    T = sig["template"].astype(float).copy()           # running mean templates (M,nsamp,nchan)
    flat = T.reshape(M, -1).copy()
    var = sig["var"].astype(float).copy(); nn = sig["n"].astype(float).copy()
    yy = sig["y0"].astype(float).copy(); off = sig["offset"].astype(float).copy()
    AA = sig["A"].astype(float).copy()                  # merge-updated amplitude for the energy gate
    times = [np.asarray(t, float) for t in sig["times"]]; chunk = sig["chunk"]
    use_cfiber = gate == "cfiber"
    cthr = float(cfiber_thr) if (use_cfiber and cfiber_thr is not None) else np.inf
    var_env = var_env_mult * float(np.median(var)) if len(var) else np.inf   # fixed single-unit envelope
    shape_cache = {}
    def shape_of(i):
        s = shape_cache.get(i)
        if s is None:
            s = _cfiber_shapes(T[i], cfiber_win)[0]; shape_cache[i] = s
        return s
    label = np.arange(M)
    def edge(i, j):                                    # admission on CURRENT state -> strength or None
        if abs(yy[i] - yy[j]) > depth_gate:
            return None
        if amp_gate > 0 and abs(np.log(max(AA[i], 1.0)) - np.log(max(AA[j], 1.0))) > amp_gate:
            return None                                # absolute energy gate (same shape, too far in amplitude)
        c = float(flat[i] @ flat[j] / (np.linalg.norm(flat[i]) * np.linalg.norm(flat[j]) + 1e-9))
        if c < cos_thr and align_lag > 0:                  # recover a same-unit pair whose medians sit
            _, _, c = _register(T[i], T[j], align_lag, align_upsample)   # at slightly different positions
        if c < cos_thr:
            return None
        if use_cfiber:
            sd = float(np.linalg.norm(shape_of(i) - shape_of(j)))
            if sd > cthr:
                return None
            strength = cthr - sd
        else:
            strength = c
        o = _offset_rms(off[i], off[j])
        ot = off_thr if (off_n_ref is None) else _off_thr_eff(off_thr, nn[i], nn[j], off_n_ref, off_ceil)
        if o > ot:
            return None
        mv, _ = _merge_var(flat[i], var[i], nn[i], flat[j], var[j], nn[j])
        if mv > var_env:                               # variance envelope (absolute, self-limiting)
            return None
        if _ccg_refrac(times[i], times[j], sr, ccg_win_ms) > ccg_thr:    # temporal
            return None
        return strength - o
    for ch in np.unique(chunk):
        ix = list(np.flatnonzero(chunk == ch)); active = set(ix); heap = []
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                s = edge(ix[a], ix[b])
                if s is not None:
                    heapq.heappush(heap, (-s, ix[a], ix[b]))
        while heap:
            _, i, j = heapq.heappop(heap)
            if i not in active or j not in active:
                continue
            if edge(i, j) is None:                     # RE-EVALUATE on current (possibly merged) state
                continue
            w = nn[i] + nn[j]
            Tj = T[j]
            if align_lag > 0:                              # align AFTER every pairwise merge: re-register
                Tj, _, _ = _register(T[i], T[j], align_lag, align_upsample)   # Tj onto Ti before combining
            flatj = Tj.reshape(-1)                         # so the merged template stays sharp instead of
            mv, _ = _merge_var(flat[i], var[i], nn[i], flatj, var[j], nn[j])  # smearing two shifted medians
            T[i] = (T[i] * nn[i] + Tj * nn[j]) / w; flat[i] = T[i].reshape(-1)
            off[i] = fg.interchannel_offsets(T[i]); yy[i] = (yy[i] * nn[i] + yy[j] * nn[j]) / w
            AA[i] = (AA[i] * nn[i] + AA[j] * nn[j]) / w   # update amplitude before nn[i] is overwritten
            var[i] = mv; nn[i] = w; times[i] = np.sort(np.concatenate([times[i], times[j]]))
            shape_cache.pop(i, None); active.discard(j); label[j] = i
            for k in active:
                if k == i:
                    continue
                s2 = edge(i, k)
                if s2 is not None:
                    heapq.heappush(heap, (-s2, i, k))
    def root(x):
        while label[x] != x:
            x = label[x]
        return x
    _, dense = np.unique(np.array([root(k) for k in range(M)]), return_inverse=True)
    return dense.astype(int)


def dynamic_merge_split(realigned, times, init_label, mask, *, sr=32552.0,
                        cos_thr=DEFAULT_COS_THR, off_thr=DEFAULT_OFF_THR, depth_gate=2.0,
                        var_env_mult=1.5, split_pca=6, split_min_sil=0.12, split_min_n=40,
                        split_var_drop=0.9, max_passes=8):
    """Unified dynamic-graph merge+split on ONE live node set.  Nodes are clusters; the graph
    updates after EVERY operation: a merge removes two nodes and inserts one (recompute + re-score
    its edges); a split removes one node and inserts its sub-units (compute their signatures + edges).
    Each pass drains confident merges first (low residual variance + good shape, growth capped at the
    single-unit envelope), then scans the remaining high-variance nodes and splits the ones that are
    mixtures (PCA -> 2-means -> accept iff separable AND splitting drops the variance), and the split
    products re-enter the merge queue on the next pass -- so merge->split->merge composes on the same
    graph until nothing changes.

    realigned : (nspk,nsamp,nchan) realigned (mutual-centred) waveforms for the chunk's spikes.
    times     : (nspk,) spike times (s).   init_label : (nspk,) starting cluster id per spike.
    Returns a dense 0-based per-SPIKE unit label (splits mean the map is per-spike, not per-fragment)."""
    import heapq
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    nspk, nsamp, nch = realigned.shape
    F = realigned[:, mask, :].reshape(nspk, -1)             # clustering/shape features (stderiv masked)
    nodes = {}; spike_node = np.full(nspk, -1, int); nid = 0
    def make_node(members):
        members = np.asarray(members, int); m = realigned[members]; tmpl = m.mean(0)
        fm = F[members]; mean = fm.mean(0); var = float(((fm - mean) ** 2).sum(1).mean())
        e = (tmpl ** 2).sum(0); y0 = float((np.arange(nch) * e).sum() / (e.sum() + 1e-9))
        return dict(members=members, mean=mean, tmpl=tmpl, var=var, n=len(members),
                    off=fg.interchannel_offsets(tmpl), y0=y0, t=np.sort(times[members]))
    for L in np.unique(init_label):
        if L < 0:
            continue
        mem = np.flatnonzero(init_label == L)
        if len(mem) == 0:
            continue
        nodes[nid] = make_node(mem); spike_node[mem] = nid; nid += 1
    var_env = var_env_mult * float(np.median([nd["var"] for nd in nodes.values()])) if nodes else np.inf
    def edge(i, j):                                        # merge admission on CURRENT state
        a, b = nodes[i], nodes[j]
        if abs(a["y0"] - b["y0"]) > depth_gate:
            return None
        c = float(a["mean"] @ b["mean"] / (np.linalg.norm(a["mean"]) * np.linalg.norm(b["mean"]) + 1e-9))
        if c < cos_thr:
            return None
        if _offset_rms(a["off"], b["off"]) > off_thr:
            return None
        w = a["n"] + b["n"]; m = (a["mean"] * a["n"] + b["mean"] * b["n"]) / w
        mv = (a["n"] * (a["var"] + float(((a["mean"] - m) ** 2).sum())) +
              b["n"] * (b["var"] + float(((b["mean"] - m) ** 2).sum()))) / w
        if mv > var_env:                                   # variance envelope: growth ok up to single-unit scale
            return None
        return c
    active = set(nodes)
    for _ in range(max_passes):
        heap = []                                          # ---- MERGE drain (dynamic recompute + re-edge) ----
        al = list(active)
        for x in range(len(al)):
            for y in range(x + 1, len(al)):
                s = edge(al[x], al[y])
                if s is not None:
                    heapq.heappush(heap, (-s, al[x], al[y]))
        while heap:
            _, i, j = heapq.heappop(heap)
            if i not in active or j not in active or edge(i, j) is None:
                continue
            mem = np.concatenate([nodes[i]["members"], nodes[j]["members"]])
            nodes[i] = make_node(mem); spike_node[mem] = i
            active.discard(j); del nodes[j]
            for k in active:
                if k != i:
                    s = edge(i, k)
                    if s is not None:
                        heapq.heappush(heap, (-s, min(i, k), max(i, k)))
        any_split = False                                  # ---- SPLIT scan (mixtures) ----
        for i in sorted(active, key=lambda k: -nodes[k]["var"]):
            nd = nodes[i]
            if nd["n"] < 2 * split_min_n or nd["var"] <= 0.8 * var_env:   # cheap prefilter
                continue
            mem = nd["members"]; X = F[mem] - F[mem].mean(0)
            U = np.linalg.svd(X, full_matrices=False)[2][:split_pca]; P = X @ U.T
            lab = KMeans(2, n_init=3, random_state=0).fit_predict(P)
            if min(int((lab == 0).sum()), int((lab == 1).sum())) < split_min_n:
                continue
            sub = [mem[lab == 0], mem[lab == 1]]
            vmax = max(float(((F[s] - F[s].mean(0)) ** 2).sum(1).mean()) for s in sub)
            ssub = P if len(P) <= 4000 else P[np.random.default_rng(0).choice(len(P), 4000, replace=False)]
            sil = silhouette_score(ssub, lab[:len(ssub)]) if len(np.unique(lab[:len(ssub)])) > 1 else 0.0
            if sil >= split_min_sil and vmax < split_var_drop * nd["var"]:   # separable AND variance drops => mixture
                del nodes[i]; active.discard(i)
                for s in sub:
                    nodes[nid] = make_node(s); spike_node[s] = nid; active.add(nid); nid += 1
                any_split = True
        if not any_split:
            break
    _, dense = np.unique(spike_node, return_inverse=True)
    return dense.astype(int)


def _pooled_sigma(sig, mm, wn):
    """Pooled per-sample std of the union stack from member (template, sigma, weight):
    law of total variance, elementwise -- member spread PLUS between-member template
    disagreement, so a merge of shape-divergent fragments correctly widens the band."""
    t = sig["template"][mm].astype(float)
    tw = (t * wn.reshape(-1, 1, 1)).sum(0)
    s2 = (wn.reshape(-1, 1, 1) * (sig["sigma"][mm].astype(float) ** 2 + (t - tw) ** 2)).sum(0)
    return np.sqrt(s2)


def aggregate_units(sig, label):
    """Collapse fragment signatures into per-chunk UNIT signatures (n-weighted,
    re-centred template; n-weighted position).  This is the table fiber_link links
    across chunks.  Returns a dict shaped like build_signatures' output plus
    `members` (list of source-cluster-id arrays) and `unit` (0-based unit id).

    'Shaped like build_signatures' output' is a CONTRACT: group_intrachunk_iter feeds
    this dict straight back into group_intrachunk, whose gates read sigma (band),
    feat (mmd/kcov), celltype (dual off-thr), times (ccg/refrac) and var.  Dropping
    those keys made every pass>=2 of the iterated grouping crash for gate='band'
    (KeyError: 'sigma') and silently disarm the dual/ccg gates for the rest."""
    U = np.unique(label); uN = len(U)
    out = dict(unit=np.arange(uN), template=np.zeros((uN, *sig["template"].shape[1:]), np.float32),
               offset=np.zeros((uN, sig["offset"].shape[1]), np.float32),
               x0=np.zeros(uN), y0=np.zeros(uN), z0=np.zeros(uN), A=np.zeros(uN),
               chunk=np.zeros(uN, int), t_mid=np.zeros(uN), n=np.zeros(uN, int), members=[])
    if "sigma" in sig:    out["sigma"] = np.zeros((uN, *sig["sigma"].shape[1:]), np.float32)
    if "celltype" in sig: out["celltype"] = np.zeros(uN, int)
    if "var" in sig:      out["var"] = np.zeros(uN)
    _ragged = [k for k in ("times", "feat") if k in sig]
    _rest = [k for k in sig if k not in out and k not in _ragged and k != "ids"]
    for k in _ragged + _rest: out[k] = []
    _rng = np.random.default_rng(0)
    _flat = sig["template"].astype(float).reshape(len(label), -1) if "var" in sig else None
    for k, L in enumerate(U):
        mm = np.flatnonzero(label == L); w = sig["n"][mm].astype(float); wn = w / w.sum()
        tw = (sig["template"][mm] * w[:, None, None]).sum(0) / w.sum()
        t = fg.mutual_center(tw)
        out["template"][k] = t; out["offset"][k] = fg.interchannel_offsets(t)
        for f in ("x0", "y0", "z0", "A", "t_mid"):
            out[f][k] = float((sig[f][mm] * wn).sum())
        out["chunk"][k] = int(sig["chunk"][mm[0]]); out["n"][k] = int(w.sum())
        out["members"].append(sig["ids"][mm])
        if "sigma" in sig:
            out["sigma"][k] = _pooled_sigma(sig, mm, wn)
        if "celltype" in sig:                                # n-weighted majority
            out["celltype"][k] = int((np.asarray(sig["celltype"], float)[mm] * wn).sum() >= 0.5)
        if "var" in sig:                                     # exact pooled within-unit variance
            cf = _flat[mm[0]].copy(); cv = float(sig["var"][mm[0]]); cn = float(w[0])
            for pi in range(1, len(mm)):
                cv, cf = _merge_var(cf, cv, cn, _flat[mm[pi]], float(sig["var"][mm[pi]]), float(w[pi]))
                cn += float(w[pi])
            out["var"][k] = cv
        if "times" in sig:
            out["times"].append(np.sort(np.concatenate([np.asarray(sig["times"][m], float) for m in mm])))
        if "feat" in sig:                                    # union of member feature samples, re-capped
            fv = np.vstack([np.asarray(sig["feat"][m], float) for m in mm])
            if len(fv) > 80: fv = fv[np.sort(_rng.choice(len(fv), 80, replace=False))]
            out["feat"].append(fv)
        for kk in _rest:                                     # shape_null etc.: representative
            out[kk].append(sig[kk][mm[0]])
    for kk in _ragged:
        out[kk] = np.array(out[kk], dtype=object)
    for kk in _rest:
        try:    out[kk] = np.array(out[kk], dtype=np.asarray(sig[kk]).dtype)
        except Exception:    out[kk] = np.array(out[kk], dtype=object)
    return out


def units_arrays(units):
    """The arrays of a .units.npz: a unit's members, spike times and feature samples are lists of
    arrays of unequal length, written as KEY__flat + KEY__offsets (npz_safe.pack_ragged; read back
    with npz_safe.ragged), so the file loads without pickles."""
    out = {}
    for k, v in units.items():
        out.update(npz_safe.plain(k, v))
    return out


def group_intrachunk_iter(sig, *, max_iter=5, **kw):
    """Iterated intra-chunk grouping: group -> aggregate (re-estimate clean unit signatures from the
    pooled spikes) -> regroup, to convergence, composing the fragment->unit map across passes.  Because
    aggregation denoises each partial merge, the SAME tight gate keeps finding merges on later passes
    (g5: 1724 one-pass -> 1124 at max_iter>=4, tight gate, within-unit CCG ~0.07) -- the principled
    alternative to loosening off_thr for low-count fragments.  **kw forward to group_intrachunk every
    pass, so --off-n-ref / --cos-thr / gate compose.  max_iter=1 reproduces a single group_intrachunk
    pass exactly (same partition).  Returns a dense 0-based label over the ORIGINAL fragment rows."""
    cur = sig
    f2u = np.arange(len(sig["ids"]))
    for _ in range(max_iter):
        lab = group_intrachunk(cur, **kw)
        if len(np.unique(lab)) == len(cur["ids"]):     # nothing merged this pass -> converged
            break
        f2u = lab[f2u]                                  # compose orig->cur with cur->new
        u = aggregate_units(cur, lab); u["ids"] = u["unit"]
        cur = u
    return f2u


def _boundary_sig(waves, sigma=fg.DEFAULT_SMOOTH_SIGMA):
    """Centered mean template (flattened, unit-norm), inter-channel offsets, and an
    energy-weighted channel-centroid depth (geometry-free, channel units) from a small
    boundary-window spike stack.  None if too few spikes to sign."""
    al = fg.mutual_center_spikes(fg.denoise(fl.realign(np.asarray(waves, float)), sigma))
    t = al.mean(0)
    e = (t ** 2).sum(0)
    dep = float((np.arange(t.shape[1]) * e).sum() / (e.sum() + 1e-9))
    return t.ravel() / (np.linalg.norm(t) + 1e-9), fg.interchannel_offsets(t), dep


def _boundary_std_template(waves, sigma=fg.DEFAULT_SMOOTH_SIGMA):
    """Unit-norm MEDIAN standard (raw) template (nsamp, nch), mutual_center'd exactly like
    _boundary_sig, from a boundary-window RAW spike stack.  This is the discriminative shape axis the
    stderiv transform (spatial+temporal derivative) collapses -- two different co-located units can sit
    at stderiv cosine ~0.99 yet standard cosine <0.5.  Median, not mean, to shrug off the boundary
    window's outlier spikes.  None if empty."""
    w = np.asarray(waves, float)
    if len(w) == 0:
        return None
    al = fg.mutual_center_spikes(fg.denoise(fl.realign(w), sigma))
    t = np.median(al, 0)
    return t / (np.linalg.norm(t) + 1e-9)


def overlap_backbone(units, member_spikes, spkD, t_spike_s, *, chunk_min=12.0,
                     half_window=3.0, cos_thr=0.90, off_thr=0.80, depth_tol=1.0, min_n=8,
                     raw_waves=None, std_cos_thr=0.75, warp_thr=None):
    """Anchor units across each chunk boundary using only the spikes that STRADDLE it.

    Spikes within +/-half_window minutes of a boundary are measured at almost the same
    time, so the drift between the chunk-c side and the chunk-(c+1) side is ~0.  Matching
    boundary-window signatures (template cosine + offset + boundary depth) therefore links
    the same neuron across the boundary with the drift confound removed.  Two outputs:

      * backbone links  : (unit_i, unit_j) pairs -- the high-confidence cross-chunk
                          correspondence (mutual-NN cosine>=cos_thr, offset<=off_thr,
                          boundary depth within depth_tol channels).
      * drift D(c)      : cumulative median of the *whole-cluster* depth difference over
                          backbone pairs -- a true per-unit drift estimate that does not
                          suffer the composition contamination of a density cross-corr
                          (on real g5 it reads a small wandering +/-~20um where the density
                          method read a spurious ~120um).

    DISCRIMINATIVE CO-GATE (`raw_waves`).  The boundary match above runs on the stderiv `spkD`; the
    stderiv transform (spatial+temporal derivative) removes common mode and reweights channels, so it
    is near-blind to the depth/amplitude axis -- two DIFFERENT co-located units routinely sit at stderiv
    cosine ~0.99 (validated on g4: 25% of the emitted backbone pairs have standard-template cosine <0.75,
    some anti-correlated to -0.38, spanning 40-117um of drift-corrected depth).  Those contaminated
    anchors then bypass every downstream link gate as trusted seeds and weld distinct neurons.  When the
    RAW standard waveforms are supplied, each accepted pair is additionally required to agree in STANDARD
    median-template cosine (>= std_cos_thr) -- the axis stderiv collapses.  On g4 std_cos_thr in 0.5..0.7
    keeps 100% of the same-unit pairs (standard cosine >=0.85) and rejects 100% of the anti-correlated
    ones.  `warp_thr` (Omlor-Giese group-delay coherence) is available as an extra co-gate but defaults
    OFF: on this octrode most units concentrate on <=2 channels, so the per-channel group-delay profile
    has <3 valid channels and warp_correlation collapses to 0 for same- and different-unit pairs alike
    (non-discriminative here) -- keep it None unless the probe geometry spreads energy over >=3 channels.

    member_spikes : list (per unit) of spike indices into spkD / t_spike_s / raw_waves.
    t_spike_s     : per-spike time in seconds.  Returns (links, {chunk_id: D_um})."""
    uC = units["chunk"]; uY = units["y0"]; uN = len(uC)
    chunks = sorted({int(c) for c in uC})
    ut = [t_spike_s[ix] for ix in member_spikes]
    links = []; D = {chunks[0]: 0.0}
    for kk in range(1, len(chunks)):
        tb = chunks[kk] * chunk_min * 60.0                  # boundary time (s)
        lo, hi = tb - half_window * 60.0, tb + half_window * 60.0
        a = [u for u in range(uN) if uC[u] == chunks[kk - 1]]
        b = [u for u in range(uN) if uC[u] == chunks[kk]]
        SA, SB = {}, {}; RA, RB = {}, {}
        for u in a:
            m = (ut[u] >= lo) & (ut[u] < tb)
            if m.sum() >= min_n:
                SA[u] = _boundary_sig(spkD[member_spikes[u][m]])
                if raw_waves is not None:
                    RA[u] = _boundary_std_template(raw_waves[member_spikes[u][m]])
        for u in b:
            m = (ut[u] >= tb) & (ut[u] < hi)
            if m.sum() >= min_n:
                SB[u] = _boundary_sig(spkD[member_spikes[u][m]])
                if raw_waves is not None:
                    RB[u] = _boundary_std_template(raw_waves[member_spikes[u][m]])
        if len(SA) < 2 or len(SB) < 2:
            D[chunks[kk]] = D[chunks[kk - 1]]; continue
        al, bl = list(SA), list(SB)
        TA = np.array([SA[u][0] for u in al]); TB = np.array([SB[u][0] for u in bl])
        DA = np.array([SA[u][2] for u in al]); DB = np.array([SB[u][2] for u in bl])
        C = TA @ TB.T; pairs = []
        for ii in range(len(al)):
            jj = int(np.argmax(C[ii]))
            if int(np.argmax(C[:, jj])) == ii and C[ii, jj] >= cos_thr \
                    and _offset_rms(SA[al[ii]][1], SB[bl[jj]][1]) <= off_thr \
                    and abs(DA[ii] - DB[jj]) <= depth_tol \
                    and _std_shape_ok(RA.get(al[ii]), RB.get(bl[jj]), std_cos_thr, warp_thr, raw_waves):
                pairs.append((al[ii], bl[jj]))
        links += [(int(i), int(j)) for i, j in pairs]
        ds = float(np.median([uY[j] - uY[i] for i, j in pairs])) if pairs else 0.0
        D[chunks[kk]] = D[chunks[kk - 1]] + ds
    return links, D


def _std_shape_ok(Ra, Rb, std_cos_thr, warp_thr, raw_waves):
    """Standard-space discriminative co-gate for a candidate backbone pair (see overlap_backbone).
    Passes trivially when no raw waveforms were supplied (backward-compatible).  Refuses a pair whose
    standard median templates disagree in cosine, or -- if warp_thr is set -- in group-delay coherence."""
    cos_on = std_cos_thr is not None and std_cos_thr > 0
    if raw_waves is None or (not cos_on and warp_thr is None):
        return True                                          # co-gate disabled / no raw waveforms
    if Ra is None or Rb is None:
        return False                                         # no boundary standard template -> untrusted
    if cos_on and float(Ra.ravel() @ Rb.ravel()) < std_cos_thr:
        return False
    return not (warp_thr is not None and fg.warp_correlation(fg.group_delay_profile(Ra), fg.group_delay_profile(Rb)) < warp_thr)


def member_spike_index(src_ids, members):
    """list (per unit) of spike indices into the source arrays, from each unit's member
    source-cluster ids (the inverse of build_signatures' grouping)."""
    order = np.argsort(src_ids, kind="stable"); cs = src_ids[order]
    uq, st = np.unique(cs, return_index=True); en = np.r_[st[1:], len(cs)]
    by_clu = {int(u): order[st[k]:en[k]] for k, u in enumerate(uq)}
    return [np.concatenate([by_clu[int(c)] for c in mm]) if len(mm) else np.array([], int)
            for mm in members]


def intrachunk_clu(src_ids, sig_ids, label, *, reserve=(0, 1)):
    """Map every source spike's cluster id to its per-chunk unit id.  Reserve ids pass
    through; clusters not signed (reserve / too few spikes / no position) keep fresh
    singleton ids so nothing is silently dropped.  Returns (per-spike ids, n_clusters)."""
    unit_of = {int(sig_ids[k]): int(label[k]) for k in range(len(sig_ids))}
    nid = max(reserve) + 1; remap = {}
    def fresh(key):
        if key not in remap:
            remap[key] = len(remap)
        return remap[key]
    lut = {}
    for c in np.unique(src_ids):
        c = int(c)
        lut[c] = c if c in reserve else (nid + fresh(("U", unit_of[c])) if c in unit_of
                                         else nid + fresh(("S", c)))
    out = np.array([lut[int(c)] for c in src_ids], np.int32)
    return out, int(out.max()) + 1


def _amp_band_partition(newids, child, get_std, top_frac, gap, min_n,
                        sub_cap=300, log=None):
    """Post-linkage amplitude-band partition of every unit (any linkage).

    The stderiv shape gates are near-blind to amplitude, and the 'ms'
    linkage carries no pairwise amplitude gate at all — so same-shape cells
    of different sizes weld on correlation alone (measured: welded units at
    stderiv ncorr 0.92-0.95 with 2.3-2.7x amplitude ratio between their
    atoms' ceilings).  A CEILING is the median best-channel peak-to-peak of
    an atom's top `top_frac` spikes on the RAW standard waveforms: the
    un-adapted top of the adaptation ladder, so it is free of the
    burst-attenuation spread that forces the whole-cluster amp_gate to
    tolerate 3x.  Same-cell ceilings agree within ~1.3x (measured);
    different cells sit >= 2.3x apart.

    Within each unit, anchor atoms (>= min_n spikes) are sorted by log2
    ceiling and CUT wherever the gap between neighbors exceeds `gap` —
    banding, not pairwise ratio, because a mixed unit's ceilings form a
    ladder that chains any transitive pairwise test.  Sub-anchor atoms
    attach to the nearest band.  The most populous band keeps the unit id;
    the rest become new units.  Returns (newids, n_extra_units)."""
    newids = np.asarray(newids, np.int64).copy()
    child = np.asarray(child, np.int64)
    next_id = int(newids.max()) + 1
    n_extra = 0
    for u in np.unique(newids):
        if u <= 1:
            continue                                   # reserves never band
        um = np.flatnonzero(newids == u)
        uch = child[um]
        atoms = np.unique(uch)
        atoms = atoms[atoms > 0]
        if atoms.size < 2:
            continue
        counts = {int(at): int((uch == at).sum()) for at in atoms}
        anchors = [at for at in atoms if counts[int(at)] >= int(min_n)]
        if len(anchors) < 2:
            continue
        ceil_ = {}
        for at in atoms:
            ai = um[uch == at]
            take = ai[:: max(1, ai.size // int(sub_cap))][: int(sub_cap)]
            W = fl.realign(np.asarray(get_std(take), float))
            p2p = (W.max(1) - W.min(1)).max(1)
            k = max(1, int(np.ceil(float(top_frac) * p2p.size)))
            ceil_[int(at)] = float(np.median(np.sort(p2p)[-k:]))
        lc = np.log2(np.maximum([ceil_[int(a_)] for a_ in anchors], 1.0))
        order = np.argsort(lc)
        cuts = np.flatnonzero(np.diff(lc[order]) > float(gap))
        if cuts.size == 0:
            continue
        band_idx = np.zeros(len(order), int)
        for cpos in cuts:
            band_idx[cpos + 1:] += 1
        band_of = {int(anchors[order[p]]): int(band_idx[p]) for p in range(len(order))}
        anchor_lc = {int(anchors[order[p]]): float(lc[order][p]) for p in range(len(order))}
        for at in atoms:
            if int(at) in band_of:
                continue
            l2 = np.log2(max(ceil_[int(at)], 1.0))
            near = min(anchor_lc, key=lambda k2: abs(anchor_lc[k2] - l2))
            band_of[int(at)] = band_of[near]
        bmap = np.array([band_of[int(c2)] for c2 in uch])
        nb = int(band_idx.max()) + 1
        keep = int(np.argmax([(bmap == b2).sum() for b2 in range(nb)]))
        for b2 in range(nb):
            if b2 == keep:
                continue
            newids[um[bmap == b2]] = next_id
            next_id += 1
            n_extra += 1
        if log:
            spans = []
            for b2 in range(nb):
                v = [anchor_lc[k3] for k3 in anchor_lc if band_of[k3] == b2]
                spans.append(f"{2 ** min(v):.0f}-{2 ** max(v):.0f}" if v else "?")
            log(f"amp-band: unit {u} -> {nb} bands (ceilings {' | '.join(spans)})")
    return newids, n_extra


def _residual_recut(newids, get_waves, *, gate="all", dims=4, rounds=2, min_n=40,
                    min_spk=60, alpha=0.01, giqr_thr=0.4, win=10, peak=None,
                    cap=3000, rng=None, log=None):
    """Low-dimensional median-residual KlustaKwik denoising of every unit.

    Per unit (>= min_spk spikes): realign, median template, residual cropped
    to peak +/- win, top `dims` PCA features, one classic-KlustaKwik round.
    The dominant component keeps the unit id; other components >= min_n
    become NEW units; kk's noise bucket and sub-min_n components shed to
    reserve (id 1), the kk-linkage strip convention.  Spikes beyond the
    `cap` subsample are assigned to the nearest component median.  Products
    >= min_spk are re-tested for up to `rounds` total passes (the curator's
    "double round").

    `gate` picks which units are tried: 'all' (default — surveyed on g6,
    54/207 units split, 40 improved GT purity by >2pp and NONE got worse,
    so the acceptance side is the real quality control and the whole sweep
    costs ~30 s), 'dip' (Hartigan dip on the residual PCs < alpha; needs
    diptest, and measured it covers only about half the improvable units —
    a compute saver, not a safety gate), 'giqr' (own-gain IQR > giqr_thr,
    same caveat).  Returns (newids, n_new_units, n_shed)."""
    if not gate:
        return np.asarray(newids, np.int64), 0, 0
    rng = rng or np.random.default_rng(0)
    newids = np.asarray(newids, np.int64).copy()
    next_id = int(newids.max()) + 1
    have_dip = None
    if gate == "dip":
        try:
            import diptest as _dt
            have_dip = _dt
        except ImportError:
            if log:
                log("residual recut: diptest not installed -- gate 'dip' falls back to 'all'")
            gate = "all"
    try:
        from .klustakwik import klustakwik as _kk
        from . import fiber_consolidate as _fc
    except ImportError:
        from klustakwik import klustakwik as _kk
        import fiber_consolidate as _fc
    n_new = n_shed = 0
    queue = [int(u) for u in np.unique(newids) if u > 1]
    passes = {int(u): 0 for u in queue}
    while queue:
        U = queue.pop(0)
        m = np.flatnonzero(newids == U)
        if m.size < int(min_spk) or passes.get(U, 0) >= int(rounds):
            continue
        passes[U] = passes.get(U, 0) + 1
        take = m[:: max(1, m.size // int(cap))][: int(cap)]
        W = fl.realign(np.asarray(get_waves(take), float), iters=1)
        pk = int(peak) if peak is not None else W.shape[1] // 2
        med = np.median(W, 0)
        lo, hi = max(0, pk - int(win)), min(W.shape[1], pk + int(win) + 1)
        R = (W - med)[:, lo:hi, :].reshape(len(W), -1)
        R = R - R.mean(0)
        kdim = min(int(dims), R.shape[1], R.shape[0] - 1)
        F = R @ np.linalg.svd(R, full_matrices=False)[2][:kdim].T
        if gate == "dip":
            if min(have_dip.diptest(np.sort(F[:, j]))[1] for j in range(kdim)) > float(alpha):
                continue
        elif gate == "giqr":
            t = _fc._tpl_terms(med)
            if t is None:
                continue
            _, g = _fc._score_block(W.reshape(len(W), -1), t)
            if float(np.quantile(g, 0.75) - np.quantile(g, 0.25)) <= float(giqr_thr):
                continue
        lk = _kk(F, max_clusters=max(2, min(6, len(F) // (2 * int(min_n)))),
                 min_clusters=2, splits=False, verbose=False,
                 seed=int(rng.integers(2 ** 31)))
        comps = [c for c in np.unique(lk) if c != 0 and (lk == c).sum() >= int(min_n)]
        if len(comps) < 2 and not (len(comps) == 1 and (lk == 0).sum() >= int(min_n)):
            continue                                   # nothing structural to take out
        sizes = [(lk == c).sum() for c in comps]
        dom = comps[int(np.argmax(sizes))]
        cmed = {c: np.median(W[lk == c], 0) for c in comps}
        # Shape-distinctness acceptance: a component whose median matches ANY
        # already-kept component at REGISTERED cosine >= 0.98 (_register:
        # sub-sample alignment, the merge gates' own comparator) is the same
        # shape — kk cutting noise, an alignment-phase axis, or an amplitude
        # sublevel (that axis belongs to the amp-band partition) — and folds
        # back by nearest-median assignment instead of splitting.  All-pairs,
        # not dominant-only, so same-shape SIBLING components merge too.
        # Sub-sample registration matters: phase-split components of one cell
        # measure ~0.92 at integer best-lag but 0.997 registered.  This is
        # what keeps repeated rounds harmless.
        kept = [dom]
        for c in sorted((c for c in comps if c != dom),
                        key=lambda c2: -int((lk == c2).sum())):
            if all(_register(cmed[c], cmed[k], 6, 4)[2] < 0.98 for k in kept):
                kept.append(c)
        comps = kept
        if len(comps) < 2 and (lk == 0).sum() < int(min_n):
            continue
        cmed = {c: cmed[c] for c in comps}
        # assign every unit spike (incl. beyond the subsample) to its nearest
        # component median; spikes nearest to NO component (kk noise pattern)
        # follow the subsample's noise verdict only inside the subsample.
        Wall = fl.realign(np.asarray(get_waves(m), float), iters=1) \
            if m.size > take.size else W
        flat = Wall.reshape(len(Wall), -1)
        D = np.stack([np.linalg.norm(flat - cmed[c].reshape(1, -1), axis=1)
                      for c in comps], 1)
        best = np.asarray(comps)[D.argmin(1)]
        sub_pos = {int(t_): i for i, t_ in enumerate(take)}
        for i, sp in enumerate(m):
            j = sub_pos.get(int(sp))
            if j is not None and lk[j] == 0:
                best[i] = 0                            # subsampled noise verdict wins
        newid_of = {}
        for c in comps:
            if c == dom:
                newid_of[c] = U
            else:
                newid_of[c] = next_id
                next_id += 1
                n_new += 1
        out = np.where(best == 0, 1, 0)
        for c in comps:
            out = np.where(best == c, newid_of[c], out)
        n_shed += int((out == 1).sum())
        newids[m] = out
        if log:
            log(f"residual recut: unit {U} -> {len(comps)} component(s)"
                + (f" + {int((out == 1).sum())} shed" if (out == 1).any() else ""))
        for c in comps:                                # the curator's extra rounds
            v = newid_of[c]
            passes.setdefault(v, passes[U] if v != U else passes[U])
            if passes.get(v, 0) < int(rounds):
                queue.append(v)
    return newids, n_new, n_shed


def main():
    ap = argparse.ArgumentParser(description="Collapse over-split fragments within each "
                                             "chunk into units (stderiv cosine + offset + depth).")
    sy.add_session_args(ap, channels=False, ntotal=False, nsamp=False, nchan=False, sr=False)
    ap.add_argument("--probe", nargs="*", default=None,
                    help="probe file(s) for on-the-fly localization when no fiber-cpos table exists "
                         "(else the probe named in <session>.yaml)")
    ap.add_argument("--cpos-method", default="stderiv")
    ap.add_argument("--cpos-stage", default=None,
                    help="positions (.cpos) stage tag; default follows --clu-stage, else 'refine'")
    ap.add_argument("--clu-method", default=None); ap.add_argument("--clu-stage", default=None)
    ap.add_argument("--chunk-minutes", "--chunk-min", type=float, default=12.0)
    IntrachunkConfig.add_arguments(ap)        # gate/threshold knobs (CLI > env > <session>.yaml > default)
    fcons.add_consolidate_args(ap, _load_gcfg(), stage="INTRA")   # per-spike strip+knn cleanup of the
                                                   # final labels (default off; FK_CONS_* / FK_INTRA_CONS_MODE
                                                   # defaults from the global yaml)
    ap.add_argument("--profile", choices=("default", "recommended"), default="default",
                    help="fallback profile for any intrachunk knob left unset in CLI/env/<session>.yaml: "
                         "'recommended' = the tuned pipeline baseline (cfiber gate, amp-gate 1.1, refrac 1.0, "
                         "pre-merge 0.97, sig-cap 8000); 'default' = the conservative library baseline.")
    ap.add_argument("--off-n-ref", type=float, default=DEFAULT_OFF_NREF,
                    help="SNR-adaptive offset gate: spike count at which --off-thr applies as-is; "
                         "loosens ~1/sqrt(n) below it (recommend ~150). Omit for flat off_thr.")
    ap.add_argument("--off-ceil", type=float, default=DEFAULT_OFF_CEIL,
                    help="cap on the adaptive offset tolerance (default 2.0; ~95%% same-neuron knee).")
    # --iter (dest n_iter) is an IntrachunkConfig knob (config.py) so --profile recommended / the
    # exp config can carry it; it is added by IntrachunkConfig.add_arguments above.
    ap.add_argument("--split-min-sil", type=float, default=0.12, help="ms linkage: min silhouette to accept a split.")
    ap.add_argument("--split-min-n", type=int, default=40, help="ms linkage: min spikes per split sub-unit.")
    ap.add_argument("--var-env-mult", type=float, default=3.0,
                    help="dynamic linkage: single-unit variance envelope = this * median fragment variance; "
                         "blocks merges that push a unit's spread past it (permits the growth de-fragmentation "
                         "needs, caps over-growth).")
    ap.add_argument("--ccg-thr", type=float, default=1e9,
                    help="dynamic linkage: max cross-CCG refractory ratio to admit a merge.  DEFAULT OFF "
                         "(1e9): a simple refractory-dip requirement is WRONG-SIGNED for de-fragmentation -- "
                         "same-neuron over-split fragments (time-shift dups, and amplitude-splits of bursting "
                         "cells whose spikes attenuate through the burst) show a short-lag cross-CCG PEAK, not "
                         "a dip, so a low threshold rejects true merges (g5: collapses 1243->1850).  Left as "
                         "scaffolding; a correct temporal term needs duplicate-coincidence vs distinct-co-activity.")
    ap.add_argument("--ccg-win", type=float, default=2.0, help="dynamic linkage: cross-CCG refractory half-window (ms).")
    ap.add_argument("--cfiber-thr", type=float, default=None,
                    help="gate='cfiber' shape-distance threshold; default None self-calibrates from "
                         "per-fragment split-half nulls at --cfiber-q.")
    ap.add_argument("--min-n", type=int, default=DEFAULT_MIN_N)
    ap.add_argument("--boundary-minutes", type=float, default=3.0, help="half-window (min) of straddling spikes for the overlap backbone anchor (--emit-units)")
    ap.add_argument("--backbone-std-cos", type=float, default=0.75,
                    help="STANDARD median-template cosine a backbone pair must also clear (--emit-units). The "
                         "stderiv boundary match is near-blind to depth/amplitude; this co-gate on the raw axis "
                         "rejects the different-unit anchors it lets through. 0 disables.")
    ap.add_argument("--backbone-warp", type=float, default=None,
                    help="optional Omlor-Giese group-delay coherence a backbone pair must also clear. OFF by "
                         "default: on octrodes most units span <=2 channels so group-delay is degenerate "
                         "(non-discriminative). Set only if energy spreads over >=3 channels.")
    ap.add_argument("--out-stage", default=None, help="output .clu stage (default: <clu-stage>_intrachunk)")
    ap.add_argument("--emit-units", action="store_true", help="also write a <...>.units.npz unit-signature table for fiber-link")
    ap.add_argument("--no-provenance", dest="provenance", action="store_false", default=True,
                    help="skip the .merge.tsv per-merge provenance sidecar (default: write it)")
    cfgmod.apply_profile_knobs(ap, "fiber-intrachunk")     # the knobs fiber-pipeline passes as flags: a run by hand reads them too
    cfgmod.check_choice_defaults(ap)
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-intrachunk")
    a = ap.parse_args()

    cfg = sy.resolve_session_params(a.session, a.group, require=("ntotal", "sr"))
    isec = sy.pipeline_section(a.session, "intrachunk")             # <session>.yaml fiber_kit.intrachunk
    IntrachunkConfig.resolve(a, os.environ, isec, profile=a.profile).apply_to(a)   # CLI > env > <session>.yaml > profile
    base = cfg.base; elec = a.group; sr = float(cfg.sr)
    nsamp = int(cfg.nsamp); nch = int(cfg.nchan)
    clu_method = a.clu_method if a.clu_method is not None else a.cpos_method
    # positions and labels default to the SAME stage: set either --clu-stage or --cpos-stage and both follow
    cpos_stage = a.cpos_stage if a.cpos_stage is not None else (a.clu_stage if a.clu_stage is not None else "refine")
    a.cpos_stage = cpos_stage
    clu_stage = a.clu_stage if a.clu_stage is not None else cpos_stage
    out_stage = a.out_stage if a.out_stage is not None else (f"{clu_stage}_intrachunk" if clu_stage else "intrachunk")

    _, src = nio.read_clu_at(base, elec, variant=clu_method, tag=clu_stage)
    res = nio.read_res(base, elec)
    try:                                  # consume the .clu/.clc/.clp triple if the source sort emitted one
        from .fiber_refiberize import FiberHierarchy
        hier = FiberHierarchy.load(base, elec, variant=clu_method, tag=clu_stage)
    except FileNotFoundError:
        hier = None                       # flat .clu source (legacy) -> output stays flat
    except Exception as e:  # noqa: BLE001 -- reported, then flat: the sort itself is still usable
        hier = None
        _log(f"WARNING: the source .clc/.clp cannot be read ({e}); the output is a FLAT .clu and the "
             "atom hierarchy of the source is not carried")

    def _emit(newids):
        """Write the result and return its number of distinct ids (the .clu header).  With a source
        triple, PRESERVE+re-parent atoms so the intrachunk merge lands in the hierarchy atomically
        with link (parent owns its merged set of children, unmergeable via FiberHierarchy.split_parent).  intrachunk is per-chunk, so an atom whose
        spikes straddle a chunk boundary is SPLIT into per-chunk children first -- and the child
        key below also carries the FINAL UNIT, so each child sits in exactly one unit even under a
        per-spike labeling ('ms' linkage, or the consolidation pass) while the source atom remains
        recoverable for diagnosis."""
        newids = np.asarray(newids, np.int64)
        if a.amp_band_gap > 0 and hier is not None:
            # Post-linkage amplitude-band partition: split units whose atoms'
            # top-cohort CEILINGS (raw standard waveforms) fall in separated
            # amplitude bands -- the correlation gates are stderiv-blind to
            # amplitude and 'ms' has no pairwise amplitude gate at all.
            try:
                _std, _ = nio.open_spk(base, elec, nsamp, nch, prefer=["standard"])
            except FileNotFoundError:
                _std = None
            if _std is None:
                _log("amp-band partition: no .spk.standard on disk -- gate inert")
            else:
                newids, n_extra = _amp_band_partition(
                    newids, hier.child, lambda ix: _std[np.asarray(ix)],
                    a.amp_band_top, a.amp_band_gap, a.amp_band_min, log=_log)
                if n_extra:
                    _log(f"amp-band partition: {n_extra} amplitude-band split(s) "
                         f"(gap {a.amp_band_gap} log2, top {a.amp_band_top:.0%}, "
                         f"anchor >= {a.amp_band_min} spk)")
        if a.recut_gate:
            # Per-unit median-residual KlustaKwik denoise (curator's recipe:
            # low-dimensional residual features, one or two rounds).
            newids, n_rc, n_sh = _residual_recut(
                newids, lambda ix: spkD[np.asarray(ix)], gate=a.recut_gate,
                dims=a.recut_dims, rounds=a.recut_rounds, min_n=a.recut_min_n,
                min_spk=a.recut_min_spk, alpha=a.recut_alpha, giqr_thr=a.recut_giqr,
                win=a.kk_win, peak=getattr(cfg, "peak", None), log=None)
            if n_rc or n_sh:
                _log(f"residual recut ({a.recut_gate}): {n_rc} new unit(s), "
                     f"{n_sh} spike(s) shed to reserve")
        if a.cons_mode != "off":
            # Per-spike cleanup of the finished labels: the Klusters template strip +
            # knn-peel (fiber_consolidate), per chunk, reserves (0,1) untouched.
            mode, strip_kw, knn_kw = fcons.kwargs_from_args(a)
            chid_c = (res.astype(float) / sr / 60.0 / a.chunk_minutes).astype(np.int64)
            newids, _ = fcons.consolidate(lambda ix: spkD[np.asarray(ix)].astype(np.float32),
                                          newids, chid_c, mode=mode, exclude=(0, 1),
                                          strip_kw=strip_kw, knn_kw=knn_kw, log=_log,
                                          tag="intrachunk consolidate")
        out_path = nio.session_path(base, "clu", elec, variant=clu_method, tag=out_stage)
        if hier is None:
            nio.write_clu_file(out_path, newids)
            return nio.clu_header(out_path, newids)
        from .fiber_refiberize import FiberHierarchy as _FH
        ch = np.asarray(hier.child, np.int64); nid = np.asarray(newids)
        chid_sp = (res.astype(float) / sr / 60.0 / a.chunk_minutes).astype(np.int64)
        nz = ch > 0
        uk, inv = np.unique(np.stack([ch[nz], chid_sp[nz], nid[nz]], 1), axis=0, return_inverse=True)
        newchild = np.zeros(len(ch), np.int64); newchild[nz] = inv + 1     # per-(atom,chunk,unit) child
        newpar = {}
        for cid in np.unique(newchild[newchild > 0]):
            sp = int(np.flatnonzero(newchild == cid)[0]); newpar[int(cid)] = int(nid[sp])
        _FH(newchild, newpar).save(base, elec, variant=clu_method, tag=out_stage, backup=False)
        _log(f"intrachunk hierarchy: {len(newpar)} per-chunk atoms -> "
             f"{len(set(newpar.values()))} units (.clu/.clc/.clp)")
        return nio.clu_header(out_path, newids)

    spkD, _ = nio.open_spkD(base, elec, nsamp, nch, prefer=clu_method)   # returns (memmap, path)
    tbl = nio.session_path(base, "cpos", elec, variant=a.cpos_method, tag=a.cpos_stage) + ".clusters.npz"
    def _load_positions():
        # positions are only needed by the signature-based gates (build_signatures); the 'ms'
        # dynamic merge+split path is purely waveform-based and needs none.  Load the fiber-cpos
        # table if it exists; otherwise compute (x0,y0,z0,A) on the fly with the canonical
        # fiber-cpos localizer so intrachunk can run directly on a sort that never went through the
        # fiber-cpos stage (e.g. the fiber-stochastic triplet), without a precomputed .clusters.npz.
        if os.path.exists(tbl):
            z = np.load(tbl)
            return {int(c): (float(x), float(y), float(zz), float(A))
                    for c, x, y, zz, A in zip(z["clu"], z["x0"], z["y0"], z["z0"], z["A"])}
        from . import fiber_cpos as fcp, fiber_localize as loc
        probe = getattr(a, "probe", None) or cfg.get("probe")
        if not probe:
            raise SystemExit("fiber-intrachunk: no fiber-cpos table and no probe geometry to compute one: "
                             "run fiber-cpos first, or name a probe in <session>.yaml / pass --probe")
        xy = loc.load_geometry(probe, cfg["channels"])
        per = fcp.localize_clusters(lambda idx: spkD[idx].astype(float), src, xy)
        _log(f"intrachunk: no .cpos table at {tbl}; localised {len(per)} clusters on the fly")
        return {c: (u["x0"], u["y0"], u["z0"], u["A"]) for c, u in per.items()}

    pos = None                                           # lazily loaded only where a gate needs it

    _m = fl.build_masks(nsamp, cfg.peak)                  # peak-relative realign window for this nSamples
    if a.linkage == "ms":                                  # unified dynamic merge+split (per-spike; no sig needed)
        sigma = fg.DEFAULT_SMOOTH_SIGMA; res_s = res.astype(float) / sr
        chid = (res_s / 60.0 / a.chunk_minutes).astype(int)
        out_lab = np.ones(len(res), int); nxt = 2          # reserve id 1 for too-small / unsigned
        for ch in np.unique(chid):
            sel = np.flatnonzero((chid == ch) & (src.astype(np.int64) > 1))
            if len(sel) < 2 * a.min_n:
                continue
            rw = fg.mutual_center_spikes(fg.denoise(fl.realign(spkD[sel].astype(float), _m.realign_lo, _m.realign_hi), sigma))
            lab = dynamic_merge_split(rw, res_s[sel], src[sel].astype(int), _m.full, sr=sr,
                        cos_thr=a.cos_thr, off_thr=a.off_thr, depth_gate=max(1.0, a.depth_gate / 20.0),
                        var_env_mult=a.var_env_mult, split_min_sil=a.split_min_sil, split_min_n=a.split_min_n)
            out_lab[sel] = lab + nxt; nxt += int(lab.max()) + 1
        out_path = nio.session_path(base, "clu", elec, variant=clu_method, tag=out_stage)
        ncl = _emit(out_lab)
        _log(f"merge+split over {len(np.unique(chid)):,} chunks → "
             f"{len(np.unique(out_lab[out_lab > 1])):,} per-chunk units (per-spike labeling)")
        _log(f"wrote {out_path}   ({ncl:,} clusters incl reserve)")
        return
    if a.linkage == "kk":                                 # MW-cluster then median-residual KlustaKwik, per chunk
        import importlib
        kk = importlib.import_module("fiber_kit.klustakwik")
        from scipy.cluster.hierarchy import linkage as _linkage, fcluster as _fcluster
        from scipy.spatial.distance import pdist as _pdist
        # Three-stage within-chunk consolidation that CANNOT pool distinct neurons:
        #  (A) FOLD the many tiny atoms into the fold: fiber_stochastic emits mostly tiny atoms (g5: median
        #      2 spikes, 80% < 20 spikes) whose own median waveform is too noisy to group -- so assign each
        #      small atom (< kk_big spikes) to the nearest BIG atom by windowed median-waveform cosine, but
        #      ONLY if that best match >= kk_fold_thr; else send it to the reserve (id 1).  The cosine gate
        #      is the reject option a plain Mahalanobis assignment lacks: a tiny fragment of a real cell
        #      folds in, a tiny distinct/noise atom that matches nothing stays out (validated: this brings
        #      the singles into the fold and kills the over-split while holding 0% distinct-atom false-merge,
        #      where a seeded-CEM assignment over-merged 15-95%).
        #  (B) cluster the (big + folded) atoms' MEDIAN WAVEFORMS (windowed +-kk_win, all channels) by
        #      complete-linkage on cosine distance, cut at 1-cos = kk_mw_thr.  Complete linkage + a cosine
        #      wall means atoms only group if EVERY pair of medians is near-identical, so different cells
        #      (which differ in median shape) never merge.
        #  (C) within each MW group, split with KlustaKwik on the MEDIAN-RESIDUAL waveform (spike minus group
        #      median, same window) reduced to kk_dims PCs -- subtracting the shared median isolates the
        #      between-cell deviation, so a group still holding two cells splits cleanly.
        # A little over-splitting is intended (curation reunites; under-merge is the safe failure mode).
        win = int(a.kk_win); w0, w1 = cfg.peak - win, cfg.peak + win + 1
        res_s = res.astype(float) / sr
        chid = (res_s / 60.0 / a.chunk_minutes).astype(int)
        out_lab = np.ones(len(res), int); nxt = 2          # reserve id 1 for too-small / unmatched

        def _mw(ids):                                      # unit-norm windowed median waveform of a spike set
            W = fl.realign(spkD[ids[:250]].astype(float), _m.realign_lo, _m.realign_hi)[:, w0:w1, :]
            v = np.median(W, 0).reshape(-1); return v / (np.linalg.norm(v) + 1e-9)

        def _split_mrkk(gi):                               # median-residual KlustaKwik within one MW group
            if len(gi) < 2 * a.min_n:
                return np.zeros(len(gi), int)
            W = fl.realign(spkD[gi].astype(float), _m.realign_lo, _m.realign_hi)[:, w0:w1, :].reshape(len(gi), -1)
            R = W - np.median(W, 0)                        # median residual
            Rc = R - R.mean(0)
            _, _, Vt = np.linalg.svd(Rc, full_matrices=False)
            d = a.kk_dims if 0 < a.kk_dims < Rc.shape[1] else Rc.shape[1]
            return kk.klustakwik(Rc @ Vt[:d].T, min_size=a.kk_min_size)

        n_fold = n_reserve = 0
        for ch in np.unique(chid):
            sel = np.flatnonzero((chid == ch) & (src.astype(np.int64) > 1))
            if len(sel) < 2 * a.min_n:
                continue
            lab_in = src[sel].astype(int)
            sizes = {int(c): int((lab_in == c).sum()) for c in np.unique(lab_in)}
            bigs = [c for c, n in sizes.items() if n >= a.kk_big]
            if len(bigs) < 1:                              # no big atoms to fold into -> pass through as-is
                for c in sizes:
                    out_lab[sel[lab_in == c]] = nxt; nxt += 1
                continue
            # (A) fold small atoms into nearest big by gated MW cosine
            bigMW = np.array([_mw(sel[lab_in == b]) for b in bigs])
            fold = lab_in.copy()                           # per-spike atom id after folding
            for c, n in sizes.items():
                if n >= a.kk_big:
                    continue
                ci = np.flatnonzero(lab_in == c)
                cos = bigMW @ _mw(sel[ci]); k = int(cos.argmax())
                if cos[k] >= a.kk_fold_thr:
                    fold[ci] = bigs[k]; n_fold += 1        # matches a big cell -> fold in
                else:
                    fold[ci] = -1; n_reserve += 1          # matches nothing -> reserve
            out_lab[sel[fold < 0]] = 1                     # reserved small atoms -> reserve id 1
            atoms = list(bigs)                      # group only the big (+ folded) atoms
            if len(atoms) < 2:                             # single big atom: still split it
                gi_local = np.flatnonzero(fold == atoms[0])
                sub = _split_mrkk(sel[gi_local])
                for s in np.unique(sub):
                    out_lab[sel[gi_local[sub == s]]] = nxt; nxt += 1
                continue
            # (B) MW clustering (complete-linkage cosine) of the big/folded atoms
            MW = np.array([_mw(sel[fold == b]) for b in atoms])
            Z = _linkage(_pdist(MW, metric="cosine"), method="complete")
            grp_id = _fcluster(Z, t=a.kk_mw_thr, criterion="distance")
            atom_grp = {atoms[i]: int(grp_id[i]) for i in range(len(atoms))}
            grp = np.array([atom_grp.get(int(c), -1) for c in fold])
            # (C) MR-KK split within each MW group
            for g in np.unique(grp):
                if g < 0:
                    continue                               # reserved spikes already set to id 1
                gi_local = np.flatnonzero(grp == g)
                sub = _split_mrkk(sel[gi_local])
                for s in np.unique(sub):
                    out_lab[sel[gi_local[sub == s]]] = nxt; nxt += 1
        n_strip = 0
        if a.kk_strip:
            # Per-channel POLYNOMIAL-COEFFICIENT contamination strip.  Fitting each spike's per-channel
            # waveform (windowed +-kk_win) with a low-order Legendre polynomial smooths away the per-sample
            # stderiv noise into a few stable coefficients -- so a clean spike stays near the unit's median
            # in coefficient space while a spike from a co-located different cell deviates in the low-order
            # SHAPE coefficients on the channel(s) where the cells differ.  A spike is stripped (-> reserve,
            # id 1) if its per-channel coefficient vector is a robust-z outlier (> kk_strip_z on any of the
            # DEG+1 coeffs, MAD-scaled) on more than kk_strip_maxbad signal channels.  Raw per-sample
            # correlation/band strips could NOT do this (individual stderiv waveforms self-correlate ~0.6,
            # so clean spikes look as 'off' as contaminants); the polynomial fit is what beats that floor.
            # Validated on the pooled small-atom units: keeps ~100% of clean units usable (median ~83% of
            # their spikes, none reduced below viability) while cleaning most contaminated units; barely
            # touches the already-clean big-atom units (~88% kept).  On by default.
            for u in np.unique(out_lab):
                if u <= 1:
                    continue
                ui = np.flatnonzero(out_lab == u)
                if len(ui) < max(3 * a.min_n, 30):         # too small to estimate a stable per-channel band
                    continue
                Wu = fl.realign(spkD[ui].astype(float), _m.realign_lo, _m.realign_hi)      # (n,T,C)
                coef = fl.legendre_coeffs(Wu, a.kk_strip_deg, w0, w1)           # (n, deg+1, C)
                med = np.median(coef, 0); mad = np.median(np.abs(coef - med), 0) + 1e-9
                sig = np.ptp(med, 0) >= 0.05 * np.abs(med).max()               # (C,) real-signal channels
                bad = np.zeros((len(ui), Wu.shape[2]), bool)
                for ch in np.flatnonzero(sig):
                    z = np.abs(coef[:, :, ch] - med[:, ch]) / mad[:, ch]        # (n, deg+1)
                    bad[:, ch] = z.max(1) > a.kk_strip_z
                drop = bad.sum(1) > a.kk_strip_maxbad
                if drop.any() and (~drop).sum() >= a.min_n:                     # keep the unit viable
                    out_lab[ui[drop]] = 1; n_strip += int(drop.sum())
        out_path = nio.session_path(base, "clu", elec, variant=clu_method, tag=out_stage)
        ncl = _emit(out_lab)
        _log(f"MW-cluster + median-residual KlustaKwik over {len(np.unique(chid)):,} chunks → "
             f"{len(np.unique(out_lab[out_lab > 1])):,} per-chunk units "
             f"({n_fold:,} small atoms folded, {n_reserve:,} reserved"
             + (f", {n_strip:,} spikes stripped" if a.kk_strip else "") + "; over-split for curation)")
        _log(f"wrote {out_path}   ({ncl:,} clusters incl reserve)")
        return
    feats = "cfiber" if a.gate == "cfiber" else ("wave" if a.gate in ("mmd", "kcov") else None)
    celltype = None
    if a.off_thr_int is not None or a.off_thr_pyr is not None:   # dual gate: classify fragments from RAW templates
        raw_spk, _ = nio.open_spk(base, elec, nsamp, nch, prefer=["standard"])
        _src = src.astype(np.int64); _rng = np.random.default_rng(0); celltype = {}
        for _c in np.unique(_src):
            if _c <= 1: continue
            _ci = np.flatnonzero(_src == _c)
            if len(_ci) < a.min_n: continue
            if len(_ci) > 2000: _ci = _rng.choice(_ci, 2000, replace=False)
            _rt = np.asarray(raw_spk[np.sort(_ci)], float).mean(0)
            celltype[int(_c)] = 1 if fg.classify_celltype(_rt, sr) == "int" else 0
        _log(f"dual gate: cell-typed {len(celltype)} fragments "
             f"({sum(v==1 for v in celltype.values())} int / {sum(v==0 for v in celltype.values())} pyr)")
    if pos is None:                                       # signature gates need positions; ms path skipped this
        pos = _load_positions()
    sig = build_signatures(spkD, src.astype(np.int64), res.astype(float) / sr, pos,
                           chunk_min=a.chunk_minutes, min_n=a.min_n, celltype=celltype,
                           feats=feats, peak=cfg.peak, sig_cap=a.sig_cap,
                           realign_lohi=(_m.realign_lo, _m.realign_hi), cfiber_null=a.cfiber_null)
    cfiber_win = _cfiber_win(nsamp, cfg.peak); cfiber_thr = a.cfiber_thr
    if a.gate == "cfiber" and cfiber_thr is None:
        nulls = sig.get("shape_null", np.array([])); nulls = nulls[np.isfinite(nulls)]
        cfiber_thr = float(np.quantile(nulls, a.cfiber_q)) if nulls.size else np.inf
        floored = max(cfiber_thr, a.cfiber_thr_floor) if a.cfiber_thr_floor > 0 else cfiber_thr
        _log(f"cfiber gate: shape_thr self-calibrated to {cfiber_thr:.3f}"
             + (f" → floored {floored:.3f}" if floored != cfiber_thr else ""))
        _det("null", f"split-half '{a.cfiber_null}' · q={a.cfiber_q} · n={nulls.size:,}")
        cfiber_thr = floored
    band_thr = a.band_thr
    if a.gate == "band" and band_thr is None:
        band_thr = 0.5
    if a.gate == "band" and a.linkage == "dynamic":
        raise SystemExit("fiber-intrachunk: gate='band' is supported with complete linkage only")
    pre = None
    if getattr(a, "pre_merge_cos", 0.0) and a.pre_merge_cos > 0.0:
        pre = pre_merge_obvious(sig, pre_cos=a.pre_merge_cos, off_thr=a.off_thr, depth_gate=a.depth_gate,
                                off_n_ref=a.off_n_ref, off_ceil=a.off_ceil, sr=sr,
                                var_env_mult=a.var_env_mult, ccg_thr=a.ccg_thr, ccg_win_ms=a.ccg_win)
        sig_run = _collapse_sig(sig, pre)
        _log(f"pre-merge: {len(sig['ids']):,} → {len(sig_run['ids']):,} fragments  "
             f"(mutual-NN cosine ≥ {a.pre_merge_cos:.3f})")
    else:
        sig_run = sig
    if a.linkage == "dynamic":
        label = group_intrachunk_dynamic(sig_run, cos_thr=a.cos_thr, off_thr=a.off_thr, depth_gate=a.depth_gate,
                    off_n_ref=a.off_n_ref, off_ceil=a.off_ceil, gate=a.gate,
                    cfiber_thr=cfiber_thr, cfiber_win=cfiber_win, sr=sr,
                    var_env_mult=a.var_env_mult, ccg_thr=a.ccg_thr, ccg_win_ms=a.ccg_win,
                    align_lag=a.align_lag, align_upsample=a.align_upsample, amp_gate=a.amp_gate)
    else:
        label = group_intrachunk_iter(sig_run, max_iter=a.n_iter, cos_thr=a.cos_thr, off_thr=a.off_thr, depth_gate=a.depth_gate,
                                 off_n_ref=a.off_n_ref, off_ceil=a.off_ceil,
                                 gate=a.gate, cfiber_thr=cfiber_thr, cfiber_win=cfiber_win, band_thr=band_thr,
                                 refrac_ceiling=a.refrac_ceiling, warp_thr=a.warp_thr, warp_resid_thr=a.warp_resid_thr,
                                 off_thr_int=a.off_thr_int, off_thr_pyr=a.off_thr_pyr,
                                 align_lag=a.align_lag, align_upsample=a.align_upsample, amp_gate=a.amp_gate)
    if pre is not None:
        label = np.asarray(label)[pre]                    # super-node label -> per original fragment
    newids, _ = intrachunk_clu(src, sig["ids"], label)
    out_path = nio.session_path(base, "clu", elec, variant=clu_method, tag=out_stage)
    ncl = _emit(newids)
    if a.provenance:                       # per-merge gate-score sidecar for overmerge diagnosis
        try:
            from . import fiber_provenance as _fp
            lab = np.asarray(label); ids = np.asarray(sig["ids"]); nn = np.asarray(sig["n"], float)
            y0s = np.asarray(sig["y0"], float); chs = np.asarray(sig["chunk"]); tm = sig["template"]
            tims = sig.get("times")
            _ml = _fp.MergeLog()
            for u in np.unique(lab):
                mem = np.flatnonzero(lab == u)
                if len(mem) < 2:
                    continue
                p = mem[int(np.argmax(nn[mem]))]             # representative = highest-count fragment
                for m in mem:
                    if m == p:
                        continue
                    ta = (np.asarray(tims[p], float) * sr) if tims is not None else None
                    tb = (np.asarray(tims[m], float) * sr) if tims is not None else None
                    sc = _fp.score_pair(tm[p], tm[m], sr=sr, pos_a=float(y0s[p]), pos_b=float(y0s[m]),
                                        times_a=ta, times_b=tb)
                    _ml.edge("intrachunk", int(chs[m]), int(ids[p]), int(ids[m]), int(nn[m]), sc)
            mp = out_path + ".merge.tsv"; _ml.write(mp)
            _log(f"provenance: {len(_ml)} intrachunk merge edges → {mp.split('/')[-1]}")
        except Exception as e:
            _log(f"provenance: skipped ({e})")
    nunits = len(np.unique(label))
    _log(f"{len(sig['ids']):,} signed fragments over {len(np.unique(sig['chunk']))} chunks "
         f"→ {nunits:,} per-chunk units")
    _log(f"wrote {out_path}   ({ncl:,} clusters incl reserve+singletons)")
    if a.emit_units:
        units = aggregate_units(sig, label)
        mspk = member_spike_index(src.astype(np.int64), units["members"])
        raw_bb, _ = nio.open_spk(base, elec, nsamp, nch, prefer=["standard"])  # standard co-gate for the backbone
        bb, D = overlap_backbone(units, mspk, spkD, res.astype(float) / sr,
                                 chunk_min=a.chunk_minutes, half_window=a.boundary_minutes,
                                 raw_waves=raw_bb, std_cos_thr=a.backbone_std_cos,
                                 warp_thr=a.backbone_warp)
        dch = np.array(sorted(D)); dum = np.array([D[c] for c in dch], float)
        upath = out_path + ".units.npz"
        npz_safe.savez(upath, compressed=False, **units_arrays(units),
                       backbone=np.array(bb, int).reshape(-1, 2), drift_chunks=dch, drift_um=dum)
        _log("wrote")
        _det("units", f"{upath}   ({nunits:,} signatures · {len(bb):,} backbone anchors · "
                      f"drift {dum.min():.0f}..{dum.max():.0f} um)")


if __name__ == "__main__":
    main()
