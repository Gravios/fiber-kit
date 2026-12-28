# ════════════════════════════════════════════════════════════════════════════
#  fiber_realign.py — per-spike fiber-template offsets and .res time correction.
#
#  Each spike's waveform is aligned to the template of the unit it belongs to by
#  multichannel cross-correlation (integer lag within +-max_shift), refined to
#  sub-sample resolution by a parabola through the correlation peak.  The per-spike
#  offset (in samples; the "fiber template offset") is saved, and the .res spike
#  times are corrected by the rounded integer part:  res_corrected = res + round(off).
#
#  The template is recomputed from the aligned spikes and the alignment repeated a
#  couple of rounds so it converges; units with too few spikes are left untouched
#  (their template is too noisy to anchor an alignment).
#
#  This both removes residual detection jitter and — importantly after re-linking —
#  forces every spike of a merged unit onto ONE canonical template, so a unit built
#  from fibers detected against different per-chunk references gets a single
#  consistent spike-time convention.  Where the extractor already peak-aligned the
#  spikes, the offsets are correctly small (mostly 0, +-1); the tool still writes
#  them and the corrected .res so the convention is explicit and reproducible.
# ════════════════════════════════════════════════════════════════════════════
import contextlib
import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
try:
    from .cores import workers
    from .usage import UsageError
except ImportError:                                   # run as a script
    from cores import workers
    from usage import UsageError

_LP = "\u25b8 fiber-realign"
def _log(m=""): print(f"{_LP} \u00b7 {m}" if m else _LP)
def _det(k, v, w=8): print(f"{' ' * (len(_LP) + 3)}{k:<{w}} {v}")

try:
    from . import fiber_chunks as _fch
except ImportError:
    import fiber_chunks as _fch
try:
    from . import neuro_io as nio
except ImportError:
    import neuro_io as nio
try:
    from . import fiber_lib as fl
except ImportError:
    import fiber_lib as fl
try:
    from . import session_yaml as sy
except ImportError:
    import session_yaml as sy
try:
    from . import fiber_stderiv as fst
except ImportError:
    import fiber_stderiv as fst
try:
    from . import config as cfgmod
except ImportError:
    import config as cfgmod
try:
    from . import fiber_pca as fpca
except ImportError:
    import fiber_pca as fpca


def _read_clu(path):
    nclu, ids = nio.read_clu_file(path)
    return nclu, ids                                    # nClusters, per-spike ids


def _parse_clu_variant_tag(clu_path, base, group):
    """Infer (variant, tag) from a clu path <base>.clu[.<variant>].<group>[.<tag>] so the realign
    outputs ADHERE to the sort that was passed in (e.g. stderiv / refine) instead of defaulting to
    standard.  Returns ('', '') if the name doesn't parse."""
    import os
    name = os.path.basename(str(clu_path))
    pre = f"{os.path.basename(str(base))}.clu."
    if not name.startswith(pre):
        return "", ""
    toks = name[len(pre):].split(".")
    g = str(group)
    if g not in toks:
        return "", ""
    gi = toks.index(g)
    return ".".join(toks[:gi]), ".".join(toks[gi + 1:])


def _upsample_spline(W, factor):
    """Cubic-spline upsample waveforms (n, T, C) along the sample axis by `factor`,
    returning (n, factor*(T-1)+1, C).  Used to align on a finer grid (factor=2 -> half-
    sample lags) for better template matching; the committed .res is rounded back to
    whole original samples afterwards."""
    from scipy.interpolate import CubicSpline
    n, T, C = W.shape
    t = np.arange(T)
    tu = np.linspace(0.0, T - 1, factor * (T - 1) + 1)
    return CubicSpline(t, np.asarray(W, np.float64), axis=1)(tu).astype(np.float32)


def _lround(x):
    """C lround: round half away from zero (Python's round() is banker's)."""
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def rms_recenter_shift(energy, peak, rmin=0.4):
    """Klusters' --recenter-rms group shift (libklustersshared realign_center::circularRecenterShift):
    circular weighted mean of the per-sample energy profile; when its mean resultant length R >= rmin
    the minimal signed circular shift (roll convention new[t] = old[(t+shift)%T]) that puts the centroid
    on `peak`, else 0.  Returns (shift, centroid, R, applied)."""
    e = np.asarray(energy, np.float64); T = e.size
    th = 2.0 * np.pi * np.arange(T) / T
    W = e.sum(); C = (e * np.cos(th)).sum(); S = (e * np.sin(th)).sum()
    rlen = float(np.hypot(C, S) / W) if W > 0 else 0.0
    if rlen < rmin:
        return 0, 0.0, rlen, False
    c = np.arctan2(S, C)
    if c < 0:
        c += 2.0 * np.pi
    c *= T / (2.0 * np.pi)
    d = np.fmod(c - peak, T)
    if d > T / 2.0:
        d -= T
    if d < -T / 2.0:
        d += T
    return _lround(d), float(c), rlen, True


def realign_kernel_weights(kernel, width, pk, T, templ=None):
    """Klusters' correlation window (klustersdoc_realign.cpp realignKernelWeights): per-sample weights
    w[s] in the template's frame (its peak at `pk`).  gauss: exp(-((s-pk)/(width/2))^2/2); hann: the raised
    cosine over [pk-width, pk+width], 0 outside; template: the channel-summed energy of `templ` (T, C),
    3-sample box smoothed, / max, floored at 0.02.  None / 'none' -> None (the whole window)."""
    if not kernel or kernel == "none":
        return None
    if kernel == "template":
        if templ is None:
            raise ValueError("the template kernel needs the template")
        e = (np.asarray(templ, np.float64) ** 2).sum(1)
        w = np.array([e[max(0, s - 1):s + 2].mean() for s in range(T)])
        if not w.max() > 0:
            return None
        return np.maximum(0.02, w / w.max()).astype(np.float64)
    hw = float(max(1, int(width)))
    d = np.arange(T, dtype=np.float64) - float(pk)
    if kernel == "gauss":
        return np.exp(-0.5 * (d / (hw / 2.0)) ** 2)
    if kernel == "hann":
        return np.where(np.abs(d) <= hw, 0.5 * (1.0 + np.cos(np.pi * d / hw)), 0.0)
    if kernel == "hamming":
        return np.where(np.abs(d) <= hw, 0.54 + 0.46 * np.cos(np.pi * d / hw), 0.0)
    raise ValueError(f"unknown realign kernel '{kernel}' (none, gauss, hann, hamming, template)")


ALIGN_ROWS = 1024       # spikes of a unit aligned at once: their windows fit a core's own cache


def klusters_offsets(spk, labels, peak, max_shift=None, iters=2, min_n=20,
                     min_score=0.70, upsample=1, noise_label=0, recenter=False, rmin=0.4,
                     kernel=None, kernel_width=None, jobs=1):
    """Klusters-faithful per-spike realignment: KlustersDoc::realignSpikes (klustersdoc_realign.cpp)
    around the libklustersshared kernel (realign_xcorr_omp.cpp), step for step.  Per unit, up to
    `iters` times:

      * template = MEAN of the currently-aligned spikes, the int64 sum divided by n and truncated toward
        zero (Klusters' int16 template);
      * pre-roll it CIRCULARLY so its summed-|amplitude| peak sample (argmax_s Sigma_ch |tmpl[s,ch]|,
        first maximum) lands on `peak` -- the 0-BASED peak, i.e. Klusters' peakSampleIndex - 1;
      * score every currently-aligned spike over integer lags in [-max_shift, max_shift] by normalized
        cross-correlation with a FULL-window CIRCULAR shift and a constant full-energy denominator,

            score(L) = Sigma_ch Sigma_s tmpl[s,ch] * spike[(s+L) % T, ch] / sqrt(E_tmpl * E_spike)

        in float32, first maximum wins; a spike whose best score is below `min_score` is not moved this
        pass;
      * roll the moved spikes and add the lag to their CUMULATIVE shift (so the total can exceed
        max_shift over the passes, as in Klusters); stop when nothing moves.

    recenter=True adds Klusters' realign mode 2 (--recenter-rms): after the passes, the whole unit is
    shifted so the circular centroid of its channel-summed energy lands on `peak`, unless the profile's
    mean resultant length is below `rmin` (energy not single-lobed) -- rms_recenter_shift.

    kernel / kernel_width: Klusters' correlation window (--kernel gauss|hann|template, --kernel-width;
    realign_kernel_weights).  Under a window the score is the correlation of the template with the part of
    the spike the window admits, normalized by THAT part's energy at each lag (xcorr_omp_compute_weighted),
    so a second spike in the window -- a collision -- neither feeds the score nor its normalization; a lag
    with no energy under the window is skipped.  kernel_width None = max(2, pk // 2) (Klusters' automatic
    half-width), x upsample on the upsampled grid.

    Defaults are Klusters' (threshold 0.70, 2 iterations, max_shift = max(1, peak // 2) clamped to
    T - 1).  Units below `min_n` spikes and `noise_label` are left unshifted (Klusters realigns whatever
    cluster is selected).  With upsample > 1 the windows are cubic-spline interpolated first (a fiber-kit
    extension; the template is then a float mean) and the offsets returned in original samples.

    jobs: threads (0 = every CPU).  All units make their passes side by side, cut into pieces of ALIGN_ROWS spikes, so one
    large unit does not leave the others' threads without work; the sums are of integers and exact, so the offsets do not
    depend on it.  Interpolated or float windows are summed a whole unit at a time.

    Returns (off, ioff): off (N,) float32 offset in original samples, ioff (N,) int32 rounded;
    res_corrected = res + ioff (Klusters' newTs = ts + shift)."""
    spk = np.asanyarray(spk)
    f = max(1, int(upsample))
    exact = f == 1 and np.issubdtype(spk.dtype, np.integer)
    if f > 1:
        spk = _upsample_spline(spk.astype(np.float32), f)
        peak = int(peak) * f
    N, T, C = spk.shape
    pk = int(peak)
    ms = (max(1, pk // 2) if max_shift is None else int(max_shift) * f)
    ms = int(min(max(ms, 1), T - 1))
    lags = np.arange(-ms, ms + 1)
    arT = np.arange(T)
    kw_width = (max(2, pk // 2) if kernel_width is None else int(kernel_width) * f)
    kw_width = int(min(max(kw_width, 1), T - 1))
    kernel = None if kernel in (None, "", "none") else str(kernel)
    kind = np.int64 if exact else np.float64
    ioff_up = np.zeros(N, np.int64)
    lab = np.asarray(labels).astype(np.int64)
    order = np.argsort(lab, kind="stable")
    cut = np.r_[0, np.flatnonzero(np.diff(lab[order])) + 1, N] if N else np.zeros(1, int)
    units = [order[a:b] for a, b in zip(cut[:-1], cut[1:]) if lab[order[a]] != noise_label and b - a >= min_n]

    def aligned(rows):
        """The windows of these spikes as they stand after the passes so far."""
        return np.take_along_axis(np.asarray(spk[rows]).astype(kind), ((arT[None, :] + ioff_up[rows][:, None]) % T)[:, :, None], axis=1)

    def template(acc, n):
        templ = (np.sign(acc) * (np.abs(acc) // n)).astype(np.float64) if exact else acc / n
        ts = pk - int(np.argmax(np.abs(templ).sum(1)))
        if ts:
            templ = templ[(arT - ts) % T]                         # circular: src = (t - tShift) % T
        return templ, realign_kernel_weights(kernel, kw_width, pk, T, templ) if kernel else None

    def lags_of(rows, templ, kw):
        """The lag each of these spikes moves by in this pass (0 = its best score is below min_score)."""
        n = len(rows)
        alf = aligned(rows).astype(np.float64)
        best = np.full(n, -np.inf, np.float32)
        blag = np.zeros(n, np.int64)
        if kw is None:
            denom = np.sqrt((templ * templ).sum()) * np.sqrt((np.asarray(spk[rows]).astype(kind).astype(np.float64) ** 2).sum((1, 2)))
            for L in lags:
                num = np.einsum("ntc,tc->n", alf[:, (arT + L) % T, :], templ)
                score = np.where(denom > 1e-12, num / np.where(denom > 1e-12, denom, 1.0), 0.0).astype(np.float32)
                upd = score > best
                best[upd] = score[upd]; blag[upd] = L
        else:
            tnorm = np.sqrt((kw[:, None] * templ * templ).sum())
            any_lag = np.zeros(n, bool)
            for L in lags:
                seg = alf[:, (arT + L) % T, :]
                num = np.einsum("ntc,tc->n", seg * kw[None, :, None], templ)
                denom = tnorm * np.sqrt((kw[None, :, None] * seg * seg).sum((1, 2)))
                okd = denom > 1e-12
                score = np.where(okd, num / np.where(okd, denom, 1.0), -np.inf).astype(np.float32)
                any_lag |= okd
                upd = score > best
                best[upd] = score[upd]; blag[upd] = L
            best = np.where(any_lag, best, 0.0).astype(np.float32); blag = np.where(any_lag, blag, 0)
        return np.where(best >= np.float32(min_score), blag, 0)

    def per_unit(run, part, on):
        """part(rows) summed over the pieces of each unit of `on`."""
        todo = [(u, p) for u in on for p in pieces[u]]
        out = {}
        for (u, _), v in zip(todo, run(lambda t: part(t[1]), todo)):
            out[u] = out[u] + v if u in out else v
        return out
    pieces = [[r[a:a + ALIGN_ROWS] for a in range(0, len(r), ALIGN_ROWS)] if exact else [r] for r in units]
    n_thr = workers(jobs)
    with contextlib.ExitStack() as stack:
        run = map
        if n_thr > 1 and sum(map(len, pieces)) > 1:
            run = stack.enter_context(ThreadPoolExecutor(n_thr)).map
        on = list(range(len(units)))
        for _ in range(max(1, int(iters))):
            acc = per_unit(run, lambda rows: aligned(rows).sum(0), on)
            tk = {u: template(acc[u], len(units[u])) for u in on}
            todo = [(u, p) for u in on for p in pieces[u]]
            moved = set()
            for (u, p), sh in zip(todo, list(run(lambda t, tk=tk: lags_of(t[1], *tk[t[0]]), todo))):
                if sh.any():
                    ioff_up[p] += sh; moved.add(u)
            on = [u for u in on if u in moved]
            if not on:
                break
        if recenter:
            en = per_unit(run, lambda rows: (aligned(rows).astype(np.float64) ** 2).sum((0, 2)), range(len(units)))
            for u, e in en.items():
                dg, _, _, applied = rms_recenter_shift(e, pk, rmin)
                if applied and dg:
                    ioff_up[units[u]] += dg
    off = ioff_up.astype(np.float32) / f
    ioff = np.rint(off).astype(np.int32)
    return off, ioff


def timestamp_index(peak):
    """0-based index of the spike timestamp inside its window, from the 1-based peakSampleIndex.

    neurosuite-3 cuts every window as [ts - (peakSampleIndex - 1), ...): the extractor
    (SpikeWindowSpec.peakSample is 0-based), Klusters' re-cut after a realign
    (klustersdoc_realign.cpp: peakSampleIndex() - 1) and the .nst header all use this index, and it is
    the sample the klusters algorithm aligns each template's peak to.  A commit has to cut its windows
    with the same index, or the windows it writes are one sample off from the target it aligned them to
    (and from a fresh extraction at the same times).  Where the waveform's peak actually sits differs
    between data sets; this is only the window geometry the YAML declares for the group."""
    return int(peak) - 1


def roll_spikes(spk, ioff):
    """Circularly shift each (T,C) spike window by its integer offset -- the no-.fil commit.

    The realign convention is res_corrected = res + ioff and a window that starts at
    res - timestamp_index(peak), so the
    re-extracted-at-res_corr window equals new[t] = old[(t+ioff) % T]; this reproduces that by a per-spike
    circular roll instead of reading the .fil.  Exact for high-pass-filtered .spk windows (the edges are
    ~zero, so the samples rolled in from the far end carry no signal).  Because the stderiv transform
    (SDIFF_ALLPAIRS + temporal first-difference) commutes with a circular time shift, rolling the existing
    stderiv .spk is equivalent (up to the negligible filtered seam) to re-deriving it from a rolled raw
    window -- so both variants can be committed from the uploaded .spk alone.  `spk` (N,T,C); `ioff` (N,)
    int.  Returns the rolled array in the input dtype (int16)."""
    spk = np.asarray(spk)
    N, T, C = spk.shape
    sidx = (np.arange(T)[None, :] + np.asarray(ioff, int)[:, None]) % T      # new[t] = old[(t+ioff)%T]
    return np.take_along_axis(spk, sidx[:, :, None], axis=1)


def reextract_from_fil(filmm, gch, res_corr, nsamp, peak, batch=50000):
    """Re-extract each spike's waveform window from the FILTERED signal at its CORRECTED
    timestamp — the real thing, not a circular roll of the old window.  filmm is the
    (nSamples, ntotal) int16 memmap from neuro_io.open_signal; gch the group's channel
    columns; the window is [ts - peak, ts - peak + nsamp), i.e. `peak` is the 0-BASED index of
    the timestamp in the returned window (a commit passes timestamp_index(peakSampleIndex), + 1
    when it reads one extra leading sample).  Edge spikes are clamped.
    Returns (n, nsamp, len(gch)) int16, sample-major (the .spk layout)."""
    gch = np.asarray(gch, int)
    n = len(res_corr); Tlen = filmm.shape[0]
    out = np.empty((n, nsamp, len(gch)), np.int16)
    win = np.arange(nsamp)
    for b0 in range(0, n, batch):
        b1 = min(b0 + batch, n)
        idx = (np.asarray(res_corr[b0:b1])[:, None] - int(peak)) + win[None, :]   # (m, nsamp)
        np.clip(idx, 0, Tlen - 1, out=idx)
        block = filmm[idx]                                 # (m, nsamp, ntotal)
        out[b0:b1] = block[:, :, gch]
    return out


def refeaturize(spk_new, res_corr, basis):
    """Reproject re-extracted windows onto the PCA `basis` (the on-disk .pca.standard the
    sort used, via fiber_pca.read_pca) to refresh the .fet, and append the corrected
    timestamp as the final feature column (the neurosuite .fet time convention).  Returns
    an int64 (n, nCh*nComp + 1) array ready for neuro_io.write_fet."""
    win = fpca.extract_windows(np.asarray(spk_new, np.float64), basis["recShift"], basis["data2use"])
    fet = fpca.project(win, basis)                         # (n, nCh*nComp), channel-major
    full = np.empty((len(fet), fet.shape[1] + 1), np.int64)
    full[:, :-1] = fst._round_half_away(fet).astype(np.int64)   # ns3 process_pca uses llround (half-away); np.rint is half-even
    full[:, -1] = np.asarray(res_corr, np.int64)           # time feature (last column)
    return full


def _refresh_lag_alias_fets(base, group, refreshed, res_corr, out_tag=""):
    """Rewrite each on-disk _D<lag><dims> alias .fet from a freshly committed base variant.

    fiber-session --out-variant <method>_D<lag><dims> --emit-fet/--emit-pca names the lag
    feature space as an ALIAS of the extraction method: the alias owns a .clu copy, a .fet
    and a .pca, but deliberately NO waveform file -- its .pca is the lag space re-expressed
    as an ordinary basis on a widened window (fiber_pca.lag_basis), so its .fet is a plain
    projection of the METHOD waveform.  A realign commit rewrites the shared .res and the
    method .spk/.fet, which leaves that alias .fet stale twice over: its feature values
    project pre-commit windows, and its final column carries the PRE-correction timestamps,
    disagreeing with the .res beside it.

    So: for every <base>.pca.<tok>.<group> whose token parses with a _D lag and whose
    D-stripped base token is one of the variants this commit just refreshed, project that
    variant's committed waveform onto the alias basis and rewrite the alias .fet -- the
    exact projection the emitter used, since the widened basis exists to make it one plain
    project() (verified equal to the emitter's lag_project to 1e-14, identically rounded).
    `refreshed` maps the RESOLVED committed token -> its (n, nsamp, nch) waveform.  No
    alias .spk is ever written: the alias names a feature space, not a waveform space, and
    a second same-family .spk would make every bare-family resolve ambiguous."""
    g = str(group)
    base = nio.layout_base(base, "pca", group)             # the group's directory in a units session
    stem, tail = f"{base}.pca.", f".{g}"
    for pth in sorted(glob.glob(f"{stem}*{tail}")):
        tok = pth[len(stem):-len(tail)]
        if not tok or "." in tok:                          # stage-tagged / off-slot name
            continue
        spec = nio.parse_variant_token(tok)
        if not spec.lag:
            continue
        base_tok = spec.family + (f"_{spec.kind}{spec.order}" if spec.kind else "")
        wav = refreshed.get(base_tok)
        if wav is None:
            continue                                       # its base was not committed this run
        basis = fpca.read_pcad(pth)
        rs, d2u = int(basis["recShift"]), int(basis["data2use"])
        if rs < 0 or rs + d2u > wav.shape[1]:
            _det("fet", f"alias {tok}: widened window [{rs},{rs + d2u}) does not fit "
                        f"nsamp {wav.shape[1]}; .fet left as it was")
            continue
        fet = refeaturize(wav, res_corr, basis)
        fet_out = nio.write_fet(base, group, fet, variant=tok, tag=out_tag)
        _det("fet", f"{fet_out}   (alias of {base_tok}; {fet.shape[1]} features incl. time)")


def open_waveforms(base, group, nsamp, nch, token):
    """The .spk a realign aligns / commits for `token`, by the custody contract (neurosuite-3
    doc/ndmanager-plugins/formats/naming.md): .spk is Shared -- the exact token, then its WAVEFORM
    token for a _D feature-space token (stderiv_C5_D34 -> .spk.stderiv_C5; no _D waveform set exists),
    then standard, then the untagged name.  The contract allows the standard fallback, but realigning
    RAW waveforms for a stderiv request would align and commit the wrong domain, so that case is
    refused here (the contract's own advice: check the resolved method).  Returns (memmap,
    ResolvedInput)."""
    r = nio.resolve(base, "spk", group, token)
    if not r.found:
        raise FileNotFoundError(f"no waveform file for token '{token}': {r.path} (and the standard / "
                                f"untagged fallbacks) not found")
    if nio.is_stderiv_variant(token) and not nio.is_stderiv_variant(r.variant):
        raise FileNotFoundError(f"token '{token}' is a stderiv space but the only waveforms found are "
                                f"{os.path.basename(r.path)}; refusing to realign raw waveforms in its place")
    return nio.open_spk_file(r.path, nsamp, nch), r


_SUPERSAMPLED_NOTE = ("a super-sampled space (factor x nSamples ticks, its own tick .res and phase column, cut "
                      "with the interpolator it was built with): this commit cannot rebuild it and leaves it "
                      "as it is -- rebuild it in Klusters (Sync Feature Spaces, or remove its files and "
                      "super-sample again) or with ndm_extractspikes --supersample")


def supersampled_variants_on_disk(base, group):
    """The _U<factor> waveform tokens with a .spk for the group (Klusters' / ndm's super-sampled
    spaces).  A commit never writes them: their windows are factor x nSamples TICKS of an interpolated
    raw cut, their spike times a tick .res of their own, their .fet carries a phase column -- deriving
    them as the base-rate variant (what _derive_from_fil would do by family) wrote a 52-sample window
    under a _U4 name and left the tick .res behind (found on g6 0316, 2026-11-12, the day the session
    first had _U4 spaces beside the ones fiber-session commits)."""
    g = str(group)
    base = nio.layout_base(base, "spk", group)             # the group's directory in a units session
    stem, tail = f"{base}.spk.", f".{g}"
    out = []
    for pth in sorted(glob.glob(f"{stem}*{tail}")):
        tok = pth[len(stem):-len(tail)]
        if tok and "." not in tok and nio.supersample_of(tok) > 1:
            out.append(tok)
    return out


def _variants_on_disk(base, group):
    """Every waveform variant with a .spk for the group: standard first, then each method-tagged
    <base>.spk.<token>.<group> (no stage tag, not a _D feature-space alias -- those own no waveforms --
    and not a _U super-sampled space: supersampled_variants_on_disk, which a commit leaves alone).
    The `--variants all` set: a realign re-extracts EVERY base-rate waveform space from the .fil, so
    none is left stale against the corrected .res."""
    g = str(group)
    base = nio.layout_base(base, "spk", group)             # the group's directory in a units session
    stem, tail = f"{base}.spk.", f".{g}"
    toks = []
    for pth in sorted(glob.glob(f"{stem}*{tail}")):
        tok = pth[len(stem):-len(tail)]
        if not tok or "." in tok:
            continue
        spec = nio.parse_variant_token(tok)
        if spec.lag or spec.supersample > 1:
            continue
        toks.append(tok)
    return ["standard"] + [t for t in toks if t != "standard"]


def _drop_supersampled(want, base, group):
    """Remove _U tokens from a commit's variant list, saying so once per token; a commit never writes
    a super-sampled space (supersampled_variants_on_disk)."""
    keep = []
    for v in want:
        if nio.supersample_of(v) > 1:
            _log(f"variant '{v}': {_SUPERSAMPLED_NOTE}")
        else:
            keep.append(v)
    behind = [v for v in supersampled_variants_on_disk(base, group) if v not in want]
    for v in behind:
        _det("stale", f".spk.{v}.{group} (and its tick .res / .fet) is not refreshed by this commit: {_SUPERSAMPLED_NOTE}")
    return keep


def _resolve_variant_token(base, group, variant):
    """The method token actually on disk for a requested one, or the request itself.

    resolve_input family-matches a bare token (asking for 'stderiv' finds
    .spk.stderiv_C5.N), which is what lets the default --variants work on a
    custom-pattern session.  But the caller then needs to know WHICH token it got,
    because the transform to apply and the token to write both depend on it.
    """
    try:                                   # exact / _D -> waveform token, by the custody contract
        r = nio.resolve(base, "spk", group, variant)
        if r.found and r.variant and nio.variant_family(r.variant) == nio.variant_family(variant):
            return r.variant
    except Exception:
        pass
    try:
        r = nio.resolve_input(base, "spk", group, [variant])
        if r.found and r.variant:
            return r.variant
    except Exception:
        pass
    return variant
def _variant_present(base, group, variant):
    """True if this session has a <variant> spk or pca on disk (so realign should refresh it)."""
    try:
        if nio.resolve_input(base, "spk", group, [variant]).found:
            return True
    except Exception:
        pass
    try:
        fpca.read_pca(base, group, prefer=[variant])
        return True
    except Exception:
        return False


def _derive_from_fil(v, raw_ext, cfg, group):
    """Re-derive variant `v`'s waveform from the re-extracted .fil window (`raw_ext`: nsamp+1
    samples, one before the window).  Returns None, with the reason logged, when the .fil cannot
    derive it (an opaque variant such as fiber-adlp's, or a _C token without a usable sdiffPairs);
    the caller then rolls the variant's existing .spk so it still matches the shifted .res."""
    spec = nio.parse_variant_token(v)
    if spec.family == "standard":
        wav = raw_ext[:, 1:, :]
    elif spec.family in ("stderiv", "D") and spec.kind is None:
        wav = fst.apply_stderiv_transform(raw_ext)         # SDIFF_ALLPAIRS + temporal diff (verbatim)
    elif spec.family == "stderiv" and spec.kind == "C":
        # _C<order> is the session's OWN pattern, carried in
        # spikeDetection.channelGroups[<group-1>].sdiffPairs -- a partner map
        # (order 4) or reference sets (order 5) in group-local 0-based
        # positions.  Read from the session rather than assumed, so the
        # re-derived waveform is the one this session's extractor produced.
        pat = cfg.get("sdiff_pairs")
        if not pat:
            _log(f"variant '{v}': token says a custom pattern but "
                 f"spikeDetection.channelGroups[{group - 1}].sdiffPairs is absent from "
                 f"{cfg.get('yaml')}; refusing to guess one. Add it, or re-extract with "
                 f"ndm_extractspikes -P.")
            return None
        # The token records the order the extractor applied; the pattern's own
        # grammar implies one too ('+' => sets => order 5).  If they disagree,
        # one of them is wrong about this session, and picking either would
        # write a file whose name contradicts its contents.
        pat_order = fst.sdiff_spec_order(pat)
        # A session mixing forms runs order 6 for every group, an older-form group
        # extracted as the expressions it computes (the same values): read it so.
        if spec.order == 6:
            pat_order = 6
        if spec.order != pat_order:
            _log(f"variant '{v}': token says order {spec.order} but the session's "
                 f"sdiffPairs parses as order {pat_order}; refusing rather than writing "
                 f"a file whose name contradicts its contents.")
            return None
        try:
            if pat_order == 6:
                wav = fst.apply_stderiv_transform(raw_ext, exprs=fst.parse_sdiff_exprs(pat))
            elif pat_order == 5:
                wav = fst.apply_stderiv_transform(raw_ext, sets=fst.parse_sdiff_sets(pat))
            else:
                partner, _root = fst.parse_sdiff_pairs(pat)
                wav = fst.apply_stderiv_transform(raw_ext, partner=partner)
        except ValueError as e:
            _log(f"variant '{v}': sdiffPairs {pat!r} unusable for this group ({e})")
            return None
        _det("sdiff", f"{v}: order {pat_order} from session sdiffPairs {pat!r}")
    elif spec.family == "stderiv" and spec.kind == "S":
        # _S<order>: the extractor's plain spatial derivative (process_extractspikes_stderiv
        # computeSDiff: 1 nearest-neighbour, 2 Laplacian, 3 all-pairs), then the temporal
        # first-difference -- the same rounding / clamping as the other orders.
        try:
            partner, sets = fst.plain_order_spec(spec.order, raw_ext.shape[2])
        except ValueError as e:
            _log(f"variant '{v}': {e}")
            return None
        wav = fst.apply_stderiv_transform(raw_ext, partner=partner, sets=sets)
        _det("sdiff", f"{v}: plain spatial-derivative order {spec.order}")
    else:
        _log(f"variant '{v}': no .fil transform derives it"); return None
    return wav


class WindowIndex(NamedTuple):
    """Where the windows on disk hold the spike time (window_index)."""
    index: int          # 0-based sample of the window that is the spike time
    variant: str        # the .spk token it was measured on
    frac: float         # fraction of the sampled windows a .fil cut at `index` reproduces
    n: int              # windows sampled


def window_index(filmm, cfg, group, res, nsamp, nch, base, tokens=("standard",), n=200, seed=0):
    """Measure where the windows on disk hold the spike time: the 0-based k for which cutting the .fil
    at [ts - k, ts - k + nsamp) reproduces them.  That is the geometry the windows were cut with --
    the YAML's peakSampleIndex - 1 for a neurosuite-3 extraction, one more for windows a 0.38.1-0.50
    commit cut -- and the index the spike time has to sit at for an alignment of THESE windows to
    move it onto the template's peak.

    Up to `n` spikes away from the file's ends are re-cut at every k and derived into the variant
    (_derive_from_fil); the windows' central half is compared, so a --shift-spk roll's wrapped edge
    does not hide the match.  `tokens` are tried in order until one the .fil derives reproduces at
    a single k (at least half the sampled windows, no other k within a fifth of that).  Returns a
    WindowIndex, or None: no variant reproduces (cut from another signal, only opaque variants, or
    no spike inside the .fil)."""
    import contextlib
    import io
    res = np.asarray(res, np.int64)
    pad = 2 * int(nsamp) + 2
    q = int(nsamp) // 4
    for tok in dict.fromkeys(t for t in tokens if t):
        try:
            spk_v, r = open_waveforms(base, group, nsamp, nch, tok)
        except (FileNotFoundError, ValueError):
            continue
        m = min(res.size, spk_v.shape[0])
        inside = np.flatnonzero((res[:m] >= pad) & (res[:m] < filmm.shape[0] - pad))
        if inside.size == 0:
            return None
        sub = np.sort(np.random.default_rng(seed).choice(inside, min(int(n), inside.size), replace=False))
        # one wide cut per spike, [ts - nsamp - 1, ts + nsamp); the window with the spike time at k (plus
        # its leading sample) starts nsamp - k into it
        wide = reextract_from_fil(filmm, cfg["channels"], res[sub], 2 * nsamp + 1, nsamp + 1)
        raw = np.concatenate([wide[:, nsamp - k:2 * nsamp - k + 1] for k in range(nsamp)])
        with contextlib.redirect_stdout(io.StringIO()):    # a refusal here only means: try the next token
            der = _derive_from_fil(r.variant or "standard", raw, cfg, group)
        have = np.asarray(spk_v[sub], np.int32)
        if der is None or der.shape[1:] != have.shape[1:]:
            continue
        der = np.asarray(der, np.int32).reshape(nsamp, sub.size, nsamp, -1)
        frac = (der[:, :, q:nsamp - q, :] == have[None, :, q:nsamp - q, :]).all(axis=(2, 3)).mean(1)
        k = int(np.argmax(frac))
        runner = float(np.sort(frac)[-2]) if frac.size > 1 else 0.0
        if frac[k] >= 0.5 and runner <= 0.2 * frac[k]:
            return WindowIndex(k, r.variant or "standard", float(frac[k]), int(sub.size))
    return None


def realign(base, elec, nsamp, nch, clu_path=None, max_shift=None, iters=2,
            min_n=20, method="klusters", peak=None, min_score=0.70, upsample=1,
            variant="standard", verbose=True, recenter=False, rmin=0.4, align_index=None,
            chunks=None, sr=None, chunk_min=12.0, kernel=None, kernel_width=None, only=None, jobs=1):
    """Read the .spk of the VARIANT the clu/res points to, .res, .clu; compute per-spike
    offsets and corrected .res.

    The alignment waveform follows `variant` (resolved by nio.open_spk(prefer=variant)), NOT the
    method -- so a stderiv clu aligns the stderiv waveforms the curator actually views, instead of
    deriving the shift from the standard .spk and leaving the stderiv jittered.

    method='klusters'  iterative normalised-xcorr to the cluster template (needs a peak: cfg['peak']
                       for the standard variant, else the variant's own pooled energy-peak);
    method='template'  legacy median/un-normalised aligner;
    method='centroid'  reference-free per-spike energy-centroid alignment (fiber_lib.centroid_shift) to
                       the population's own circular-mean centroid -- needs NO peak/template/labels.
    align_index: the klusters target when the windows on disk were measured to hold the spike time
    somewhere else than timestamp_index(peak) (window_index); None = timestamp_index(peak).
    Returns (res, off, ioff, res_corrected, spk, spk_path, labels)."""
    # the clu names the variant exactly (.clu.stderiv.N -> .spk.stderiv.N); load THAT file, not a
    # preference search.  prefer must be a list of variant tokens (a bare string would be walked
    # character-by-character).  There is no canonical .spk -- only .spk.<variant>.N.
    if nio.supersample_of(variant or "standard") > 1:
        raise SystemExit(f"fiber-realign: variant '{variant}' is {_SUPERSAMPLED_NOTE}; realign its base-rate "
                         f"token ({nio.base_rate_token(variant)}) -- Klusters realigns in a super-sampled space")
    spk, r = open_waveforms(base, elec, nsamp, nch, variant or "standard")
    spk_path = r.path
    res = nio.read_res(base, elec)
    _, labels = _read_clu(clu_path or nio.session_path(base, "clu", elec))
    if not (len(res) == len(labels) == spk.shape[0]):
        # The commit rewrites the SHARED .res and every .spk/.fet at the length aligned here, so
        # aligning "the first n" would cut every file of the group down to a stale clu's length.
        raise SystemExit(f"fiber-realign: length mismatch: res={len(res):,} clu={len(labels):,} "
                         f"spk={spk.shape[0]:,} ({spk_path}) -- the clu or the .spk belongs to another "
                         "spike set; nothing written")
    spk = np.asarray(spk)
    n = len(res)
    # FROZEN spikes are never moved: the reserved clusters (spikes of chunks a stage did not compute, see
    # fiber_chunks) and, with `chunks`, every spike outside them.  They join no template (label 0, the
    # unit klusters_offsets skips) and keep offset 0 -- so a commit re-cuts their windows where they were.
    freeze = _fch.is_reserved(labels)
    if chunks is not None:
        freeze |= ~_fch.active_mask(res, sr, chunks, chunk_min)
    if only is not None:                       # --only-clusters: every other cluster is frozen (offset 0)
        freeze = freeze | ~np.isin(np.asarray(labels), np.asarray(sorted(only), np.int64))
    labels_align = np.where(freeze, 0, labels) if freeze.any() else labels
    if method == "centroid":
        T = spk.shape[1]
        pos = np.asarray(fl._centroid_pos(spk.astype(float)))           # per-spike circular centroid
        ang = np.angle(np.exp(2j * np.pi * pos / T).mean())            # population circular-mean centroid
        target = (ang % (2.0 * np.pi)) * T / (2.0 * np.pi)            # reference-free target (no peak arg)
        # centroid_shift returns sh = signed(target - pos); re-extraction applies roll(-ioff), so the
        # committing offset that lands each centroid on target is ioff = pos - target = -sh
        off = -np.asarray(fl.centroid_shift(spk, target), float)
        ioff = np.rint(off).astype(np.int32)
        align_peak = target
    elif method == "klusters":
        # Klusters aligns to peakSampleIndex - 1 (its parameter is 1-based) whatever .spk variant is
        # loaded -- the same index the commit cuts its windows at (timestamp_index), so a committed
        # window holds its template's peak on the target and a second pass moves nothing.  Windows cut
        # with another geometry (align_index, measured) are aligned in their own: that moves each time
        # onto its template's peak, and the commit's cut then puts the peak on timestamp_index(peak).
        if peak is None:
            raise ValueError("klusters method needs the canonical peak sample (cfg['peak'])")
        align_peak = timestamp_index(peak) if align_index is None else int(align_index)
        off, ioff = klusters_offsets(spk, labels_align, align_peak, max_shift, iters, min_n, min_score, upsample,
                                     recenter=recenter, rmin=rmin, kernel=kernel, kernel_width=kernel_width, jobs=jobs)
    else:
        off, ioff = fl.template_offsets(spk, labels_align, max_shift, iters, min_n)
        align_peak = None
    if freeze.any():
        off = np.asarray(off).copy(); ioff = np.asarray(ioff).copy()
        off[freeze] = 0; ioff[freeze] = 0
    # the .res stays in time order: a spike that would pass the spike of the row before or after it
    # has slipped onto a colliding spike, and stays where it is (keep_in_order; Klusters does the same)
    res_corr, held = keep_in_order(res, res + ioff.astype(np.int64))
    if held.any():
        off = np.asarray(off).copy(); ioff = np.asarray(ioff).copy()
        off[held] = 0; ioff[held] = 0
    if verbose:
        nz = np.count_nonzero(ioff)
        up = f" upsample={upsample}x" if (method == "klusters" and upsample > 1) else ""
        if method == "klusters":
            up += (f" threshold={min_score:g} iters={iters} max_shift="
                   f"{max_shift if max_shift is not None else 'peak//2'}" + (f" recenter-rms rmin={rmin:g}" if recenter else "")
                   + (f" kernel={kernel}" + (f" width={kernel_width if kernel_width is not None else 'auto'}"
                                             if kernel in ("gauss", "hann") else "") if kernel and kernel != "none" else ""))
        pk = f" peak={align_peak:.2f}" if align_peak is not None else ""
        _log(f"realign {method}{up}  variant={variant or 'canonical'}{pk}")
        _det("input", f"{n:,} spikes · {np.unique(labels[labels > 1]).size:,} units · {spk_path}")
        _det("offsets", f"{nz:,} nonzero ({100 * nz / n:.1f}%) · mean {off.mean():+.3f} · "
                        f"std {off.std():.3f} · max {int(np.abs(ioff).max())} samp")
        if held.any():
            _det("slipped", f"{int(held.sum()):,} spikes left where they were: moved, they would have passed "
                            "the spike of the row before or after them (the .res stays in time order)")
    return res, off, ioff, res_corr, spk, spk_path, labels


def keep_in_order(res, new):
    """(new times, held): `new` with every moved spike that would pass the spike of the row before or
    after it -- each neighbor where it ends -- put back at its time in `res`, until none is left;
    `held` marks them.  A realign moves times and never rows, so this keeps the .res in time order:
    a spike that would pass a neighbor has slipped onto a colliding spike.  A neighbor the spike was
    already out of order with in `res` (a .res written before this rule) does not hold it back.
    Two neighbors that would swap are both put back (Klusters' resorder.h, which goes row by row,
    keeps one of them moved when that is in order)."""
    res = np.asarray(res, np.int64)
    new = np.asarray(new, np.int64).copy()
    n = res.size
    held = np.zeros(n, bool)
    if n < 2:
        return new, held
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    was_prev = np.r_[True, res[1:] >= res[:-1]]          # in order with the row before, as it was
    was_next = np.r_[res[:-1] <= res[1:], True]
    while True:
        prev = np.r_[lo, new[:-1]]
        nxt = np.r_[new[1:], hi]
        bad = (new != res) & (((new < prev) & was_prev) | ((new > nxt) & was_next))
        if not bad.any():
            return new, held
        new[bad] = res[bad]
        held |= bad


def time_coincidences(times, labels, reserve=(0, 1)):
    """Spikes that share one sample: ((same), (cross)) as (k, 2) arrays of row pairs (earlier row,
    later row).  `same` holds pairs inside one unit -- a commit that aligns two detections of one spike
    onto the same template peak makes one, and its windows are identical: the spike is counted twice;
    `cross` pairs sit in two units, one of which owns the window wrongly.  Spikes in the `reserve` bins
    (Klusters' artifact and noise clusters) are left out."""
    t = np.asarray(times, np.int64); lab = np.asarray(labels)
    rows = np.flatnonzero(~np.isin(lab, list(reserve)))
    o = rows[np.lexsort((rows, t[rows]))]                 # by time, then row
    eq = t[o][1:] == t[o][:-1]
    a, b = o[:-1][eq], o[1:][eq]
    pairs = np.stack([np.minimum(a, b), np.maximum(a, b)], 1) if a.size else np.zeros((0, 2), np.int64)
    same = lab[pairs[:, 0]] == lab[pairs[:, 1]] if a.size else np.zeros(0, bool)
    return pairs[same], pairs[~same]


def time_inversions(times, labels, reserve=(0, 1)):
    """(all, within_unit): how many times the .res steps backwards in row order -- over the whole
    group, and inside each unit's own spike list (what Klusters' correlogram sweep reads in order)."""
    t = np.asarray(times, np.int64); lab = np.asarray(labels)
    n_all = int(np.count_nonzero(np.diff(t) < 0))
    rows = np.flatnonzero(~np.isin(lab, list(reserve)))
    o = rows[np.argsort(lab[rows], kind="stable")]        # unit by unit, row order kept
    within = (lab[o][1:] == lab[o][:-1]) & (np.diff(t[o]) < 0)
    return n_all, int(np.count_nonzero(within))


def template_peaks(spk, labels, min_n=20, per_unit=500, reserve=(0, 1), seed=0):
    """{unit: (n, index)}: the sample where each unit's template (mean window, channel-summed |.|)
    peaks, on the windows as they are."""
    lab = np.asarray(labels); rng = np.random.default_rng(seed)
    out = {}
    for u in np.unique(lab):
        if int(u) in reserve:
            continue
        idx = np.flatnonzero(lab == u)
        if idx.size < min_n:
            continue
        sub = np.sort(rng.choice(idx, per_unit, replace=False)) if idx.size > per_unit else idx
        out[int(u)] = (int(idx.size), int(np.argmax(np.abs(np.asarray(spk[sub], np.float64).mean(0)).sum(1))))
    return out


def realign_report(res, res_corr, ioff, labels, spk=None, target=None, min_n=20):
    """Log what a realign does (or would do): the spikes it moves, where each unit's template peaks
    against the alignment target on the windows as they are, and the spike-time coincidences and
    inversions in the .res before and after the shift.  Returns the numbers as a dict."""
    ioff = np.asarray(ioff); n = ioff.size
    nz = int(np.count_nonzero(ioff))
    v, c = np.unique(ioff[ioff != 0], return_counts=True)
    top = ", ".join(f"{int(x):+d}: {int(k):,}" for x, k in sorted(zip(v, c), key=lambda p: -p[1])[:5])
    rep = dict(n=n, moved=nz)
    _det("moves", f"{nz:,} of {n:,} spikes ({100 * nz / max(n, 1):.1f}%)" + (f"  [{top}]" if nz else ""))
    if labels is None:
        return rep
    if spk is not None and target is not None:
        tp = template_peaks(spk, labels, min_n=min_n)
        d = np.array([p - int(target) for _, p in tp.values()]); w = np.array([k for k, _ in tp.values()])
        on = int(np.count_nonzero(d == 0)) if d.size else 0
        rep.update(units=len(tp), on_target=on)
        if d.size:
            dv, dc = np.unique(d, return_counts=True)
            hist = ", ".join(f"{int(x):+d}: {int(k)}" for x, k in zip(dv, dc))
            _det("peaks", f"{on} of {len(tp)} units' templates peak on the target (index {int(target)}), "
                          f"{100 * w[d == 0].sum() / w.sum():.1f}% of their spikes  [peak - target: {hist}]")
    for name, tt in (("now", res), ("after", res_corr)):
        same, cross = time_coincidences(tt, labels)
        inv, inv_u = time_inversions(tt, labels)
        rep[f"same_{name}"], rep[f"cross_{name}"] = len(same), len(cross)
        rep[f"inv_{name}"], rep[f"inv_unit_{name}"] = inv, inv_u
        _det(f"res {name}", f"{len(same):,} same-unit and {len(cross):,} cross-unit spike pairs on one sample; "
                            f"{inv:,} inversions ({inv_u:,} inside a unit)")
    return rep


def _hierarchy_siblings(clu_path, base):
    """(.clc, .clp) beside <base>.clu.<rest>: the same name with the type token swapped, whatever
    variant and stage tokens <rest> holds (or none).  None when the name is not <base>.clu.*."""
    d, name = os.path.split(os.path.abspath(str(clu_path)))
    bn = os.path.basename(str(base))
    if not name.startswith(f"{bn}.clu."):
        return None
    rest = name[len(f"{bn}.clu."):]
    return os.path.join(d, f"{bn}.clc.{rest}"), os.path.join(d, f"{bn}.clp.{rest}")


def duplicates_cluster(labels):
    """The cluster parked duplicates go to: the next free id (below the reserved chunk block).  Not 0:
    only a derivative outlier (fiber-flag-artifacts) sends a spike to the artifact cluster, and a second
    detection of a spike is not one -- it is kept, as its own cluster, for the curator to delete."""
    return _fch.next_free_id(np.asarray(labels, np.int64))


def park_duplicates(base, group, clu_path, rows):
    """Move `rows` -- the later spike of each same-unit pair a commit put on one sample -- to a new
    duplicates cluster (duplicates_cluster) in the clu at `clu_path`, in place, and return how many moved.
    The row count never changes, so every stage stays aligned with the shared .res.  When the clu has its
    .clc/.clp siblings (the same name with the type swapped), the parked spikes become ONE new child atom
    whose parent is that cluster (reviewable and revertible in Klusters) and every other label is checked
    to come back unchanged; the three files are rewritten where they are.  A hierarchy that does not
    reproduce its own .clu is left alone and only the flat .clu is edited."""
    rows = np.unique(np.asarray(rows, np.int64))
    if rows.size == 0:
        return 0
    try:
        from .fiber_refiberize import FiberHierarchy
    except ImportError:
        from fiber_refiberize import FiberHierarchy
    _, labels = nio.read_clu_file(clu_path)
    labels = np.asarray(labels, np.int64)
    dup = duplicates_cluster(labels)
    want = labels.copy(); want[rows] = dup
    sib = _hierarchy_siblings(clu_path, base)
    if sib and os.path.exists(sib[0]) and os.path.exists(sib[1]):
        clc, clp = sib
        h = FiberHierarchy.load(base, group, clc=clc, clp=clp)
        if h.child.size == labels.size:
            child = h.child.copy()
            new = int(child.max()) + 1
            child[rows] = new
            parent = dict(h.parent); parent[new] = dup
            clu_b, clc_b, clp_b = FiberHierarchy(child, parent).refiberize(renumber=False)
            if np.array_equal(clu_b, want):
                for path, arr in ((clu_path, clu_b), (clc, clc_b), (clp, clp_b)):
                    nio.write_clu_file(path, arr)
                _det("parked", f"{rows.size:,} duplicate spike(s) -> cluster {dup} (duplicates), child atom {new} "
                               f"({os.path.basename(clu_path)} + .clc/.clp)")
                return int(rows.size)
        _det("parked", "the .clc/.clp do not reproduce the .clu; editing the flat .clu only")
    nio.write_clu_file(clu_path, want)
    _det("parked", f"{rows.size:,} duplicate spike(s) -> cluster {dup} (duplicates) ({os.path.basename(clu_path)})")
    return int(rows.size)


def write_coincidences(path, times, labels, same, cross, parked):
    """TSV of the same-sample spike pairs a commit left (or parked): kind, rows, times, units."""
    t = np.asarray(times, np.int64); lab = np.asarray(labels)
    pk = set(np.asarray(parked, np.int64).tolist())
    with open(path, "w") as f:
        f.write("kind\trow_a\trow_b\ttime\tunit_a\tunit_b\tparked\n")
        for kind, pairs in (("same_unit", same), ("cross_unit", cross)):
            for i, j in pairs:
                f.write(f"{kind}\t{int(i)}\t{int(j)}\t{int(t[i])}\t{int(lab[i])}\t{int(lab[j])}\t"
                        f"{int(j) in pk}\n")
    return path


def write_outputs(base, elec, off, res_corr, out_res=None, out_off=None):
    out_res = out_res or nio.session_path(base, "res", elec, tag="realigned")
    out_off = out_off or nio.session_path(base, "offsets", elec) + ".npy"
    nio.write_res_file(out_res, res_corr)               # binary LE int64, same as .res
    np.save(out_off, off.astype(np.float32))            # sub-sample per-spike offsets
    return out_res, out_off


# ── commit journal ──────────────────────────────────────────────────────────
# A commit rewrites every waveform variant and then the shared .res.  A run that dies in between leaves
# windows that already moved beside the old .res -- and with --shift-spk (a relative roll) a re-run cannot
# tell: it measures ~0 shift on the moved windows and leaves them moved.  So the commit keeps a journal
# (<base>.realign[.<variant>].<group>[.<tag>].pending.npz: the corrected times, the offsets, the mode, the
# variants planned and done).  A run that finds one first finishes THAT commit -- the variants not yet
# written, the lag-alias .fet, then the .res -- and then runs the alignment it was asked for.

def _journal_path(base, group, tag):
    return nio.session_path(base, "realign", group, tag=tag or "") + ".pending.npz"


def _journal_save(path, res_corr, off, ioff, frac=None, **meta):
    import json
    frac = np.zeros(len(res_corr), np.float32) if frac is None else np.asarray(frac, np.float32)
    with nio.atomic_write(path) as fh:
        np.savez(fh, res_corr=np.asarray(res_corr, np.int64), off=np.asarray(off, np.float32),
                 ioff=np.asarray(ioff, np.int32), frac=frac, meta=np.array(json.dumps(meta)))


def _with_done(refreshed, R, base, group, nsamp, nch):
    """On a resumed commit the variants written before the interruption are on disk, already moved: read
    them back so the lag-alias .fet refresh sees every committed variant."""
    if R is None:
        return refreshed
    out = dict(refreshed)
    for v in R["done"]:
        if v not in out:
            with contextlib.suppress(Exception):   # a variant without a .spk has no alias to refresh
                out[v] = np.asarray(open_waveforms(base, group, nsamp, nch, v)[0])
    return out


def _journal_load(path):
    import json
    with np.load(path, allow_pickle=False) as z:
        st = dict(res_corr=z["res_corr"], off=z["off"], ioff=z["ioff"],
                  frac=z["frac"] if "frac" in z.files else np.zeros(z["res_corr"].size, np.float32))
        st.update(json.loads(str(z["meta"])))
    return st


def _only_clusters(spec):
    """--only-clusters: '' -> None (all), '2,5,9' or '@file' -> the set of ids."""
    spec = str(spec or "").strip()
    if not spec:
        return None
    if spec.startswith("@"):
        with open(spec[1:], encoding="utf-8") as fh:
            spec = ",".join(ln.split("#")[0].strip() for ln in fh)
    ids = {int(x) for x in spec.replace(" ", "").split(",") if x}
    if not ids:
        raise UsageError("fiber-realign: --only-clusters names no cluster")
    return ids


def main(argv=None):
    """CLI entry point.  `argv` (default sys.argv[1:]) lets fiber-session run the same commit
    in-process at the end of a sort (fiber_session --realign), flag for flag."""
    ap = argparse.ArgumentParser(
        prog="fiber-realign",
        description="Per-spike Klusters-style realignment + corrected .res spike times, with "
                    "optional re-extraction from .fil and re-featurisation (commit-and-reextract "
                    "finalize).  Probe geometry is read from <session>.yaml; flags override.")
    sy.add_session_args(ap, sdiff=True)
    ap.add_argument("--peak", type=int, default=None,
                    help="override: the group's peakSampleIndex, 1-BASED like the YAML's (default the YAML's "
                         "value; fiber-session passes one when the session has none).  Windows hold the spike "
                         "time at index peak-1 -- neurosuite-3's cut -- which is also where the klusters "
                         "algorithm aligns each template's peak.  With a .fil, the windows on disk are located "
                         "in it first: windows cut elsewhere (a 0.38.1-0.50 commit cut them at peak) are "
                         "aligned in their own geometry and re-cut at peak-1")
    ap.add_argument("--clu", default=None,
                    help="cluster file (default <base>.clu.<group>; pass the refined/relinked one, "
                         "e.g. <base>.clu.stderiv.<group>.refine)")
    ap.add_argument("--align-algo", "--align-method", dest="align_method", choices=["klusters", "template", "centroid"], default="klusters",
                    help="alignment algorithm (runs on the clu's variant waveform): klusters = iterative "
                         "normalised-xcorr vs pre-aligned mean; template = legacy median/un-normalised; "
                         "centroid = reference-free per-spike energy-centroid (fiber_lib.centroid_shift), "
                         "no peak/template/labels needed.  (Named --align-method to avoid colliding with "
                         "the --method extraction-variant flag used by other tools.)")
    _g = cfgmod.load_global_config()

    def _kd(name, typ, fb):
        v = os.environ.get(name, "")
        if v in (None, ""):
            v = _g.get(name)
        return fb if v in (None, "") else typ(v)
    ap.add_argument("--max-shift", type=int, default=_kd("FK_REALIGN_MAX_SHIFT", int, None),
                    help="klusters: lag search radius (default Klusters': max(1, (peak-1)//2)) "
                         "[FK_REALIGN_MAX_SHIFT]")
    ap.add_argument("--iters", type=int, default=_kd("FK_REALIGN_ITERS", int, 2),
                    help="klusters: template/xcorr passes (Klusters --iterations, default 2) [FK_REALIGN_ITERS]")
    ap.add_argument("--min-n", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=0,
                    help="klusters: threads for the passes (0 = every CPU); the offsets do not depend on it")
    ap.add_argument("--min-score", type=float, default=_kd("FK_REALIGN_MIN_SCORE", float, 0.70),
                    help="klusters: leave a spike unshifted in a pass if its best normalized xcorr is below "
                         "this (Klusters --threshold, default 0.70) [FK_REALIGN_MIN_SCORE]")
    ap.add_argument("--recenter-rms", type=int, default=_kd("FK_REALIGN_RECENTER_RMS", int, 0),
                    help="klusters: 1 = Klusters realign mode 2 (--recenter-rms): after the passes, shift each "
                         "unit so its channel-summed energy centroid lands on the peak [FK_REALIGN_RECENTER_RMS]")
    ap.add_argument("--rmin", type=float, default=_kd("FK_REALIGN_RMIN", float, 0.4),
                    help="klusters --recenter-rms: minimum mean resultant length of the energy profile; below "
                         "it the recenter is skipped (Klusters --rmin, default 0.4) [FK_REALIGN_RMIN]")
    ap.add_argument("--kernel", choices=["none", "gauss", "hann", "hamming", "template"],
                    default=_kd("FK_REALIGN_KERNEL", str, "hamming"),
                    help="klusters: the correlation window (Klusters --kernel, Preferences > Realignment > Correlation "
                         "window): hamming (default) / hann / gauss = a bell of --kernel-width samples each side of the "
                         "peak sample; template = the template's own energy profile; none = the whole window (the "
                         "pre-0.67.9 kernel).  Under a window the score is normalized by the energy the window admits "
                         "at each lag, so a second spike in the window (a collision) cannot steer the lag "
                         "[FK_REALIGN_KERNEL]")
    ap.add_argument("--kernel-width", type=int, default=_kd("FK_REALIGN_KERNEL_WIDTH", int, 16),
                    help="klusters --kernel-width: half-width of the gauss / hann / hamming window in samples of the "
                         "recording (default 16 = 0.49 ms at 32,552 Hz; 0 = half the peak position, Klusters' automatic) "
                         "[FK_REALIGN_KERNEL_WIDTH]")
    ap.add_argument("--upsample", type=int, default=1,
                    help="klusters: cubic-spline upsample factor for sub-sample matching "
                         "(2 = half-sample lags).  With --reextract the .res takes the whole samples and "
                         "the .rsf beside it the rest, and every space is cut at the sub-sample time "
                         "(neuro_io.cut_fractional); with --shift-spk the shift is rounded to whole samples")
    ap.add_argument("--reextract", action="store_true",
                    help="re-extract each spike's window from .fil at the corrected timestamp -> new .spk")
    ap.add_argument("--shift-spk", dest="shift_spk", action="store_true",
                    help="commit WITHOUT a .fil: circularly roll the existing .spk of each variant by the "
                         "per-spike integer offset (valid for high-pass .spk; the stderiv transform commutes "
                         "with a time shift).  The no-.fil equivalent of --reextract; pair with --refeaturize "
                         "to reproject the rolled windows onto .pca.  Mutually exclusive with --reextract.")
    ap.add_argument("--refeaturize", action="store_true",
                    help="reproject the re-extracted/rolled windows onto .pca.<variant> -> new .fet (implies "
                         "--reextract, or --shift-spk when that is set)")
    ap.add_argument("--fil", default=None, help="filtered signal path (default <base>.fil)")
    ap.add_argument("--variants", default=None,
                    help="'all' = every base-rate waveform variant with a .spk for the group (+ the --variant's "
                         "waveform token; a super-sampled _U<factor> space is never written by a commit -- Klusters' "
                         "Sync Feature Spaces or ndm_extractspikes --supersample rebuilds it); or a comma list of "
                         "feature spaces to refresh from .fil (default: standard + "
                         "stderiv if present).  Each is re-derived from the re-extracted raw window: "
                         "standard=raw; stderiv=SDIFF_ALLPAIRS+temporal-diff; stderiv_C4/_C5 use the "
                         "session's own spikeDetection.channelGroups[N].sdiffPairs pattern "
                         "(partner map / reference sets); then projected onto its .pca")
    ap.add_argument("--out-stage", "--out-tag", dest="out_tag", default="",
                    help="stage tag for committed outputs (default: empty -> overwrite the canonical "
                         ".res/.clu/.spk/.fet[.<variant>].<group> in place; the realign IS the commit). "
                         "Pass a tag only if you want a side-by-side copy, e.g. --out-tag realigned")
    ap.add_argument("--variant", default="",
                    help="feature variant the .clu/.spk/.fet adhere to (e.g. stderiv_C5): drives which "
                         ".spk is aligned and which .fet is refreshed, OVERRIDING the variant inferred from the .clu name. "
                         "The pipeline hard-codes 'stderiv' in the clu path, so a custom-sdiffPairs session "
                         "(stderiv_C5) needs this to name its real variant instead of leaning on "
                         "family-matching.  The .res stays the single shared copy (resolve_any).  "
                         "(FK_REALIGN_VARIANT)")
    ap.add_argument("--out-variant", default=None,
                    help="variant the .res/.clu adhere to (default: inferred from --clu, e.g. stderiv; "
                         "falls back to standard).  There is one .res/.clu under this variant; .spk/.fet "
                         "are written per feature space in --variants (standard raw, stderiv transform)")
    ap.add_argument("--emit-clu", dest="emit_clu", action="store_true", default=True,
                    help="re-emit the (label-unchanged) clu next to the committed .res/.spk/.fet so the "
                         "set opens in Klusters as a unit (default on)")
    ap.add_argument("--no-emit-clu", dest="emit_clu", action="store_false",
                    help="do NOT write the clu.  Use when the input --clu is a stage-tagged clu but the "
                         "outputs commit canonically (--out-tag ''): re-emitting would overwrite the BASE "
                         ".clu.<variant>.<group> with this stage's labels.  The stage clu already exists and "
                         "its labels are unchanged, so skipping the write keeps the base over-cluster intact.")
    ap.add_argument("--recut", action="store_true",
                    help="re-cut every variant's windows from the .fil at the CURRENT .res and move no spike "
                         "(zero offsets): the repair for windows committed with another geometry (before 0.51 "
                         "a commit cut them one sample after its alignment target) and the refresh after any "
                         ".res edit.  Implies --reextract; pair with --refeaturize and --variants all.  The "
                         ".clu is not re-emitted (no label changes)")
    ap.add_argument("--check", action="store_true",
                    help="report what a realign of this sort would do and write NOTHING: where the windows "
                         "on disk hold the spike time against the group's peakSampleIndex - 1 (with a .fil), "
                         "the spikes it would move, where each unit's template peaks against the target on the "
                         "windows as they are, and the same-sample spike pairs and inversions in the .res now "
                         "and after the shift.  The commit flags are ignored")
    ap.add_argument("--only-clusters", default="",
                    help="realign only these clusters (2,5,9 or @file with one id per line); every other spike "
                         "keeps its time and window (offset 0).  Klusters' automatic realign after an edit "
                         "touches only the clusters the edit made; fiber-morpho-localize uses this for the "
                         "clusters of its .morpho sort that merged clusters of the sort")
    ap.add_argument("--park-duplicates", dest="park_duplicates", action=argparse.BooleanOptionalAction,
                    default=bool(_kd("FK_REALIGN_PARK_DUPS", int, 0)),
                    help="after the shift, move the later spike of every same-unit pair that landed on one "
                         "sample (two detections of one spike; identical windows) to a new duplicates cluster (the "
                         "next free id; never 0) in the --clu, in place, as one child atom under it when the clu "
                         "has its .clc/.clp; with --out-tag "
                         "(the canonical .res is left alone) only in the clu emitted under the tag.  Rows are "
                         "never removed.  Cross-unit pairs are only listed (<base>.realign.<variant>.<group>"
                         "[.<tag>].tsv).  fiber-session's own commit parks; a stand-alone run only lists "
                         "unless this is set [FK_REALIGN_PARK_DUPS]")
    ap.add_argument("--out-res", default=None)
    ap.add_argument("--out-off", default=None)
    _fch.add_argument(ap, _g)
    cfgmod.apply_profile_knobs(ap, "fiber-realign")     # the knobs fiber-pipeline passes as flags: a run by hand reads them too
    cfgmod.check_choice_defaults(ap)
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-realign")
    a = ap.parse_args(argv)
    if a.recut and a.check:
        raise UsageError("fiber-realign: --recut writes, --check does not: pick one")
    if a.recut and a.shift_spk:
        raise UsageError("fiber-realign: --recut re-reads the .fil; --shift-spk would roll every window by zero")
    if a.check:
        a.reextract = a.refeaturize = a.shift_spk = False
    if a.recut:
        a.reextract = True
    # peak is needed for the klusters align and any commit; ntotal (the .fil width) is needed ONLY for
    # the .fil re-extraction path -- --shift-spk rolls the existing .spk, so it never reads the .fil.
    fil_path = a.reextract or (a.refeaturize and not a.shift_spk)
    need = ("nchan", "nsamp") + (("ntotal",) if fil_path else ()) \
        + (("peak",) if (a.peak is None and (fil_path or a.shift_spk or a.align_method == "klusters")) else ())
    cfg = sy.resolve_session_params(a.session, a.group, channels=a.channels, ntotal=a.ntotal,
                                    nchan=a.nchan, nsamp=a.nsamp, sr=a.sr, sdiff_pairs=a.sdiff_pairs,
                                    require=need)
    base, group, nsamp, nch = cfg["base"], cfg["group"], cfg["nsamp"], cfg["nchan"]
    peak = a.peak if a.peak is not None else cfg.get("peak")
    # the clu's variant (e.g. stderiv) drives BOTH which .spk is aligned and which variant is committed
    cv, _ctag = _parse_clu_variant_tag(a.clu, base, group) if a.clu else ("", "")
    # --variant (explicit) wins over the clu-name inference and --out-variant, so a stderiv_C5 session
    # names its real variant instead of the hard-coded 'stderiv' the pipeline puts in the clu path.
    out_variant = a.variant or (a.out_variant if a.out_variant is not None else (cv or "standard"))
    # Where do the windows on disk hold the spike time?  Measured against the .fil when there is one.
    # Windows cut with another geometry than the group's (a 0.38.1-0.50 commit cut them one sample
    # late) are aligned in their own, so each time moves onto its template's peak and the re-cut puts
    # that peak on timestamp_index(peak): one pass repairs them, where aligning at the group's index
    # would shift every window by the difference (and the next pass would shift it back).  Measured on
    # the aligned variant ONLY: an old commit re-cut the variants the .fil derives and merely rolled the
    # others, so another variant's geometry says nothing about these windows.
    align_index = win_note = None
    fil = a.fil or f"{base}.fil"
    if ((a.align_method == "klusters" or a.recut) and peak is not None and cfg.get("ntotal")
            and os.path.exists(fil)):
        wi = window_index(nio.open_signal(fil, cfg["ntotal"]), cfg, group, nio.read_res(base, group),
                          nsamp, nch, base, tokens=(out_variant,))
        tp = timestamp_index(peak)
        if wi is None:
            win_note = (f"not located in {os.path.basename(fil)} (cut from another signal, or no variant the "
                        f".fil derives)" + ("" if a.recut else f": aligned at the group's index {tp}"))
        elif wi.index == tp:
            win_note = (f".spk.{wi.variant}: the spike time at index {tp}, the group's geometry "
                        f"({wi.frac:.0%} of {wi.n} sampled windows re-cut identically)")
        else:
            align_index = wi.index
            what = (f"re-cut at {tp}" if a.recut else
                    f"a realign aligns at {wi.index}; --reextract or --recut re-cuts at {tp}" if a.check else
                    f"aligned at {wi.index}, re-cut at {tp}" if fil_path else
                    f"aligned at {wi.index}; --shift-spk keeps that geometry (re-cut with --reextract or --recut)")
            win_note = (f".spk.{wi.variant}: the spike time at index {wi.index}, NOT the group's {tp} "
                        f"({wi.frac:.0%} of {wi.n} sampled windows re-cut identically): {what}")
    J = _journal_path(base, group, a.out_tag)
    R = _journal_load(J) if (os.path.exists(J) and not a.check) else None
    if R is not None:
        # finish the interrupted commit exactly as it was planned, with its own offsets; no new alignment
        res_corr, off, ioff = R["res_corr"], R["off"], R["ioff"]
        res = res_corr
        if nio.read_res(base, group).size != res_corr.size:
            raise SystemExit(f"fiber-realign: {J}: an interrupted commit of {res_corr.size:,} spikes, but the .res "
                             "now has another count -- remove the journal only if you know the group is consistent")
        labels = None
        a.emit_clu = False
        a.shift_spk, a.reextract = R["mode"] == "shift", R["mode"] == "reextract"
        a.refeaturize = bool(R["refeaturize"])
        left = [v for v in R["want"] if v not in R["done"]]
        _log(f"finishing an interrupted commit ({os.path.basename(J)}): {len(R['done'])} variant(s) already "
             f"written, {len(left)} left ({', '.join(left) or 'none'}), then the .res")
    elif a.recut:
        res = np.asarray(nio.read_res(base, group), np.int64)
        off = np.zeros(res.size, np.float32); ioff = np.zeros(res.size, np.int32); res_corr = res.copy()
        labels = nio.read_clu_file(a.clu, n_spikes=res.size)[1] if a.clu else None
        a.emit_clu = False                                 # no label changes: nothing to re-emit
        _log(f"recut: {res.size:,} spikes re-cut at their current times (no alignment)")
    else:
        res, off, ioff, res_corr, spk, spk_path, labels = realign(
            base, group, nsamp, nch, a.clu, a.max_shift, a.iters, a.min_n,
            method=a.align_method, peak=peak, min_score=a.min_score, upsample=a.upsample,
            variant=out_variant, recenter=bool(a.recenter_rms), rmin=a.rmin, align_index=align_index,
            chunks=_fch.parse(a.chunks), sr=cfg["sr"], chunk_min=a.chunk_length,
            kernel=a.kernel, kernel_width=(a.kernel_width or None), only=_only_clusters(a.only_clusters), jobs=a.jobs)
        if a.only_clusters:
            _det("only", f"{len(_only_clusters(a.only_clusters)):,} cluster(s) realigned; every other spike keeps "
                         "its time and window")
        if _fch.parse(a.chunks) is not None:
            _det("chunks", _fch.describe(_fch.parse(a.chunks), a.chunk_length) + "; their spikes are not moved")
            labels = _fch.mark_inactive(labels, res, cfg["sr"], _fch.parse(a.chunks), a.chunk_length)
    if win_note:
        _det("windows", win_note)
    if a.check:
        _log("check: nothing written")
        target = align_index if align_index is not None else (timestamp_index(peak) if peak is not None else None)
        realign_report(res, res_corr, ioff, labels, spk, target, min_n=a.min_n)
        return
    if labels is not None:
        # Aligning two detections of one spike onto the same template peak puts them on one sample with
        # identical windows (the detector drops identical positions; the commit makes new ones).  Park the
        # later of each same-unit pair (opt-in, in place on the --clu), list every pair for review.
        realign_report(res, res_corr, ioff, labels)
        same, cross = time_coincidences(res_corr, labels)
        if len(same):                                     # a reserved cluster is many cells, not one: no parking
            same = same[~_fch.is_reserved(np.asarray(labels)[same[:, 0]])]
        parked = same[:, 1] if (a.park_duplicates and len(same) and a.clu) else np.zeros(0, np.int64)
        if parked.size and a.out_tag and not a.emit_clu:
            _det("parked", "none: a side-by-side commit (--out-tag) parks only in the clu it emits, and "
                           "--no-emit-clu writes none")
            parked = np.zeros(0, np.int64)
        if parked.size and not a.out_tag:
            park_duplicates(base, group, a.clu, parked)    # the shared .res moved: so does the input sort
        elif parked.size:
            # a side-by-side commit leaves the canonical .res, and so the input sort, alone: the parking
            # goes only into the clu it emits under the tag
            _det("parked", f"{parked.size:,} duplicate spike(s) -> cluster {duplicates_cluster(labels)} "
                           "(duplicates) in the clu emitted under "
                           f"tag {a.out_tag} (the input clu is left as it is)")
        listed = labels
        if parked.size:
            _dup = duplicates_cluster(labels)
            labels = np.asarray(labels).copy(); labels[parked] = _dup   # an emitted clu carries the parking
        if len(same) or len(cross):
            # rows and times are those of the .res this run writes: the stage's, or the tagged copy's
            tsv = nio.session_path(base, "realign", group, variant=cv or out_variant,
                                   tag=a.out_tag or _ctag) + ".tsv"
            write_coincidences(tsv, res_corr, listed, same, cross, parked)
            _det("pairs", f"{tsv}" + ("" if parked.size or not len(same) else
                                      "  (same-unit pairs listed, not parked: --park-duplicates)"))


    # realignment shifts timestamps/waveforms but NOT cluster assignments, so emit the clu unchanged
    # under the same variant+tag -- this completes the .clu/.res/.spk/.fet set Klusters loads together
    # (without it the realigned .res has no matching .clu and the set can't be opened as a unit).
    # Skipped under --no-emit-clu: when --clu is stage-tagged but outputs commit canonically, this write
    # would overwrite the BASE .clu.<variant>.<group> with the stage's labels (the stage clu already exists).
    # The sub-sample part of each time (the .rsf beside the .res; neuro_io.rsf_offsets_for): the windows on
    # disk were cut at res + its offsets, so a measured offset is from there.  A re-cut from the .fil keeps
    # the whole sub-sample time -- the .res takes the whole samples, the .rsf the rest -- and cuts every
    # space there (cut_fractional); a roll of the .spk (--shift-spk) moves whole samples and keeps the .rsf.
    _rr_in = nio.resolve_any(base, "res", group)
    _rsf_in = nio.rsf_path_for_res(_rr_in.path) if getattr(_rr_in, "found", False) else ""
    frac_old, had_rsf = (nio.rsf_offsets_for(_rr_in.path, res.size) if _rsf_in else
                         (np.zeros(res.size, np.float32), False))
    if R is not None:
        frac = np.asarray(R["frac"], np.float32)
    elif (a.reextract or (a.refeaturize and not a.shift_spk)) and not a.recut:
        total = np.asarray(off, np.float64) + frac_old
        ioff = np.rint(total).astype(np.int32)
        res_corr, held = keep_in_order(res, res + ioff.astype(np.int64))
        ioff[held] = 0
        frac = np.where(held, frac_old, total - ioff).astype(np.float32)
        frac = np.clip(frac, -0.5, 0.5)
        if np.any(frac != 0):
            _det("sub-sample", f"{int(np.count_nonzero(frac)):,} spikes keep a sub-sample offset "
                               f"(mean |offset| {float(np.abs(frac).mean()):.3f} sample) -> the .rsf beside the .res")
    else:
        frac = frac_old
    if had_rsf:
        _det("rsf", f"{os.path.basename(_rsf_in)}: the windows were cut at the sub-sample times")

    if a.emit_clu:
        clu_out = nio.write_clu(base, group, np.asarray(labels, np.int64), variant=out_variant, tag=a.out_tag)
        _det("clu", f"{clu_out}   (ids unchanged)")
    else:
        _det("clu", "re-emit skipped (--no-emit-clu); base over-cluster intact")

    if a.shift_spk:
        if a.reextract:
            ap.error("--shift-spk and --reextract are mutually exclusive (one reads the "
                             ".fil, the other rolls the existing .spk)")
        if a.variants and a.variants.strip() == "all":
            want = _variants_on_disk(base, group) + [out_variant]
        elif a.variants:
            want = [v.strip() for v in a.variants.split(",") if v.strip()]
        else:
            want = ["standard"] + [v for v in ("stderiv",) if _variant_present(base, group, v)]
        refreshed = {}                                     # resolved token -> committed waveform
        want = _drop_supersampled(list(dict.fromkeys(_resolve_variant_token(base, group, v) for v in want)), base, group)
        want, done = (list(R["want"]), list(R["done"])) if R is not None else (want, [])
        _journal_save(J, res_corr, off, ioff, frac=frac, mode="shift", want=want, done=done, refeaturize=bool(a.refeaturize))
        for v in want:
            if v in done:
                continue
            try:
                spk_v, _r = open_waveforms(base, group, nsamp, nch, v)
            except Exception:
                _log(f"variant '{v}': no .spk, skipping"); continue
            # Write under the token that was actually RESOLVED, not the one asked
            # for.  resolve_input family-matches a bare request, so asking for
            # 'stderiv' on a custom-pattern session hands back .spk.stderiv_C5.N --
            # and writing that rolled waveform back as .spk.stderiv.N would label a
            # C5-derived file as plain allpairs stderiv.  The roll itself is a
            # circular shift and is transform-agnostic, so any token is fine to
            # roll; only the provenance label has to stay honest.
            vout = _r.variant or v
            wav = roll_spikes(np.asarray(spk_v[:len(res_corr)]), ioff)        # circular per-spike roll
            spk_out = nio.write_spk(base, group, wav, variant=vout, tag=a.out_tag)
            refreshed[vout] = wav
            _log(f"rolled {len(wav):,} {vout} spikes by offset (no .fil) → {spk_out}")
            if a.refeaturize:
                try:
                    basis = fpca.read_pca(base, group, prefer=[vout, "standard", ""]
                                          if nio.variant_family(vout) == "standard" else [vout, "D"])
                except FileNotFoundError:
                    basis = None
                    _det("fet", f"no .pca basis for {vout}; .fet not written")
                if basis is not None:
                    fet = refeaturize(wav, res_corr, basis)
                    fet_out = nio.write_fet(base, group, fet, variant=vout, tag=a.out_tag)
                    _det("fet", f"{fet_out}   ({fet.shape[1]} features incl. time)")
            done.append(v)
            _journal_save(J, res_corr, off, ioff, frac=frac, mode="shift", want=want, done=done, refeaturize=bool(a.refeaturize))
        if a.refeaturize:
            _refresh_lag_alias_fets(base, group, _with_done(refreshed, R, base, group, nsamp, nch), res_corr,
                                    a.out_tag)
    elif a.reextract or a.refeaturize:
        fil = a.fil or f"{base}.fil"
        filmm = nio.open_signal(fil, cfg["ntotal"])
        # Cut where neurosuite-3 cuts (the timestamp at peakSampleIndex - 1, the klusters target), PLUS
        # one preceding sample (nsamp+1) so the stderiv temporal diff at t=0 uses the true previous .fil
        # sample; standard = raw_ext[:, 1:, :].  (Until 0.51 this read at peakSampleIndex: every committed
        # window sat one sample after its alignment target and after a fresh extraction at the same time.)
        # with sub-sample offsets every window is cut at res + offset (cut_fractional, byte for byte
        # neurosuite-3's extractSpikeWindows with SpikeWindowSpec::offsets); without, at whole samples
        raw_ext = (nio.cut_fractional(filmm, cfg["channels"], res_corr, nsamp, timestamp_index(peak),
                                      offsets=frac, lead=1) if np.any(frac != 0) else
                   reextract_from_fil(filmm, cfg["channels"], res_corr, nsamp + 1, timestamp_index(peak) + 1))
        # which feature spaces to refresh: standard always; stderiv (+any listed) when present
        if a.variants and a.variants.strip() == "all":
            want = _variants_on_disk(base, group) + [out_variant]
        elif a.variants:
            want = [v.strip() for v in a.variants.split(",") if v.strip()]
        else:
            want = ["standard"] + [v for v in ("stderiv",) if _variant_present(base, group, v)]
        # Resolve each requested token to the one actually on disk BEFORE choosing a
        # transform.  A bare 'stderiv' family-matches .spk.stderiv_C5.N, and deciding
        # on the requested name would apply the allpairs transform to a session whose
        # waveforms were built from a custom sdiffPairs pattern -- then write the
        # result under a token claiming otherwise.  Deciding on the resolved token is
        # what makes the refusal below reachable at all.
        want = _drop_supersampled(list(dict.fromkeys(_resolve_variant_token(base, group, v) for v in want)), base, group)
        refreshed = {}                                     # resolved token -> committed waveform
        want, done = (list(R["want"]), list(R["done"])) if R is not None else (want, [])
        _journal_save(J, res_corr, off, ioff, frac=frac, mode="reextract", want=want, done=done,
                      refeaturize=bool(a.refeaturize))
        for v in want:
            if v in done:
                continue
            wav = _derive_from_fil(v, raw_ext, cfg, group)
            if wav is not None:
                how = f"re-extracted {len(wav):,} {v} spikes from {fil}"
            else:
                # transform-agnostic, like --shift-spk: better than leaving this .spk/.fet stale
                # against the shifted .res (what skipping used to do)
                try:
                    spk_v, _r = open_waveforms(base, group, nsamp, nch, v)
                except Exception:
                    spk_v, _r = None, None
                if _r is None or _r.variant != v:          # never roll a fallback file under v's name
                    _log(f"variant '{v}': no .spk.{v} to roll either; skipping"); continue
                wav = roll_spikes(np.asarray(spk_v[:len(res_corr)]), ioff)
                how = f"rolled {len(wav):,} {v} spikes by offset (the .fil cannot derive it)"
            spk_out = nio.write_spk(base, group, wav, variant=v, tag=a.out_tag)
            refreshed[v] = wav
            _log(f"{how} → {spk_out}")
            if a.refeaturize:
                try:
                    basis = fpca.read_pca(base, group, prefer=[v, "standard", ""] if v == "standard"
                                          else [v, "D"])
                except FileNotFoundError:
                    basis = None
                    _det("fet", f"no .pca basis for {v}; .fet not written")
                if basis is not None:
                    fet = refeaturize(wav, res_corr, basis)
                    fet_out = nio.write_fet(base, group, fet, variant=v, tag=a.out_tag)
                    _det("fet", f"{fet_out}   ({fet.shape[1]} features incl. time)")
            done.append(v)
            _journal_save(J, res_corr, off, ioff, frac=frac, mode="reextract", want=want, done=done,
                          refeaturize=bool(a.refeaturize))
        if a.refeaturize:
            _refresh_lag_alias_fets(base, group, _with_done(refreshed, R, base, group, nsamp, nch), res_corr,
                                    a.out_tag)

    # COMMIT POINT -- written LAST, after every .spk/.fet/.clu above, and then the journal is removed.  A
    # run that dies earlier leaves the journal; the next run finishes this commit from it (see
    # _journal_path).  Writing the .res first (as up to 0.56) left shifted times beside the old windows,
    # and a re-run shifted them twice.
    # .res is the ONE shared artifact (resolve_any finds it under whatever token it wears): commit the
    # correction back to THAT file, not a feature-variant copy.  Without this, realigning a session whose
    # res is .res.stderiv.N under a stderiv_C5 clu (out_variant=stderiv_C5) spawns a SECOND .res.stderiv_C5.N
    # -- two res per folder, which breaks the single-res invariant.  A stage-tagged commit keeps the tag.
    _rr = nio.resolve_any(base, "res", group)
    _res_variant = _rr.variant if getattr(_rr, "found", False) else out_variant
    res_out = nio.write_res(base, group, res_corr, variant=_res_variant, tag=a.out_tag)
    # the .rsf follows the .res it belongs to: written whenever an offset is not 0 or the .res had one
    rsf_out = nio.rsf_path_for_res(res_out)
    if rsf_out and (had_rsf or np.any(frac != 0)):
        nio.write_rsf(rsf_out, frac, group=group)
        _det("rsf", f"{rsf_out}   ({int(np.count_nonzero(frac)):,} spikes off the whole sample)")
    np.save(a.out_off or nio.session_path(base, "offsets", group) + ".npy", off.astype(np.float32))
    if a.out_res:                                          # optional extra explicit copy
        nio.write_res_file(a.out_res, res_corr)
        if rsf_out and (had_rsf or np.any(frac != 0)) and nio.rsf_path_for_res(a.out_res):
            nio.write_rsf(nio.rsf_path_for_res(a.out_res), frac, group=group)
    if os.path.exists(J):
        os.remove(J)                                       # the commit is complete
    _log("committed timestamps")
    _det("res", f"{res_out}   (variant {out_variant or 'canonical'}, "
                f"{'overwrote canonical' if not a.out_tag else f'tag={a.out_tag}'})")
    if R is not None:                                      # the interrupted commit is finished: now the run
        _log("interrupted commit finished; running the requested alignment")   # that was asked for
        main(argv)


if __name__ == "__main__":
    main()
