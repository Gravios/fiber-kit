# ════════════════════════════════════════════════════════════════════════════
#  fiber_pca.py — standalone neurosuite-3 .pca/.pcaD basis: I/O, fit, project,
#  and the Stage-2 PCA-projection-energy canonical shift.
#
#  Makes fiber-kit self-contained for the Klusters-style realign + reproject that
#  process_pca / process_alignspikes_pca (ndmanager-plugins) provide in C++, so the
#  package does not depend on the state of that pipeline.  Pairs with
#  fiber_lib.template_offsets, which already implements Stage 1 (per-spike
#  cross-correlation alignment to the cluster template, iters=2, max_shift=5).
#
#  ── .pca.N / .pcaD.N binary layout — PCAE (mirror of libneurosuite-core) ──
#    int32 header   :  magic=0x50434145 ("PCAE"), version,
#                      nCh, data2use, nComp, recShift, centered,
#                      [v2+: method, nInputChannels]
#    nCh   x  data2use            double  : per-channel mean window  (ALL channels)
#    nCh   x  nComp x data2use    double  : eigenvectors, col-major  (ALL channels)
#  Block-wise (all means, then all eigenvectors) and means written UNCONDITIONALLY
#  (the `centered` flag governs whether projection subtracts the mean, NOT whether
#  the means are stored).  This module reads+writes the SAME PCAE format as
#  neurosuite::core::{loadPca,writePca}; the Method enum below mirrors
#  neurosuite::core::Method exactly (cross-repo contract).
#
#  The projection window is samples [recShift : recShift + data2use] of each spike;
#  recShift is stored in the header (so the window start is not guessed).
# ════════════════════════════════════════════════════════════════════════════
import argparse
import enum
import struct
import os
import warnings
import numpy as np
from pathlib import Path

try:
    from . import neuro_io as nio, session_yaml as sy
except ImportError:
    import neuro_io as nio, session_yaml as sy


# ── PCAE format + transform method (mirror of libneurosuite-core/pca_projection.hpp) ──
PCAE_MAGIC   = 0x50434145          # "PCAE"
PCAE_VERSION = 2                   # v2 adds method + nInputChannels


class Method(enum.IntEnum):
    """Transform a basis was trained against.  Integer values MUST match
    neurosuite::core::Method exactly — a basis written by either repo is read by
    the other.  Flattened (no separate sdiffOrder), so illegal combinations are
    unrepresentable."""
    STANDARD          = 0          # raw waveform, no transform
    SDIFF_FIRST       = 1          # spatial derivative only
    SDIFF_LAPLACIAN   = 2
    SDIFF_ALLPAIRS    = 3
    STDERIV_FIRST     = 4          # spatial derivative + temporal first-difference
    STDERIV_LAPLACIAN = 5
    STDERIV_ALLPAIRS  = 6          # canonical
    STDERIV_CUSTOM     = 7         # per-group sdiffPairs partner map    (stderiv_C4)
    STDERIV_CUSTOM_CAR = 8         # per-group sdiffPairs reference sets (stderiv_C5)
    STDERIV_EXPR       = 9         # per-group sdiffPairs expressions    (stderiv_C6)


def method_tag(m):
    """Chain-of-custody tag ('standard' / 'sdiff' / 'stderiv') for a Method."""
    m = Method(m)
    if m in (Method.SDIFF_FIRST, Method.SDIFF_LAPLACIAN, Method.SDIFF_ALLPAIRS):
        return "sdiff"
    if m in (Method.STDERIV_FIRST, Method.STDERIV_LAPLACIAN, Method.STDERIV_ALLPAIRS,
             Method.STDERIV_CUSTOM, Method.STDERIV_CUSTOM_CAR, Method.STDERIV_EXPR):
        return "stderiv"
    return "standard"


def has_temporal_diff(m):
    """True if the method applies the temporal first-difference (stderiv vs sdiff/raw)."""
    return Method(m) in (Method.STDERIV_FIRST, Method.STDERIV_LAPLACIAN,
                         Method.STDERIV_ALLPAIRS, Method.STDERIV_CUSTOM,
                         Method.STDERIV_CUSTOM_CAR, Method.STDERIV_EXPR)


def spatial_order(m):
    """Spatial-derivative order a method applies (0=none, 1=first, 2=laplacian,
    3=allpairs, 4=custom pattern, 5=custom reference-set, 6=custom expressions).
    Mirrors neurosuite::core::spatialOrder."""
    m = Method(m)
    if m in (Method.SDIFF_FIRST, Method.STDERIV_FIRST):
        return 1
    if m in (Method.SDIFF_LAPLACIAN, Method.STDERIV_LAPLACIAN):
        return 2
    if m in (Method.SDIFF_ALLPAIRS, Method.STDERIV_ALLPAIRS):
        return 3
    if m is Method.STDERIV_CUSTOM:
        return 4
    if m is Method.STDERIV_CUSTOM_CAR:
        return 5
    if m is Method.STDERIV_EXPR:
        return 6
    return 0

def read_pcad(path):
    """Read a neurosuite-3 PCAE .pca/.pcaD basis.

    Returns dict(nCh, data2use, nComp, centered, recShift, method, nInputChannels,
                 means  (nCh, data2use),
                 evec   (nCh, nComp, data2use)  -- evec[ch,k] is eigenvector k).
    Header field order matches neurosuite::core (recShift BEFORE centered).  Means
    are always present (block-wise body).  v1 files (no transform descriptor) load
    as method=STANDARD, nInputChannels=0."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: too short for a PCAE header")
    magic, version = struct.unpack("<2i", raw[:8])
    if magic != PCAE_MAGIC:
        raise ValueError(f"{path}: not a PCAE file (magic={magic:#x}); regenerate as PCAE")
    if not 1 <= version <= PCAE_VERSION:
        raise ValueError(f"{path}: unsupported PCAE version {version}")
    nCh, data2use, nComp, recShift, centered = struct.unpack("<5i", raw[8:28])
    if version >= 2:
        method, nInputChannels = struct.unpack("<2i", raw[28:36])
        off = 36
    else:
        method, nInputChannels, off = int(Method.STANDARD), 0, 28
    body = np.frombuffer(raw, "<f8", offset=off)
    n_means = nCh * data2use
    n_evec = nCh * nComp * data2use
    if body.size != n_means + n_evec:
        raise ValueError(f"{path}: {body.size} doubles != means {n_means} + evec {n_evec}")
    means = body[:n_means].reshape(nCh, data2use).copy()
    evec = body[n_means:].reshape(nCh, nComp, data2use).copy()
    return dict(nCh=nCh, data2use=data2use, nComp=nComp, centered=int(centered),
                recShift=recShift, method=int(method), nInputChannels=int(nInputChannels),
                means=means, evec=evec)


def read_pca(base, elec, prefer=None):
    """Resolve and read <base>.pca[.<variant>].<elec> (RAW/standard first by default), returning
    the read_pcad dict tagged _pca/_path for amplitude-basis use.  Centralizes .pca resolve+read
    here next to read_pcad (neuro_io owns res/clu/fet/spk; fiber_pca owns .pca/.pcaD — and since
    fiber_pca imports neuro_io, this is the only side that can hold both).  RAW/standard only by
    default — never the stderiv .pcaD.  Raises FileNotFoundError if absent."""
    r = nio.resolve_input(base, "pca", elec, prefer or nio.prefer_standard())
    if not r.found:
        raise FileNotFoundError(f"no .pca for {base} elec {elec}")
    b = read_pcad(r.path)
    b["_pca"] = True                                      # tag for fiber_localize._profile dispatch
    b["_path"] = r.path
    return b


def write_pcad(path, means, evec, recShift, centered=0,
               method=Method.STANDARD, n_input_channels=0):
    """Write a PCAE v2 .pca/.pcaD (block-wise means-then-evec, col-major
    eigenvectors), byte-compatible with neurosuite::core::writePca.
    means (nCh,data2use); evec (nCh,nComp,data2use).  `method` is the transform the
    basis was trained against; `n_input_channels` is the raw channel count the
    transform consumes (0 ⇒ == nCh, i.e. no channel drop)."""
    means = np.ascontiguousarray(means, np.float64)
    evec = np.ascontiguousarray(evec, np.float64)
    nCh, data2use = means.shape
    nComp = evec.shape[1]
    nin = int(n_input_channels) if int(n_input_channels) > 0 else nCh
    with nio.atomic_write(path, "wb") as f:
        # header order matches core: magic, version, nCh, data2use, nComp,
        # recShift, centered, method, nInputChannels
        f.write(struct.pack("<9i", PCAE_MAGIC, PCAE_VERSION, nCh, data2use, nComp,
                            int(recShift), int(centered), int(method), nin))
        f.write(means.tobytes())                          # nCh x data2use
        f.write(evec.tobytes())                           # nCh x (nComp x data2use), col-major per ch
    return path


def extract_windows(spk, recShift, data2use):
    """(N, nsamp, nCh) waveforms -> (N, data2use, nCh) PCA window [recShift:recShift+data2use]."""
    return np.asarray(spk, np.float64)[:, recShift:recShift + data2use, :]


def fit_basis(windows, nComp=3, centered=True):
    """Per-channel temporal PCA (the process_pca fit).  windows (N, data2use, nCh).
    Returns means (nCh,data2use), evec (nCh,nComp,data2use).  Eigenvectors come from the
    mean-subtracted covariance regardless of `centered`; `centered` is only recorded in
    the file and governs projection-time mean subtraction."""
    N, data2use, nCh = windows.shape
    means = np.zeros((nCh, data2use)); evec = np.zeros((nCh, nComp, data2use))
    for ch in range(nCh):
        X = windows[:, :, ch]
        mu = X.mean(0); Xc = X - mu
        C = (Xc.T @ Xc) / max(N - 1, 1)
        w, V = np.linalg.eigh(C)
        V = V[:, ::-1][:, :nComp]                         # top nComp eigenvectors (cols)
        # sign convention: largest-magnitude entry positive (reproducible across runs)
        for k in range(nComp):
            if V[np.argmax(np.abs(V[:, k])), k] < 0:
                V[:, k] = -V[:, k]
        means[ch] = mu; evec[ch] = V.T
    return means, evec


def project(windows, basis):
    """Project windows (N, data2use, nCh) onto the basis -> features (N, nCh*nComp),
    channel-major then component (the .fet column order of process_pca).  Subtracts the
    per-channel mean iff basis['centered']."""
    means, evec, centered = basis["means"], basis["evec"], basis["centered"]
    nCh, nComp, _ = evec.shape
    out = np.empty((len(windows), nCh * nComp))
    col = 0
    for ch in range(nCh):
        X = windows[:, :, ch]
        if centered:
            X = X - means[ch]
        out[:, col:col + nComp] = X @ evec[ch].T          # (N, nComp)
        col += nComp
    return out


def read_cluster_basis(base, elec, method="standard"):
    """Resolve and read the GLOBAL per-channel PCA basis used for clustering features
    (the ndm_pca / process_pca basis).  `method`: 'standard' (raw .pca) or 'stderiv'
    (.pca.stderiv).  Returns the basis dict (means, evec, recShift, data2use, centered)
    or None if absent, so callers can fall back to a per-call local SVD.  nComponents and
    the window come from the basis header (= the session.yaml `nFeatures` the basis was fit
    with), so regenerating the basis at a different nFeatures (2 -> 4) or with --varimax
    propagates into clustering without any code change here."""
    req = "standard" if method in (None, "") else str(method)
    if req == "standard":
        prefer = nio.prefer_standard()
    else:
        # A .pca is MethodSpecific: it must never be satisfied from another FAMILY, because the
        # basis would then have been fit against a different transform than the waveforms it is
        # about to project -- silently, since the projection is a valid linear map either way.
        # But a SUFFIXED token of the same family is the right file: a session extracted as
        # stderiv_C5 has .pca.stderiv_C5.<g> and no .pca.stderiv.<g>, and a caller asking for
        # 'stderiv' wants exactly that.  Discover them by scanning, as resolve_any does for
        # Shared artifacts -- no fixed list can enumerate the suffixes.
        #
        # ORDER MATTERS.  resolve_input family-scans a bare token itself and deliberately
        # RAISES when the family has several members ("pass the exact token").  The scanned
        # list holds those exact tokens -- but appended AFTER the bare req they are
        # unreachable in exactly the several-member case: the raise from req's own scan
        # aborts the walk before they are tried.  That case is now the NORMAL layout of a
        # lag-alias session (fiber-session --emit-pca writes .pca.<method>_D<lag><dims>
        # beside the method basis), and it silently cost callers the global basis: the fine
        # split fell back to a local SVD, --emit-fet skipped, and anchor-link's --feat-lag
        # scored the raw template.  So the bare req leads only while its exact file exists;
        # otherwise the exact tokens (method basis first) lead and req trails as the
        # legacy-glued-form fallback.
        fam = _same_family_variants(base, elec, req)
        if fam and not os.path.exists(nio.session_path(base, "pca", elec, variant=req)):
            prefer = fam + [req]
        else:
            prefer = [req] + fam
    try:
        r = nio.resolve_input(base, "pca", elec, prefer)
    except Exception:
        return None
    if not getattr(r, "found", False):
        return None
    b = read_pcad(r.path)
    b["_path"] = r.path
    b["_variant"] = getattr(r, "variant", "") or ""
    if b["_variant"] and b["_variant"] != req:
        # Say so once, here, rather than in each of the six callers' banners.
        print(f"[pca] basis request '{req}' resolved to {os.path.basename(r.path)} (same family)")
    return b


def _same_family_variants(base, elec, req):
    """Tokens of <base>.pca.<tok>.<elec> on disk whose FAMILY matches `req`:
    extraction-method tokens first, _D<lag><dims> feature-space aliases after them,
    longest first within each class.

    Family = the custody grammar's (neuro_io.parse_variant_token): stderiv, stderivex, cmstd and
    stderiv_<kind><order>[_D<lag><dims>] are all the stderiv family.  A malformed/opaque token is
    its own family and so can only ever satisfy itself, which is the intended containment.

    The method-before-alias order is load-bearing: a family request wants the basis the
    waveforms were FIT against, and a _D alias (fiber-session --emit-pca) is a widened
    re-expression of that basis, not a second method.  Callers that lag-expand the result
    themselves (cluster_features via _lag) would double-expand an alias, so the alias is
    reachable only when it is all the family has."""
    fam = nio.variant_family(req)
    base = nio.layout_base(base, "pca", elec)             # the group's directory in a units session
    d = os.path.dirname(os.path.abspath(base)) or "."
    stem = os.path.basename(base) + ".pca."
    tail = "." + str(elec)
    out = []
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for n in names:
        if not (n.startswith(stem) and n.endswith(tail)):
            continue
        tok = n[len(stem):-len(tail)]
        if tok and tok != req and nio.variant_family(tok) == fam:
            out.append(tok)
    return sorted(out, key=lambda t: (nio.parse_variant_token(t).lag > 0, -len(t), t))


def lag_basis(basis, lag, *, keep_pc2=True):
    """Express the lagged-PC1 space as an ORDINARY PCAE basis on a widened window.

    PC1 evaluated at window offset k is the same number as PC1 PLACED at offset k inside a
    window widened by `lag` on each side.  So the whole construction is a standard
    (means, evec, recShift, data2use) basis -- which means Klusters, process_pca and
    ndm_refeaturize consume it with no special case, and the .fet a run emits is exactly the
    projection of this file rather than something only fiber-kit knows how to reproduce.

        recShift' = recShift - lag        data2use' = data2use + 2*lag
        evec'[ch] = [PC1 @0, PC1 @lag, PC1 @2*lag] (+ [PC2 @lag])

    centered=0 deliberately.  A widened window has a widened mean, and no slice of the narrow
    per-channel mean is the correct mean for all three lags at once, so keeping centered=1 would
    make the emitted .fet disagree with this basis by a per-column constant.  Dropping the mean
    subtraction makes the two exactly consistent; the resulting DC offset is a pure translation of
    the feature space, removed anyway by cluster_features' top-`dims` SVD, and irrelevant to both
    KlustaKwik and a Klusters feature plot."""
    evec, rs, d2u = basis["evec"], int(basis["recShift"]), int(basis["data2use"])
    nCh, nComp, _ = evec.shape
    lag = int(lag)
    if nComp < 2:
        keep_pc2 = False
    per = 3 + (1 if keep_pc2 else 0)
    wide = d2u + 2 * lag
    E = np.zeros((nCh, per, wide))
    for ch in range(nCh):
        for k in range(3):
            E[ch, k, k * lag:k * lag + d2u] = evec[ch][0]
        if keep_pc2:
            E[ch, 3, lag:lag + d2u] = evec[ch][1]
    return dict(means=np.zeros((nCh, wide)), evec=E, recShift=rs - lag,
                data2use=wide, centered=0,
                method=basis.get("method", 0), _lag=lag, _lag_pc2=bool(keep_pc2))


def lag_project(windows_fn, basis, lag, *, keep_pc2=True):
    """PC1 sampled at three time lags per channel, optionally plus PC2 at lag 0.

    A shift-AWARE alternative to the (PC1,PC2,PC3) columns of the .fet.  `windows_fn(shift)`
    must return the PCA window displaced by `shift` samples, so the caller owns the bounds.

    Per channel the columns are [PC1@-lag, PC1@0, PC1@+lag] (+ [PC2@0] when keep_pc2), i.e.
    4 features/channel at the default, against 3 for the classic basis.  Since
    (f(+L) - f(-L))/2L ~ dPC1/dt and (f(+L) + f(-L) - 2f(0)) ~ d2PC1/dt2, the triple spans
    approximately {PC1, PC1', PC1''} -- the shift structure is represented EXPLICITLY instead
    of leaking into a shape component.

    Why PC3 is dropped: on the reference session the third component of the classic basis is
    almost pure sub-sample alignment jitter (|cos| 0.82 with the template's temporal derivative,
    7.8% of between-cluster difference variance) -- a nuisance axis the splitter is free to cut
    on.  The lag triple now carries that information per channel, so PC3 is redundant.  PC2 is
    NOT redundant: it is genuine orthogonal shape and dropping it costs within-chunk separation.

    Choose `lag` on the basis's own timebase, not by copying an integer: it must be wide enough
    that the three copies span a real derivative basis rather than three near-duplicates.  On the
    reference session (32552 Hz, 25-sample window) the basis condition number runs 10.6 at lag 1,
    2.4 at lag 2, 1.8 at lag 3; matching quality peaks at lag 3 (~92 us) and decays by lag 6."""
    evec, means, centered = basis["evec"], basis["means"], basis["centered"]
    nCh, nComp, _ = evec.shape
    if nComp < 2 and keep_pc2:
        keep_pc2 = False
    per = 3 + (1 if keep_pc2 else 0)
    shifts = (-int(lag), 0, int(lag))
    W = {sh: windows_fn(sh) for sh in shifts}
    out = np.empty((len(W[0]), nCh * per))
    for ch in range(nCh):
        col = ch * per
        for k, sh in enumerate(shifts):
            X = W[sh][:, :, ch]
            if centered:
                X = X - means[ch]
            out[:, col + k] = X @ evec[ch][0]
        if keep_pc2:
            X = W[0][:, :, ch]
            if centered:
                X = X - means[ch]
            out[:, col + 3] = X @ evec[ch][1]
    return out


def hybrid_stack(w_method, w_raw):
    """The hybrid waveform array: the method's (stderiv) windows with the PAIRED raw
    (.spk.standard) windows of the same spikes appended as trailing channels, (N, T, nCh + nRaw).
    One array so every aligner call in the fine split shifts both blocks by the same amount
    (fiber_lib's align-channel lever keeps the raw block from voting in that alignment), and so
    no feature-builder call site needs a second argument it could forget to pass."""
    a = np.asarray(w_method, np.float64); b = np.asarray(w_raw, np.float64)
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f"hybrid_stack: {a.shape} and {b.shape} disagree in spikes or samples")
    return np.concatenate([a, b], axis=2)


def hybrid_basis(std_basis, *, pcs=2, scale=1.0, gain=1.0, nraw=None):
    """The `_hyb` record carried ON the cluster basis (next to `_lag`): the standard basis cut to
    its leading `pcs` components per channel, the block scale, and the gain that puts the raw
    block on the method block's scale (set from data by fit_hybrid_gain).  `nraw` is the raw
    channel count the stacked array carries (defaults to the basis's)."""
    evec = np.asarray(std_basis["evec"], np.float64)
    pcs = max(1, min(int(pcs), evec.shape[1]))
    cut = dict(std_basis)
    cut["evec"] = evec[:, :pcs, :].copy()
    cut.pop("_lag", None); cut.pop("_lag_pc2", None)
    return dict(basis=cut, pcs=pcs, scale=float(scale), gain=float(gain),
                nraw=int(nraw if nraw is not None else evec.shape[0]))


def _method_block(w, basis):
    """The method block's features of an already-aligned (N, T, nCh) array: the lag space when
    the basis carries `_lag`, else the classic projection.  None on a channel-count mismatch."""
    nb = basis["evec"].shape[0]
    if w.shape[2] != nb:
        if w.shape[2] == nb + 1:
            w = w[:, :, :nb]                              # stderiv: drop trailing dependent channel
        else:
            return None
    rs, d2u = int(basis["recShift"]), int(basis["data2use"])
    lag = int(basis.get("_lag", 0) or 0)                  # set by the caller; 0 = classic basis
    if lag > 0 and rs - lag >= 0 and rs + d2u + lag <= w.shape[1]:
        lb = lag_basis(basis, lag, keep_pc2=bool(basis.get("_lag_pc2", True)))
        return project(extract_windows(w, int(lb["recShift"]), int(lb["data2use"])), lb)
    if lag > 0:
        warnings.warn(f"feature lag {lag} does not fit the PCA window "
                      f"[{rs},{rs + d2u}) in {w.shape[1]} samples -- using the classic basis", stacklevel=2)
    return project(extract_windows(w, rs, d2u), basis)


def hybrid_features(w, basis):
    """Features of a hybrid_stack'ed, already-aligned array under a basis carrying `_hyb`:
    [method block | scale * gain * standard PCs of the raw block], or None when the array does
    not carry the raw block (then the caller is on a plain method array and gets the method
    block alone -- a hybrid basis never breaks a non-hybrid call)."""
    hyb = basis["_hyb"]; nraw = int(hyb["nraw"])
    if w.shape[2] <= nraw:
        return _method_block(w, basis)
    Fm = _method_block(w[:, :, :w.shape[2] - nraw], basis)
    if Fm is None:
        return None
    sb = hyb["basis"]
    raw = w[:, :, w.shape[2] - nraw:]
    rs, d2u = int(sb["recShift"]), int(sb["data2use"])
    if raw.shape[2] != sb["evec"].shape[0] or rs + d2u > raw.shape[1]:
        return None
    Fr = project(extract_windows(raw, rs, d2u), sb) * (float(hyb["scale"]) * float(hyb["gain"]))
    return np.concatenate([Fm, Fr], axis=1)


def energy_half(w_raw, half):
    """Boolean mask of the spikes in the `half` ('low' | 'high') of raw-window energy (per-channel
    mean removed, log10 of the summed squares; the median splits).  'all' -> every spike."""
    if half in (None, "", "all"):
        return np.ones(len(w_raw), bool)
    w = np.asarray(w_raw, np.float64)
    e = ((w - w.mean(1, keepdims=True)) ** 2).sum((1, 2))
    med = np.median(e)
    return e <= med if half == "low" else e > med


def refit_basis(basis, windows):
    """A copy of `basis` with the per-channel components refit by PCA on `windows`
    (N, data2use, nCh) -- same window, same component count, same centering flag.  Used to fit
    the method (stderiv) block's basis on the HIGH-energy half only: in the derivative space the
    low-energy spikes' variance is nearly flat across components (a third of it lands on the
    session basis, 0.10/0.13/0.10 on 0312 g6), so a basis fit on everyone spends a direction on
    their noise; the high half's components are the structured ones."""
    out = dict(basis)
    evec = np.asarray(basis["evec"], np.float64)
    nCh, nComp, _ = evec.shape
    means = np.zeros((nCh, windows.shape[1]))
    ev = np.zeros_like(evec)
    for ch in range(nCh):
        X = np.asarray(windows[:, :, ch], np.float64)
        means[ch] = X.mean(0)
        Xc = X - means[ch] if basis["centered"] else X
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        V = Vt[:nComp]
        # keep the session basis's sign convention so a swapped sign cannot read as a change
        for k in range(nComp):
            if float(V[k] @ evec[ch, k]) < 0:
                V[k] = -V[k]
        ev[ch] = V
    out["evec"], out["means"] = ev, means
    return out


def fit_hybrid_gain(w_method, w_raw, basis, fit="all"):
    """The gain that puts the raw block's features on the method block's scale: the ratio of the
    two blocks' total feature SD over a sample of spikes (aligned once, together).  With it,
    scale 1.0 means "the two blocks carry equal variance", so the top-`dims` SVD of
    cluster_features cannot drop one block merely because its data units are smaller.
    `fit` ('all' | 'low' | 'high'): the energy half of the sample the ratio is taken over.  Over
    'all' the ratio is set by the big spikes (the top quartile holds ~4x the per-spike feature
    variance of the bottom one, 0312 g6) and the low three quartiles end up loading more on the
    derivative block than the nominal share; 'low' equalises the blocks for them instead."""
    try:
        from . import fiber_lib as fl
    except ImportError:
        import fiber_lib as fl
    hyb = basis["_hyb"]
    w = fl.realign(hybrid_stack(w_method, w_raw))
    keep = energy_half(w[:, :, w.shape[2] - int(hyb["nraw"]):], fit)
    if keep.sum() >= 50:
        w = w[keep]
    Fm = _method_block(w[:, :, :w.shape[2] - int(hyb["nraw"])], basis)
    sb = hyb["basis"]
    Fr = project(extract_windows(w[:, :, w.shape[2] - int(hyb["nraw"]):],
                                 int(sb["recShift"]), int(sb["data2use"])), sb)
    sm = float(np.sqrt((Fm - Fm.mean(0)).var(0).sum())); sr = float(np.sqrt((Fr - Fr.mean(0)).var(0).sum()))
    return sm / sr if sr > 0 else 1.0


def cluster_features(spk, basis, *, realign=True, dims=None):
    """Project (optionally realigned) waveforms onto the GLOBAL ndm_pca basis, returning
    (N, nCh*nComp) cluster features in the .fet column order.  This is the shared-basis
    replacement for a per-call local SVD: one basis across every chunk/run, so features are
    comparable and a basis change (nFeatures, varimax) propagates.  The stderiv all-pairwise
    spatial derivative makes the trailing channel linearly dependent, so a basis with exactly
    one fewer channel than the input drops the trailing channel (process_pca_stderiv's
    reduction).  Returns None on an unresolvable channel-count mismatch so the caller falls
    back to local_features().

    `dims`: if given and < nCh*nComp, reduce the projected features to their top-`dims` SVD
    scores (mean-centred), exactly as local_features() reduces the raw masked waveforms.  The
    channel-major projection is nCh*nComp wide (14 at nFeatures=2, 28 at nFeatures=4); feeding
    that straight into a full-covariance CEM (klustakwik) or GMM costs O(D^2) params and needs
    >= D+2 points per cluster, which silently over-merges.  Reducing to the caller's target
    dims keeps the drift-stable global basis as the feature SPACE while handing the splitter the
    dimensionality it is tuned for.  None (default) keeps the full projection."""
    try:
        from . import fiber_lib as fl
    except ImportError:
        import fiber_lib as fl
    w = np.asarray(spk, np.float64)
    if realign:
        w = fl.realign(w)
    # `_hyb` on the basis (hybrid_basis): the array may be a hybrid_stack of method + raw windows,
    # and the features are [method block | scaled standard PCs of the raw block].
    F = hybrid_features(w, basis) if basis.get("_hyb") else _method_block(w, basis)
    if F is None:
        return None
    if dims is not None and 0 < int(dims) < F.shape[1]:
        Fc = F - F.mean(0)
        U, S, _ = np.linalg.svd(Fc, full_matrices=False)
        F = U[:, :int(dims)] * S[:int(dims)]             # top-`dims` PCs of the global-basis features
    return F


def local_features(spk, dims=12, *, mask=None, realign=True):
    """Legacy per-call local SVD of the masked window -> top `dims` scores (the historical
    klustakwik feature path).  The basis is refit on every call, so features are NOT
    comparable across chunks/runs; used only as the fallback when no global basis exists."""
    try:
        from . import fiber_lib as fl
    except ImportError:
        import fiber_lib as fl
    w = np.asarray(spk, np.float64)
    if realign:
        w = fl.realign(w)
    if mask is not None:
        w = w[:, mask, :]
    M = w.reshape(len(w), -1)
    M = M - M.mean(0)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, :dims] * S[:dims]


def projection_energy(mean_window, basis):
    """Stage-2 metric E = sum_ch sum_k <evec_ch,k, mean_window_ch (- mu if centered)>^2.
    mean_window (data2use, nCh).  Higher E => the mean lies more strongly along the
    cluster's principal axes (process_alignspikes_pca's pcaProjectionEnergy)."""
    means, evec, centered = basis["means"], basis["evec"], basis["centered"]
    nCh = min(evec.shape[0], mean_window.shape[1])
    e = 0.0
    for ch in range(nCh):
        x = mean_window[:, ch] - (means[ch] if centered else 0.0)
        s = evec[ch] @ x                                  # (nComp,)
        e += float(s @ s)
    return e


def stage2_shift(cluster_spikes, basis, *, max_global=4):
    """Rigid whole-cluster shift maximizing PCA-projection energy of the cluster mean.

    cluster_spikes (n, nsamp, nCh).  Returns the integer shift s* in [-max_global, max_global]
    that, applied to every spike, brings the cluster mean's window onto its PC-energy maximum
    (Stage 2 of process_alignspikes_pca).  Uses circular shift of the extracted window -- exact
    when re-extraction from .fil is unavailable; for the typical small s* the window edges are
    ~0 so the two agree."""
    r, d = basis["recShift"], basis["data2use"]
    best_s, best_e = 0, -1.0
    mean_full = np.asarray(cluster_spikes, np.float64).mean(0)   # (nsamp, nCh)
    for s in range(-max_global, max_global + 1):
        win = np.roll(mean_full, s, axis=0)[r:r + d, :]
        e = projection_energy(win, basis)
        if e > best_e:
            best_e, best_s = e, s
    return best_s


def _shift_spikes(spk, shift_per_spike):
    """Circular-shift each spike along the sample axis (a positive shift moves the waveform
    later).  Standalone substitute for re-extracting from .fil at the corrected timestamp;
    exact for the small shifts realign produces (window edges ~0)."""
    out = np.array(spk, np.float64)
    for s in np.unique(shift_per_spike):
        if s:
            m = shift_per_spike == s
            out[m] = np.roll(out[m], int(s), axis=1)
    return out


def realign_pca(spk, clu, res, basis, *, max_shift=5, iters=2, min_n=20, max_global=4):
    """Full standalone Klusters-style realign on in-memory arrays.

    Stage 1 — per-spike xcorr alignment to the cluster template (fiber_lib.template_offsets).
    Stage 2 — per-cluster rigid shift to the PCA-projection-energy maximum (this module).
    Then reproject the realigned windows onto `basis` to refresh features.

    spk (N,nsamp,nCh), clu (N,), res (N,).  Returns dict(res, spk, fet, ioff, s2) with the
    corrected times, realigned waveforms, refreshed .fet, and the two shift components.
    To align a waveform to its template we roll by -ioff (the inverse of the measured lag);
    the .res convention res+ioff matches fiber_realign."""
    try:
        from . import fiber_lib as fl
    except ImportError:
        import fiber_lib as fl
    spk = np.asarray(spk, np.float64)
    off, ioff = fl.template_offsets(spk, clu, max_shift=max_shift, iters=iters, min_n=min_n)
    spk1 = _shift_spikes(spk, -ioff)                       # canonicalize waveform to template
    s2 = np.zeros(len(clu), np.int32)
    by = {}
    for i, l in enumerate(clu):
        by.setdefault(int(l), []).append(i)
    for u, rows in by.items():
        if u < 2 or len(rows) < min_n:
            continue
        idx = np.asarray(rows)
        s = stage2_shift(spk1[idx], basis, max_global=max_global)
        if s:
            s2[idx] = s
    spk2 = _shift_spikes(spk1, -s2)
    win = extract_windows(spk2, basis["recShift"], basis["data2use"])
    fet = project(win, basis)
    return dict(res=res + ioff.astype(np.int64) + s2.astype(np.int64),
                spk=spk2, fet=fet, ioff=ioff, s2=s2)


def main():
    ap = argparse.ArgumentParser(description="neurosuite-3 .pca/.pcaD basis: fit a per-channel "
                                             "PCA basis from .spk+.clu and write the binary, or inspect one.")
    sy.add_session_args(ap, channels=False, ntotal=False, nsamp=False, nchan=False, sr=False)
    ap.add_argument("--info", default=None, help="print the header of an existing .pcaD and exit")
    ap.add_argument("--clu-method", default="stderiv"); ap.add_argument("--clu-stage", default="refine")
    ap.add_argument("--data2use", type=int, default=None, help="PCA window length (default: nSamples)")
    ap.add_argument("--rec-shift", type=int, default=None, help="window start sample (default: peak - data2use//2)")
    ap.add_argument("--ncomp", type=int, default=3)
    ap.add_argument("--centered", action="store_true", help="store centered flag (projection subtracts the mean)")
    ap.add_argument("--stderiv", action="store_true", help="fit on .spkD (stderiv) instead of .spk")
    ap.add_argument("--out", default=None, help="output .pcaD path (default <base>.pca<D>.<group>)")
    a = ap.parse_args()

    if a.info:
        b = read_pcad(a.info)
        print(f"[pca] {a.info}: nCh={b['nCh']} data2use={b['data2use']} nComp={b['nComp']} "
              f"centered={b['centered']} recShift={b['recShift']} "
              f"method={Method(b['method']).name}({method_tag(b['method'])}) "
              f"nInputChannels={b['nInputChannels']}  "
              f"(evec per-ch orthonormal: {np.allclose(b['evec'][0] @ b['evec'][0].T, np.eye(b['nComp']), atol=1e-6)})")
        return

    cfg = sy.resolve_session_params(a.session, a.group, require=("nchan", "nsamp"))
    base, elec, nsamp, nch = cfg["base"], cfg["group"], cfg["nsamp"], cfg["nchan"]
    data2use = a.data2use or nsamp
    rec_shift = a.rec_shift if a.rec_shift is not None else max(0, nsamp // 2 - data2use // 2)
    spk = (nio.open_spkD(base, elec, nsamp, nch, prefer=a.clu_method)[0] if a.stderiv
           else nio.open_spk_raw(base, elec, nsamp, nch)[0])
    win = extract_windows(spk[:], rec_shift, data2use)
    means, evec = fit_basis(win, nComp=a.ncomp, centered=a.centered)
    out = a.out or nio.session_path(base, "pcaD" if a.stderiv else "pca", elec)
    # Tag the transform.  This fit runs on .spkD (already stderiv-transformed by the
    # extractor) without dropping a channel, so nInputChannels == nch (no drop).  The
    # spatial order defaults to the canonical ALLPAIRS; a basis built from a .spkD made
    # with a different order should carry the matching StderivLaplacian/First instead
    # (follow-up: read sdiffOrder from the session YAML, as the klusters nudge path does).
    method = Method.STDERIV_ALLPAIRS if a.stderiv else Method.STANDARD
    write_pcad(out, means, evec, rec_shift, centered=int(a.centered),
               method=method, n_input_channels=nch)
    print(f"[pca] fit {len(win)} spikes, {means.shape[0]}ch x {a.ncomp} comp, data2use={data2use}, "
          f"recShift={rec_shift} method={method.name} -> wrote {out}")


if __name__ == "__main__":
    main()
