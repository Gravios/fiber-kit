#!/usr/bin/env python3
"""fiber-polish-pca -- fiber-polish with the t-SNE island finder swapped for local PCA + rkk.

Everything but the island finder is fiber-polish's own code and knobs: the strip -> pool -> rkk loops, the
top-channel realign, the move rule of an island (its median must fit the target's median better than its own
parent's by ISLAND_MARGIN, gain-only residual), the reverse-strip merge, the hybrid features of the pool rkk,
the residue cluster and its record.  The FK_POLISH_* knobs set both stages; see fiber_polish.py.

THE ISLAND FINDER (per cluster of at least ISLAND_MIN_CLU spikes, the residue cluster skipped):
  leaves    PCA_LEAF > 0: the cluster is cut into leaves of at most PCA_LEAF spikes by median bisection
            along its first two principal components (fiber-polish's kd_leaves); 0 = the whole cluster
            is one leaf.  A leaf below ISLAND_MIN_CLU is left alone.
  features  a LOCAL PCA, fitted on the leaf alone: each channel's waveform block separately, PCA_PCS
            components per channel (Klusters' per-channel PCA, fitted on this leaf rather than the
            session), so a leaf of a C-channel group has PCA_PCS x C features.  The windows are the RAW
            .spk.standard at the current realignment (PCA_SPACE raw) or the method .spk (PCA_SPACE method,
            e.g. stderiv; raw when the method is standard or its .spk is absent).
  rkk       KlustaKwik (fiber-session's rkk, one starting K = PCA_K, its FK_SESSION_RKK_* effort knobs) on
            those features.  An rkk cluster below ISLAND_MIN and rkk's noise cluster stay with the parent.
  islands   every rkk cluster but the leaf's largest.

PCA_FINDER tsne (0.81.0): the same local per-channel PCA space, clustered by fiber-polish's resampled t-SNE
consensus instead of rkk -- ISLAND_RUNS subsampled embeddings per leaf of at most LEAF (300) spikes, the
co-neighbour communities, every one but the leaf's largest an island.  fiber-polish's own t-SNE runs on the
SESSION feature space (the hybrid .pca projection, or a session-wide SVD across channels), where the largest
channel sets most of the distance; here every channel's two components are z-scored to equal weight.
PCA_MIN_SNR > 0 leaves out of a leaf's PCA the channels on which its median stays below that many noise SDs,
so the channels without this unit do not get an equal say made of noise.

Why leaves at all: this rkk is pure Python and grows faster than linearly -- ~0.8 s for 2000 spikes x 16
features, ~60 s for 20000 (2026-11-30, synthetic Gaussians).  2000 keeps a large cluster in many small fits.
The leaf cut is a geometric cut of the cluster, not a decision: a sub-population split across two leaves is
found in both.

The island pass logs why the islands that did not move stayed: closest to their own cluster, closer to
another one but not by ISLAND_MARGIN, or no other cluster within the cosine gate.

What is NOT known: none of the defaults has been measured against curated labels.  On synthetic isotropic
Gaussians rkk at K 8 cut one 2000-spike Gaussian into 6 parts (K 4 kept it whole, and lost a 500-spike
second cluster), so expect many islands per leaf; the margin rule is what decides a move, as in
fiber-polish.  No worker process needs the [consensus] extra.
"""
import numpy as np

try:
    from . import fiber_polish as fpo
except ImportError:                                    # run as a script from src/fiber_kit
    import fiber_polish as fpo
try:
    from .usage import UsageError
except ImportError:                                   # run as a script
    from usage import UsageError

# fiber-polish's knobs (LEAF and ISLAND_RUNS are read by the t-SNE finder only) and the finder's own.
_KNOBS = dict(fpo._KNOBS)
_KNOBS["FK_POLISH_ISLAND"] = ("island", int, 1, "1 = run the island pass (local PCA + rkk or t-SNE), 0 = merge only")
_KNOBS["FK_POLISH_LEAF"] = ("leaf", int, 300, "islands, PCA_FINDER tsne: most spikes per t-SNE leaf (rkk: PCA_LEAF)")
_KNOBS["FK_POLISH_ISLAND_RUNS"] = ("island_runs", int, 8, "islands, PCA_FINDER tsne: resampled t-SNE runs per leaf")
_KNOBS["FK_POLISH_ISLAND_MIN"] = ("island_min", int, 10, "islands: smallest rkk cluster / t-SNE community treated as an island")
_KNOBS["FK_POLISH_ISLAND_MIN_CLU"] = ("island_min_clu", int, 60, "islands: smallest cluster (and leaf) that is clustered")
_KNOBS["FK_POLISH_SEED"] = ("seed", int, 0, "random seed (subsamples, rkk, t-SNE runs)")
_KNOBS.update({
    "FK_POLISH_PCA_FINDER": ("pca_finder", str, "rkk", "islands: what clusters each leaf's local PCA space -- rkk, or "
                                                       "tsne (fiber-polish's resampled t-SNE consensus; needs the "
                                                       "[consensus] extra)"),
    "FK_POLISH_PCA_MIN_SNR": ("pca_min_snr", float, 0.0, "islands: a channel whose leaf median peaks below this many "
                                                          "noise SDs (robust SD of the leaf's residuals on it) is left "
                                                          "out of the local PCA (0 = every channel)"),
    "FK_POLISH_PCA_PCS": ("pca_pcs", int, 2, "islands: local principal components per channel"),
    "FK_POLISH_PCA_K": ("pca_k", int, 8, "islands, PCA_FINDER rkk: starting cluster count of each leaf's rkk"),
    "FK_POLISH_PCA_LEAF": ("pca_leaf", int, 2000, "islands, PCA_FINDER rkk: most spikes per leaf (0 = the whole "
                                                  "cluster; the rkk is slow above a few thousand)"),
    "FK_POLISH_PCA_SPACE": ("pca_space", str, "raw", "islands: windows the local PCA is fitted on: raw "
                                                     "(.spk.standard) or method (the clu method's .spk)"),
    "FK_POLISH_PCA_FIT_CAP": ("pca_fit_cap", int, 5000, "islands: most spikes of a leaf each channel's PCA is "
                                                        "fitted on (every spike is projected)"),
})


def local_pca(W, pcs=2, fit_cap=5000, rng=None):
    """(m, S, C) windows -> (m, pcs * C) scores: a PCA per channel, fitted on these windows alone (an even
    subset of at most `fit_cap`), each block's own scale kept (a large channel weighs more)."""
    W = np.asarray(W, float)
    m, S, C = W.shape
    k = max(1, min(int(pcs), S, m))
    fit = np.arange(m) if m <= fit_cap else np.sort((rng or np.random.default_rng(0)).choice(m, fit_cap, replace=False))
    out = np.empty((m, k * C))
    for c in range(C):
        X = W[:, :, c]
        mu = X[fit].mean(0)
        Vt = np.linalg.svd(X[fit] - mu, full_matrices=False)[2][:k]
        out[:, c * k:(c + 1) * k] = (X - mu) @ Vt.T
    return out


def signal_channels(W, min_snr):
    """Channels of the (m, S, C) windows whose median peaks at >= `min_snr` noise SDs, the noise SD being
    1.4826 x the MAD of the windows minus that median, on that channel.  The largest channel is always kept;
    min_snr <= 0 keeps every channel."""
    C = W.shape[2]
    if not min_snr or float(min_snr) <= 0:
        return np.arange(C)
    med = np.median(W, 0)
    sd = 1.4826 * np.median(np.abs(W - med), axis=(0, 1)).clip(1e-9)
    snr = np.abs(med).max(0) / sd
    keep = np.flatnonzero(snr >= float(min_snr))
    return keep if keep.size else np.array([int(snr.argmax())])


def _tsne_islands(X, loc, ci, runs, island_min, rng):
    """fiber-polish's per-leaf t-SNE consensus on the leaf's features X (columns z-scored): the leaf's
    non-largest co-neighbour communities of at least island_min spikes, as rows of `loc`."""
    try:
        from . import fiber_consensus as fcs
    except ImportError:
        import fiber_consensus as fcs
    Zc = (X - X.mean(0)) / X.std(0).clip(1e-9)
    sub = max(17, int(round(0.7 * loc.size)))
    rr = [fcs._one_run(Zc, np.sort(rng.choice(loc.size, sub, replace=False)),
                       min(30.0, (sub - 2) / 3.0), 1000 * ci + r, 15, 1, 120, 300) for r in range(int(runs))]
    com = fcs.coneighbour_communities(rr, loc.size, seed=ci)
    sizes = np.bincount(com)
    core = int(sizes.argmax())
    return [loc[com == k] for k in np.flatnonzero(sizes >= island_min) if k != core]


def _pca_island_cluster(task):
    """The islands of ONE cluster: leaves, a local per-channel PCA per leaf, rkk (or t-SNE).  Same contract as
    fiber_polish._island_cluster (a top-level function, its randomness seeded by (seed, cluster id), so
    the result does not depend on the worker count).  Returns (ci, leaves, [rows forming an island, ...])."""
    ci, f, W, min_clu, island_min, seed, pcs, k, leaf, fit_cap = task[:10]
    finder, runs, tleaf, min_snr = (task[10:14] if len(task) > 10 else ("rkk", 8, 300, 0.0))
    if finder == "tsne":
        leaf = tleaf
    try:
        from .fiber_session import _rkk_labels as rkk
    except ImportError:
        from fiber_session import _rkk_labels as rkk
    rng = np.random.default_rng([int(seed), int(f)])
    W = np.asarray(W, float)
    m = W.shape[0]
    if int(leaf) > 0 and m > int(leaf):
        Z = W.reshape(m, -1)
        sub = np.arange(m) if m <= fit_cap else np.sort(rng.choice(m, int(fit_cap), replace=False))
        mu = Z[sub].mean(0)
        Vt = np.linalg.svd(Z[sub] - mu, full_matrices=False)[2][:2]
        locs = fpo.kd_leaves((Z - mu) @ Vt.T, int(leaf))
    else:
        locs = [np.arange(m)]
    leaves, out = 0, []
    for loc in locs:
        if loc.size < max(int(min_clu), 2 * int(island_min)):
            continue
        leaves += 1
        Wl = W[loc][:, :, signal_channels(W[loc], min_snr)]
        X = local_pca(Wl, pcs, fit_cap, rng)
        if finder == "tsne":
            out += _tsne_islands(X, loc, ci, runs, island_min, rng)
            continue
        lab = rkk(X, max_clusters=min(int(k), max(2, loc.size // max(int(island_min), 1))),
                  min_size=int(island_min), seed=int(rng.integers(1, 2 ** 31)))
        ok = lab >= 0
        if not ok.any():
            continue
        sizes = np.bincount(lab[ok])
        core = int(sizes.argmax())                             # the leaf's core stays
        out += [loc[lab == c] for c in np.flatnonzero(sizes >= island_min) if c != core]
    return ci, leaves, out


def _island_hook(a, raw, spk_m, log):
    if a.pca_finder not in ("rkk", "tsne"):
        raise UsageError(f"fiber-polish-pca: --pca-finder must be rkk or tsne, not {a.pca_finder!r}")
    if a.pca_space not in ("raw", "method"):
        raise UsageError(f"fiber-polish-pca: --pca-space must be raw or method, not {a.pca_space!r}")
    wave = raw
    if a.pca_space == "method":
        if spk_m is None:
            log("[polish-pca] --pca-space method: no method .spk for this clu method -- the raw windows")
        else:
            wave = lambda ix: np.asarray(spk_m[np.asarray(ix)], float)   # noqa: E731
    how = (f"t-SNE consensus ({a.island_runs} runs), leaves of {a.leaf}" if a.pca_finder == "tsne" else
           f"rkk K {a.pca_k}, leaves of {a.pca_leaf if a.pca_leaf > 0 else 'the whole cluster'}")
    log(f"[polish-pca] islands: local PCA, {a.pca_pcs} per channel on the "
        f"{'method' if wave is not raw else 'raw'} windows"
        + (f" (channels above {a.pca_min_snr:g} noise SD)" if a.pca_min_snr > 0 else "") + f", {how}")
    return dict(island_finder=_pca_island_cluster, island_wave=wave,
                island_finder_args=(int(a.pca_pcs), int(a.pca_k), int(a.pca_leaf), int(a.pca_fit_cap),
                                    a.pca_finder, int(a.island_runs), int(a.leaf), float(a.pca_min_snr)))


def main(argv=None):
    fpo.cli(argv, prog="fiber-polish-pca", knobs=_KNOBS, out_suffix="_polish_pca", island_hook=_island_hook,
            description="Polish an over-split sort: residual strip + pooled full-dimensional rkk, islands from a "
                        "local per-channel PCA + rkk, reverse-strip merge.")


if __name__ == "__main__":
    main()
