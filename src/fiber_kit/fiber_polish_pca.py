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

Why leaves at all: this rkk is pure Python and grows faster than linearly -- ~0.8 s for 2000 spikes x 16
features, ~60 s for 20000 (2026-11-30, synthetic Gaussians).  2000 keeps a large cluster in many small fits.
The leaf cut is a geometric cut of the cluster, not a decision: a sub-population split across two leaves is
found in both.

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

# fiber-polish's knobs, without the two only the t-SNE finder reads, and the finder's own.
_KNOBS = {k: v for k, v in fpo._KNOBS.items() if k not in ("FK_POLISH_LEAF", "FK_POLISH_ISLAND_RUNS")}
_KNOBS["FK_POLISH_ISLAND"] = ("island", int, 1, "1 = run the island pass (local PCA + rkk), 0 = merge only")
_KNOBS["FK_POLISH_ISLAND_MIN"] = ("island_min", int, 10, "islands: smallest rkk cluster treated as an island")
_KNOBS["FK_POLISH_ISLAND_MIN_CLU"] = ("island_min_clu", int, 60, "islands: smallest cluster (and leaf) that is clustered")
_KNOBS["FK_POLISH_SEED"] = ("seed", int, 0, "random seed (subsamples, rkk)")
_KNOBS.update({
    "FK_POLISH_PCA_PCS": ("pca_pcs", int, 2, "islands: local principal components per channel"),
    "FK_POLISH_PCA_K": ("pca_k", int, 8, "islands: starting cluster count of each leaf's rkk"),
    "FK_POLISH_PCA_LEAF": ("pca_leaf", int, 2000, "islands: most spikes per leaf (0 = the whole cluster; the rkk "
                                                  "is slow above a few thousand)"),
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


def _pca_island_cluster(task):
    """The islands of ONE cluster: leaves, a local per-channel PCA per leaf, rkk.  Same contract as
    fiber_polish._island_cluster (a top-level function, its randomness seeded by (seed, cluster id), so
    the result does not depend on the worker count).  Returns (ci, leaves, [rows forming an island, ...])."""
    ci, f, W, min_clu, island_min, seed, pcs, k, leaf, fit_cap = task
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
        X = local_pca(W[loc], pcs, fit_cap, rng)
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
    if a.pca_space not in ("raw", "method"):
        raise SystemExit(f"fiber-polish-pca: --pca-space must be raw or method, not {a.pca_space!r}")
    wave = raw
    if a.pca_space == "method":
        if spk_m is None:
            log("[polish-pca] --pca-space method: no method .spk for this clu method -- the raw windows")
        else:
            wave = lambda ix: np.asarray(spk_m[np.asarray(ix)], float)   # noqa: E731
    log(f"[polish-pca] islands: local PCA, {a.pca_pcs} per channel on the "
        f"{'method' if wave is not raw else 'raw'} windows, rkk K {a.pca_k}, leaves of "
        f"{a.pca_leaf if a.pca_leaf > 0 else 'the whole cluster'}")
    return dict(island_finder=_pca_island_cluster, island_wave=wave,
                island_finder_args=(int(a.pca_pcs), int(a.pca_k), int(a.pca_leaf), int(a.pca_fit_cap)))


def main(argv=None):
    fpo.cli(argv, prog="fiber-polish-pca", knobs=_KNOBS, out_suffix="_polish_pca", island_hook=_island_hook,
            description="Polish an over-split sort: residual strip + pooled full-dimensional rkk, islands from a "
                        "local per-channel PCA + rkk, reverse-strip merge.")


if __name__ == "__main__":
    main()
