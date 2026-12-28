#!/usr/bin/env python3
"""fiber-cluster -- sort a group from its waveforms in overlapping energy bands, top band first.

A stand-alone alternative to fiber-session (+ fiber-polish, fiber-clean, fiber-xcorr-merge and
fiber-cnn): the spikes are cut into --bands overlapping bands of log energy (equal-count quantile
bands, --overlap of each band shared with the next; 4 bands at 0.5 = quantiles 0.6-1, 0.4-0.8,
0.2-0.6, 0-0.4) and the bands are sorted from the top down, each seeded by what the bands above
it found:

  0. ARTIFACTS before the sort, a spike with a channel at or near zero (magnitude <= --zero-eps x
               the channel's noise) for --zero-run samples in a row is taken out: it is in no band,
               no template and no training set, and ends in cluster 0 (fiber_autoclean.artifact_rows).
  C. COLLIDED  (--collided 1) a spike with a second spike in its window is set aside the same way: a
               trough 5 samples or more from the peak that the 40 spikes most like it about the peak do
               not have (fiber_collided).  It ends in the reserved cluster 16777215, which every later
               stage leaves alone; fiber-place-collided gives it to its unit once the units are final.
  H. HYBRID    (--hybrid 1, when the session has the stderiv .spk and the .pca of the standard and
               the stderivex space) the mixture runs on features of BOTH spaces: the standard
               features of the raw windows and the stderivex features of the stderiv windows, as
               the two .pca give them (the .fet's numbers), cut to the --hybrid-n (24) with the
               highest median residual variance over a provisional over-split of the group, each in
               units of its own floor.  Chosen once for the group.
  R. REALIGN   (--realign postop | low | all | off, with the hybrid) clusters are realigned on their
               --realign-topch (2) largest channels (Klusters' "Realign top-ch",
               fiber_polish.cluster_shifts; +- --realign-maxlag samples).  A spike's shift is applied
               to its raw and its stderiv window alike and its features are projected again.  The
               shifts live in memory: no .res or .spk is rewritten.
               postop (default): Klusters' automatic realign after an edit.  Every cluster an
               operation made or changed is realigned WHOLE, in the STDERIV windows: the components
               after the over-split and the clean's cuts, the joined clusters after the joins, and
               the units that changed after the attach (or, in the last band, the assignment).  A
               cluster above --realign-max-n spikes (64,000, Klusters' limit) is left as it is.
               With --hybrid-space standard (default) this is "align in stderiv, sort in standard".
               low / all: the older scheme -- the components of a provisional over-split are
               realigned BEFORE the band is sorted, the last band in the raw windows (low), the
               bands above it in the stderiv windows too (all); labeled spikes keep their shift.
  1. CLUSTER   the band's spikes that are not locked are over-split by a full-covariance Gaussian
               mixture on the features (about one component per --k-per spikes); the components
               are joined greedily, best pair first, while their templates' windowed cosine
               (Klusters' Hamming correlation window, fiber_lib.wcos) is >= --x-open, their norms
               differ by no more than --amp-ratio, the components of the joined cluster by no more
               than --amp-span (0 = no limit; it holds for the attachments and the locked merges below
               too), the two lie no further apart than --join-band widths of their spikes' band about the
               median on any channel (fiber_bands; 0 = no limit; it holds for the attachments and the
               locked merges too, not for the spikes the last band assigns) and the join does not add
               more than --isi-merge
               of refractory violations.  Each component is a LEAF of the merge history.
               CLEAN (--clean 1), between the over-split and the joins: a component of at least
               --clean-min-n spikes whose quality value (fiber_corecut.residual_variance on the
               method .spk) is at or above --clean-q gets the curator's clean-up -- one core cut,
               one residual-outlier strip (fiber_autoclean.clean_unit, on the raw windows).  The
               spikes taken out are components of their own (leaves `clean-spurious`,
               `clean-outlier`), joined and attached like any other.
  2. ATTACH    each joined cluster goes, in this order, to
               * a LOCKED unit of a band above whose template it matches at >= --x-locked (one value
                 per band, the last for every later band), unless the refractory cross-correlogram
                 vetoes it -- taken on the unit's spikes outside the cluster, since the band
                 overlap puts the same spikes in both;
               * a new locked unit, when it passes the LOCK test: >= --lock-n spikes, the largest
                 per-channel residual variance (over the window edges' noise) <= --lock-rv,
                 refractory violations <= --lock-isi, median log energy at or above the
                 --lock-energy-q quantile, and isolation distance (in the band's standardized
                 features) >= --lock-iso x d / 24 for d features;
               * an OPEN label of a band above at >= --x-open (norm ratio and veto as above);
               * else a new open label.
               A locked unit's spikes keep their identity: later bands never relabel them.  Spikes
               merged into a locked unit join it but are not locked.  Where bands overlap, the
               label a spike got in the higher band stands.  After each band, locked units of one
               cell (split by amplitude, both locked) join at the band's --x-locked cosine unless the
               refractory gate vetoes; the joined unit hangs under the one it joined in the tree.
  3. ASSIGN    the last band is assignment only (--last-band assign): each spike not yet labeled
               goes to the label whose spikes in the band above it fits best as a Gaussian in the
               features, if inside the --assign-chi2 quantile and --assign-margin nats better than
               the runner-up; then, per label, a refractory gate of the whole assigned set and a
               per-spike veto inside the refractory period of the label's own spikes.
  4. DUMP      every unlocked leaf whose spikes' median cosine to the leaf's template is below
               --dump-coh (0.6; 0 = off), or that has fewer than --dump-min-n (20) spikes, goes to
               the noise cluster.  The last band's assigned sets are leaves too, and most of them go:
               the dump is that band's quality gate.
  5. (option)  --reassign cnn trains a small 1-D CNN on the kept clusters' windows (plus noise
               windows and copies scaled to low energy) and gives a noise-cluster spike to the
               cluster it names at p >= --reassign-p.  The CNN sees the .spk windows, not the .fil;
               it is not fiber-cnn.  Needs fiber-kit[cnn].

THE BAND OVERLAPS (--overlap-record 1): where two bands overlap, a spike the band above labeled (and did
not lock) is sorted again in the band below, and the band below's cluster that holds it may hold spikes
the band above put in other units.  Its label from the band above stands, so that evidence is lost --
unless it is recorded: every cluster of a band below that holds a spike the band above had labeled is
written, with its spikes and which of them were labeled above, to
<base>.cluster_overlap.<method>.<elec>.<out>.npz.  fiber-overlap-merge reads it after the later stages
and merges the final clusters the band below had kept together (docs/stages.md).  Rows of the .res, so
the stages between may relabel spikes but not add or drop them.

Writes the flat .clu at --out-tag and, with --hierarchy 1 (default), the .clc/.clp beside it: the
leaves are Klusters' children, each under the cluster it ended in (spikes never labeled: child 1 under
the noise).  The whole history -- leaves, the joins between them with their cosine, how each joined
cluster reached its unit -- is the table <base>.cluster_tree.<method>.<elec>.<out>.tsv, one row per
node; a row's `atom` is its child id in the .clc.

The measurements (0316 group 8 against its curated ground truth, per version) are in CHANGELOG.md
(0.103.x) and the project's claude/fiber-cluster-proto-2026-12-07; they are not repeated here.  The
isolation-distance cut, the band-3 cosine and --dump-coh were set on that one session.  The seed moves
the ARI there by ~0.02, more than any option, and the mixture (scikit-learn's GaussianMixture) and BLAS
decide the clusters too: the same seed on another machine or library version can give other clusters.
TIME CHUNKS (--chunk-min, 0.160.0): the group is cut into chunks of --chunk-min minutes, neighbours sharing
--chunk-overlap-min, and each chunk is sorted alone, as above (its own bands, locks, dump and CNN); --jobs
sorts several at once.  The clusters stay each chunk's own (ids past the chunks before); a spike both chunks
sort takes the label of the chunk whose half of the overlap holds it.  With --overlap-record 1 each chunk's
cluster holding spikes of an overlap goes into the record too, and fiber-overlap-merge joins the chunks
from it (a cell's pieces in two neighbouring chunks share those spikes).  On g7 0316 -e (79 min, 4 chunks
of 30 min sharing 10): 155 clusters, joined to 60 at ARI 0.981 against the curator's sort (the whole group
at once, joined the same way: 37 at 0.983).  On 2 cores 319 s one chunk after the other, 200 s with --jobs 0,
122 s for the whole group: each chunk costs nearly what a short group does, so the time comes back from
many cores (--jobs 0: a process per chunk, each with cores / workers BLAS threads; the .clu is the same).

TIGHT FIRST CLUSTERS (--band-width, 0.183.0): right after the over-split every component is cut until its
spikes' band about their median -- the interquartile range as a variance, over the channel's noise -- is
within the limit on every channel (fiber_tight).  --baseline (0.185.0) is the number of samples at a window's
start whose mean is subtracted before that band is measured: 3 as before, 0 for windows cut from the filtered
signal.  There the first samples are background like the rest, so their mean is noise put on every sample:
on g6 0312 -e the band of spike-free windows is 1.45 with it and 0.68 without, of whole units 2.75 and 1.60,
and --band-width needs about half its value.

Not FK_CHUNKS-aware (those are the reserved-cluster chunk runs): fiber-pipeline refuses it while FK_CHUNKS
is set.
"""
import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np

try:
    from . import config as cfgmod
    from . import fiber_autoclean as fac
    from . import fiber_bands as fbn
    from . import fiber_ccg as fcg
    from . import fiber_chunks as fch
    from . import fiber_collided as fcd
    from . import fiber_corecut as fcc
    from . import fiber_lib as fl
    from . import fiber_pca as fpca
    from . import fiber_polish as fpol
    from . import fiber_spread as fsp, fiber_tight as ft
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:
    import config as cfgmod
    import fiber_autoclean as fac
    import fiber_bands as fbn
    import fiber_ccg as fcg
    import fiber_chunks as fch
    import fiber_collided as fcd
    import fiber_corecut as fcc
    import fiber_lib as fl
    import fiber_pca as fpca
    import fiber_polish as fpol
    import fiber_spread as fsp
    import fiber_tight as ft
    import neuro_io as nio
    import session_yaml as sy

TREE_COLS = ["id", "parent", "atom", "kind", "band", "label", "how", "wcos", "wcos_to_unit", "locked", "n", "chunk"]
looks_like_time_column = fl.looks_like_time_column
residual_variance = fl.channel_residual_variance


# ── the options: one table for the sort's defaults and the command line ──────────────────────────────
# (dest, flag type, default, help).  sort_bands reads the SORT keys, main() the rest; the parser and
# DEFAULTS are built from this table, so a default is written once.  Each option is also the knob
# FK_CLUSTER_<DEST> (environment, then $FK_CONFIG, then the default here; config.knob_value), listed with
# its comment in section [J] of fiber-kit-exp.yaml.
OPTIONS = (
    ("bands", int, 4, "energy bands"),
    ("overlap", float, 0.5, "share of a band's width it has in common with the next"),
    ("k_per", int, 250, "spikes per mixture component"),
    ("k_min", int, 8, "fewest components per band"),
    ("k_max", int, 60, "most components per band"),
    ("band_width", float, 0.0, "cut every component of the over-split until its spikes' band about the median -- the robust "
                               "variance over the noise's -- is within this on every channel (fiber_tight; 1 = the noise "
                               "alone, 0 = off)"),
    ("band_grow", float, 0.0, "--band-width: how much the limit rises with a component's size: by the square of this share of its "
                              "median's root mean square on each channel (a cell's spikes differ in size by a share of their size; "
                              "0 = one limit for every size)"),
    ("baseline", int, 3, "--band-width: samples at a window's start whose mean is subtracted before the band is measured "
                         "(0 = none: for windows cut from the filtered signal, where that mean is noise put on every "
                         "sample; the band of the noise alone is then about half as wide)"),
    ("gmm_fit_cap", int, 20000, "most spikes a band's mixture is fitted on"),
    ("x_open", float, 0.97, "windowed cosine to join components and to attach to an open label"),
    ("amp_ratio", float, 1.3, "largest template-norm ratio of an open join"),
    ("amp_span", float, 0.0, "largest over smallest peak-to-peak among the components of one unit, however it "
                             "was put together: joins, attachments, locked merges (0 = no limit)"),
    ("join_band", float, 0.0, "farthest two groups of components may lie apart to be one unit, in widths of their spikes' "
                              "band about the median, on the worst channel at the real size (fiber_bands): joins, "
                              "attachments, locked merges (0 = no limit)"),
    ("join_grow", float, 0.0, "--join-band: the band those widths are counted in grows with the amplitude, by this share of it "
                              "(fiber_bands; 0 = in noise alone)"),
    ("isi_merge", float, 0.001, "refractory violations a join may add"),
    ("x_locked", "floats", (0.98, 0.98, 0.97),
     "windowed cosine to attach to a locked unit, per band; the last value for later bands"),
    ("lock_n", int, 50, "lock: fewest spikes (of those it takes)"),
    ("lock_rv", float, 1.5, "lock: largest per-channel residual variance over the edge noise"),
    ("lock_isi", float, 0.005, "lock: most refractory violations"),
    ("lock_energy_q", float, 0.35, "lock: the cluster's median log energy at or above this quantile of the group's"),
    ("lock_iso", float, 70.0, "lock: smallest isolation distance in the band's standardized features, per 24 "
                              "features: the cut is lock_iso x d / 24 for d features (the squared distance "
                              "grows with d; 70 was set on 24)"),
    ("last_band", ("assign", "cluster"), "assign",
     "assign: the last band only joins existing labels; cluster: sort it like the others"),
    ("assign_chi2", float, 0.99, "last band: chi-square quantile a spike's Mahalanobis distance must be inside"),
    ("assign_margin", float, 2.0, "last band: log-likelihood margin over the runner-up"),
    ("refrac_ms", float, 2.0, "refractory period, ms"),
    ("window_ms", float, 0.3, "half-width of the cosine's Hamming window, ms"),
    ("shift", int, 6, "cosine shift, samples"),
    ("dump_coh", float, 0.6, "send unlocked leaves whose spikes' median cosine to the leaf template is below "
                             "this to the noise cluster -- the last band's assigned sets included (0 = off)"),
    ("dump_min_n", int, 20, "with the dump on, unlocked leaves of fewer spikes go to the noise cluster too "
                            "(0 = only the cosine decides)"),
    ("hybrid", int, 1, "1 = run the mixture on hybrid features: standard features of the raw windows and stderivex "
                       "features of the stderiv windows, projected on the session's .pca; needs the stderiv .spk and "
                       "both .pca, else the stage says so and sorts on --fet as before (0 = off)"),
    ("hybrid_space", ("both", "standard"), "standard",
     "hybrid: the features the mixture runs on -- both: the --hybrid-n best of standard + stderivex; standard: "
     "the standard features alone, projected from the (realigned) raw windows"),
    ("hybrid_n", int, 24, "hybrid: the number of features kept, those with the highest median residual variance"),
    ("realign", ("off", "low", "all", "postop"), "postop",
     "hybrid: realign clusters on their largest channels and project the features again -- low: the components of "
     "the last (lowest) band, in the raw windows, before it is sorted; all: the bands above it too, in the stderiv "
     "windows; postop: Klusters' automatic realign after an edit -- every cluster an operation made or changed "
     "(over-split and clean, join, attach, assign) is realigned whole, in the stderiv windows"),
    ("realign_max_n", int, 0, "realign postop: a cluster above this many spikes is left as it is; 0 = no limit "
                              "(Klusters' 64000-spike limit on its automatic realign keeps the GUI responsive; a "
                              "stage run has no reason for it)"),
    ("realign_topch", int, 2, "realign: channels that vote (the largest of the component's median; 0 = all)"),
    ("realign_maxlag", int, 3, "realign: largest shift, samples"),
    ("zero_run", int, 8, "before the sort, a spike with a channel at or near zero for this many samples in a row "
                         "is an artifact: out of the sort, into cluster 0 (0 = off)"),
    ("zero_eps", float, 0.05, "a sample is near zero when its magnitude is at most this fraction of the channel "
                              "noise (0 = exactly zero)"),
    ("collided", int, 1, "1 = before the sort, a spike with a second spike in its window (a trough 5 samples or more from "
                         "the peak that the spikes like it at the peak do not have, fiber_collided) is set aside: out of "
                         "the sort, into the reserved cluster 16777215, for fiber-place-collided (0 = off)"),
    ("collided_thr", float, fcd.THR, "collided: smallest such trough, in noise SD (of the windows' first differences)"),
    ("collided_min", float, 20.0, "collided: minutes of the stretch the look-alikes are taken from"),
    ("clean", int, 1, "1 = clean each band's messy components before they are joined: one core cut, one "
                      "residual-outlier strip, the spikes taken out as components of their own (0 = off)"),
    ("clean_q", float, 0.52, "a component is messy at this quality value or above, on the method .spk"),
    ("clean_min_n", int, 100, "smallest component that is cleaned"),
    ("reassign", ("none", "cnn"), "none", "cnn: a window CNN trained on the clusters gives noise-cluster spikes "
                                          "back (needs fiber-kit[cnn])"),
    ("reassign_p", float, 0.9, "CNN probability to reassign"),
    ("reassign_core", float, 1.0, "train the CNN on each cluster's core: this fraction of its spikes closest to "
                                  "its template (1 = every spike, up to 1500 at random)"),
    ("levels", float, 0.0, "last, split a unit that holds two cells, mostly two energy levels: two gaussians on the 3 components "
                           "of its spikes less their median, cut when the valley between them is at least this deep "
                           "(0..1; 0 = off).  For time chunks: over hours a drifting cell looks like two"),
    ("seed", int, 0, "random seed"),
    ("chunk_min", float, 0.0, "sort the group in time chunks of this many minutes, each alone (0 = the whole group "
                              "at once); neighbouring chunks share --chunk-overlap-min, and the clusters stay each "
                              "chunk's own: fiber-overlap-merge links them from the record (--overlap-record 1)"),
    ("chunk_overlap_min", float, 10.0, "minutes two neighbouring chunks share (sorted in both; each spike's label "
                                       "comes from the chunk whose half of the overlap it lies in)"),
    ("jobs", int, 1, "time chunks sorted at once, each in a process of its own holding its chunk's waveforms "
                     "(1 = one after the other; 0 = one per core)"),
    ("overlap_record", int, 0, "1 = write the band overlaps' evidence for fiber-overlap-merge: each cluster of a "
                               "band below that holds spikes the band above had labeled, with its spikes "
                               "(<base>.cluster_overlap.<method>.<elec>.<out>.npz)"),
)
SORT_KEYS = ("bands", "overlap", "k_per", "k_min", "k_max", "band_width", "band_grow", "baseline", "gmm_fit_cap", "x_open", "amp_ratio", "amp_span", "join_band", "join_grow",
             "isi_merge",
             "x_locked", "lock_n", "lock_rv", "lock_isi", "lock_energy_q", "lock_iso", "last_band", "assign_chi2",
             "assign_margin", "refrac_ms", "window_ms", "shift", "seed", "clean", "clean_q", "clean_min_n",
             "realign", "realign_topch", "realign_maxlag", "realign_max_n")
DEFAULTS = {k: d for k, _, d, _ in OPTIONS if k in SORT_KEYS}
DEFAULTS.update(gmm_reg=1e-3, refrac_thr=0.3, refrac_min_exp=5.0)


# ── bands, features, per-cluster measures ───────────────────────────────────────────────────────────
def band_edges(logE, n_bands=4, overlap=0.5):
    """(lo, hi) log-energy edges of n_bands equal-count quantile bands, the top band first; each shares
    `overlap` of its width with the next.  The top band is open above, the bottom band below."""
    n_bands = int(n_bands)
    if n_bands < 1 or not 0.0 <= float(overlap) < 1.0:
        raise ValueError(f"bands {n_bands}, overlap {overlap}: need >= 1 band and 0 <= overlap < 1")
    width = 1.0 / (1.0 + (n_bands - 1) * (1.0 - float(overlap)))
    step = width * (1.0 - float(overlap))
    out = []
    for b in range(n_bands):
        hi_q = round(1.0 - b * step, 12)
        lo_q = round(max(0.0, hi_q - width), 12)
        lo = -np.inf if b == n_bands - 1 else float(np.quantile(logE, lo_q))
        hi = np.inf if b == 0 else float(np.quantile(logE, min(1.0, hi_q)))
        out.append((lo, hi))
    return out


def log_energy(W, chunk=65536):
    """log10 of each window's energy, the per-channel mean of the window removed.  Read in chunks of
    `chunk` windows, so a memory-mapped .spk is never converted whole."""
    out = np.empty(len(W))
    for s0 in range(0, len(W), chunk):
        X = np.asarray(W[s0:s0 + chunk], np.float64)
        out[s0:s0 + chunk] = np.log10(((X - X.mean(1, keepdims=True)) ** 2).sum((1, 2)) + 1e-9)
    return out


def pca_features(W, pcs=3, fit_cap=20000, rng=None, chunk=65536):
    """`pcs` principal components per channel, each channel fitted on its own (the .fet layout without
    the time column), for a group whose .fet cannot be read.  Fitted on <= fit_cap windows, projected
    in chunks."""
    rng = rng or np.random.default_rng(0)
    n, ns, nc = W.shape
    sub = np.asarray(W[np.sort(rng.choice(n, fit_cap, replace=False))] if n > fit_cap else W[:], np.float64)
    mu = sub.mean(0)
    basis = [np.linalg.svd(sub[:, :, c] - mu[:, c], full_matrices=False)[2][:pcs].T for c in range(nc)]
    out = np.empty((n, nc * pcs))
    for s0 in range(0, n, chunk):
        X = np.asarray(W[s0:s0 + chunk], np.float64) - mu
        for c in range(nc):
            out[s0:s0 + chunk, c * pcs:(c + 1) * pcs] = X[:, :, c] @ basis[c]
    return out


def template(W, rows, rng, cap=800):
    """fiber_lib.median_template on <= cap spikes (the argument order of this module)."""
    return fl.median_template(W, rows, cap, rng)


def isi_violations(t, refrac):
    t = np.sort(np.asarray(t))
    return float(np.mean(np.diff(t) < refrac)) if len(t) > 1 else 0.0


def isolation_distance(Fz, rows, pool):
    """The len(rows)-th smallest squared Mahalanobis distance (the cluster's covariance) of the pool's
    other spikes.  When the pool has fewer other spikes than the cluster, the largest of theirs (the
    conventional measure is undefined there; this keeps the test, where inf would pass any cluster
    that fills half its band); inf only when there are none."""
    m = np.isin(pool, rows)
    if len(rows) < 2:
        return 0.0
    if not (~m).any():
        return np.inf
    C = Fz[rows]
    iv = np.linalg.pinv(np.cov(C.T))
    X = Fz[pool[~m]] - C.mean(0)
    d = np.einsum("ij,jk,ik->i", X, iv, X)
    k = min(len(rows), len(d)) - 1
    return float(np.partition(d, k)[k])


def refractory_veto(res, rows, unit_rows, dur, refrac, thr=0.3, min_exp=5.0):
    """True when the refractory cross-correlogram of `rows` against the unit's spikes OUTSIDE `rows`
    vetoes a merge (fiber_ccg.refractory_gate).  Band overlap puts the same spikes in a cluster and the
    unit it joins; with them in both trains each counts as a coincidence with itself at lag 0
    (cross_coincidences counts |dt| <= refrac with no censor), which vetoed every band tail."""
    other = np.setdiff1d(unit_rows, rows)
    if len(other) == 0:
        return False
    g = fcg.refractory_gate(np.sort(res[rows]), np.sort(res[other]), dur, refrac, thr=thr, min_exp=min_exp)
    return g["verdict"] == "veto"


def refractory_thin(t, score, unit_t, refrac):
    """Which candidate spikes (times t, fit `score`) may join a unit (spike times unit_t): none inside the
    refractory period of a unit spike, and of candidates inside one refractory period of each other only
    the best fit.  Returns a bool mask over t."""
    t = np.asarray(t, np.int64); score = np.asarray(score, float)
    tu = np.sort(np.asarray(unit_t, np.int64))
    keep = np.ones(len(t), bool)
    if len(tu):
        i = np.searchsorted(tu, t)
        near = np.minimum(np.abs(t - tu[np.clip(i - 1, 0, len(tu) - 1)]), np.abs(tu[np.clip(i, 0, len(tu) - 1)] - t))
        keep &= near >= refrac
    o = np.argsort(t, kind="stable")
    ts, ss, ks = t[o], score[o], keep[o]
    for j in np.argsort(-ss, kind="stable"):
        if not ks[j]:
            continue
        lo, hi = np.searchsorted(ts, ts[j] - refrac + 1), np.searchsorted(ts, ts[j] + refrac - 1, "right")
        clash = np.arange(lo, hi)
        ks[clash[clash != j]] = False
    keep[o] = ks
    return keep


def groups_of(labels, ids=None):
    """{label: its rows (ascending)} for every label in `ids` (all labels when None), from one sort
    instead of a scan of the labels per label."""
    labels = np.asarray(labels)
    o = np.argsort(labels, kind="stable")
    ls = labels[o]
    cut = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1], True])
    out = {int(ls[a]): o[a:b] for a, b in zip(cut[:-1], cut[1:])}
    if ids is None:
        return out
    empty = np.empty(0, np.int64)
    return {int(u): out.get(int(u), empty) for u in ids}


# ── the hybrid feature space ────────────────────────────────────────────────────────────────────────
class Hybrid:
    """Features of both spaces from the windows: [standard features of the raw windows | stderivex features
    of the stderiv windows], each the projection on its .pca (the .fet's numbers), cut to `sel`."""

    def __init__(self, b_std, b_ex):
        self.b_std, self.b_ex = b_std, b_ex
        self.sel = None
        self.names = ([f"standard ch{c} pc{k + 1}" for c in range(b_std["evec"].shape[0]) for k in range(b_std["evec"].shape[1])]
                      + [f"stderivex ch{c} f{k + 1}" for c in range(b_ex["evec"].shape[0]) for k in range(b_ex["evec"].shape[1])])

    def full(self, w_raw, w_sd):
        a = fpca._method_block(np.asarray(w_raw, np.float64), self.b_std)
        b = fpca._method_block(np.asarray(w_sd, np.float64), self.b_ex)
        if a is None or b is None:
            raise ValueError("the .pca's channel count does not fit the windows")
        return np.concatenate([a, b], axis=1)

    def features(self, w_raw, w_sd):
        F = self.full(w_raw, w_sd)
        return F if self.sel is None else F[:, self.sel]

    def all_features(self, W, Ws, rows=None, chunk=50000):
        rows = np.arange(len(W)) if rows is None else np.asarray(rows)
        return np.concatenate([self.features(W[rows[a:a + chunk]], Ws[rows[a:a + chunk]])
                               for a in range(0, len(rows), chunk)]) if len(rows) else np.empty((0, 0))

    def select(self, W, Ws, rows, n_keep, seed=0, fit_n=20000, k=40, min_n=150):
        """Choose `n_keep` features: a provisional mixture (k components on up to fit_n of `rows`, every
        feature standardized) gives clusters; a feature's residual variance in a cluster is its variance
        about the cluster median, in units of the feature's floor (the 10th percentile over the clusters);
        the features with the highest median over the clusters are kept.  Returns (sel, score)."""
        from sklearn.mixture import GaussianMixture
        rng = np.random.default_rng(seed)
        rows = np.asarray(rows)
        fit = rows if len(rows) <= fit_n else np.sort(rng.choice(rows, fit_n, replace=False))
        self.sel = None
        X = self.all_features(W, Ws, fit)
        d = X.shape[1]
        if n_keep >= d or len(fit) < 4 * min_n:
            self.sel = np.arange(d)
            return self.sel, np.ones(d)
        Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
        k = int(np.clip(len(fit) // (3 * min_n), 2, k))
        z = GaussianMixture(k, covariance_type="diag", reg_covar=1e-3, max_iter=100, random_state=int(seed)).fit_predict(Z)
        RV = np.array([((X[z == c] - np.median(X[z == c], 0)) ** 2).mean(0) for c in np.unique(z) if (z == c).sum() >= min_n])
        if len(RV) < 3:
            self.sel = np.arange(d)
            return self.sel, np.ones(d)
        score = np.median(RV / (np.quantile(RV, 0.10, axis=0) + 1e-12), axis=0)
        self.sel = np.sort(np.argsort(-score, kind="stable")[:int(n_keep)])
        return self.sel, score


# ── the merge history ────────────────────────────────────────────────────────────────────────────────
class History:
    """Nodes of the merge history: 'leaf' (a mixture component, a last-band or a reassigned set),
    'merge' (two nodes joined) and 'unit' (a final label).  Each node has one parent (-1 = a root)."""

    def __init__(self):
        self.nodes = []

    def add(self, kind, band, parent=-1, **kw):
        kw.update(id=len(self.nodes), kind=kind, band=band, parent=parent)
        self.nodes.append(kw)
        return kw["id"]

    def set(self, i, **kw):
        self.nodes[i].update(kw)


# ── the sort ─────────────────────────────────────────────────────────────────────────────────────────
NO_SPAN = (float("inf"), 0.0)                        # the size range of nothing: any other joined to it is itself


class BandSorter:
    """The band-by-band sort, one method per step (see the module docstring).  The state -- labels, locks,
    each spike's leaf, the units, the history -- is on the object, so each step can be run and tested
    alone.  W (n, nsamp, nchan) windows, F (n, d) features, res (n,) sample times."""

    def __init__(self, W, F, res, sr, peak, log=None, exclude=None, Wq=None, hybrid=None, **kw):
        """exclude: (n,) bool, spikes kept out of the sort (artifacts); they end with label 0.
        Wq: the windows the clean step's quality value is taken on (the method .spk); None = W.
        hybrid: a Hybrid whose features F holds (W raw, Wq stderiv); with it and `realign` the bands'
        components are realigned and W, Wq and F are replaced, row by row, by in-memory shifted copies."""
        unknown = set(kw) - set(DEFAULTS)
        if unknown:
            raise TypeError(f"unknown parameters: {sorted(unknown)}")
        self.p = p = dict(DEFAULTS); p.update(kw)
        self.log = log or (lambda s: None)
        self.rng = np.random.default_rng(int(p["seed"]))
        self.W = W
        self.n = n = len(W)
        self.res = np.asarray(res, np.int64)
        self.F = np.asarray(F, np.float64)
        self.excl = np.zeros(n, bool) if exclude is None else np.asarray(exclude, bool)
        self.Wq = W if Wq is None else Wq
        self.sr = float(sr)
        self.hyb = hybrid
        self.do_realign = p["realign"] != "off" and hybrid is not None and Wq is not None
        self.postop_on = self.do_realign and p["realign"] == "postop"
        self.moved = np.zeros(n, bool)                 # spikes realigned in the band being sorted
        self.tshift = np.zeros(n)                      # each spike's realign shift, samples (0 = as stored)
        if self.do_realign:                            # the stored windows stay; shifted rows go to copies
            self.W0, self.Wq0 = W, Wq
            self.W = np.array(W); self.Wq = np.array(Wq)
        self.logE = log_energy(W)
        inE = self.logE[~self.excl] if (~self.excl).any() else self.logE
        self.E_lock = float(np.quantile(inE, p["lock_energy_q"]))
        self.wx = (int(peak), max(1, int(round(float(p["window_ms"]) * float(sr) / 1000.0))), int(p["shift"]))
        self.refrac = fcg.refrac_samples(p["refrac_ms"], sr)
        self.dur = float(self.res.max() - self.res.min()) if n > 1 else 1.0
        self.xl = [float(x) for x in p["x_locked"]]
        self.edges = band_edges(inE, p["bands"], p["overlap"])
        self._noise = None
        self.H = History()
        self.lab = np.zeros(n, np.int64)
        self.locked = np.zeros(n, bool)
        self.leaf = np.full(n, -1, np.int64)
        self.cnode = np.full(n, -1, np.int64)
        self.units, self.unode = {}, {}
        self.nxt = 2
        self.report = []
        self.gshape = {}                               # and those components' shapes, for --join-band
        self.apart = 0                                 # pairs --join-band alone kept apart
        self.gspan = {}                                # per joined cluster (join_open): its components' sizes
        self.overlap = []                              # the band overlaps' evidence (record_overlap)

    # ── pieces ──
    def noise(self):
        """Noise variance per channel of the windows as stored (fiber_spread.edge_noise)."""
        if self._noise is None:
            self._noise = fsp.edge_noise(self.W0 if self.do_realign else self.W)
        return self._noise

    def veto(self, rows, unit_rows):
        return refractory_veto(self.res, rows, unit_rows, self.dur, self.refrac, self.p["refrac_thr"],
                               self.p["refrac_min_exp"])

    def norm_ok(self, a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return max(na, nb) / max(min(na, nb), 1e-9) <= self.p["amp_ratio"]

    def size(self, rows, T=None):
        """Span of one component: its median's peak-to-peak twice, or nothing under 20 spikes (their median is noise)."""
        if not self.p["amp_span"] > 0 or len(rows) < 20:
            return NO_SPAN
        return fl.size_of(template(self.W, rows, np.random.default_rng(0)) if T is None else T)

    def span_ok(self, a, b):
        """Would the components of the two keep within --amp-span?  a, b: (smallest, largest) peak-to-peak."""
        return fl.span_ok(self.p["amp_span"], a, b)

    def shape(self, rows):
        """[the shape of one component], for the band distance; [] with no --join-band or too few spikes."""
        if not self.p["join_band"] > 0:
            return []
        x = fbn.shape_of(self.W, rows, self.wx[0], grow=self.p["join_grow"])
        return [] if x is None else [x]

    def band_ok(self, a, b, seen=None):
        """Do the components of the two (lists of shapes) lie within --join-band?  seen: the pairs already refused in this
        step, a set, with the key of this one."""
        if not self.p["join_band"] > 0:
            return True
        if seen is not None and seen[1] in seen[0]:
            return False
        if not fbn.out_of_band(self.p["join_band"], a, b):
            return True
        self.apart += 1
        if seen is not None:
            seen[0].add(seen[1])
        return False

    def new_unit(self, band, locked):
        u = self.nxt; self.nxt += 1
        self.units[u] = dict(locked=bool(locked), band=band, span=NO_SPAN, shapes=[])
        self.unode[u] = self.H.add("unit", band, label=u, how="lock" if locked else "open", locked=int(bool(locked)))
        return u

    def lock_ok(self, rows, pool, Fz):
        p, res = self.p, self.res
        if len(rows) < p["lock_n"]:
            return False
        if np.nanmax(residual_variance(self.W, rows, self.rng)) > p["lock_rv"]:
            return False
        if isi_violations(res[rows], self.refrac) > p["lock_isi"] or np.median(self.logE[rows]) < self.E_lock:
            return False
        return isolation_distance(Fz, rows, pool) >= p["lock_iso"] * Fz.shape[1] / 24.0

    def record_overlap(self, g, band, gid, target, how):
        """A cluster of this band that holds spikes the band above labeled: its spikes, which of them were
        labeled above (their labels stand), and where the cluster went.  Called before the cluster's fresh
        spikes are labeled."""
        above = self.lab[g] > 0
        if above.any():
            self.overlap.append(dict(rows=np.asarray(g, np.int64), above=above, band=int(band), node=int(gid),
                                     target=int(target), how=how))

    # ── steps ──
    def postop(self, groups, rec):
        """Klusters' automatic realign after an edit (KlustersApp::autoPostClusterEdit): every cluster in
        `groups` -- one an operation just made or changed -- is realigned WHOLE on its largest channels in the
        stderiv windows; a cluster above realign_max_n spikes (0 = no limit) is left as it is.  Returns the
        spikes moved."""
        if not self.postop_on:
            return 0
        mx = self.p["realign_max_n"]
        return self.realign_band([g for g in groups if not mx or len(g) <= mx], 0, False, rec, whole=True)

    def zscore(self, pool):
        """The features standardized on `pool` (as split does), from the features as they are now."""
        return (self.F - self.F[pool].mean(0)) / (self.F[pool].std(0) + 1e-9)

    def realign_band(self, comps, band, raw_space, rec, whole=False):
        """REALIGN: each component's spikes that have no label yet get the shift that aligns the component
        on its largest channels -- found in the raw windows (raw_space) or the stderiv ones, always from
        the STORED windows -- and their raw window, stderiv window and features are replaced by the shifted
        ones.  Returns the spikes moved."""
        p = self.p
        src = self.W0 if raw_space else self.Wq0
        moved = []
        for c in comps:
            fresh = np.ones(len(c), bool) if whole else self.lab[c] == 0
            if len(c) < 20 or not fresh.any():
                continue
            sh, _ = fpol.cluster_shifts(np.asarray(src[c], np.float32), topch=p["realign_topch"],
                                        maxlag=p["realign_maxlag"], rng=self.rng)
            r = c[fresh]
            self.tshift[r] = sh[fresh]
            moved.append(r)
        if not moved:
            return 0
        r = np.sort(np.concatenate(moved))
        for a in range(0, len(r), 20000):
            q = r[a:a + 20000]
            wr = fpol.shift_windows(np.asarray(self.W0[q], np.float64), self.tshift[q])
            ws = fpol.shift_windows(np.asarray(self.Wq0[q], np.float64), self.tshift[q])
            self.W[q] = np.clip(np.rint(wr), -32768, 32767).astype(self.W.dtype)
            self.Wq[q] = np.clip(np.rint(ws), -32768, 32767).astype(self.Wq.dtype)
            self.F[q] = self.hyb.features(self.W[q], self.Wq[q])
        self.moved[r] = True
        mv = np.flatnonzero(self.moved)
        rec["realigned"] = len(mv)                    # distinct spikes realigned in this band so far
        rec["realign_space"] = "raw" if raw_space else "stderiv"
        rec["realign_rms"] = round(float(np.sqrt(np.mean(self.tshift[mv] ** 2))), 2)
        return len(r)

    def split(self, pool, band, record=True):
        """CLUSTER, first half: the mixture over-split of the band's pool -> (components, leaf ids, Fz).
        record=False: a provisional split (for the realign) -- no leaf is added to the history."""
        from sklearn.mixture import GaussianMixture
        p, F = self.p, self.F
        mu, sd = F[pool].mean(0), F[pool].std(0) + 1e-9
        Fz = (F - mu) / sd
        k = int(np.clip(len(pool) // max(1, int(p["k_per"])), p["k_min"], p["k_max"]))
        k = max(1, min(k, len(pool) // 2))
        fit = pool if len(pool) <= p["gmm_fit_cap"] else np.sort(self.rng.choice(pool, p["gmm_fit_cap"], replace=False))
        gm = GaussianMixture(k, covariance_type="full", reg_covar=p["gmm_reg"], max_iter=200,
                             random_state=int(p["seed"])).fit(Fz[fit])
        z = gm.predict(Fz[pool])
        comps = [pool[z == c] for c in np.unique(z)]
        if not record:
            return comps, [], Fz
        if p["band_width"] > 0:
            n0 = len(comps)
            comps = ft.tighten(self.W, comps, self.wx[0], p["band_width"], self.noise(), seed=int(p["seed"]),
                               baseline=int(p["baseline"]), grow=p["band_grow"])
            self.log(f"[cluster] band {band}: {n0} components, {len(comps)} once every channel's band is within "
                     f"{p['band_width']:g} noise variances" + (f" and {p['band_grow']:.0%} of its size" if p["band_grow"] else ""))
        ids = [self.H.add("leaf", band) for _ in comps]
        for c_, i_ in zip(comps, ids):
            self.cnode[c_] = i_
        return comps, ids, Fz

    def clean(self, comps, ids, band, rec):
        """CLEAN, between the over-split and the joins: each messy component (>= clean_min_n spikes, quality
        value >= clean_q on Wq) gets one core cut and one residual-outlier strip on the raw windows; what is
        taken out becomes components of its own (leaves how=clean-spurious / clean-outlier)."""
        p, W, res = self.p, self.W, self.res
        comps, ids = list(comps), list(ids)
        chunk = int(round(12 * 60 * self.sr))
        for i in range(len(comps)):
            c = comps[i]
            if len(c) < p["clean_min_n"]:
                continue
            sub = c if len(c) <= 1000 else c[np.linspace(0, len(c) - 1, 1000).astype(np.int64)]
            q = fcc.residual_variance(np.asarray(self.Wq[sub], np.float32))
            if not (q >= p["clean_q"]):                 # NaN (too few spikes) is not messy
                continue
            rec["messy"] += 1
            code, _ = fac.clean_unit(np.asarray(W[c], np.float32), res[c], self.sr, strip_chunk=chunk)
            if not (code > 0).any() or not (code == 0).any():
                continue
            comps[i] = c[code == 0]
            self.H.set(ids[i], cleaned=1)
            for kind, how in ((fac.KIND_SPURIOUS, "clean-spurious"), (fac.KIND_OUTLIER, "clean-outlier")):
                r = c[code == kind]
                if len(r):
                    node = self.H.add("leaf", band, how=how, cut_from=ids[i])
                    self.cnode[r] = node
                    comps.append(r); ids.append(node)
                    rec["cleaned_out"] += len(r)
        return comps, ids

    def join_open(self, groups, ids, band):
        """CLUSTER, second half: join components best pair first (cosine, norm ratio, ISI)."""
        p, res, refrac, rng, W = self.p, self.res, self.refrac, self.rng, self.W
        groups, ids = list(groups), list(ids)
        spans, shapes, refused = None, [self.shape(g) for g in groups], set()
        while len(groups) > 1:
            Tm = np.stack([template(W, g, rng) for g in groups])
            if spans is None:                            # the components' own sizes, before any join
                spans = [self.size(g, t) for g, t in zip(groups, Tm)]
            S = fl.wcos_matrix(Tm, *self.wx)
            np.fill_diagonal(S, -1)
            iu, ju = np.triu_indices(len(groups), 1)
            done = False
            for k in np.argsort(-S[iu, ju]):
                i, j = int(iu[k]), int(ju[k])
                if S[i, j] < p["x_open"]:
                    break
                if not self.norm_ok(Tm[i], Tm[j]) or not self.span_ok(spans[i], spans[j]):
                    continue
                m = np.sort(np.concatenate([groups[i], groups[j]]))
                worse = max(isi_violations(res[groups[i]], refrac), isi_violations(res[groups[j]], refrac))
                if isi_violations(res[m], refrac) > worse + p["isi_merge"]:
                    continue
                if not self.band_ok(shapes[i], shapes[j], (refused, (ids[i], ids[j]))):
                    continue
                node = self.H.add("merge", band, how="open-open", wcos=round(float(S[i, j]), 4))
                self.H.set(ids[i], parent=node); self.H.set(ids[j], parent=node)
                groups[i], ids[i], spans[i] = m, node, fl.size_span(spans[i], spans[j])
                shapes[i] = shapes[i] + shapes[j]
                groups.pop(j); ids.pop(j); spans.pop(j); shapes.pop(j)
                done = True
                break
            if not done:
                break
        if spans is None:
            spans = [self.size(g) for g in groups]
        self.gspan, self.gshape = dict(zip(ids, spans)), dict(zip(ids, shapes))
        return groups, ids

    def attach(self, groups, gids, band, pool, Fz, rec):
        """ATTACH: each joined cluster, the largest first, to a locked unit, a new lock, an open label or a
        new open label (module docstring)."""
        p, W, rng, lab, locked = self.p, self.W, self.rng, self.lab, self.locked
        units = self.units
        unit_rows = groups_of(lab, units)
        lk = [u for u in units if units[u]["locked"]]
        op = [u for u in units if not units[u]["locked"]]
        TL = np.stack([template(W, unit_rows[u][locked[unit_rows[u]]], rng) for u in lk]) if lk else None
        TO = np.stack([template(W, unit_rows[u], rng) for u in op]) if op else None
        thr_l = self.xl[min(band - 1, len(self.xl) - 1)]
        for i_ in sorted(range(len(groups)), key=lambda i_: -len(groups[i_])):
            g, gid = groups[i_], gids[i_]
            tg = template(W, g, rng)
            target, how, wc, span = None, "", None, self.gspan.get(gid, NO_SPAN)
            shp = self.gshape.get(gid) or self.shape(g)
            if lk:
                s = fl.wcos_row(tg, TL, *self.wx)
                for j in np.argsort(-s):
                    if s[j] < thr_l:
                        break
                    if self.span_ok(span, units[lk[j]]["span"]) and not self.veto(g, unit_rows[lk[j]]) \
                            and self.band_ok(shp, units[lk[j]]["shapes"]):
                        target, how, wc = lk[j], "xcorr", round(float(s[j]), 4)
                        break
            fresh = g[lab[g] == 0]                   # what a lock would take: the higher band's label stands
            # the lock test judges those spikes, among the pool less the cluster's spikes labeled above
            if target is None and len(fresh) >= p["lock_n"] and self.lock_ok(fresh, np.setdiff1d(pool, g[lab[g] > 0]), Fz):
                target = self.new_unit(band, True)
                units[target]["span"], units[target]["shapes"] = span, list(shp)
                self.record_overlap(g, band, gid, target, "lock")
                self.H.set(gid, parent=self.unode[target], how="lock")
                lab[fresh] = target; locked[fresh] = True; self.leaf[fresh] = self.cnode[fresh]
                unit_rows[target] = fresh
                lk.append(target)                    # a target for the band's later clusters
                t_new = template(W, fresh, rng)[None]
                TL = t_new if TL is None else np.concatenate([TL, t_new])
                rec["locked_new"] += 1
                continue
            if target is None and op:
                s = fl.wcos_row(tg, TO, *self.wx)
                for j in np.argsort(-s):
                    if s[j] < p["x_open"]:
                        break
                    if self.norm_ok(tg, TO[j]) and self.span_ok(span, units[op[j]]["span"]) \
                            and not self.veto(g, unit_rows[op[j]]) and self.band_ok(shp, units[op[j]]["shapes"]):
                        target, how, wc = op[j], "open", round(float(s[j]), 4)
                        break
            if target is None:
                target = self.new_unit(band, False)
                how = "new"
                rec["open_new"] += 1
            else:
                rec["to_locked" if how == "xcorr" else "to_open"] += 1
            units[target]["span"] = fl.size_span(span, units[target]["span"])
            units[target]["shapes"] = units[target]["shapes"] + shp
            self.record_overlap(g, band, gid, target, how)
            sel = g[lab[g] == 0]                     # the higher band's label stands
            lab[sel] = target; self.leaf[sel] = self.cnode[sel]
            unit_rows[target] = np.union1d(unit_rows.get(target, np.empty(0, np.int64)), sel)
            self.H.set(gid, parent=self.unode[target], how=how, wcos_to_unit=wc)
        return thr_l

    def merge_locked(self, band, thr):
        """Locked units of one cell -- split by amplitude, both locked -- join, best pair first, at a windowed
        cosine >= thr unless the refractory gate vetoes; the larger keeps its label, every spike stays locked.
        Returns the joins."""
        p, res, lab = self.p, self.res, self.lab
        nj, refused = 0, set()
        while True:
            lk = [u for u in self.units if self.units[u]["locked"]]
            if len(lk) < 2:
                return nj
            rows = groups_of(lab, lk)
            Tm = np.stack([template(self.W, rows[u], self.rng) for u in lk])
            S = fl.wcos_matrix(Tm, *self.wx)
            np.fill_diagonal(S, -1)
            iu, ju = np.triu_indices(len(lk), 1)
            hit = None
            for k in np.argsort(-S[iu, ju]):
                i, j = int(iu[k]), int(ju[k])
                if S[i, j] < thr:
                    break
                if not self.span_ok(self.units[lk[i]]["span"], self.units[lk[j]]["span"]):
                    continue
                if fcg.refractory_gate(np.sort(res[rows[lk[i]]]), np.sort(res[rows[lk[j]]]), self.dur, self.refrac,
                                       thr=p["refrac_thr"], min_exp=p["refrac_min_exp"])["verdict"] != "veto" \
                        and self.band_ok(self.units[lk[i]]["shapes"], self.units[lk[j]]["shapes"], (refused, (lk[i], lk[j]))):
                    hit = (lk[i], lk[j], float(S[i, j]))
                    break
            if hit is None:
                return nj
            ua, ub, sc = hit
            keep, gone = (ua, ub) if len(rows[ua]) >= len(rows[ub]) else (ub, ua)
            lab[rows[gone]] = keep
            self.H.set(self.unode[gone], parent=self.unode[keep], how="lock-merge", wcos=round(sc, 4), merged_band=band)
            self.units[keep]["span"] = fl.size_span(self.units[keep]["span"], self.units[gone]["span"])
            self.units[keep]["shapes"] = self.units[keep]["shapes"] + self.units[gone]["shapes"]
            refused = {x for x in refused if keep not in x}      # the joined unit is asked again
            del self.units[gone]
            nj += 1

    def assign_last(self, pool):
        """ASSIGN: each unlabelled spike of the last band to the label whose spikes in the band above fit it
        best as a Gaussian in the standardized features; refractory gate per label, then per spike."""
        from scipy.stats import chi2
        p, F, lab, logE, res = self.p, self.F, self.lab, self.logE, self.res
        rows = pool[lab[pool] == 0]
        lo_above, hi_above = self.edges[-2]
        Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)
        d = Fz.shape[1]
        above = (logE >= lo_above) & (logE < hi_above)
        rows_of = groups_of(lab, self.units)
        ref = {u: r[above[r]] for u, r in rows_of.items() if above[r].sum() >= 100}
        us = list(ref)
        out = dict(assigned=0, assign_candidates=0, assign_sets_vetoed=0, assign_sets_too_small=0, assign_spikes_vetoed=0)
        if len(rows) == 0 or len(us) < 1:
            return out
        LL = np.empty((len(rows), len(us))); D2 = np.empty_like(LL)
        for k, u in enumerate(us):
            X = Fz[ref[u]]; C = np.cov(X.T); C = C + 1e-6 * np.trace(C) / d * np.eye(d)
            iv = np.linalg.inv(C); z = Fz[rows] - X.mean(0)
            D2[:, k] = np.einsum("ij,jk,ik->i", z, iv, z)
            LL[:, k] = -0.5 * (D2[:, k] + np.linalg.slogdet(C)[1]) + np.log(len(ref[u]))
        o = np.argsort(-LL, 1)
        ar = np.arange(len(rows))
        best = o[:, 0]
        margin = LL[ar, best] - LL[ar, o[:, 1]] if len(us) > 1 else np.full(len(rows), np.inf)
        ok = (D2[ar, best] <= chi2.ppf(p["assign_chi2"], d)) & (margin >= p["assign_margin"])
        out["assign_candidates"] = int(ok.sum())
        for k, u in enumerate(us):
            r = rows[ok & (best == k)]
            if not len(r):
                continue
            ur = rows_of[u]
            if self.veto(r, ur):
                out["assign_sets_vetoed"] += 1
                continue
            keep = refractory_thin(res[r], LL[np.searchsorted(rows, r), k], res[ur], self.refrac)
            out["assign_spikes_vetoed"] += int((~keep).sum())
            if keep.any() and not self.span_ok(self.size(r[keep]), self.units[u]["span"]):
                out["assign_sets_too_small"] += 1        # the Gaussian of a cell's weakest spikes took another cell's
                continue
            if keep.any():
                node = self.H.add("leaf", len(self.edges), parent=self.unode[u], how="assign")
                lab[r[keep]] = u; self.leaf[r[keep]] = node
                out["assigned"] += int(keep.sum())
        return out

    def run_band(self, b):
        p = self.p
        lo, hi = self.edges[b]
        band = b + 1
        inb = (self.logE >= lo) & (self.logE < hi)
        inb &= ~self.excl
        pool = np.flatnonzero(inb & ~self.locked)
        last = b == len(self.edges) - 1 and b > 0
        rec = dict(messy=0, cleaned_out=0, realigned=0, realign_space="", realign_rms=0.0, band=band, lo=round(lo, 3), hi=round(hi, 3), n_band=int(inb.sum()), pool=len(pool), clusters=0,
                   locked_new=0, locked_joined=0, to_locked=0, to_open=0, open_new=0, assigned=0, apart=0)
        self.moved[:] = False
        if self.do_realign and not self.postop_on:  # the lowest band in the raw windows, the others in stderiv
            todo = pool[self.lab[pool] == 0] if (last and p["last_band"] == "assign") else pool
            if len(todo) >= 40 and (last or p["realign"] == "all"):
                self.realign_band(self.split(todo, band, record=False)[0], band, last, rec)
        before = self.lab.copy() if self.postop_on else None
        self.apart = 0
        if last and p["last_band"] == "assign":
            rec.update(self.assign_last(pool))
        elif len(pool) >= 2:
            comps, ids, Fz = self.split(pool, band)
            if p["clean"]:
                comps, ids = self.clean(comps, ids, band, rec)
            if self.postop(comps, rec):             # after the over-split and the clean's cuts
                Fz = self.zscore(pool)
            groups, gids = self.join_open(comps, ids, band)
            one = {(int(c.min()), len(c), int(c.max())) for c in comps if len(c)}
            if self.postop([g for g in groups if (int(g.min()), len(g), int(g.max())) not in one], rec):   # the joins
                Fz = self.zscore(pool)
            rec["clusters"] = len(groups)
            thr_l = self.attach(groups, gids, band, pool, Fz, rec)
            rec["locked_joined"] = self.merge_locked(band, thr_l)
            rec["apart"] = self.apart
        if self.postop_on:                          # after the attach / the assignment: the units that changed
            ch = np.unique(self.lab[(self.lab != before) & (self.lab > 0)])
            self.postop([np.flatnonzero(self.lab == u) for u in ch], rec)
        return rec

    def run(self):
        t0 = time.time()
        for b in range(len(self.edges)):
            rec = self.run_band(b)
            rec.update(locked_spikes=int(self.locked.sum()), labelled=int((self.lab > 0).sum()),
                       seconds=round(time.time() - t0, 1))
            self.report.append(rec)
            self.log(f"[cluster] band {rec['band']} [{rec['lo']:.2f}, {rec['hi']:.2f}): {rec['n_band']:,} spikes, "
                     f"pool {rec['pool']:,} | {rec['clusters']} clusters: {rec['locked_new']} locked "
                     f"({rec['locked_joined']} joined), {rec['to_locked']} to locked units, "
                     f"{rec['to_open']} to open labels, {rec['open_new']} new"
                     + (f" | realigned {rec['realigned']:,} spikes in the {rec['realign_space']} windows (rms shift "
                        f"{rec['realign_rms']:g} samples)" if rec["realigned"] else "")
                     + (f" | cleaned {rec['messy']} messy components, {rec['cleaned_out']:,} spikes taken out"
                        if rec["messy"] else "")
                     + (f" | assigned {rec['assigned']:,}" if rec["assigned"] else "")
                     + (f" | {rec['apart']} joins refused by the band" if rec["apart"] else "")
                     + f" | labelled {rec['labelled']:,} ({rec['seconds']} s)")
        self.lab[self.lab == 0] = 1
        self.lab[self.excl] = 0
        return self


def sort_bands(W, F, res, sr, peak, log=None, exclude=None, Wq=None, hybrid=None, **kw):
    """The band-by-band sort (BandSorter.run).  Returns dict(lab (n,) labels -- 1 = never labeled --,
    locked (n,) bool, leaf (n,) history node of the leaf each spike's label came from (-1 none), history,
    units {label: dict(locked, band)}, unode, bands, report [per band], logE, W the windows the sort ended
    with (realigned rows replaced), shift (n,) each spike's realign shift in samples)."""
    s = BandSorter(W, F, res, sr, peak, log=log, exclude=exclude, Wq=Wq, hybrid=hybrid, **kw).run()
    for u in s.units.values():                          # the medians served the joins: not part of the result
        u.pop("shapes", None)
    return dict(lab=s.lab, locked=s.locked, leaf=s.leaf, history=s.H, units=s.units, unode=s.unode, bands=s.edges,
                report=s.report, logE=s.logE, W=s.W, shift=s.tshift, overlap=s.overlap)


OVERLAP_KIND = "fiber-cluster band overlaps"
OVERLAP_VERSION = 2


def overlap_path(base, elec, method, tag):
    """<base>.cluster_overlap.<method>.<elec>.<tag>.npz: the band overlaps' evidence of the stage <tag>."""
    return nio.session_path(base, "cluster_overlap", elec, variant=method, tag=tag) + ".npz"


def write_overlap(path, overlap, n, edges, stage, chunks=None):
    """The evidence record_overlap gathered: one entry per cluster of a band below that held spikes the band
    above had labeled -- its rows of the .res (`rows`, ragged), which of them were labeled above (`above`,
    ragged), its band, its node in the merge history and the unit it went to.  With time chunks (`chunks`,
    the chunk_spans; `edges` then one band list per chunk) also one entry per cluster of a chunk holding
    spikes of an overlap with a neighbour (`group_kind` 1): its spikes there, `above` marking those whose
    label is the neighbour's."""
    from . import npz_safe as nz
    per = edges if chunks else [edges]
    m = dict(kind=OVERLAP_KIND, version=OVERLAP_VERSION, n_spikes=int(n), stage=stage,
             bands=[[float(a), float(b)] for a, b in per[0]],
             bands_per_chunk=[[[float(a), float(b)] for a, b in e] for e in per])
    if chunks:
        m["chunks"] = [[int(v) for v in c] for c in chunks]
    arrays = dict(meta=nz.text(m),
                  band=np.array([o["band"] for o in overlap], np.int64),
                  node=np.array([o["node"] for o in overlap], np.int64),
                  target=np.array([o["target"] for o in overlap], np.int64),
                  group_kind=np.array([1 if o.get("kind") == "chunk" else 0 for o in overlap], np.int64),
                  chunk=np.array([o.get("chunk", 0) for o in overlap], np.int64))
    arrays.update(nz.pack_ragged("rows", [o["rows"] for o in overlap]))
    arrays.update(nz.pack_ragged("above", [o["above"] for o in overlap]))
    with nio.atomic_write(path) as fh:
        nz.savez(fh, **arrays)
    return path


def read_overlap(path, n=None):
    """(groups [rows arrays], above [bool arrays], band, target, meta) of a file write_overlap wrote; ValueError
    when it is not one, or holds another number of spikes than n."""
    from . import npz_safe as nz
    with nz.load(path) as z:
        m = nz.meta(z)
        if m.get("kind") != OVERLAP_KIND:
            raise ValueError(f"{path}: not a fiber-cluster band-overlap file")
        if n is not None and int(m.get("n_spikes", -1)) != int(n):
            raise ValueError(f"{path}: written for {m.get('n_spikes')} spikes, the sort has {n}")
        return (nz.ragged(z, "rows"), [a.astype(bool) for a in nz.ragged(z, "above")], z["band"].copy(),
                z["target"].copy(), m)


def read_overlap_kinds(path):
    """Each entry's kind in a record: 0 a band overlap's, 1 a chunk overlap's (a version-1 record: all 0)."""
    from . import npz_safe as nz
    with nz.load(path) as z:
        if "group_kind" in z.files:
            return z["group_kind"].astype(np.int64)
        return np.zeros(len(z["band"]), np.int64)


# ── time chunks ──────────────────────────────────────────────────────────────────────────────────────
def chunk_spans(res, sr, chunk_min, overlap_min):
    """[(lo, hi, core_lo, core_hi)] in samples: chunk k spans [lo, hi) and shares overlap_min minutes with
    each neighbour; a spike's label comes from the chunk whose core [core_lo, core_hi) holds it (the cores
    split each overlap at its middle and cover the recording).  One span when chunk_min is 0 or the
    recording is not longer than one chunk; the last chunk runs to the end."""
    res = np.asarray(res, np.int64)
    t0, t1 = int(res.min()), int(res.max()) + 1
    if chunk_min <= 0:
        return [(t0, t1, t0, t1)]
    L = int(round(float(chunk_min) * 60.0 * float(sr)))
    O = int(round(float(overlap_min) * 60.0 * float(sr)))
    if not 0 <= O < L:
        raise ValueError(f"--chunk-overlap-min {overlap_min:g} must be at least 0 and below --chunk-min {chunk_min:g}")
    step = L - O
    starts = [t0]
    while starts[-1] + L < t1:                          # the last chunk runs to the end, longer than the overlap
        starts.append(starts[-1] + step)
    spans = []
    for k, lo in enumerate(starts):
        hi = t1 if k == len(starts) - 1 else lo + L
        core_lo = t0 if k == 0 else lo + O // 2
        core_hi = t1 if k == len(starts) - 1 else starts[k + 1] + O // 2
        spans.append((lo, hi, core_lo, core_hi))
    return spans


def sort_chunk(W, F, res, sr, peak, a, kw, rng, *, exclude=None, Wq=None, hybrid=None, log=None):
    """The whole sort of one chunk (or of the whole group): the bands, the dump and the CNN reassignment.
    Returns sort_bands' dict with lab, leaf and the history after the dump and the reassignment."""
    log = log or (lambda s: None)
    if not len(res):                         # a silent chunk (a pause, a stretch taken out): nothing to sort
        none = np.zeros(0, np.int64)
        log("[cluster] a chunk without spikes: nothing to sort")
        return dict(lab=none, locked=np.zeros(0, bool), leaf=none, history=History(), units={}, unode={},
                    bands=[(-np.inf, np.inf)] * int(kw.get("bands", DEFAULTS["bands"])), report=[], logE=np.zeros(0), W=None,
                    shift=np.zeros(0), overlap=[])
    out = sort_bands(W, F, res, sr, peak, log=log, exclude=exclude, Wq=Wq, hybrid=hybrid, **kw)
    Wr = out["W"]                            # the realigned windows, where the sort realigned
    lab, leaf, locked, H = out["lab"], out["leaf"], out["locked"], out["history"]
    if a.dump_coh > 0:
        d = dump_incoherent(Wr, lab, leaf, locked, H, a.dump_coh, rng, min_n=a.dump_min_n)
        log(f"[cluster] dump: {len(d)} leaves below median cosine {a.dump_coh:g} or under {a.dump_min_n} spikes -> "
            f"the noise cluster ({int((lab == 1).sum()):,} spikes there)")
    if a.reassign == "cnn":
        reassign_cnn(Wr, lab, leaf, H, out["unode"], edge_noise_sd(Wr, rng), p_min=a.reassign_p, seed=a.seed,
                     core=a.reassign_core, log=log)
    if getattr(a, "levels", 0) > 0:
        split_units(Wr, out, int(peak), float(a.levels), seed=a.seed, log=log)
    out["W"] = None                          # the caller has no use for the chunk's copy
    return out


def split_units(W, out, peak, depth, *, min_n=200, min_part=40, seed=0, log=None):
    """The finished units that hold two cells, mostly two energy levels, taken apart (fiber_levels) -- here, where a unit
    spans one chunk's minutes and the drift is small.  In place on sort_chunk's dict: a second part is a new unit with
    leaves of its own.  Returns the splits [(unit, spikes kept, new unit, its spikes)]."""
    try:
        from . import fiber_levels as flv
    except ImportError:                                  # pragma: no cover - script use
        import fiber_levels as flv
    lab, leaf, H = out["lab"], out["leaf"], out["history"]
    new, parts = flv.split_levels(lab, W, peak, depth=depth, min_n=min_n, min_part=min_part, seed=seed)
    for u, _n, v, _m in parts:
        out["units"][v] = dict(out["units"].get(u, {}))
        out["unode"][v] = H.add("unit", None, label=int(v), how="levels")
    moved = np.flatnonzero(new != lab)
    for v, r in (groups_of(new[moved]) if len(moved) else {}).items():
        r = moved[r]
        for _lf, q in groups_of(leaf[r]).items():        # a leaf lies under one unit: the moved spikes get their own
            leaf[r[q]] = H.add("leaf", None, parent=out["unode"][v], how="levels")
    lab[:] = new
    if log:
        log(f"[cluster] levels: {len(parts)} units that hold two cells split ({len(moved):,} spikes into new units)")
    return parts


def _chunk_job(args):
    """One chunk's sort in a worker process (--jobs): the arrays are the chunk's own copies; the hybrid comes
    as its bases and selection (rebuilt here, so nothing defined in a script's __main__ is pickled)."""
    W, F, res, sr, peak, a, kw, seed, art, Wq, hyb_state, threads = args
    hyb = None
    if hyb_state is not None:
        hyb = Hybrid(hyb_state[0], hyb_state[1])
        hyb.sel = hyb_state[2]
    try:                                                 # the cores shared out: no process runs a BLAS per core
        from threadpoolctl import threadpool_limits
        lim = threadpool_limits(limits=threads)
    except ImportError:                                  # pragma: no cover - comes with scikit-learn
        lim = None
    try:
        return sort_chunk(W, F, res, sr, peak, a, kw, np.random.default_rng(seed), exclude=art, Wq=Wq, hybrid=hyb,
                          log=lambda s_: print(s_, file=sys.stderr, flush=True))
    finally:
        if lim is not None:
            lim.unregister()


def _job_target():
    """_chunk_job as the importable module's (when this file runs as __main__, its own functions do not pickle)."""
    import importlib
    try:
        return importlib.import_module("fiber_kit.fiber_cluster")._chunk_job
    except ImportError:                                 # pragma: no cover - run from src/fiber_kit
        return importlib.import_module("fiber_cluster")._chunk_job


def assemble(n, res, spans, parts):
    """One sort from the chunks' (parts[k] = (rows, sort_chunk's dict)): each spike takes the label, leaf and
    lock of the chunk whose core holds it; chunk k's units are renumbered past the chunks before (0 and 1 stay),
    its history nodes too, every node marked with its chunk.  The band overlaps' entries are mapped to the
    group's rows, and each chunk's cluster holding spikes of an overlap with a neighbour adds an entry of its
    own (kind chunk; `above` = the spike's label is the neighbour's).  Returns (lab, leaf, locked, History,
    units {global label: dict}, overlap entries, the chunks' band edges)."""
    res = np.asarray(res, np.int64)
    lab = np.zeros(n, np.int64); leaf = np.full(n, -1, np.int64); locked = np.zeros(n, bool)
    H = History(); units = {}; overlap = []; edges = []
    shift, node_off = 0, 0
    many = len(spans) > 1
    for k, ((_lo, _hi, clo, chi), (rows, out)) in enumerate(zip(spans, parts)):
        lb = out["lab"]
        g = np.where(lb >= 2, lb + shift, lb)
        lf = np.where(out["leaf"] >= 0, out["leaf"] + node_off, -1)
        t = res[rows]
        core = (t >= clo) & (t < chi)
        lab[rows[core]] = g[core]; leaf[rows[core]] = lf[core]; locked[rows[core]] = out["locked"][core]
        for nd in out["history"].nodes:
            nn = dict(nd)
            nn["id"] = nd["id"] + node_off
            nn["parent"] = nd["parent"] + node_off if nd["parent"] >= 0 else -1
            if nn.get("label") is not None and nd["kind"] == "unit" and nn["label"] >= 2:
                nn["label"] = nn["label"] + shift
            if many:
                nn["chunk"] = k
            H.nodes.append(nn)
        for u, d in out["units"].items():
            units[u + shift] = dict(d, chunk=k)
        for o in out["overlap"]:
            overlap.append(dict(o, rows=rows[o["rows"]], node=o["node"] + node_off,
                                target=o["target"] + shift if o["target"] >= 2 else o["target"], chunk=k, kind="band"))
        if many:
            shared = np.zeros(len(t), bool)                    # inside an overlap with a neighbour
            if k > 0:
                shared |= t < spans[k - 1][1]
            if k < len(spans) - 1:
                shared |= t >= spans[k + 1][0]
            for c in np.unique(lb[shared & (lb >= 2)]):
                m = shared & (lb == c)
                overlap.append(dict(rows=rows[m], above=~core[m], band=0, node=-1, target=int(c + shift),
                                    how="chunk", chunk=k, kind="chunk"))
        edges.append(out["bands"])
        shift += max(int(lb.max()) - 1, 0) if lb.size else 0
        node_off += len(out["history"].nodes)
    return lab, leaf, locked, H, units, overlap, edges


# ── the dump, and the option: reassign the noise cluster with a CNN ──────────────────────────────────
def _centred_cosine(W, rows, rng):
    """Each window's cosine to the median template of `rows`, both with the per-channel mean of the window
    removed (as the energy and the windowed cosine take them)."""
    X = np.asarray(W[rows], np.float64)
    X = X - X.mean(1, keepdims=True)
    sub = np.sort(rng.choice(len(rows), 800, replace=False)) if len(rows) > 800 else slice(None)
    t = np.median(X[sub], 0).ravel()                  # the template of the centered windows
    X = X.reshape(len(rows), -1)
    return X @ t / (np.linalg.norm(X, axis=1) * np.linalg.norm(t) + 1e-9)


def dump_incoherent(W, lab, leaf, locked, H, coh, rng, noise_id=1, min_n=20):
    """Every unlocked leaf whose spikes' median cosine to the leaf's template is below `coh`, and every
    unlocked leaf of fewer than `min_n` spikes, goes to the noise cluster (in place).  The last band's
    assigned sets are leaves too: the dump is that band's quality gate (CHANGELOG 0.103.2).  Returns the
    leaves dumped."""
    out = []
    for lf, r in groups_of(leaf).items():
        if lf < 0 or locked[r].any():
            continue
        if len(r) < min_n or np.median(_centred_cosine(W, r, rng)) < coh:
            lab[r] = noise_id
            H.set(int(lf), dumped=1)
            out.append(int(lf))
    return out


def core_rows(W, rows, frac, rng):
    """The `frac` of `rows` whose windows have the highest cosine to the cluster's median template (all
    of them at frac >= 1)."""
    if frac >= 1.0 or len(rows) < 2:
        return rows
    c = _centred_cosine(W, rows, rng)
    k = max(1, int(round(frac * len(rows))))
    return np.sort(rows[np.argsort(-c)[:k]])


def reassign_cnn(W, lab, leaf, H, unode, noise_sd, *, p_min=0.9, min_n=40, epochs=6, per=1500, seed=0,
                 core=1.0, noise_id=1, log=None):
    """Train a small 1-D CNN on the (nsamp, nchan) windows of every cluster >= min_n (as recorded and
    scaled down to the lower half of the energies, plus edge-noise) and a noise class, and give each
    noise-cluster spike to the cluster it names at p >= p_min (in place).  core < 1 trains each cluster on
    its core only: the `core` fraction of its spikes closest (cosine) to its template.  Returns the
    spikes moved."""
    try:                                     # fiber-cnn's import: one install hint, and no 75 % GPU preallocation
        from . import fiber_cnn as _fcnn
    except ImportError:
        import fiber_cnn as _fcnn
    jax, jnp, optax = _fcnn._jax("fiber-cluster --reassign cnn")
    rng = np.random.default_rng(seed)
    n, ns, nc = W.shape
    sd = np.asarray(noise_sd, np.float32)
    logE = log_energy(W)
    rows_of = groups_of(lab)
    cls = [u for u, r in rows_of.items() if u > 1 and len(r) >= min_n]
    q = rows_of.get(int(noise_id), np.empty(0, np.int64))
    if not cls or not len(q):
        return 0
    Xs, ys = [], []
    for c, u in enumerate(cls, 1):
        r = core_rows(W, rows_of[u], core, rng)
        r = r if len(r) <= per else rng.choice(r, per, replace=False)
        x = np.asarray(W[r], np.float32)
        Xs.append(x); ys.append(np.full(len(r), c))
        s = np.minimum(1.0, 10 ** ((rng.uniform(logE.min(), np.median(logE), len(r)) - logE[r]) / 2)).astype(np.float32)
        Xs.append(x * s[:, None, None] + rng.normal(0, 1, x.shape).astype(np.float32) * sd); ys.append(np.full(len(r), c))
    Xs.append(rng.normal(0, 1, (2 * per, ns, nc)).astype(np.float32) * sd); ys.append(np.zeros(2 * per, int))
    X = (np.concatenate(Xs) / sd).astype(np.float32); y = np.concatenate(ys)
    h1 = ns // 2; h2 = h1 // 2

    def init(key, ncls):
        k = jax.random.split(key, 4)
        he = lambda kk, shape, fan: jax.random.normal(kk, shape) * np.sqrt(2.0 / fan)  # noqa: E731
        return dict(c1=he(k[0], (5, nc, 32), 5 * nc), b1=jnp.zeros(32), c2=he(k[1], (5, 32, 64), 160), b2=jnp.zeros(64),
                    d1=he(k[2], (64 * h2, 128), 64 * h2), e1=jnp.zeros(128), d2=he(k[3], (128, ncls), 128),
                    e2=jnp.zeros(ncls))

    def fwd(prm, x):
        dn = ("NWC", "WIO", "NWC")
        h = jax.nn.relu(jax.lax.conv_general_dilated(x, prm["c1"], (1,), "SAME", dimension_numbers=dn) + prm["b1"])
        h = h[:, :2 * h1].reshape(h.shape[0], h1, 2, 32).max(2)
        h = jax.nn.relu(jax.lax.conv_general_dilated(h, prm["c2"], (1,), "SAME", dimension_numbers=dn) + prm["b2"])
        h = h[:, :2 * h2].reshape(h.shape[0], h2, 2, 64).max(2).reshape(h.shape[0], -1)
        return jax.nn.relu(h @ prm["d1"] + prm["e1"]) @ prm["d2"] + prm["e2"]
    prm = init(jax.random.PRNGKey(seed), len(cls) + 1)
    opt = optax.adam(1e-3); st = opt.init(prm)

    @jax.jit
    def step(prm, st, xb, yb):
        g = jax.grad(lambda q_: optax.softmax_cross_entropy_with_integer_labels(fwd(q_, xb), yb).mean())(prm)
        up, st = opt.update(g, st)
        return optax.apply_updates(prm, up), st
    bs = 256
    for _ in range(int(epochs)):
        o = rng.permutation(len(X))
        for s0 in range(0, len(o) - bs + 1, bs):
            prm, st = step(prm, st, X[o[s0:s0 + bs]], y[o[s0:s0 + bs]])
    f = jax.jit(lambda x: jax.nn.softmax(fwd(prm, x)))
    P = np.concatenate([np.asarray(f((np.asarray(W[q[s0:s0 + 4096]], np.float32) / sd).astype(np.float32)))
                        for s0 in range(0, len(q), 4096)])
    c = P.argmax(1); ok = (P.max(1) >= p_min) & (c > 0)
    moved = 0
    for k, u in enumerate(cls, 1):
        r = q[ok & (c == k)]
        if len(r):
            node = H.add("leaf", None, parent=unode[u], how="reassign-cnn")
            lab[r] = u; leaf[r] = node; moved += len(r)
    if log:
        log(f"[cluster] reassign: CNN on {len(cls)} clusters ({'all spikes' if core >= 1 else f'cores of {core:.0%}'}) "
            f"+ noise, {moved:,} of {len(q):,} noise-cluster spikes at p >= {p_min}")
    return moved


def edge_noise_sd(W, rng, cap=5000):
    """Per channel, the RMS of the windows' first and last tenth (fiber_lib.channel_noise)."""
    return np.sqrt(fl.channel_noise(W, np.arange(len(W)), rng, cap))


# ── output ───────────────────────────────────────────────────────────────────────────────────────────
def hierarchy(lab, leaf, noise_id=1):
    """(clc, clp): each spike's child id -- its leaf + 2, or 1 for a spike with no leaf -- and the
    child -> cluster table (entry i = the cluster of child i + 1; child 1 under the noise)."""
    clc = np.where(leaf >= 0, leaf + 2, 1).astype(np.int64)
    art = (lab == 0) & (leaf < 0)                     # the artifacts: one child of cluster 0, the last id
    if art.any():
        clc[art] = int(clc.max()) + 1
    for c in np.unique(lab[fch.is_reserved(lab)]):    # the collided spikes: one child of the reserved cluster
        clc[lab == c] = int(clc.max()) + 1
    clp = np.zeros(int(clc.max()), np.int64)
    clp[0] = noise_id
    for a, r in groups_of(clc).items():
        if a <= 1:
            continue
        us = np.unique(lab[r])
        if len(us) != 1:
            raise AssertionError(f"child {a} lies in clusters {us.tolist()}")
        clp[a - 1] = int(us[0])
    return clc, clp


def tree_rows(H, lab, leaf):
    """One dict per history node with TREE_COLS: n = the final spikes under it (its leaves' spikes)."""
    kids = defaultdict(list)
    for nd in H.nodes:
        kids[nd["parent"]].append(nd["id"])
    rows_of = groups_of(leaf)
    memo = {}

    def count(i):                                    # iterative: a deep history must not hit the recursion limit
        stack = [(i, False)]
        while stack:
            j, done = stack.pop()
            if j in memo:
                continue
            if done:
                memo[j] = len(rows_of.get(j, ())) + sum(memo[c] for c in kids.get(j, []))
            else:
                stack.append((j, True))
                stack.extend((c, False) for c in kids.get(j, []) if c not in memo)
        return memo[i]
    rows = []
    for nd in H.nodes:
        r = {k: nd.get(k) for k in TREE_COLS}
        r["n"] = count(nd["id"])
        if nd["kind"] == "leaf":
            r["atom"] = nd["id"] + 2
            sp = rows_of.get(nd["id"])
            r["label"] = int(lab[sp[0]]) if sp is not None and len(sp) else None
            if nd.get("dumped"):
                r["how"] = (r.get("how") or "") + "+dumped"
        rows.append(r)
    return rows


def write_tree(path, rows):
    with nio.atomic_write(path, "w") as fh:
        fh.write("\t".join(TREE_COLS) + "\n")
        for r in rows:
            fh.write("\t".join("" if r.get(c) is None else str(r.get(c)) for c in TREE_COLS) + "\n")
    return path


def _floats(s):
    """'0.98,0.98,0.97', '0.98 0.98 0.97' or a yaml list's text -> (0.98, 0.98, 0.97)."""
    return tuple(float(x) for x in str(s).translate(str.maketrans(",[]()", "     ")).split())


def _fmt_default(d):
    return ",".join(f"{x:g}" for x in d) if isinstance(d, tuple) else d


def knob_name(dest):
    return "FK_CLUSTER_" + dest.upper()


def build_parser(gcfg=None):
    """The stage's parser; each OPTIONS default is its FK_CLUSTER_* knob when one is set."""
    gcfg = cfgmod.load_global_config() if gcfg is None else gcfg
    ap = argparse.ArgumentParser(
        prog="fiber-cluster",
        description="Sort a group from its waveforms in overlapping energy bands, the top band first: a Gaussian "
                    "mixture over-split per band joined by windowed cosine, clean clusters locked, the lower bands "
                    "attached to the units above, the last band assigned.  Writes a flat .clu plus the merge "
                    "history as .clc/.clp children and a tree table.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method token the output .clu is filed under (default stderiv)")
    ap.add_argument("--out-tag", default="fc_cluster", help="output stage tag (default fc_cluster)")
    ap.add_argument("--fet", default="standard",
                    help="the .fet variant the mixture runs on (default standard; its time column is dropped); "
                         "'' = 3 principal components per channel of the raw .spk")
    ap.add_argument("--res-variant", default="", help="pin the .res variant ('' = the shared .res)")
    for dest, typ, default, hlp in OPTIONS:
        flag = "--" + dest.replace("_", "-")
        knob = knob_name(dest)
        if isinstance(typ, tuple):
            d = cfgmod.knob_value(knob, str, default, gcfg, choices=typ)
            ap.add_argument(flag, choices=typ, default=d, help=f"{hlp} ({knob}; default {d})")
        elif typ == "floats":
            d = _fmt_default(cfgmod.knob_value(knob, str, _fmt_default(default), gcfg))
            ap.add_argument(flag, default=d, help=f"{hlp} ({knob}; default {d})")
        else:
            d = cfgmod.knob_value(knob, typ, default, gcfg)
            ap.add_argument(flag, type=typ, default=d, help=f"{hlp} ({knob}; default {d:g})"
                            if isinstance(d, float) else f"{hlp} ({knob}; default {d})")
    ap.add_argument("--hierarchy", type=int, default=1, help="1 = also write the .clc/.clp (default)")
    cfgmod.check_choice_defaults(ap)
    return ap


def main(argv=None):
    ap = build_parser()
    try:
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-cluster")
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731

    cfg = sy.resolve_session_params(a.base, a.elec, verbose=False)
    base = cfg["base"]; NS, NC = int(cfg["nsamp"]), int(cfg["nchan"]); sr = float(cfg["sr"]); peak = int(cfg["peak"])
    res = nio.read_res_at(base, a.elec, variant=a.res_variant) if a.res_variant else nio.read_res(base, a.elec)
    res = np.asarray(res, np.int64)
    n = len(res)
    try:
        W, rs = nio.open_spk(base, a.elec, NS, NC, prefer=nio.prefer_standard())
    except FileNotFoundError:
        raise SystemExit("fiber-cluster: needs the raw waveforms (.spk.standard.<group>)") from None
    if W.shape[0] != n:
        raise SystemExit(f"fiber-cluster: {os.path.basename(rs.path)} holds {W.shape[0]:,} spikes, the .res {n:,}")
    rng = np.random.default_rng(a.seed)
    art = np.zeros(n, bool)
    if a.zero_run > 0:
        art, _ = fac.artifact_rows(W, zero_run=a.zero_run, zero_eps=a.zero_eps)
        log(f"[cluster] artifacts: {int(art.sum()):,} spikes with a channel at or near zero (<= {a.zero_eps:g} x "
            f"noise) for >= {a.zero_run} samples: out of the sort, into cluster 0")
    coll = np.zeros(n, bool)
    if a.collided:
        coll, _ = fcd.collided_rows(W, res, sr, peak, thr=a.collided_thr, minutes=a.collided_min, exclude=art,
                                    seed=a.seed, log=log)
        log(f"[cluster] collided: {int(coll.sum()):,} spikes ({coll.mean() if n else 0:.1%}) with a second trough beyond their "
            f"look-alikes' (> {a.collided_thr:g} SD): out of the sort, into the reserved cluster {fch.COLLIDED} for "
            "fiber-place-collided")
    apart = art | coll
    Wq = None
    if a.clean or a.hybrid:
        mpath, _ = nio.method_spk_path(base, a.elec, a.clu_method)
        if mpath and os.path.abspath(mpath) != os.path.abspath(rs.path):
            Wq = nio.open_spk_file(mpath, NS, NC)
            if Wq.shape[0] != n:
                raise SystemExit(f"fiber-cluster: {os.path.basename(mpath)} holds {Wq.shape[0]:,} spikes, the .res {n:,}")
    if a.clean:
        log(f"[cluster] clean: components >= {a.clean_min_n} spikes at quality >= {a.clean_q:g} on "
            + (os.path.basename(mpath) if Wq is not None else f"the raw windows (no .spk of method {a.clu_method}: "
               "the value reads lower there and few components will be found messy)")
            + " get one core cut and one residual strip before the joins")
    hyb = None
    if a.hybrid:
        b_std = fpca.read_cluster_basis(base, a.elec, "standard")
        b_ex = fpca.read_cluster_basis(base, a.elec, "stderivex")
        why = ("no .spk of the method beside the raw one" if Wq is None else
               "no .pca of the standard space" if b_std is None else
               "no .pca of the stderivex (or stderiv) space" if b_ex is None else "")
        if why:
            log(f"[cluster] hybrid OFF: {why}; the mixture runs on --fet as before, and nothing is realigned")
        else:
            hyb = Hybrid(b_std, b_ex)
    if hyb is not None:
        try:
            nstd = len(hyb.b_std["evec"]) * hyb.b_std["evec"].shape[1]
            if a.hybrid_space == "standard":             # the standard block alone; nothing to choose
                sel = hyb.sel = np.arange(nstd)
                score = np.ones(len(hyb.names))
            else:
                sel, score = hyb.select(W, Wq, np.flatnonzero(~apart), a.hybrid_n, seed=a.seed)
            F = hyb.all_features(W, Wq)
        except ValueError as e:
            raise SystemExit(f"fiber-cluster: hybrid: {e}") from None
        fname = (f"hybrid: {int((sel < nstd).sum())} standard + {int((sel >= nstd).sum())} "
                 f"{os.path.basename(hyb.b_ex['_path']).split('.pca.')[-1].rsplit('.', 1)[0]} features of {len(score)} "
                 f"({F.shape[1]} features)")
        top = np.argsort(-score)[:4]
        log(("[cluster] hybrid: the standard features alone (--hybrid-space standard)" if a.hybrid_space == "standard"
             else "[cluster] hybrid: highest residual variance: "
             + ", ".join(f"{hyb.names[j]} {score[j]:.1f}" for j in top))
            + {"off": " | no realign",
               "low": f" | realign on {a.realign_topch} channels, +-{a.realign_maxlag} samples: the last band, in the "
                      "raw windows",
               "all": f" | realign on {a.realign_topch} channels, +-{a.realign_maxlag} samples: stderiv windows, the "
                      "last band in the raw windows",
               "postop": f" | realign on {a.realign_topch} channels, +-{a.realign_maxlag} samples after every "
                         f"operation, in the stderiv windows ("
                         + (f"clusters <= {a.realign_max_n:,} spikes)" if a.realign_max_n else "every size)")}[a.realign])
    elif a.fet:
        try:
            fet = nio.read_fet_at(base, a.elec, variant=a.fet)
        except (FileNotFoundError, OSError) as e:
            raise SystemExit(f"fiber-cluster: {e} (--fet '' takes the features from the .spk)") from None
        F = np.asarray(fet.values, np.float64)
        if F.shape[0] != n:
            raise SystemExit(f"fiber-cluster: the .fet.{a.fet} holds {F.shape[0]:,} spikes, the .res {n:,}")
        if looks_like_time_column(F):
            F = F[:, :-1]
        fname = f".fet.{a.fet} ({F.shape[1]} features)"
    else:
        F = pca_features(W, 3, rng=rng)
        fname = f"3 PCs per channel of the .spk ({F.shape[1]} features)"
    xl = _floats(a.x_locked)
    bad = [m for ok, m in (
        (len(xl) > 0, "--x-locked needs at least one value"),
        (0.0 <= a.lock_energy_q <= 1.0, f"--lock-energy-q {a.lock_energy_q:g} is not a quantile (0-1)"),
        (0.0 <= a.dump_coh < 1.0, f"--dump-coh {a.dump_coh:g}: a cosine below 1 (0 = off)"),
        (a.band_grow >= 0 and a.join_grow >= 0, "--band-grow and --join-grow: 0 or more"),
        (a.band_width == 0 or a.band_width > (1 if a.baseline > 0 else 0.5),
         f"--band-width {a.band_width:g}: above 1, the noise alone (above 0.5 with --baseline 0; 0 = off)"),
        (0 <= a.baseline <= 8, f"--baseline {a.baseline}: 0 (none) to 8 samples"),
        (0.0 <= a.levels < 1.0, f"--levels {a.levels:g}: a depth below 1 (0 = off)"),
        (0.0 < a.reassign_core <= 1.0, f"--reassign-core {a.reassign_core:g}: a fraction above 0, at most 1"),
        (0.0 < a.reassign_p <= 1.0, f"--reassign-p {a.reassign_p:g}: a probability above 0"),
        (a.k_per >= 1 and 1 <= a.k_min <= a.k_max, "--k-per >= 1 and 1 <= --k-min <= --k-max"),
        (a.dump_min_n >= 0 and a.lock_n >= 1, "--dump-min-n >= 0 and --lock-n >= 1"),
        (a.zero_run >= 0 and a.zero_eps >= 0 and a.clean_min_n >= 1 and a.clean in (0, 1),
         "--zero-run and --zero-eps >= 0, --clean-min-n >= 1, --clean 0 or 1"),
        (a.collided in (0, 1) and a.collided_thr > 0 and a.collided_min > 0,
         "--collided 0 or 1, --collided-thr and --collided-min above 0"),
        (a.hybrid in (0, 1) and a.hybrid_n >= 2 and a.realign_topch >= 0 and a.realign_maxlag >= 1,
         "--hybrid 0 or 1, --hybrid-n >= 2, --realign-topch >= 0, --realign-maxlag >= 1"),
        (a.realign_max_n == 0 or a.realign_max_n >= 20, "--realign-max-n 0 (no limit) or >= 20")) if not ok]
    if bad:
        raise SystemExit("fiber-cluster: " + "; ".join(bad))
    log(f"[cluster] {os.path.basename(base)} group {a.elec}: {n:,} spikes | {a.bands} bands, overlap {a.overlap:g} | "
        f"{fname} | lock n>={a.lock_n} rv<={a.lock_rv:g} isi<={a.lock_isi:g} energy>=q{a.lock_energy_q:g} "
        f"iso>={a.lock_iso * F.shape[1] / 24.0:g} ({F.shape[1]} features) | cosine open {a.x_open:g}, locked {','.join(f'{x:g}' for x in xl)}")
    kw = {k: getattr(a, k) for k in SORT_KEYS}
    kw["x_locked"] = xl
    try:
        spans = chunk_spans(res, sr, a.chunk_min, a.chunk_overlap_min)
    except ValueError as e:
        raise SystemExit(f"fiber-cluster: {e}") from None
    many = len(spans) > 1
    if many:
        log(f"[cluster] {len(spans)} time chunks of {a.chunk_min:g} min sharing {a.chunk_overlap_min:g} min, each "
            "sorted alone; their clusters stay each chunk's own"
            + (" (fiber-overlap-merge links them from the record)" if a.overlap_record else
               " -- WITHOUT --overlap-record 1 nothing links them later"))
    parts = []
    jobs = (os.cpu_count() or 1) if a.jobs == 0 else max(1, a.jobs)
    jobs = min(jobs, len(spans))
    threads = max(1, (os.cpu_count() or 1) // jobs)
    if many and jobs > 1:
        log(f"[cluster] {jobs} chunks at a time, each in a process of its own ({threads} BLAS thread(s) each)")
    pool = None
    if jobs > 1:                                         # spawn: no forked copy of a parent's threads (JAX, BLAS)
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn"))
    futs = []
    try:
        for k, (lo, hi, _clo, _chi) in enumerate(spans):
            rows = np.flatnonzero((res >= lo) & (res < hi)) if many else np.arange(n)
            if many:
                log(f"[cluster] chunk {k + 1}/{len(spans)}: {(lo - spans[0][0]) / sr / 60:.1f}-{(hi - spans[0][0]) / sr / 60:.1f} "
                    f"min, {len(rows):,} spikes")
            take = (lambda X, r=rows: X[r]) if many else (lambda X: X)        # noqa: E731
            # each chunk its own generator (the whole group: --seed's, as before), so --jobs changes nothing
            crng = rng if not many else np.random.default_rng([a.seed, k])
            if pool is not None:
                hs = None if hyb is None else (hyb.b_std, hyb.b_ex, hyb.sel)
                futs.append((rows, pool.submit(_job_target(), (np.asarray(take(W)), take(F), take(res), sr, peak, a, kw,
                                                               [a.seed, k], take(apart),
                                                               None if Wq is None else np.asarray(Wq[rows]), hs,
                                                               threads))))
                continue
            try:
                out = sort_chunk(take(W) if many else W, take(F), take(res), sr, peak, a, kw, crng, exclude=take(apart),
                                 Wq=None if Wq is None else (Wq[rows] if many else Wq), hybrid=hyb, log=log)
            except ValueError as e:
                raise SystemExit(f"fiber-cluster: {e}") from None
            parts.append((rows, out))
        for rows, f in futs:
            try:
                parts.append((rows, f.result()))
            except ValueError as e:
                raise SystemExit(f"fiber-cluster: {e}") from None
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    lab, leaf, locked, H, units, ovr, edges = assemble(n, res, spans, parts)
    lab[coll] = fch.COLLIDED
    out = dict(units=units, overlap=ovr, bands=edges if many else edges[0])
    path = nio.write_clu(base, a.elec, lab, variant=a.clu_method, tag=a.out_tag)
    hpaths = [nio.session_path(base, k, a.elec, variant=a.clu_method, tag=a.out_tag) for k in ("clc", "clp")]
    if a.hierarchy:
        clc, clp = hierarchy(lab, leaf)
        nio.write_clu_file(hpaths[0], clc)
        nio.write_clu_file(hpaths[1], clp)
    else:                                    # an earlier run's pair would no longer match this .clu
        for hp in hpaths:
            if os.path.exists(hp):
                os.remove(hp)
                log(f"[cluster] removed {os.path.basename(hp)}: the earlier run's hierarchy, not this .clu's")
    tp = write_tree(nio.session_path(base, "cluster_tree", a.elec, variant=a.clu_method, tag=a.out_tag) + ".tsv",
                    tree_rows(H, lab, leaf))
    op = overlap_path(base, a.elec, a.clu_method, a.out_tag)
    if a.overlap_record:
        ov = out["overlap"]
        write_overlap(op, ov, n, out["bands"], a.out_tag, chunks=spans if many else None)
        ob = [o for o in ov if o.get("kind") != "chunk"]
        oc = [o for o in ov if o.get("kind") == "chunk"]
        log(f"[cluster] band overlaps: {len(ob):,} clusters of a band below held spikes the band above labeled "
            f"({sum(int(o['above'].sum()) for o in ob):,} such spikes)"
            + (f"; chunk overlaps: {len(oc):,} clusters of a chunk with spikes in an overlap with a neighbour "
               f"({sum(len(o['rows']) for o in oc):,} spikes)" if many else "")
            + f" -> {os.path.basename(op)} (for fiber-overlap-merge)")
    elif os.path.exists(op):                 # an earlier run's evidence is not this sort's
        os.remove(op)
        log(f"[cluster] removed {os.path.basename(op)}: the earlier run's band overlaps, not this .clu's")
    nlock = sum(1 for u in out["units"].values() if u["locked"])
    ncl = len(np.unique(lab[(lab > 1) & ~fch.is_reserved(lab)]))
    log(f"[cluster] wrote {os.path.basename(path)}: {ncl} clusters ({nlock} locked, {int(locked.sum()):,} locked "
        f"spikes), {int((lab == 1).sum()):,} spikes in the noise cluster"
        + (" + .clc/.clp" if a.hierarchy else "") + f"; history {os.path.basename(tp)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
