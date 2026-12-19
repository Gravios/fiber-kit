#!/usr/bin/env python3
# ════════════════════════════════════════════════════════════════════════════
#  fiber_psame.py -- fiber-psame-merge: merge clusters by a calibrated
#  probability that two clusters are ONE CELL, from history-conditioned cell models.
#
#  Each cluster gets a cell model of its spikes in a global PCA space of its .spk:
#      y_i ~ N( a_i T + (a_i - <a>) S , diag var )
#  where a_i, the spike's amplitude on the template T, is PREDICTED from the cluster's
#  own spikes BEFORE t_i (an EWMA adaptation state at the best tau, and a burst term
#  exp(-dt_prev / 8 ms)), and S is the cluster's shape change per unit of amplitude.
#  For a candidate pair the evidence is a BIC comparison of one such model of the union
#  against two:
#      dbic = [2 (LL_union - LL_A - LL_B) + k ln n] / n            (higher = one cell)
#  so fragments of one adapting/bursting cell -- whose spikes ONE adaptation and burst
#  law predicts -- score as one cell, and a co-shaped cell without that law does not.
#  P(same) = logistic(bias + w_rc * roll-cos + w_dbic * dbic).
#
#  LIMIT: a cell cut by a hard AMPLITUDE threshold.  Each piece is then narrower than the
#  cell along the noisy amplitude axis (selection), so the union always fits worse and
#  dbic < 0 (test/test_psame.py documents the synthetic numbers).  Sorted fragments are
#  rarely pure amplitude cuts -- on g6 dbic separated real same-cell pairs at AUC
#  0.79-0.98 -- but a sort that bands by energy (fiber-session eband) produces exactly
#  that case; leave those merges to the stages built for it.
#
#  Merging is SEQUENTIAL WITH REFIT: the most probable candidate pair merges, the
#  merged cluster's model is refitted and re-scored against its neighbors, repeat
#  while P >= theta.  A member-level CANNOT-LINK stops snowballing: two groups may only
#  merge if no pair of their ORIGINAL clusters was scored below --cannot-link at the
#  start (without it one growing, ever broader cluster absorbs its neighbors: on g6 a
#  single group swallowed five cells).
#
#  Calibration (the shipped coefficients): g6 sirotaA-jg-000005-20120316, the
#  exp_chunk + fs_clean sorts (2,026 GT-labelled candidate pairs, roll-cos >= 0.75,
#  8 nearest), stderiv_C5 .spk.  Held-out sorts: AUC 0.958 vs 0.878 for roll-cos alone;
#  P >= 0.97 -> 100 % same cell, 0.90-0.97 -> 97 %.  End to end on the linked sort
#  (fix_linked -> GT, ARI / purity / completeness):
#      fiber-xcorr-merge (exp plan)             0.577 / 0.758 / 0.598
#      fiber-psame-merge theta 0.5, cl 0.3      0.60-0.67 / 0.72 / 0.70-0.77 (two runs)
#      merging by the GT itself (ceiling)       0.692 / 0.759 / 0.764
#  i.e. it recovers most of the merge ceiling, at a purity cost (merges between
#  clusters that were already mixed).  The coefficients are SESSION-CALIBRATED: on a
#  different probe / filter / .spk variant re-fit them (--w-rc/--w-dbic/--bias).
#
#  --geo 1 adds the shared-geometry test of fiber_srcgeom (one 6-source chain at one
#  place for both raw templates) as a third term; it needs the STANDARD .spk and the
#  probe geometry.  On g6 it raises pair AUC (0.958 -> 0.962; held-out sort 0.871 ->
#  0.895) and purity at strict theta, but not the end-to-end ARI.  Off by default.
#
#  CHUNKS.  The cell model has no drift term: one template per cluster over its lifetime, so
#  drift across a long cluster is absorbed into its variance.  Two chunk-local modes:
#    --per-chunk 1    merge only clusters of the SAME chunk (the partition fiber-anchor-link uses:
#                     recovered from the clusters' time spans, else FK_SESSION_CHUNK_MIN by median
#                     time).  For a plan step BEFORE the linker: inside a chunk there is no drift,
#                     and the linker then sees ~100 clusters per chunk instead of ~330 fragments.
#    --chunk-aware 1  score each pair CHUNK-LOCALLY: the union is tested inside every chunk both
#                     clusters occupy (>= --min-chunk-n spikes each; rc and dbic averaged with weights
#                     min(n_a, n_b)), else across their two nearest chunks (<= --max-gap apart; farther
#                     pairs are not merged).  Chunks = FK_SESSION_CHUNK_MIN of spike time.
#  Measured on g6 0316 (four 18-min chunks, real anchor-link -> xcorr-merge -> psame, the shipped
#  weights, three seeds; ARI / purity / completeness):
#      link -> xcm -> psame                       0.617-0.635 / 0.779-0.793 / 0.785-0.793
#      link -> xcm -> psame --chunk-aware 1       0.627-0.677 / 0.800-0.808 / 0.744-0.774
#      psame --per-chunk 1 -> link -> xcm -> psame  0.677-0.685 / 0.762-0.770 / 0.828-0.854
#  per-chunk first then chunk-aware last: 0.664 / 0.780 / 0.786 (the two do not add up).
#
#  A pure .clu relabel (.res/.spk untouched); the .clc/.clp hierarchy is carried.
#  Writes <base>.psame.<group>.<out-stage>.tsv: every accepted merge with P and terms, including
#  the scale residual, the pair's noise floor, the excess and what the score term charged.
#  Knobs FK_PSAME_* (CLI > env > $FK_CONFIG > default).
# ════════════════════════════════════════════════════════════════════════════
import argparse
import os
import numpy as np

try:
    from . import neuro_io as nio, session_yaml as sy, config as cfgmod, fiber_lib as fl
except ImportError:
    import neuro_io as nio, session_yaml as sy, config as cfgmod, fiber_lib as fl

_LP = "▸ fiber-psame-merge"
TAUS = np.array([0.03, 0.1, 0.3, 0.6, 1.2])          # s; adaptation time constants searched
BURST_TAU = 0.008                                      # s; burst term exp(-dt_prev / BURST_TAU)
N_PC = 24

_KNOBS = {
    "FK_PSAME_THETA": ("theta", float, 0.5),
    "FK_PSAME_CANNOT_LINK": ("cannot_link", float, 0.3),
    "FK_PSAME_KNN": ("knn", int, 8),
    "FK_PSAME_COS_FLOOR": ("cos_floor", float, 0.75),
    "FK_PSAME_MIN_N": ("min_n", int, 50),
    "FK_PSAME_SAMPLE_KEYED": ("sample_keyed", int, 1),   # 1: per-cluster samples (model cap, mean, geometry fit) keyed by the cluster's own spikes; 0: the run's shared stream
    "FK_PSAME_SHIFT": ("shift", int, 4),
    "FK_PSAME_W_RC": ("w_rc", float, 22.2143),
    "FK_PSAME_W_DBIC": ("w_dbic", float, 0.6144),
    "FK_PSAME_BIAS": ("bias", float, -17.773),
    "FK_PSAME_GEO": ("geo", int, 0),
    "FK_PSAME_GEO_W_RC": ("geo_w_rc", float, 21.5792),
    "FK_PSAME_GEO_W_DBIC": ("geo_w_dbic", float, 0.5606),
    "FK_PSAME_GEO_W_Z": ("geo_w_z", float, -0.4395),
    "FK_PSAME_GEO_BIAS": ("geo_bias", float, -17.0015),
    "FK_PSAME_PER_CHUNK": ("per_chunk", int, 0),
    "FK_PSAME_CHUNK_AWARE": ("chunk_aware", int, 0),
    "FK_PSAME_MIN_CHUNK_N": ("min_chunk_n", int, 30),
    "FK_PSAME_MAX_GAP": ("max_gap", int, 1),
    "FK_PSAME_ALIGN_PAIRS": ("align_pairs", int, 1),   # 1: dbic on B's windows rolled by the pair's roll-cos shift (shape evidence, realign-invariant); 0: raw windows (pre-0.67.11)
    "FK_PSAME_SCALE_VETO": ("scale_veto", int, 0),     # 1: refuse an accepted merge whose dimmer template is NOT a scaled copy of the brighter one (scale_residual)
    "FK_PSAME_SCALE_THR": ("scale_thr", float, 0.20),  # relative residual above which the veto fires
    "FK_PSAME_SCALE_MIN_N": ("scale_min_n", int, 100), # both clusters need this many spikes before the veto is trusted
    "FK_PSAME_W_SRESID": ("w_sresid", float, 0.0),     # logit weight on the scale-residual EXCESS over the pair's noise floor (subtracted; 0 = off)
    "FK_PSAME_SRESID_REF": ("sresid_ref", str, "split"),  # split = per-pair split-half noise floor; fixed = use scale_thr as the floor
    "FK_PSAME_SRESID_REF_K": ("sresid_ref_k", float, 1.0),   # multiplier on that floor (the closed form runs 2-17% optimistic)
    "FK_PSAME_SRESID_REF_MAX": ("sresid_ref_max", float, 0.0),  # > 0: refuse a merge whose noise floor exceeds this -- the shape test has no power at that spike count
    "FK_PSAME_SRESID_MIN_HALF": ("sresid_min_half", int, 8),    # spikes per half before a split-half floor is trusted
}


# ── history-conditioned cell model ──────────────────────────────────────────
def ewma_state(t, tau, tq=None, horizon=10.0):
    """EWMA adaptation state sum_{t_j < q} exp(-(q - t_j)/tau) of the sorted train t at query times tq
    (default: t itself, i.e. from each spike's PREDECESSORS).  Terms older than horizon*tau are dropped
    (< 5e-5 each); vectorized over queries, one pass per predecessor rank."""
    t = np.asarray(t, float); tq = t if tq is None else np.asarray(tq, float)
    j = np.searchsorted(t, tq, side="left") - 1                     # last spike strictly before
    lo = np.searchsorted(t, tq - horizon * tau, side="left")
    out = np.zeros(len(tq))
    K = int((j - lo + 1).max()) if len(tq) else 0
    for k in range(max(K, 0)):
        jj = j - k
        ok = jj >= lo
        if not ok.any():
            break
        out[ok] += np.exp(-(tq[ok] - t[jj[ok]]) / tau)
    return out


def prev_interval(t, tq=None):
    t = np.asarray(t, float); tq = t if tq is None else np.asarray(tq, float)
    j = np.searchsorted(t, tq, side="left") - 1
    return np.where(j >= 0, tq - t[np.clip(j, 0, None)], np.inf)


class CellModel:
    """y ~ N(a_hat T + (a_hat - <a>) S, diag var), a_hat from the cell's own preceding spikes."""

    def __init__(self, Y, t):
        o = np.argsort(t, kind="stable")
        self.t = np.asarray(t, float)[o]; Y = np.asarray(Y, float)[o]
        self.T = Y.mean(0); nT = float(self.T @ self.T) or 1e-12
        a = Y @ self.T / nT; self.abar = float(a.mean())
        burst = np.exp(-prev_interval(self.t) / BURST_TAU)
        best = None
        for tau in TAUS:
            M = np.c_[np.ones(len(a)), ewma_state(self.t, tau), burst]
            b = np.linalg.lstsq(M, a, rcond=None)[0]
            sse = float(((a - M @ b) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, tau, b)
        _, self.tau, self.b = best
        R = Y - a[:, None] * self.T[None]; da = a - self.abar
        self.S = (da[:, None] * R).sum(0) / max(float(da @ da), 1e-12)
        self.var = (Y - self._mu(self.t)).var(0) + 1e-6
        self.Y = Y

    def _mu(self, tq):
        ah = (self.b[0] + self.b[1] * ewma_state(self.t, self.tau, tq)
              + self.b[2] * np.exp(-prev_interval(self.t, tq) / BURST_TAU))
        return ah[:, None] * self.T[None] + (ah - self.abar)[:, None] * self.S[None]

    def loglik(self):
        """Total log-likelihood of the model's own spikes."""
        return float(-0.5 * (((self.Y - self._mu(self.t)) ** 2) / self.var + np.log(2 * np.pi * self.var)).sum())


def dbic(mA, mB):
    """[2 (LL_union - LL_A - LL_B) + k ln n] / n: per-spike BIC evidence that A and B are one cell."""
    U = CellModel(np.concatenate([mA.Y, mB.Y]), np.concatenate([mA.t, mB.t]))
    n = len(U.t); k = 3 * U.Y.shape[1] + 4
    return float((2 * (U.loglik() - mA.loglik() - mB.loglik()) + k * np.log(n)) / n)


def rollcos_shift(a, b, shift=4):
    """(max cosine, the shift of b that gives it) over circular shifts of two mean waveforms (channel
    means removed).  The shift is what the pair's windows have to be rolled by to compare like with like."""
    a = a - a.mean(0); na = np.sqrt((a * a).sum()); best = (-1.0, 0)
    for s in range(-shift, shift + 1):
        bb = np.roll(b, s, 0); bb = bb - bb.mean(0)
        c = float((a * bb).sum() / max(na * np.sqrt((bb * bb).sum()), 1e-12))
        if c > best[0]:
            best = (c, s)
    return best


def rollcos(a, b, shift=4):
    """Max over circular shifts of the cosine of two mean waveforms (channel means removed)."""
    return rollcos_shift(a, b, shift)[0]


def pca_basis(spk, n=N_PC, nfit=60000, rng=None):
    rng = rng or np.random.default_rng(0)
    N = spk.shape[0]
    s = np.sort(rng.choice(N, min(nfit, N), replace=False))
    X = np.asarray(spk[s], np.float32).reshape(len(s), -1)
    mu = X.mean(0)
    V = np.linalg.svd(X - mu, full_matrices=False)[2][:n].T
    return mu, V.astype(np.float32)


def project(spk, idx, mu, V, roll=0):
    # NOT centered on the global mean: the cell model a T + (a - <a>) S has no offset term, so a cell
    # x = a c must stay proportional to its template (centering adds -mu to every spike, which the
    # model would then scale with the amplitude).  roll: samples to roll every window by first (the
    # pair alignment of dbic; see psame_merge align_pairs).
    W = np.asarray(spk[np.sort(idx)], np.float32)
    if roll:
        W = np.roll(W, int(roll), axis=1)
    return W.reshape(len(idx), -1) @ V


# ── the merge ───────────────────────────────────────────────────────────────
def scale_residual(Ta, Tb, shift=4):
    """Is B's template a dimmer copy of A's?  Roll A onto B over +-shift, fit ONE amplitude scalar, and
    return the residual energy relative to B's: (resid, lag, scale).

    Distance attenuates a waveform without changing its shape, so one cell's energy bands differ by a
    scalar; two different cells at matched amplitude do not.  MEASURED on g6 (2026-11-15,
    analysis/scale-residual-veto-g6-0316/): on 0316 truth units, a unit's own energy quartiles score
    0.002/0.011/0.054 (10/50/90 %) against 0.076/0.197/0.329 for different cells at roll-cos >= 0.80,
    AUC 0.968 -- the 0312 band result (analysis/adaptation-energy-band-residuals-g6-0312/) reproduced on
    the tuning session.  On the pipeline's OWN pre-psame clusters at purity >= 0.85 and n >= 100, AUC
    0.943: theta 0.20 keeps 93 % of correct merges while refusing 71 % of over-merges, and theta 0.15
    keeps 90 % while refusing 90 %.

    Two things the measurement settled.  A channel mask HURTS (AUC 0.928 at 0.25 x peak, 0.914 at 0.50,
    against 0.943 for the full template), so none is applied.  And projecting out the cell's
    amplitude-shape direction S -- the adaptation term of CellModel, the obvious candidate for telling an
    adapted tail from a more distant cell -- hurts too (0.928 -> 0.913 at the same mask): adaptation here
    is a <= 10 % amplitude effect (amp(ISI<10ms)/amp(ISI>100ms) 0.90-1.01 over six GT cells) and its
    direction is nearly shared between the look-alike pairs (|cos| 0.95 for units 5 and 8), so it carries
    no separating power.  Scale-invariance is the whole statistic.

    The guard matters more than the threshold: across ALL fragments at n >= 30 and any purity the AUC
    falls to 0.764, because a small or contaminated fragment's mean is not a single cell's template.
    Hence scale_min_n in psame_merge."""
    a = np.asarray(Ta, float); b = np.asarray(Tb, float)
    nb = float((b * b).sum()) or 1e-12
    ar_i = np.arange(a.shape[0])
    best = (float("inf"), 0, 0.0)
    for L in range(-int(shift), int(shift) + 1):
        ar = a[(ar_i + L) % a.shape[0]]
        den = float((ar * ar).sum())
        if den <= 0:
            continue
        sc = float((b * ar).sum()) / den
        r = float(((b - sc * ar) ** 2).sum()) / nb
        if r < best[0]:
            best = (r, L, sc)
    return best


def _amp(Tm):
    Tm = np.asarray(Tm, float)
    return float((Tm.max(0) - Tm.min(0)).max())


def split_half_residual(W, shift=4, min_half=8):
    """The scale residual a SINGLE cluster scores against ITSELF: its windows split into two
    interleaved halves, each averaged, one fitted to the other as a scaled copy.

    This is the residual TEMPLATE NOISE alone produces at that spike count and SNR -- the floor a
    cross-cluster residual has to clear before it says anything about two cells.  A fixed threshold
    cannot do this job: at 100 averaged spikes the floor measures ~0.24 on a synthetic template,
    above `scale_thr` 0.20 itself, which is why the veto needed `scale_min_n` to switch off there.

    The halves are interleaved (0::2 / 1::2) over time-sorted indices, not contiguous, so a
    cluster's own drift lands in BOTH halves instead of inflating the reference.  NaN when either
    half would hold fewer than `min_half` spikes."""
    W = np.asarray(W, float)
    if W.shape[0] < 2 * int(min_half):
        return float("nan")
    return float(scale_residual(W[0::2].mean(0), W[1::2].mean(0), shift)[0])


def residual_reference(sr0_lo, m_lo, m_hi, sc, k=1.0):
    """The cross-pair scale residual expected from template NOISE alone, from the DIMMER cluster's
    split-half residual.

    Template noise falls as 1/m, so with sigma^2 the per-spike waveform variance and D the window
    size the dimmer mean carries D*sigma^2/m_lo and the brighter sc^2*D*sigma^2/m_hi -- both
    relative to the dimmer's energy, which is what scale_residual normalizes by.  A split-half of
    the dimmer measures 4*D*sigma^2/(m_lo*||T||^2), i.e. sr0_lo, so

        reference = k * sr0_lo/4 * (1 + sc^2 * m_lo/m_hi)

    Measured against SAME-CELL pairs on a synthetic 32x4 template, 40 draws per point: the form runs
    2-5 % optimistic for m_lo >= 200 and 17 % at m_lo 60-100, where the mean is itself a quarter
    noise and the first-order expansion gives out.  `k` is the knob for that; 1.0 is uncorrected.
    `m_*` are the spikes ACTUALLY AVERAGED into each template (psame caps that at 1000), not the
    cluster sizes.  NaN in, NaN out."""
    if sr0_lo != sr0_lo or m_lo <= 0 or m_hi <= 0:          # NaN in, NaN out
        return float("nan")
    return float(k) * float(sr0_lo) / 4.0 * (1.0 + float(sc) ** 2 * float(m_lo) / float(m_hi))


MERGE_TABLE_COLUMNS = ("into", "merged", "p", "rc", "dbic", "geo_z", "how",
                       "sresid", "sresid_ref", "sresid_exc", "sresid_pen")


def merge_table_rows(merges):
    """The `<base>.psame.<g>.<tag>.tsv` lines for `merges`: the header, then one row each.

    sresid and its floor are in the table because they are what a curator checks after a run with
    FK_PSAME_W_SRESID on -- the floor of each accepted merge is how a session's
    FK_PSAME_SRESID_REF_MAX gets chosen, and the excess is what the score term charged.  A term the
    run did not compute (NaN, e.g. the floor with sresid_ref off) writes as an empty cell rather
    than the string 'nan', so the column reads as missing in a spreadsheet."""
    fmt = {"into": "d", "merged": "d", "p": ".4f", "rc": ".4f", "dbic": ".4f", "geo_z": ".3f"}
    out = ["\t".join(MERGE_TABLE_COLUMNS)]
    for m in merges:
        cells = []
        for c in MERGE_TABLE_COLUMNS:
            if c == "how":
                cells.append(str(m.get(c, "lifetime"))); continue
            v = m.get(c, float("nan"))
            cells.append("" if v != v else format(v, fmt.get(c, ".4f")))
        out.append("\t".join(cells))
    return out


def psame_merge(spk, times, clu, *, theta=0.5, cannot_link=0.3, knn=8, cos_floor=0.75, min_n=50, shift=4,
                w_rc=22.2143, w_dbic=0.6144, bias=-17.773, geo_term=None, w_geo=0.0, cap=None, rng=None,
                group_of=None, chunk_of=None, min_chunk_n=30, max_gap=1, log=print, keyed=True,
                align_pairs=True, scale_veto=False, scale_thr=0.20, scale_min_n=100,
                w_sresid=0.0, sresid_ref="split", sresid_ref_k=1.0, sresid_ref_max=0.0,
                sresid_min_half=8):
    """Sequential P(same) merge.  spk: (N, nsamp, nchan) memmap of the scoring variant; times (s) per spike;
    clu per spike.  geo_term: optional callable (members_a, members_b) -> shared-geometry z of the two groups'
    raw templates.
    group_of: {cluster: group} -- only clusters of the same group may merge (--per-chunk).
    chunk_of: chunk index per spike -- score pairs chunk-locally (--chunk-aware; see the header).
    align_pairs: dbic is scored with B's windows rolled by the shift that maximizes the pair's roll-cos,
    so the evidence is about SHAPE, as rc already is.  Without it, two fragments of one unit that sit at an
    offset to each other -- which is what an in-place per-cluster realign (each cluster to its own median)
    leaves behind -- read as two cells to the union model: on g6 0316 (2026-11-13) the same xcm output
    scored 0.397 after the plan's realign-3 and 0.440 on the un-realigned windows (hybrid sort), with
    units 9/10/14/15 and the big interneuron flipping between merged and not, and plain sorts flipped
    other units.
    scale_veto: refuse a merge the score already accepted when the dimmer cluster's template is not a
    SCALED copy of the brighter one (scale_residual > scale_thr), and only when both clusters hold at
    least scale_min_n spikes -- below that a fragment's mean is not a cell's template and the statistic
    loses most of its power (AUC 0.943 -> 0.764).  Off by default: it changes merge decisions.

    w_sresid: the scale residual as a SCORE TERM instead of a veto -- the logit loses
    `w_sresid * max(0, sresid - reference)`, so a template that is not a scaled copy of its partner
    lowers P(same) continuously.  The veto cannot do this: refusing the top pair leaves the loop to
    take the next-best one, so it REROUTES a merge rather than preventing it, and it has a cliff at
    scale_min_n.  0.0 = off (the logit is unchanged, bit for bit).

    sresid_ref: what the residual is excess OVER.  "split" (default) measures each pair's own noise
    floor from the dimmer cluster's split-half residual (split_half_residual / residual_reference),
    so the bar tightens as a cluster gets more spikes instead of sitting at a constant that is below
    the noise floor for anything under ~100 spikes.  "fixed" uses scale_thr, the pre-0.67.28 form.

    sresid_ref_max: > 0 refuses a merge whose noise floor alone exceeds it -- at that spike count the
    shape test cannot tell the two templates apart, and over-merging is the irreversible direction.
    Unlike the shape veto this does NOT reroute: the floor is a property of the dimmer cluster, so a
    cluster refused against one partner is refused against all of them.

    Returns (new clu, list of accepted merges as dicts)."""
    rng = rng or np.random.default_rng(0)
    clu = np.asarray(clu).astype(np.int64).copy()
    mu, V = pca_basis(spk, rng=rng)
    ids = [int(u) for u, c in zip(*np.unique(clu[clu > 1], return_counts=True)) if c >= min_n]
    if len(ids) < 2:
        return clu, []
    model, mean, muse = {}, {}, {}
    sr0, nmean = {}, {}                               # split-half noise floor and the spikes averaged into mean[u]
    cmod, cmean, cn, cuse = {}, {}, {}, {}            # chunk-aware: per cluster, per chunk

    def refresh(u):
        idx = np.flatnonzero(clu == u)
        sub = fl.subsample(idx, 1000, rng, keyed=keyed, salt=1)
        W = np.asarray(spk[sub], float)
        mean[u] = W.mean(0); nmean[u] = int(W.shape[0])
        sr0[u] = (split_half_residual(W, shift, sresid_min_half)
                  if (w_sresid or sresid_ref_max > 0) and sresid_ref == "split" else float("nan"))
        if chunk_of is None:
            use = fl.subsample(idx, cap, rng, keyed=keyed)
            model[u] = CellModel(project(spk, use, mu, V), times[use]); muse[u] = use
            return
        cmod[u], cmean[u], cn[u], cuse[u] = {}, {}, {}, {}
        for k in np.unique(chunk_of[idx]):
            ik = idx[chunk_of[idx] == k]
            if k < 0 or ik.size < min_chunk_n:
                continue
            use = fl.subsample(ik, cap, rng, keyed=keyed)
            cmod[u][int(k)] = CellModel(project(spk, use, mu, V), times[use]); cuse[u][int(k)] = use
            cmean[u][int(k)] = np.asarray(spk[use[:1000]], float).mean(0); cn[u][int(k)] = int(ik.size)

    def dbic_pair(mA, mB, use_b, s):
        """dbic with B's windows rolled by s (the pair's best roll-cos shift) when align_pairs."""
        if not align_pairs or s == 0:
            return dbic(mA, mB)
        return dbic(mA, CellModel(project(spk, use_b, mu, V, roll=s), times[use_b]))

    for u in ids:
        refresh(u)

    def neighbours(u):
        pool = (v for v in ids if v != u and (group_of is None or group_of.get(v) == group_of.get(u)))
        sc = sorted(((rollcos(mean[u], mean[v], shift), v) for v in pool), reverse=True)[:knn]
        return [v for r, v in sc if r >= cos_floor]

    def score(a, b):
        how = "lifetime"
        if chunk_of is None:
            rc, s_ = rollcos_shift(mean[a], mean[b], shift)
            d = dbic_pair(model[a], model[b], muse[b], s_)
        else:
            sh = sorted(set(cmod[a]) & set(cmod[b]))
            if sh:
                w = np.array([min(cn[a][k], cn[b][k]) for k in sh], float)
                rs = [rollcos_shift(cmean[a][k], cmean[b][k], shift) for k in sh]
                rc = float(np.average([r for r, _ in rs], weights=w))
                d = float(np.average([dbic_pair(cmod[a][k], cmod[b][k], cuse[b][k], s_) for k, (_, s_) in zip(sh, rs)],
                                     weights=w)); how = "shared"
            else:
                near = [(abs(ka - kb), ka, kb) for ka in cmod[a] for kb in cmod[b]]
                if not near or min(near)[0] > max_gap:
                    return 0.0, dict(rc=float("nan"), dbic=float("nan"), geo_z=0.0, how="far")
                _, ka, kb = min(near)
                rc, s_ = rollcos_shift(cmean[a][ka], cmean[b][kb], shift)
                d = dbic_pair(cmod[a][ka], cmod[b][kb], cuse[b][kb], s_); how = "adjacent"
        z = geo_term(members[a], members[b]) if geo_term is not None else 0.0
        hi, lo = (a, b) if _amp(mean[a]) >= _amp(mean[b]) else (b, a)
        sr, _lag, sc = scale_residual(mean[hi], mean[lo], shift)
        ref = (residual_reference(sr0.get(lo, float("nan")), nmean.get(lo, 0), nmean.get(hi, 0),
                                  sc, sresid_ref_k)
               if sresid_ref == "split" else float(sresid_ref_k) * float(scale_thr))
        exc = sr - ref if ref == ref else float("nan")
        # only an EXCESS costs: a residual at or below the pair's own noise floor says nothing, and
        # must not be read as evidence FOR one cell either.
        pen = float(w_sresid) * max(exc, 0.0) if (w_sresid and exc == exc) else 0.0
        p = 1.0 / (1.0 + np.exp(-(bias + w_rc * rc + w_dbic * d + w_geo * z - pen)))
        return float(p), dict(rc=rc, dbic=d, geo_z=z, how=how, sresid=sr,
                              sresid_ref=ref, sresid_exc=exc, sresid_pen=pen)

    members = {u: {u} for u in ids}
    cand = {}
    for u in ids:
        for v in neighbours(u):
            k = (min(u, v), max(u, v))
            if k not in cand:
                cand[k] = score(*k)
    p0 = {k: v[0] for k, v in cand.items()}

    def allowed(a, b):
        return all(p0.get((min(x, y), max(x, y)), 1.0) >= cannot_link for x in members[a] for y in members[b])

    merges = []
    nveto = nfloor = 0
    log(f"{_LP} · {len(ids)} clusters >= {min_n} spikes, {len(cand)} candidate pairs "
        f"(roll-cos >= {cos_floor}, {knn} nearest)"
        + (f"; scale veto at residual > {scale_thr} for pairs >= {scale_min_n} spikes" if scale_veto else "")
        + (f"; residual score term w {w_sresid:g} over the {sresid_ref} floor x{sresid_ref_k:g}" if w_sresid else "")
        + (f"; refusing merges whose noise floor > {sresid_ref_max:g}" if sresid_ref_max > 0 else ""))
    while cand:
        (a, b), (p, terms) = max(cand.items(), key=lambda kv: kv[1][0])
        if p < theta:
            break
        if not allowed(a, b):
            del cand[(a, b)]; continue
        if sresid_ref_max > 0:
            ref = terms.get("sresid_ref", float("nan"))
            if ref == ref and ref > sresid_ref_max:
                nfloor += 1
                log(f"{_LP} ·   no power {a}+{b}: p {p:.3f} but the pair's residual noise floor is "
                    f"{ref:.3f} > {sresid_ref_max:g} -- too few spikes to tell the templates apart")
                del cand[(a, b)]; continue
        if scale_veto:
            na, nb_ = int(np.count_nonzero(clu == a)), int(np.count_nonzero(clu == b))
            sr = terms.get("sresid", float("nan"))
            if min(na, nb_) >= scale_min_n and sr == sr and sr > scale_thr:
                nveto += 1
                log(f"{_LP} ·   scale veto {a}+{b}: p {p:.3f} but residual {sr:.3f} > {scale_thr} "
                    f"(n {na}/{nb_}) -- the dimmer template is not a scaled copy")
                del cand[(a, b)]; continue
        clu[clu == b] = a; ids.remove(b); members[a] |= members.pop(b)
        merges.append(dict(into=a, merged=b, p=p, **terms))
        for d_ in (mean, model, muse, cmod, cmean, cn, cuse):
            d_.pop(b, None)
        refresh(a)
        cand = {k: v for k, v in cand.items() if a not in k and b not in k}
        for v in neighbours(a):
            k = (min(a, v), max(a, v)); cand[k] = score(*k)
    if scale_veto:
        log(f"{_LP} · scale veto refused {nveto} merge(s) the score had accepted")
    if sresid_ref_max > 0:
        log(f"{_LP} · no-power floor refused {nfloor} merge(s) the score had accepted")
    return clu, merges


def _knob_default(name, typ, fb, gcfg):
    return cfgmod.knob_value(name, typ, fb, gcfg)


def main():
    gcfg = cfgmod.load_global_config()
    ap = argparse.ArgumentParser(prog="fiber-psame-merge",
                                 description="Merge clusters by a calibrated P(same cell) from history-conditioned "
                                             "cell models (sequential, with refit and a member cannot-link).")
    ap.add_argument("session"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv")
    ap.add_argument("--clu-stage", default="xcorr_merged", help="input .clu stage tag")
    ap.add_argument("--in-clu", default=None, help="explicit input .clu path (overrides --clu-method/--clu-stage)")
    ap.add_argument("--spk-method", "--spk-variant", dest="spk_variant", default=None,
                    help="waveform variant the cell models are fitted on (default: the WAVEFORM token of "
                         "--clu-method, e.g. stderiv_C5_D34 -> stderiv_C5; the shipped coefficients were "
                         "calibrated on stderiv_C5)")
    ap.add_argument("--out-stage", "--out-tag", dest="out_tag", default="psame_merged")
    ap.add_argument("--cap", type=int, default=None, help="spikes per cluster model (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk-min", type=float, default=cfgmod.knob_value("FK_SESSION_CHUNK_MIN", float, 12.0, gcfg),
                    help="chunk length (min) for --per-chunk's fallback partition and --chunk-aware's chunks "
                         "(default FK_SESSION_CHUNK_MIN)")
    for name, (dest, typ, fb) in _KNOBS.items():
        ap.add_argument("--" + dest.replace("_", "-"), dest=dest, type=typ, default=_knob_default(name, typ, fb, gcfg),
                        help=f"{name} (default {_knob_default(name, typ, fb, gcfg)})")
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-psame-merge")
    a = ap.parse_args()
    cfg = sy.resolve_session_params(a.session, a.elec)
    base = cfg["base"]; sr = cfg["sr"]; ns = cfg["nsamp"]; nc = cfg["nchan"]
    res = nio.read_res(base, a.elec)
    if a.in_clu:
        _, clu = nio.read_clu_file(a.in_clu, n_spikes=res.size)
    else:
        _, clu = nio.read_clu_at(base, a.elec, variant=a.clu_method, tag=a.clu_stage, n_spikes=res.size)
    # the .spk of a _D feature-space token is its WAVEFORM token (stderiv_C5_D34 -> .spk.stderiv_C5): there is
    # no _D waveform set, so the clu method itself names a file that does not exist
    var = a.spk_variant or nio.waveform_token(a.clu_method)
    spk = nio.open_spk_file(nio.session_path(base, "spk", a.elec, variant=var), ns, nc)
    if not (res.size == clu.size == spk.shape[0]):
        raise SystemExit(f"fiber-psame-merge: res/clu/spk length mismatch ({res.size}/{clu.size}/{spk.shape[0]})")
    rng = np.random.default_rng(a.seed)
    w_rc, w_dbic, bias, w_geo = a.w_rc, a.w_dbic, a.bias, 0.0
    geo_term = None
    if a.geo:
        try:
            from . import fiber_srcgeom as sg, fiber_localize as loc
        except ImportError:
            import fiber_srcgeom as sg, fiber_localize as loc
        if not cfg.get("probe"):
            raise SystemExit("fiber-psame-merge: --geo 1 needs the probe geometry: name the probe file in <session>.yaml")
        S = sg.sites3(loc.load_geometry(cfg["probe"], cfg["channels"]))
        raw = nio.open_spk_file(nio.session_path(base, "spk", a.elec, variant="standard"), ns, nc)
        fits = {}

        def _fit(mem):
            key = frozenset(mem)
            if key not in fits:
                idx = np.flatnonzero(np.isin(clu, list(mem)))     # the INPUT labels: a group = its members' spikes
                idx = fl.subsample(idx, 1500, rng, keyed=bool(a.sample_keyed))
                X = np.asarray(raw[idx], float); x = X.mean(0)
                p = (fl.content_rng(idx, salt=2) if a.sample_keyed else rng).permutation(len(X)); h = len(p) // 2
                nz = float(((X[p[:h]].mean(0) - X[p[h:]].mean(0)) ** 2).sum() / 4 / max((x ** 2).sum(), 1e-30))
                fits[key] = (x, sg.fit(x, S), nz)
            return fits[key]

        def _geo_term(ma, mb):
            xa, fa, na = _fit(ma); xb, fb, nb = _fit(mb)
            z, _, _ = sg.shared_geometry_z(xa, xb, S, na, nb, fa, fb)
            return z
        geo_term = _geo_term
        w_rc, w_dbic, bias, w_geo = a.geo_w_rc, a.geo_w_dbic, a.geo_bias, a.geo_w_z
    group_of = chunk_of = None
    if a.per_chunk:
        # the partition fiber-anchor-link uses: recovered from the clusters' time spans (chunk-local fragments
        # fall into disjoint groups), else FK_SESSION_CHUNK_MIN by each cluster's median time
        try:
            from .fiber_anchor_link import atom_chunks_and_rates
        except ImportError:
            from fiber_anchor_link import atom_chunks_and_rates
        group_of, _ = atom_chunks_and_rates(clu, res, sr, chunk_min=a.chunk_min)
        print(f"{_LP} · per-chunk: merges only within each of {len(set(group_of.values()))} chunks")
    if a.chunk_aware:
        chunk_of = np.floor(res / float(sr) / 60.0 / a.chunk_min).astype(np.int64)
        chunk_of[clu <= 1] = -1
        print(f"{_LP} · chunk-aware: pairs scored inside shared {a.chunk_min:g}-min chunks "
              f"(>= {a.min_chunk_n} spikes each), else across chunks <= {a.max_gap} apart")
    print(f"{_LP} · {base} elec {a.elec} | {var} .spk | theta {a.theta} cannot-link {a.cannot_link}"
          + (" | + shared geometry" if a.geo else "") + (" | dbic on pair-aligned windows" if a.align_pairs else "")
          + (f" | scale veto > {a.scale_thr:g} (n >= {a.scale_min_n})" if a.scale_veto else ""))
    new, merges = psame_merge(spk, res / float(sr), clu, theta=a.theta, cannot_link=a.cannot_link, knn=a.knn,
                              cos_floor=a.cos_floor, min_n=a.min_n, shift=a.shift, w_rc=w_rc, w_dbic=w_dbic,
                              bias=bias, geo_term=geo_term, w_geo=w_geo, cap=a.cap, rng=rng, keyed=bool(a.sample_keyed),
                              group_of=group_of, chunk_of=chunk_of, min_chunk_n=a.min_chunk_n, max_gap=a.max_gap,
                              align_pairs=bool(a.align_pairs), scale_veto=bool(a.scale_veto),
                              scale_thr=a.scale_thr, scale_min_n=a.scale_min_n,
                              w_sresid=a.w_sresid, sresid_ref=a.sresid_ref,
                              sresid_ref_k=a.sresid_ref_k, sresid_ref_max=a.sresid_ref_max,
                              sresid_min_half=a.sresid_min_half)
    nio.write_clu(base, a.elec, new, variant=a.clu_method, tag=a.out_tag)
    n_in = len(np.unique(clu[clu > 1])); n_out = len(np.unique(new[new > 1]))
    print(f"{_LP} · {len(merges)} merges ({n_in} -> {n_out} clusters); wrote "
          f"{os.path.basename(nio.session_path(base, 'clu', a.elec, variant=a.clu_method, tag=a.out_tag))}")
    log_path = f"{nio.layout_base(base, 'psame', a.elec)}.psame.{a.elec}.{a.out_tag}.tsv"
    with open(log_path, "w") as fh:
        fh.write("\n".join(merge_table_rows(merges)) + "\n")
    print(f"{_LP} · wrote {os.path.basename(log_path)}")
    # carry the .clc/.clp hierarchy: a merge only re-parents children
    try:
        from .fiber_refiberize import FiberHierarchy as _FH
    except ImportError:
        from fiber_refiberize import FiberHierarchy as _FH
    try:
        h = _FH.load(base, a.elec, variant=a.clu_method, tag=a.clu_stage)
    except (FileNotFoundError, OSError):
        print(f"{_LP} · no .clc/.clp at .{a.clu_stage} - wrote .clu only"); return
    remap = {}
    for m in merges:
        remap[m["merged"]] = m["into"]

    def root(x):
        while x in remap:
            x = remap[x]
        return x
    newpar = {c: int(root(int(f))) for c, f in h.parent.items()}
    _FH(np.asarray(h.child, np.int64), newpar).save(base, a.elec, variant=a.clu_method, tag=a.out_tag,
                                                     renumber=False, backup=False)
    print(f"{_LP} · hierarchy carried: {len(newpar):,} children -> {len(set(newpar.values())):,} fibers")


if __name__ == "__main__":
    main()
