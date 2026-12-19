#!/usr/bin/env python3
"""
fiber_cnn.py -- explain the spikes outside the kept units with a small CNN trained, per block, on
synthetic sums of the block's own clean spikes, and accept an answer only when subtracting the
units it names leaves a residual as small as a kept spike's own.
==================================================================================================

The question is the one fiber-unmix answers: which kept units, at which lags, make up the window of
a detection in the noise cluster (0, 1 and the doubtful clusters by default)?  The answer here
comes from a network that learnt it from examples instead of a greedy pursuit.

Per block of --block-min minutes of the .fil (with --block-step S < --block-min the blocks overlap:
the detections are split into steps of S minutes, and each step's net is trained on the --block-min
minutes centered on it -- a detection is judged by the net centered nearest it, so drift leaves no
step at the edges of a block; the default, S = --block-min, is the plain tiling):
  units      every kept cluster with --min-n spikes in the block; clusters whose templates are at
             least --equiv-cos alike are one class (named as the largest of them)
  examples   a real detection-free noise window of the block (128 samples), plus 0-3 clean spikes
             of the classes (isolated, the better half by misfit to the unit's median, denoised by
             the unit's own 8 principal components) at random times -- the second and third at a
             lag of +-8 (half) or +-30 samples from the first -- each with a random sub-sample
             shift and an amplitude scale of 0.8-1.15.  Spikes of the clusters too small for a
             class go in unlabelled (a unit the net must not name).
  target     per sample and class, a Gaussian bump (sigma 1 sample) at the spike's trough
  net        conv 7 -> 8 residual blocks of two dilated convs of width 5 (dilations 1 2 4 8 1 2 4 8)
             -> a 1x1 conv to the classes; weighted binary cross-entropy, Adam, cosine decay
  explain    each detection to explain: its 128-sample window; per class, the output's peaks
             >= --thr at least 5 samples apart within +-(window/4 + peak) samples of the detection
  check      the named classes' block templates (median of the clean spikes, the sub-sample time
             the net gives, a least-squares gain of 0.6-1.6) are subtracted from the window; the
             residual over the detection's own .spk window, in noise units, must be within the
             --resid-q quantile of what the same check leaves on kept spikes of the block.  This
             is what keeps a unit the net never saw from being named as the nearest one it knows
             (in the reference test the net alone did that to 70-90 % of such spikes).

Each detection gets a kind (the manifest's `kind`; `n_net` is how many units the net named before
the check):
  one          one class named, on the detection (|dt| <= --on-dt), residual clean
  collision    two or more, one of them on the detection, residual clean
  shadow       residual clean, but no class on the detection (a flank of a neighbor)
  unexplained  nothing named, or the residual not clean
The .clu: one-unit spikes go to one new cluster (--one-as cluster, default), one new cluster per
unit (units), or into the unit (assign); collisions into the unit on the detection (--collision-as
unit, default) or one new cluster; shadows to one new cluster; unexplained keep their label.  Kept
spikes are never moved.  The manifest <base>.cnn.<method>.<g>.<out>.tsv holds every explained row.
With --tidy core|resid|both the training units are cleaned first with Klusters' Split Off Spurious
Spikes and Strip Residual Outliers (fiber_corecut, on the .spk Klusters shows): what they take out is no
class example and is explained like the noise -- named as its own unit by the net it stays where it was,
named otherwise it goes where any explained spike goes, unexplained it stays in its unit as a 'spurious'
/ 'outlier' child.  The cuts propose, the net decides.
With --accept-p P the hierarchy puts the confident answers straight onto their unit: one-unit
spikes and collisions named with p1 >= P whose unit holds --accept-min-n spikes become a child of
that unit ('one accepted' / 'collision accepted'), not of the collision cluster.
With --children 1 (default) the stage is also written as a hierarchy under <out>_h (.clu/.clc/.clp);
an input that is itself a hierarchy (its .clc beside the .clu, e.g. a curated <out>_h) keeps its
children for the spikes that stay:
every explained detection under ONE new collision cluster, as a child per kind and unit (the one-unit
spikes named for unit k; the collisions whose first unit is k) and one child for the shadows, to
look at and move onto their units in Klusters; <base>.cnn.<method>.<g>.<out>_h.children.tsv names
each child.

Spikes already turned down: by default (--skip-rejected auto) a run on a curated stage reads the
manifest of the run whose output that stage is (<stage>, or <stage> less a trailing _h): the spikes it
named that the curator has since put in a noise cluster are not explained again, and they stay where
they are.  The list is carried from round to round in <base>.cnn.<method>.<g>.<out>.rejected.tsv, and a
spike leaves it once it is out of the noise.  --rejected-from adds a manifest or list by hand.

Curated input: after a pass in Klusters, mark units with the Quality field (saved in the stage's
.cli) and run again on that stage with --train-quality good --explain-quality messy (or --train-ids /
--explain-ids, or --explain-rest).  Only the good units are classes and set the residual bound; the
messy units' spikes are explained like the noise -- in the hierarchy, those named go under the new
collision cluster as a child per kind and unit, the rest stay in their messy cluster.  Units marked
neither keep their spikes and are no class.  With only --explain-* given, every other unit trains.
--auto-quality needs no marks: green units train, every other unit is explained (--train-dot green
--explain-rest), and a .cli, when there is one, still decides (good trains, messy is explained).  With
the dot on and no .cli, --train-quality / --explain-quality are ignored with a note.

Needs JAX and optax: pip install "fiber-kit[cnn]" (CPU), "fiber-kit[cnn-gpu]" (NVIDIA GPU, CUDA 13
driver) or "fiber-kit[cnn-gpu-cuda12]" (CUDA 12 driver).

Reference (0312 group 8, minutes 186-196, 18 known units, analysis/cnn-collision): on added pairs
the net found both spikes in 80 % (fiber-unmix 54 %) at fewer wrong extras (24 % vs 32 %); single
spikes 85-90 % vs 87 %.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

try:
    from . import fiber_corecut as fcc
    from . import fiber_deconv as fd
    from . import fiber_doubtful as fdb
    from . import fiber_unmix as fu
    from . import fiber_unmix_children as fuc
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:
    import fiber_corecut as fcc
    import fiber_deconv as fd
    import fiber_doubtful as fdb
    import fiber_unmix as fu
    import fiber_unmix_children as fuc
    import neuro_io as nio
    import session_yaml as sy
try:
    from .usage import UsageError
except ImportError:                                   # run as a script
    from usage import UsageError

NONE, ONE, COLLISION, SHADOW, UNEXPLAINED = 0, 1, 2, 3, 5
KIND_NAMES = {NONE: "none", ONE: "one", COLLISION: "collision", SHADOW: "shadow", UNEXPLAINED: "unexplained"}
WIN = 128                         # samples in a window the net sees
DIL = (1, 2, 4, 8, 1, 2, 4, 8)
MANIFEST_COLS = ("row", "res", "block", "kind", "k1", "dt1", "p1", "k2", "dt2", "p2", "k3", "dt3", "p3",
                 "n_net", "resid", "resid_max")


def _jax(who="fiber-cnn"):
    # JAX reserves 75 % of the GPU's memory at its first use; fiber-cnn needs a few hundred MB, and a CuPy
    # stage of another run on the same card would be left short.  Allocate on demand unless the caller
    # chose otherwise (set before jax is imported: it reads the variable then).
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    try:
        import jax
        import jax.numpy as jnp
        import optax
    except ImportError:
        raise SystemExit(f"fiber-cnn: {who} needs JAX and optax: `fk install gpu --only cnn` installs the build for "
                         "this machine's driver (or pip install 'fiber-kit[cnn]' (CPU), 'fiber-kit[cnn-gpu]' "
                         "(CUDA 13), 'fiber-kit[cnn-gpu-cuda12]')") from None
    return jax, jnp, optax


# ─────────────────────────────── the net ───────────────────────────────

def init_params(seed, width, nch, k):
    jax, jnp, _ = _jax()
    key = jax.random.PRNGKey(seed)

    def conv(key, w, cin, cout):
        return {"w": jax.random.normal(key, (w, cin, cout)) * np.sqrt(2.0 / (w * cin)), "b": jnp.zeros(cout)}
    ks = jax.random.split(key, 2 + 2 * len(DIL))
    p = {"in": conv(ks[0], 7, nch, width), "out": conv(ks[1], 1, width, k)}
    p["out"]["b"] = jnp.full(k, -4.0)                        # start near 'no spike'
    for i in range(len(DIL)):
        p[f"b{i}a"] = conv(ks[2 + 2 * i], 5, width, width)
        p[f"b{i}b"] = conv(ks[3 + 2 * i], 5, width, width)
        p[f"b{i}b"]["w"] = p[f"b{i}b"]["w"] * 0.1
    return p


def forward(p, x):
    """x (B, WIN, nch) in noise units -> (B, WIN, classes) logits."""
    jax, jnp, _ = _jax()

    def conv(h, c, dil=1):
        return jax.lax.conv_general_dilated(h, c["w"], (1,), "SAME", rhs_dilation=(dil,),
                                            dimension_numbers=("NWC", "WIO", "NWC")) + c["b"]
    h = jax.nn.relu(conv(x, p["in"]))
    for i, d in enumerate(DIL):
        h = jax.nn.relu(h + conv(jax.nn.relu(conv(h, p[f"b{i}a"], d)), p[f"b{i}b"], d))
    return conv(h, p["out"])


# ─────────────────────────────── block data ───────────────────────────────

def frac_shift(w, d):
    """w (n, C) delayed by d samples (|d| < 1): zero-padded FFT, nothing wraps."""
    P = 16
    x = np.concatenate([np.zeros((P, w.shape[1])), w, np.zeros((P, w.shape[1]))])
    f = np.fft.rfftfreq(len(x))
    y = np.fft.irfft(np.fft.rfft(x, axis=0) * np.exp(-2j * np.pi * f * d)[:, None], n=len(x), axis=0)
    return y[P:P + len(w)]


def place(X, w, t, peak):
    """Add w (nsamp, C), its trough at index `peak`, to X with that trough at sample t (integer)."""
    lo = int(t) - peak
    a0, b0 = max(0, lo), min(len(X), lo + len(w))
    if b0 > a0:
        X[a0:b0] += w[a0 - lo:b0 - lo]


def _cut(read_raw, t, nsamp, peak):
    return read_raw(int(t) - peak, int(t) - peak + nsamp)


def block_data(read_raw, res, clu, rows, kept, nsamp, peak, *, min_n=30, equiv_cos=0.97, n_clean=600,
               n_noise=4000, n_pc=8, seed=0):
    """Everything one block's net is trained and checked with.  rows: the block's detection indices
    (sorted by time); kept: per-detection kept mask.  None when the block has no class."""
    rng = np.random.default_rng(seed)
    rb = res[rows]
    lo, hi = int(rb.min()), int(rb.max())
    gap = np.diff(res)
    iso = np.ones(len(res), bool)
    iso[1:] &= gap > 40
    iso[:-1] &= gap > 40
    # noise: detection-free windows of the block
    t = np.sort(rng.integers(lo + WIN, max(lo + WIN + 1, hi - WIN), n_noise * 4))
    j = np.searchsorted(res, t)
    near = np.minimum(np.abs(res[np.clip(j, 0, len(res) - 1)] - t), np.abs(res[np.clip(j - 1, 0, len(res) - 1)] - t))
    t = t[near > WIN // 2 + nsamp][:n_noise]
    if len(t) < 50:
        return None
    noise = np.stack([read_raw(x - WIN // 2, x + WIN // 2) for x in t]).astype(np.float32)
    sd = 1.4826 * np.median(np.abs(noise - np.median(noise)), axis=(0, 1))
    sd = np.where(sd > 0, sd, 1.0).astype(np.float32)
    units, spikes, meds, small = [], {}, {}, []
    rk = rows[kept[rows]]
    for c in np.unique(clu[rk]):
        idx = rk[(clu[rk] == c) & iso[rk]]
        if len(idx) < max(8, min_n // 3) or (clu[rk] == c).sum() < min_n:
            if len(idx) >= 5:
                small.append(np.stack([_cut(read_raw, res[i], nsamp, peak) for i in idx[:50]]).astype(np.float32))
            continue
        if len(idx) > 3 * n_clean:
            idx = np.sort(rng.choice(idx, 3 * n_clean, replace=False))
        W = np.stack([_cut(read_raw, res[i], nsamp, peak) for i in idx]).astype(np.float32)
        med = np.median(W, 0)
        mis = (((W - med) / sd) ** 2).mean((1, 2))
        W = W[mis <= np.median(mis)]
        if len(W) >= 2 * n_pc:
            X = W.reshape(len(W), -1)
            mu = X.mean(0)
            _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
            W = (mu + (X - mu) @ Vt[:n_pc].T @ Vt[:n_pc]).reshape(W.shape)
        units.append(int(c))
        spikes[int(c)] = W[rng.permutation(len(W))[:n_clean]].astype(np.float32)
        meds[int(c)] = med.astype(np.float32)
    if not units:
        return None
    return classes_from(units, spikes, meds, size_of={c: int((clu[rk] == c).sum()) for c in units}, sd=sd,
                        noise=noise, small=small, nsamp=nsamp, peak=peak, equiv_cos=equiv_cos)


def classes_from(units, spikes, meds, *, size_of, sd, noise, small, nsamp, peak, equiv_cos=0.97):
    """The block dict the net is trained and checked with, from per-unit clean spikes and medians (raw
    units), the block's noise windows (raw units) and the waveforms of units too small to be a class:
    one class per group of templates at least equiv_cos alike (named as the largest), all in noise units."""
    # one class per group of alike templates (average linkage on the noise-scaled cosine)
    V = np.stack([(meds[c] / sd).ravel() for c in units])
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    if len(units) > 1:
        from scipy.cluster.hierarchy import fcluster, linkage
        grp = fcluster(linkage(V, method="average", metric="cosine"), t=1.0 - equiv_cos, criterion="distance")
    else:
        grp = np.ones(1, int)
    size = size_of
    classes, members = [], []
    for g in np.unique(grp):
        m = [units[i] for i in np.where(grp == g)[0]]
        classes.append(max(m, key=lambda c: size[c]))
        members.append(m)
    cls_spikes = [np.concatenate([spikes[c] for c in m]) for m in members]
    cls_tmpl = [meds[classes[i]] for i in range(len(classes))]
    return dict(sd=sd, noise=noise / sd, classes=classes, members=members,
                spikes=[s / sd for s in cls_spikes], tmpl=[t_ / sd for t_ in cls_tmpl],
                unknown=(np.concatenate(small) / sd if small else None), nsamp=nsamp, peak=peak)


def make_batch(rng, D, n):
    """n training windows (n, WIN, C) and targets (n, WIN, classes)."""
    K = len(D["classes"])
    X = D["noise"][rng.integers(len(D["noise"]), size=n)].copy()
    Y = np.zeros((n, WIN, K), np.float32)
    tt = np.arange(WIN)
    for b in range(n):
        nk = rng.choice(4, p=[0.15, 0.35, 0.35, 0.15])
        t0 = int(rng.integers(WIN // 2 - 24, WIN // 2 + 24))
        for j in range(nk):
            k = int(rng.integers(K))
            t = t0 if j == 0 else t0 + int(rng.integers(-(8 if rng.random() < 0.5 else 30), 31))
            if not 8 <= t < WIN - 8:
                continue
            d = rng.uniform(-0.5, 0.5)
            S = D["spikes"][k]
            place(X[b], frac_shift(S[rng.integers(len(S))], d) * rng.uniform(0.8, 1.15), t, D["peak"])
            Y[b, :, k] = np.maximum(Y[b, :, k], np.exp(-0.5 * (tt - (t + d)) ** 2))
        if D["unknown"] is not None and rng.random() < 0.25:
            U = D["unknown"]
            place(X[b], frac_shift(U[rng.integers(len(U))], rng.uniform(-0.5, 0.5)),
                  int(rng.integers(20, WIN - 20)), D["peak"])
    return X, Y


def train(D, *, steps=3000, batch=64, width=64, lr=2e-3, seed=0, log=None):
    jax, jnp, optax = _jax()
    K, C = len(D["classes"]), D["noise"].shape[2]
    p = init_params(seed, width, C, K)
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, max(1, min(200, steps // 5)), steps, lr * 0.02)
    opt = optax.adam(sched)
    st = opt.init(p)

    def loss_fn(p, x, y):
        l = optax.sigmoid_binary_cross_entropy(forward(p, x), y)
        return (l * (1.0 + 9.0 * y)).mean()

    @jax.jit
    def step(p, st, x, y):
        l, g = jax.value_and_grad(loss_fn)(p, x, y)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l

    rng = np.random.default_rng(seed)
    t0, run = time.time(), []
    for _i in range(steps):
        x, y = make_batch(rng, D, batch)
        p, st, l = step(p, st, jnp.asarray(x), jnp.asarray(y))
        run.append(float(l))
    if log:
        log(f"[cnn]   trained {steps} steps x {batch} in {time.time() - t0:.0f}s, loss {np.mean(run[-200:]):.4f} "
            f"(first 200 {np.mean(run[:200]):.4f})")
    return p


def infer(p, D, read_raw, times, batch=512):
    """The net's per-sample class probabilities (n, WIN, K) for windows centered on `times`."""
    out = []
    for i in range(0, len(times), batch):
        X = np.stack([read_raw(int(t) - WIN // 2, int(t) + WIN // 2) for t in times[i:i + batch]]) / D["sd"]
        out.append(infer_windows(p, X, len(D["classes"]), batch=batch))
    return np.concatenate(out) if out else np.zeros((0, WIN, len(D["classes"])), np.float32)


def infer_windows(p, X, n_classes, batch=512):
    """The net's per-sample class probabilities (n, WIN, K) for windows X (n, WIN, C), in noise units."""
    jax, jnp, _ = _jax()
    f = jax.jit(lambda x: jax.nn.sigmoid(forward(p, x)))
    out = [np.asarray(f(jnp.asarray(np.asarray(X[i:i + batch], np.float32)))) for i in range(0, len(X), batch)]
    return np.concatenate(out) if out else np.zeros((0, WIN, n_classes), np.float32)


def decode(o, thr, reach):
    """[(class, time relative to the window center, probability)] for one window's output (WIN, K)."""
    named = []
    for k in range(o.shape[1]):
        y = o[:, k]
        pk = np.where((y >= thr) & (y >= np.r_[0, y[:-1]]) & (y > np.r_[y[1:], 0]))[0]
        keep = []
        for q in sorted(pk, key=lambda q: -y[q]):
            if all(abs(q - r) >= 5 for r in keep):
                keep.append(q)
        for q in keep:
            if abs(q - WIN // 2) <= reach:
                fr = 0.0
                if 0 < q < WIN - 1:
                    den = y[q - 1] - 2 * y[q] + y[q + 1]
                    fr = float(np.clip(0.5 * (y[q - 1] - y[q + 1]) / den, -0.5, 0.5)) if den < 0 else 0.0
                named.append((k, q - WIN // 2 + fr, float(y[q])))
    return sorted(named, key=lambda z: -z[2])


def residual(D, Xw, named, nsamp, peak):
    """Noise-unit mean square of the window Xw (WIN, C; already in noise units) over the center
    detection's .spk window after the named classes' templates are subtracted (gain 0.6-1.6)."""
    R = Xw.copy()
    for k, dt, _ in named:
        t = WIN // 2 + dt
        ti = int(np.floor(t))
        w = frac_shift(D["tmpl"][k], t - ti)
        M = np.zeros_like(R)
        place(M, w, ti, peak)
        den = float((M * M).sum())
        g = float(np.clip((R * M).sum() / den, 0.6, 1.6)) if den > 0 else 0.0
        R -= g * M
    c0 = WIN // 2 - peak
    return float((R[c0:c0 + nsamp] ** 2).mean())


def explain_block(p, D, read_raw, res, rows_todo, rows_calib, *, thr=0.7, resid_q=0.95, on_dt=3.0):
    """Per row of rows_todo: kind, the named classes (as their unit ids) with times and probabilities,
    the residual and the block's bound.  The bound: the resid_q quantile of the same check on
    kept detections (rows_calib) explained by the net."""
    def windows(rows):
        if not len(rows):
            return np.zeros((0, WIN, len(D["sd"])), np.float32)
        return np.stack([read_raw(int(res[r]) - WIN // 2, int(res[r]) + WIN // 2) for r in rows]) / D["sd"]

    # calibration on kept spikes: what the check leaves on a spike the net does know
    bound, ncal = residual_bound(p, D, windows(rows_calib), thr=thr, resid_q=resid_q, on_dt=on_dt)
    return explain_windows(p, D, windows(rows_todo), bound, ncal, thr=thr, on_dt=on_dt)


def residual_bound(p, D, Xcal, *, thr=0.7, resid_q=0.95, on_dt=3.0):
    """(bound, n): the resid_q quantile of what the residual check leaves on windows Xcal (n, WIN, C, noise
    units) of spikes the net knows, each explained by its unit(s) on the detection; inf below 20 of them."""
    nsamp, peak = D["nsamp"], D["peak"]
    reach = WIN // 4 + peak // 2
    oc = infer_windows(p, Xcal, len(D["classes"]))
    cal = []
    for i in range(len(Xcal)):
        named = [z for z in decode(oc[i], thr, reach) if abs(z[1]) <= on_dt] or decode(oc[i], thr, reach)[:1]
        if named:
            cal.append(residual(D, Xcal[i], named, nsamp, peak))
    return (float(np.quantile(cal, resid_q)) if len(cal) >= 20 else float("inf")), len(cal)


def explain_windows(p, D, X, bound, ncal, *, thr=0.7, on_dt=3.0):
    """explain_block's answer for windows X (n, WIN, C, noise units) centered on the detections."""
    nsamp, peak = D["nsamp"], D["peak"]
    reach = WIN // 4 + peak // 2
    o = infer_windows(p, X, len(D["classes"]))
    out = []
    for i in range(len(X)):
        Xw = X[i]
        named = decode(o[i], thr, reach)
        n_net = len(named)
        rr = residual(D, Xw, named, nsamp, peak)
        on = [z for z in named if abs(z[1]) <= on_dt]
        if not named or rr > bound:
            kind = UNEXPLAINED
        elif not on:
            kind = SHADOW
        elif len(named) == 1:
            kind = ONE
        else:
            kind = COLLISION
            named = on[:1] + [z for z in named if z is not on[0]]      # the one on the detection first
        out.append((kind, [(D["classes"][k], dt, pr) for k, dt, pr in named], rr, bound, ncal, n_net))
    return out


# ─────────────────────────────── the stage ───────────────────────────────

def cnn(read_raw, res, clu, nsamp, peak, sr, *, todo, noise_ids=(0, 1), n_samples=None, block_min=30.0,
        blocks=None, min_n=30, equiv_cos=0.97, steps=3000, batch=64, width=64, thr=0.7, resid_q=0.95,
        on_dt=3.0, calib_n=400, seed=0, log=None, train_ids=None, block_step=None, exclude=None):
    """Explain the rows `todo` (res in any order: rows out of time order, as a realign leaves a few, are
    sorted for the work and the answer given back in the caller's order).  Returns per-row arrays kind, block, k1..k3, dt1..dt3, p1..p3, n_net (units
    the net named before the residual check), resid, resid_max (NONE / -1 / nan where not explained) and
    `blocks`, one dict per block.  train_ids: when given, only these clusters are classes and calibrate the
    residual bound (the curated units); otherwise every kept cluster is.  block_step (minutes, <= block_min):
    one net per step of block_step minutes, trained on the block_min minutes centered on it; None: the
    plain tiling (block_step = block_min).  exclude: rows that are no class example and do not calibrate,
    though their cluster trains (the spikes --tidy took out of the units)."""
    res = np.asarray(res, np.int64)
    clu = np.asarray(clu, np.int64)
    todo = np.asarray(todo, bool)
    exclude = np.zeros(len(res), bool) if exclude is None else np.asarray(exclude, bool)
    o = np.argsort(res, kind="stable")
    if np.array_equal(o, np.arange(len(res))):
        return _cnn_sorted(read_raw, res, clu, nsamp, peak, sr, todo=todo, noise_ids=noise_ids, n_samples=n_samples,
                           block_min=block_min, blocks=blocks, min_n=min_n, equiv_cos=equiv_cos, steps=steps,
                           batch=batch, width=width, thr=thr, resid_q=resid_q, on_dt=on_dt, calib_n=calib_n,
                           seed=seed, log=log, train_ids=train_ids, block_step=block_step, exclude=exclude)
    # a realign leaves a few rows out of time order: the work is done in time order, the answer is
    # given back in the caller's row order
    u = _cnn_sorted(read_raw, res[o], clu[o], nsamp, peak, sr, todo=todo[o], noise_ids=noise_ids, n_samples=n_samples,
                    block_min=block_min, blocks=blocks, min_n=min_n, equiv_cos=equiv_cos, steps=steps, batch=batch,
                    width=width, thr=thr, resid_q=resid_q, on_dt=on_dt, calib_n=calib_n, seed=seed, log=log,
                    train_ids=train_ids, block_step=block_step, exclude=exclude[o])
    out = {}
    for key, v in u.items():
        if isinstance(v, np.ndarray) and v.shape[:1] == (len(res),):
            w = np.empty_like(v)
            w[o] = v
            out[key] = w
        else:
            out[key] = v
    return out


def block_windows(n_samples, L, S=None):
    """[(core_lo, core_hi, lo, hi)] per block, in samples: the cores tile [0, n_samples) in steps of S;
    a block's net is trained on [lo, hi), the L samples centered on its core -- shifted inward at the
    recording's ends so it stays L long where the recording is.  S = L (default): no overlap, the
    window is the core."""
    S = L if not S or S >= L else int(S)
    m = (L - S) // 2
    out = []
    for b in range(max(1, int(np.ceil(n_samples / S)))):
        c0, c1 = b * S, min((b + 1) * S, max(n_samples, S))
        lo, hi = c0 - m, c1 + m
        if S < L:
            if lo < 0:
                lo, hi = 0, hi - lo
            if hi > n_samples:
                lo, hi = max(0, lo - (hi - n_samples)), n_samples
            hi = max(hi, c1)
        out.append((c0, c1, max(0, lo), hi))
    return out


def _cnn_sorted(read_raw, res, clu, nsamp, peak, sr, *, todo, noise_ids, n_samples, block_min, blocks, min_n,
                equiv_cos, steps, batch, width, thr, resid_q, on_dt, calib_n, seed, log, train_ids=None,
                block_step=None, exclude=None):
    log = log or (lambda s: None)
    n = len(res)
    kept = fu.kept_mask(clu, noise_ids)
    if train_ids is not None:
        kept &= np.isin(clu, list(train_ids))
    if exclude is not None:
        kept &= ~np.asarray(exclude, bool)
    n_samples = int(n_samples if n_samples is not None else res.max() + 4 * nsamp)
    L = max(1, int(round(block_min * 60 * sr)))
    S = L if not block_step else max(1, int(round(min(block_step, block_min) * 60 * sr)))
    wins = block_windows(n_samples, L, S)
    nb = len(wins)
    if S < L:
        log(f"[cnn] overlapping blocks: {nb} steps of {S / sr / 60:.3g} min, each net trained on the "
            f"{L / sr / 60:.3g} min centered on its step")
    out = dict(kind=np.zeros(n, np.int8), block=np.full(n, -1, np.int32), n_net=np.full(n, -1, np.int16),
               resid=np.full(n, np.nan),
               resid_max=np.full(n, np.nan))
    for j in (1, 2, 3):
        out[f"k{j}"] = np.full(n, -1, np.int64)
        out[f"dt{j}"] = np.full(n, np.nan)
        out[f"p{j}"] = np.full(n, np.nan)
    info = []
    rng = np.random.default_rng(seed)
    for b in range(nb):
        if blocks is not None and b not in blocks:
            continue
        c0, c1, lo, hi = wins[b]
        core = np.where((res >= c0) & (res < c1))[0]
        rt = core[todo[core]]
        rows = np.where((res >= lo) & (res < hi))[0]
        if not len(rt):
            continue
        D = block_data(read_raw, res, clu, rows, kept, nsamp, peak, min_n=min_n, equiv_cos=equiv_cos,
                       seed=seed + b)
        if D is None:
            log(f"[cnn] block {b}: no unit with {min_n} spikes -- {len(rt):,} rows left unexplained")
            out["kind"][rt] = UNEXPLAINED
            out["block"][rt] = b
            info.append(dict(block=b, classes=0, rows=len(rt)))
            continue
        log(f"[cnn] block {b}: {len(D['classes'])} classes from "
            f"{sum(len(m) for m in D['members'])} units, {len(rt):,} rows to explain")
        p = train(D, steps=steps, batch=batch, width=width, seed=seed + b, log=log)
        rk = rows[kept[rows]]
        rk = rk[np.isin(clu[rk], [c for m in D["members"] for c in m])]
        rc = np.sort(rng.choice(rk, min(calib_n, len(rk)), replace=False)) if len(rk) else rk
        got = explain_block(p, D, read_raw, res, rt, rc, thr=thr, resid_q=resid_q, on_dt=on_dt)
        for r, (kind, named, rr, bound, ncal, n_net) in zip(rt, got):   # noqa: B007 - ncal: the last block's, read below
            out["kind"][r] = kind
            out["n_net"][r] = n_net
            out["block"][r] = b
            out["resid"][r] = rr
            out["resid_max"][r] = bound
            if kind == UNEXPLAINED:
                continue
            for j, (u, dt, pr) in enumerate(named[:3], 1):
                out[f"k{j}"][r], out[f"dt{j}"][r], out[f"p{j}"][r] = u, dt, pr
        ks = out["kind"][rt]
        info.append(dict(block=b, classes=len(D["classes"]), rows=len(rt), calib=ncal if got else 0,
                         bound=bound if got else float("nan"),
                         **{KIND_NAMES[k]: int((ks == k).sum()) for k in (ONE, COLLISION, SHADOW, UNEXPLAINED)}))
        log(f"[cnn]   residual bound {info[-1]['bound']:.3g} (q {resid_q} of {info[-1]['calib']} kept spikes) | "
            + "  ".join(f"{KIND_NAMES[k]} {int((ks == k).sum()):,}" for k in (ONE, COLLISION, SHADOW, UNEXPLAINED)))
    out["blocks"] = info
    return out


def relabel(clu, u, one_as="cluster", collision_as="unit"):
    """The output .clu: explained noise rows moved; kept rows untouched.  Returns (new clu, ids)."""
    clu = np.asarray(clu, np.int64)
    new = clu.copy()
    top = int(clu.max()) if len(clu) else 1
    ids = dict(one=top + 1, collision=top + 2, shadow=top + 3, units={})
    one = u["kind"] == ONE
    if one_as == "cluster":
        new[one] = ids["one"]
    elif one_as == "units":
        for i, k in enumerate(np.unique(u["k1"][one])):
            ids["units"][int(k)] = top + 4 + i
            new[one & (u["k1"] == k)] = top + 4 + i
    else:
        new[one] = u["k1"][one]
    col = u["kind"] == COLLISION
    new[col] = u["k1"][col] if collision_as == "unit" else ids["collision"]
    new[u["kind"] == SHADOW] = ids["shadow"]
    return new, ids


def tidy_units(spk, clu, units, res, chunk_len, sr, *, how="both", k=3.0, log=None):
    """Klusters' two clean-ups on every unit in `units`: Split Off Spurious Spikes (fiber_corecut.analyse,
    the whole unit) and Strip Residual Outliers (fiber_corecut.residual_outliers, per chunk_len samples of
    res, both tails at k).  spk: the .spk Klusters shows (n, nSamp, nCh).  Returns per row 0, 1 (past the
    core cut), 2 (a residual outlier only); and per unit (core, resid) counts."""
    log = log or (lambda s: None)
    out = np.zeros(len(clu), np.int8)
    per = {}
    for c in units:
        rows = np.flatnonzero(clu == c)
        W = np.asarray(spk[rows], np.float32)
        core = np.zeros(len(rows), bool)
        rr = np.zeros(len(rows), bool)
        if how in ("core", "both"):
            core = ~np.asarray(fcc.analyse(W, sr)["keep"], bool)
        if how in ("resid", "both"):
            rr, _ = fcc.residual_outliers(W, chunk=res[rows] // max(1, chunk_len), k_on=k, k_off=k)
        out[rows[rr]] = 2
        out[rows[core]] = 1
        per[int(c)] = (int(core.sum()), int((rr & ~core).sum()))
    return out, per


def accepted(clu, u, p_min, min_n=500):
    """Rows whose answer goes straight onto their unit: one-unit spikes and collisions the net named
    with p1 >= p_min, whose unit (k1) holds at least min_n spikes of the stage.  On 0316 group 7 the
    curator moved 90 % (round 2) and 96 % (round 4) of the one-unit spikes this picks at 0.9 / 500
    onto the unit, against 60 % and 86 % of all of them.  p_min <= 0: none."""
    n = len(u["kind"])
    if not p_min or p_min <= 0:
        return np.zeros(n, bool)
    clu = np.asarray(clu, np.int64)
    ids, cnt = np.unique(clu, return_counts=True)
    big = ids[(cnt >= min_n) & ~fuc.is_reserved(ids) & (ids > 1)]
    p1 = np.nan_to_num(np.asarray(u["p1"], float), nan=0.0)
    return np.isin(u["kind"], (ONE, COLLISION)) & (p1 >= p_min) & np.isin(u["k1"], big)


TIDY_KINDS = {1: "spurious", 2: "outlier"}


def build_children(clu, u, child_in=None, accept=None, tidy=None):
    """The stage as a hierarchy: every explained detection (one, collision, shadow) under ONE new parent,
    the collision cluster, as a child per kind and unit -- the one-unit spikes named for unit k, the
    collisions whose first unit (the one on the detection) is k -- and one child for the shadows.  Kept
    and unexplained spikes keep their cluster as their self child.  Returns (parent, child, clp, table)
    with table [(child id, kind, unit or -1, spikes)].  Numbering as fiber-unmix-children (hierarchyfiles.h):
    a parent's self child is p + 10000, other children 20000 and up; parents must be below 10000.
    child_in: the input stage's own child layer (.clc), when it has one -- a curated hierarchy.  Kept and
    unexplained spikes then keep their child, and the new children are numbered above its ids.
    accept: rows (from accepted()) that go under their unit (k1) instead, as a child per kind and unit of
    that parent -- kinds 'one accepted' / 'collision accepted' in the table.  tidy: per row 0, or 1 / 2 for a
    spike --tidy took out of its unit (core cut / residual outlier) that nothing explained: it stays under its
    unit as a child per unit and kind ('spurious' / 'outlier'), beside the unit's own children."""
    clu = np.asarray(clu, np.int64)
    acc = np.zeros(len(clu), bool) if accept is None else np.asarray(accept, bool)
    if child_in is not None:
        child_in = np.asarray(child_in, np.int64)
        if child_in.shape != clu.shape or not fuc.check_nesting(clu, child_in):
            raise ValueError("the input's .clc does not fit its .clu (another length, or a child in two parents)")
    ordinary = clu[~fuc.is_reserved(clu)]
    top = int(ordinary.max()) if ordinary.size else 1
    P = max(top, 1) + 1
    if P >= fuc.SELF_CHILD_BASE:
        raise ValueError(f"cluster ids reach {top}: a new parent must be below {fuc.SELF_CHILD_BASE}; renumber the stage first")
    parent = clu.copy()
    expl = np.isin(u["kind"], (ONE, COLLISION, SHADOW))
    acc &= np.isin(u["kind"], (ONE, COLLISION))
    parent[expl] = P
    parent[acc] = u["k1"][acc]
    bad = np.unique(parent[(parent >= fuc.SELF_CHILD_BASE) & ~fuc.is_reserved(parent)])
    if bad.size:
        raise ValueError(f"parent ids of {fuc.SELF_CHILD_BASE} and above cannot carry a child layer "
                         f"({bad.size} of them, from {int(bad[0])}); renumber the stage first")
    child = fuc.self_child(parent) if child_in is None else np.where(expl, fuc.self_child(parent), child_in)
    table, nxt = [], fuc.FREE_CHILD_BASE
    if child_in is not None and child_in.size:
        nxt = max(nxt, int(child_in.max()) + 1)
    for kind in (ONE, COLLISION):
        m = (u["kind"] == kind) & acc
        for k in np.unique(u["k1"][m]):
            rows = m & (u["k1"] == k)
            child[rows] = nxt
            table.append((nxt, KIND_NAMES[kind] + " accepted", int(k), int(rows.sum())))
            nxt += 1
    for kind in (ONE, COLLISION):
        m = (u["kind"] == kind) & ~acc
        for k in np.unique(u["k1"][m]):
            rows = m & (u["k1"] == k)
            child[rows] = nxt
            table.append((nxt, KIND_NAMES[kind], int(k), int(rows.sum())))
            nxt += 1
    if tidy is not None:
        td = np.asarray(tidy, np.int8) * ~expl
        for code, name in TIDY_KINDS.items():
            m = td == code
            for k in np.unique(parent[m]):
                rows = m & (parent == k)
                child[rows] = nxt
                table.append((nxt, name, int(k), int(rows.sum())))
                nxt += 1
    m = u["kind"] == SHADOW
    if m.any():
        child[m] = nxt
        table.append((nxt, KIND_NAMES[SHADOW], -1, int(m.sum())))
        nxt += 1
    atoms, first = np.unique(child, return_index=True)
    clp = np.zeros(int(atoms.max()) if atoms.size else 0, np.int64)
    for a_, i in zip(atoms, first):
        if a_ >= 1:
            clp[int(a_) - 1] = parent[i]
    return parent, child, clp, table, P


def write_manifest(path, res, u):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{v:.4g}"
        return str(v)
    rows = np.flatnonzero(u["kind"] != NONE)
    with nio.atomic_write(path, "w") as f:
        f.write("\t".join(MANIFEST_COLS) + "\n")
        for r in rows:
            vals = dict(row=int(r), res=int(res[r]), block=int(u["block"][r]), kind=KIND_NAMES[int(u["kind"][r])],
                        n_net=str(int(u["n_net"][r])),
                        resid=u["resid"][r], resid_max=u["resid_max"][r])
            for j in (1, 2, 3):
                k = int(u[f"k{j}"][r])
                vals[f"k{j}"] = "" if k < 0 else str(k)
                vals[f"dt{j}"] = u[f"dt{j}"][r]
                vals[f"p{j}"] = u[f"p{j}"][r]
            f.write("\t".join(fmt(vals[c]) for c in MANIFEST_COLS) + "\n")
    return path


REJECT_KINDS = ("one", "collision", "shadow")


def prior_manifests(base, elec, method, stage):
    """The manifests (and rejected lists) of the run whose output the stage curates: written under the stage's
    own tag or, for a stage Klusters saved as the hierarchy (<tag>_h), under <tag>.  [(manifest, rejected)]"""
    out = []
    for t in dict.fromkeys(x for x in (stage, stage[:-2] if stage and stage.endswith("_h") else "") if x):
        stem = nio.session_path(base, "cnn", elec, variant=method, tag=t)
        if os.path.exists(stem + ".tsv") or os.path.exists(stem + ".rejected.tsv"):
            out.append((stem + ".tsv", stem + ".rejected.tsv"))
    return out


def _read_rows(path, kinds=None):
    """(row, res) of a manifest's explained spikes (kinds) or of a .rejected.tsv; None when unreadable."""
    try:
        with open(path, newline="") as f:
            rd = csv.DictReader(f, delimiter="\t")
            return [(int(x["row"]), int(x["res"])) for x in rd if kinds is None or x.get("kind") in kinds]
    except (OSError, KeyError, ValueError):
        return None


def rejected_rows(res, clu, noise_ids, sources, tol=64):
    """Spikes a curator has already turned down: an earlier run named them (one / collision / shadow, from its
    manifest) or an earlier run's rejected list holds them, and they are in a noise cluster now.  A source whose
    rows do not fit this .res (a row past its end, or more than 5 % of the rows more than `tol` samples from the
    spike they named -- the spikes were re-detected) is not used.
    Returns (mask, report): report[path] = rows read, rows rejected, or the reason the file was not used."""
    n = res.size
    rej = np.zeros(n, bool)
    report = {}
    noise = np.isin(clu, list(noise_ids))
    for path, kinds in sources:
        got = _read_rows(path, kinds)
        if not got:
            if got is not None:
                report[path] = (0, 0, "")
            continue
        rows = np.array([r for r, _ in got], np.int64)
        when = np.array([t for _, t in got], np.int64)
        if rows.min() < 0 or rows.max() >= n:
            report[path] = (len(rows), 0, f"a row past this .res ({n:,} spikes)")
            continue
        off = np.abs(res[rows] - when) > tol
        if off.mean() > 0.05:
            report[path] = (len(rows), 0, f"{off.mean():.0%} of its rows are not at the spike they named")
            continue
        hit = rows[noise[rows] & ~off]
        rej[hit] = True
        report[path] = (len(rows), int(hit.size), "")
    return rej, report


def device_line(jax):
    """'GPU 0: NVIDIA RTX PRO 6000 Blackwell ...' or 'CPU', for the startup line."""
    d = jax.devices()[0]
    if d.platform == "cpu":
        return "CPU"
    kind = getattr(d, "device_kind", "") or d.platform
    n = len(jax.devices())
    return f"{d.platform.upper()} {d.id}: {kind}" + (f" (1 of {n})" if n > 1 else "")


DOT_COLOURS = ("green", "yellow", "orange", "red")
DOT_LEVELS = (0.12, 0.27, 0.52)          # Klusters' defaults (Preferences > Waveform view > Cluster quality dot)
DOT_MIN_SPIKES = 30


def residual_variance(w):
    """Klusters' quality dot (klusters/src/compute/waveformquality.h): the variance of the spikes about
    their per-point median, less the background (mean square of the first and last tenth of the window,
    per channel), summed over the rest of the window and all channels, over the median's energy there.
    w: (n, nsamp, nchan).  NaN under 30 spikes, or a window under 5 samples, or a flat median."""
    w = np.asarray(w, np.float64)
    n, ns, nc = w.shape
    edge = max(2, ns // 10)
    if n < DOT_MIN_SPIKES or ns < 5 or ns - 2 * edge < 1:
        return float("nan")
    e = np.r_[0:edge, ns - edge:ns]
    noise = (w[:, e, :] ** 2).mean(axis=(0, 1))
    mid = w[:, edge:ns - edge, :]
    med = np.median(mid, axis=0)
    excess = (((mid - med) ** 2).mean(0) - noise).sum()
    energy = (med ** 2).sum()
    return float(excess / energy) if energy > 0 else float("nan")


def dot_colour(value, levels=DOT_LEVELS):
    """The dot's color for a value; '' for NaN (Klusters' empty circle)."""
    if not np.isfinite(value):
        return ""
    return DOT_COLOURS[int(np.searchsorted(np.asarray(levels, float), value, side="right"))]


def cluster_dots(spk, clu, ids, n=1000, levels=DOT_LEVELS):
    """{cluster: (value, color, spikes)} over up to n spikes per cluster spread evenly over the session
    (as Klusters' sample mode spreads them) of the .spk Klusters shows."""
    out = {}
    clu = np.asarray(clu)
    for c in ids:
        rows = np.flatnonzero(clu == c)
        if len(rows) > n:
            rows = rows[np.linspace(0, len(rows) - 1, n).round().astype(np.int64)]
        v = residual_variance(spk[rows]) if len(rows) else float("nan")
        out[int(c)] = (v, dot_colour(v, levels), int((clu == c).sum()))
    return out


def read_cli(path, group=None):
    """{cluster: quality} from a Klusters cluster-information file (.cli.<method>.<group>[.<stage>]);
    quality lower-cased and stripped, '' when the unit has none.  A quality of dashes only ("--", "----")
    is none: Klusters before ns-0241 wrote it for every field of merged unlabelled units."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            r = line.rstrip("\n").split("\t")
            try:
                g, c = int(r[0]), int(r[1])
            except (ValueError, IndexError):
                continue
            if group is not None and g != int(group):
                continue
            q = (r[5] if len(r) > 5 else "").strip().lower()
            out[c] = "" if q and not q.strip("-") else q          # "--", "----": an old Klusters merge, no value
    return out


def _ids(text):
    """'2,5,10-14' -> (2, 5, 10, 11, 12, 13, 14)."""
    out = []
    for w in str(text or "").replace(",", " ").split():
        lo, sep, hi = w.partition("-")
        out += list(range(int(lo), int(hi) + 1)) if sep else [int(lo)]
    return tuple(out)


def _words(s):
    return {w.strip().lower() for w in str(s or "").split(",") if w.strip()}


def curation(clu, noise_ids, *, quality=None, train_quality="", explain_quality="", train_ids="",
             explain_ids="", explain_rest=False, dot_train=None):
    """Which clusters train the net and which are explained, from the curator's marks.  Returns
    (train, explain, untouched): sorted tuples of cluster ids, or (None, (), ()) when nothing was asked
    (every kept cluster trains, only the noise is explained).  `quality` is read_cli()'s dict; the
    *_quality arguments are comma lists of its values ('good', 'messy', ...), the *_ids comma lists of
    cluster ids and ranges ('2,5,10-14'); dot_train the clusters whose Klusters quality dot passed (they
    train unless marked to be explained -- a mark is the curator's word over the dot's);
    explain_rest explains every cluster that does not train.  A cluster may not both train
    and be explained.  Untouched clusters keep their spikes but are no class: a messy cluster's spike
    that holds one of them is left unexplained (or named by the residual-checked units it does hold)."""
    tq, eq = _words(train_quality), _words(explain_quality)
    ti, ei = _ids(train_ids), _ids(explain_ids)
    dt = {int(c) for c in dot_train} if dot_train is not None else None
    if not (tq or eq or ti or ei or explain_rest or dt is not None):
        return None, (), ()
    if (tq or eq) and quality is None:
        raise ValueError("--train-quality / --explain-quality need the stage's .cli (save the clustering in Klusters "
                         "with Quality set on its units)")
    clu = np.asarray(clu, np.int64)
    present = [int(c) for c in np.unique(clu[fu.kept_mask(clu, noise_ids)])]
    q = quality or {}
    train = {c for c in present if c in ti or (tq and q.get(c, "") in tq)}
    explain = {c for c in present if c in ei or (eq and q.get(c, "") in eq)}
    if dt is not None:                                   # the dot's picks, less the ones marked to explain
        train |= (dt & set(present)) - explain
    elif not (tq or ti):                                 # only the messy ones named: the rest trains
        train = set(present) - explain
    if explain_rest:
        explain |= set(present) - train
    both = train & explain
    if both:
        raise ValueError(f"clusters both train and are explained: {sorted(both)[:10]}")
    missing = (set(ti) | set(ei)) - set(present)
    if missing:
        raise ValueError(f"clusters named but not in the stage (or noise / reserved): {sorted(missing)[:10]}")
    if not train:
        raise ValueError("no cluster left to train the net")
    untouched = set(present) - train - explain
    return tuple(sorted(train)), tuple(sorted(explain)), tuple(sorted(untouched))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Explain the spikes outside the kept units with a CNN trained per block on sums of the "
                    "block's clean spikes; an answer counts only when subtracting the named units leaves a "
                    "residual as small as a kept spike's own.  Kept spikes are not touched.  Needs fiber-kit[cnn].")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    nio.add_clu_args(ap, method_default="stderiv", stage_default="fiber_session", stage_dest="clu_stage",
                     stage_alias=None)
    ap.add_argument("--res-variant", default="", help="pin the .res variant ('' = the shared .res)")
    ap.add_argument("--signal", default="", help="the filtered recording (default <base>.fil)")
    ap.add_argument("--noise-ids", default="0,1", help="clusters whose spikes are explained (default 0,1)")
    ap.add_argument("--doubtful", choices=("auto", "off"), default="auto",
                    help="auto (default): the input stage's doubtful clusters are explained too and give no class")
    ap.add_argument("--block-min", type=float, default=30.0, help="minutes per block: one net per block (default 30)")
    ap.add_argument("--block-step", type=float, default=0.0,
                    help="minutes between overlapping blocks: one net per step, trained on the --block-min minutes "
                         "centered on it, so a detection is judged by the net centered nearest it (0: no overlap, "
                         "step = --block-min); --blocks then counts steps")
    ap.add_argument("--blocks", default="", help="run only these 0-based blocks, e.g. 0-2,7 (default all)")
    ap.add_argument("--min-n", type=int, default=30, help="spikes a kept unit needs in a block to be a class")
    ap.add_argument("--equiv-cos", type=float, default=0.97,
                    help="units whose templates are at least this alike are one class, named as the largest")
    ap.add_argument("--steps", type=int, default=3000, help="training steps per block (default 3000)")
    ap.add_argument("--batch", type=int, default=64, help="windows per training step (default 64)")
    ap.add_argument("--width", type=int, default=64, help="channels of the net's hidden layers (default 64)")
    ap.add_argument("--thr", type=float, default=0.7, help="output probability a class must reach (default 0.7)")
    ap.add_argument("--resid-q", type=float, default=0.95,
                    help="an answer is clean within this quantile of the kept spikes' own residual (default 0.95)")
    ap.add_argument("--on-dt", type=float, default=3.0, help="samples a class may be off the detection and be on it")
    ap.add_argument("--calib-n", type=int, default=400, help="kept spikes per block the residual bound is measured on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--one-as", choices=("cluster", "units", "assign"), default="cluster",
                    help="one-unit spikes: one new cluster (default), one new cluster per unit, or into the unit")
    ap.add_argument("--collision-as", choices=("unit", "cluster"), default="unit",
                    help="collisions: into the unit on the detection (default) or one new cluster")
    ap.add_argument("--accept-p", type=float, default=0.0,
                    help="hierarchy: put one-unit and collision spikes the net named with p1 >= this straight under "
                         "their unit, as a child of it, instead of under the collision cluster (0: off; 0.9 kept "
                         "90-96%% of what the curator accepted on 0316 group 7)")
    ap.add_argument("--accept-min-n", type=int, default=500,
                    help="--accept-p only for units of at least this many spikes (default 500)")
    ap.add_argument("--tidy", default="none", choices=("none", "core", "resid", "both"),
                    help="clean the training units first with Klusters' Split Off Spurious Spikes (core) and/or "
                         "Strip Residual Outliers (resid), on the .spk Klusters shows: what they take out is no class "
                         "example and is explained like the noise -- named as its own unit, it stays where it was; "
                         "unexplained, a 'spurious' / 'outlier' child of its unit in the hierarchy (default none)")
    ap.add_argument("--tidy-k", type=float, default=3.0,
                    help="--tidy resid: both tails at median + k * 1.4826 MAD (Klusters' default 3)")
    ap.add_argument("--skip-rejected", default="auto", choices=("auto", "off"),
                    help="auto (default): spikes an earlier fiber-cnn run named (one-unit, collision, shadow) and "
                         "the curator then put in a noise cluster are not explained again -- read from the run whose "
                         "output the input stage curates (its .tsv manifest, and its .rejected.tsv, carried from "
                         "round to round); the list is written as <out>.rejected.tsv.  off: explain them again")
    ap.add_argument("--rejected-from", action="append", default=[],
                    help="also skip what this earlier manifest (.tsv) or .rejected.tsv names, if in a noise cluster "
                         "now (repeatable)")
    ap.add_argument("--children", type=int, default=1, choices=(0, 1),
                    help="1 (default) = also write the stage as a hierarchy under <out-tag>_h: every explained "
                         "detection under one new collision cluster, a child per kind and unit (and one for the "
                         "shadows), to move onto their units in Klusters; 0 = the flat .clu only")
    ap.add_argument("--out-tag", default=None, help="output stage tag (default <clu-stage>_cnn)")
    g = ap.add_argument_group("curated input", "train on the units you marked good, explain the ones you marked "
                              "messy; marks are the Quality field Klusters saves in the stage's .cli")
    g.add_argument("--train-quality", default="", help="comma list of Quality values whose units train the net, "
                   "e.g. good (default: every kept unit trains)")
    g.add_argument("--explain-quality", default="", help="comma list of Quality values whose units' spikes are "
                   "explained, e.g. messy,mua")
    g.add_argument("--train-ids", default="", help="comma list / ranges of clusters that train (with or instead of "
                   "--train-quality)")
    g.add_argument("--explain-ids", default="", help="comma list / ranges of clusters to explain")
    g.add_argument("--explain-rest", action="store_true", help="explain every unit that does not train")
    g.add_argument("--auto-quality", nargs="?", const="green", default="", choices=("", "green", "yellow", "orange"),
                   help="no marks needed: units whose quality dot is green (or the color given) train, every other "
                        "unit is explained (--train-dot green --explain-rest); a .cli, when there is one, still "
                        "decides (good trains, messy is explained)")
    g.add_argument("--train-dot", default="", choices=("", "green", "yellow", "orange"),
                   help="units whose Klusters quality dot is this color or better train (green: residual "
                        "variance under 0.12); marks and ids add to it, an explain mark takes a unit out")
    g.add_argument("--dot-levels", default="0.12,0.27,0.52",
                   help="the dot's yellow, orange and red thresholds (Klusters' defaults, for stderiv_C5)")
    g.add_argument("--dot-n", type=int, default=1000, help="spikes per unit the dot is measured on, spread over "
                   "the session (default 1000)")
    g.add_argument("--spk", default="", help="the .spk the dot is measured on (default: the method's, the one "
                   "Klusters shows)")
    g.add_argument("--cli", default="", help="the cluster-information file (default: the input stage's .cli)")
    try:
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-cnn")
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    _jax()                                                 # fail early, with the install line

    cfg = sy.resolve_session_params(a.base, a.elec, verbose=False, require=("channels", "ntotal", "nsamp", "sr"))
    base = cfg["base"]; NS = int(cfg["nsamp"]); sr = float(cfg["sr"])
    peak = int(cfg["peak"]) if cfg.get("peak") is not None else NS // 2
    res = nio.read_res_at(base, a.elec, variant=a.res_variant) if a.res_variant else nio.read_res(base, a.elec)
    res = np.asarray(res, np.int64)
    n = res.size
    _, clu = nio.resolve_clu(a, base, a.elec, n_spikes=n, stage_dest="clu_stage")
    clu = np.asarray(clu, np.int64)
    if clu.size != n:
        raise SystemExit(f"fiber-cnn: the .clu holds {clu.size:,} spikes, the .res {n:,}")
    sig = a.signal or f"{base}.fil"
    if not os.path.exists(sig):
        raise SystemExit(f"fiber-cnn: needs the filtered recording: {sig} not found (--signal)")
    mm = nio.open_signal(sig, int(cfg["ntotal"]))
    read_raw = fd.memmap_reader(mm, cfg["channels"])
    noise_ids = fu._id_list(a.noise_ids)
    bin_ids = tuple(noise_ids)                              # the noise clusters a curator deletes into
    dbt = fdb.read(base, a.elec, a.clu_method, a.clu_stage) if a.doubtful == "auto" else None
    if dbt:
        dbt, stale = fdb.fresh(dbt, clu)
        if stale:
            log(f"[cnn] {len(stale)} doubtful entries no longer match their cluster's size (the stage was edited, "
                f"e.g. in Klusters): not doubtful any more -- {', '.join(map(str, stale[:12]))}"
                + (" ..." if len(stale) > 12 else ""))
    if dbt:
        present = set(np.unique(clu).tolist())
        dids = tuple(sorted(c for c in dbt if c in present and c not in noise_ids))
        log(f"[cnn] {len(dids)} doubtful clusters of '{a.clu_stage}' "
            f"({int(np.isin(clu, dids).sum()):,} spikes) are explained, not used as classes")
        noise_ids = tuple(noise_ids) + dids
    cli_path = a.cli or nio.session_path(base, "cli", a.elec, variant=a.clu_method, tag=a.clu_stage)
    quality = read_cli(cli_path, a.elec) if os.path.exists(cli_path) else None
    if a.auto_quality:
        a.train_dot = a.train_dot or a.auto_quality
        a.explain_rest = True
        if quality is not None:
            a.train_quality = a.train_quality or "good"
            a.explain_quality = a.explain_quality or "messy"
    if quality is None and (a.train_quality or a.explain_quality) and a.train_dot:
        log(f"[cnn] no {os.path.basename(cli_path)}: --train-quality / --explain-quality ignored, the dot decides")
        a.train_quality = a.explain_quality = ""
    elif quality is not None and (a.train_quality or a.explain_quality):
        log(f"[cnn] marks from {os.path.basename(cli_path)}: "
            + ", ".join(f"{q or '(none)'} {sum(1 for v in quality.values() if v == q)}" for q in sorted(set(quality.values()))))
    dots, dot_train = {}, None
    if a.train_dot:
        levels = tuple(float(x) for x in a.dot_levels.split(","))
        if len(levels) != 3 or list(levels) != sorted(levels):
            raise UsageError(f"fiber-cnn: --dot-levels wants three rising thresholds, not {a.dot_levels}")
        spk_path = a.spk or nio.method_spk_path(base, a.elec, a.clu_method)[0]
        if not spk_path or not os.path.exists(spk_path):
            raise SystemExit(f"fiber-cnn: --train-dot needs the .spk Klusters shows for '{a.clu_method}' (--spk)")
        spk = nio.open_spk_file(spk_path, NS, len(cfg["channels"]))
        nio.check_spk_count(n, spk, spk_path, NS, len(cfg["channels"]))
        units = np.unique(clu[fu.kept_mask(clu, noise_ids)])
        dots = cluster_dots(spk, clu, units, n=a.dot_n, levels=levels)
        ok_c = DOT_COLOURS[:DOT_COLOURS.index(a.train_dot) + 1]
        dot_train = {c for c, (_, col, _) in dots.items() if col in ok_c}
        cnt = {col: sum(1 for v in dots.values() if v[1] == col) for col in DOT_COLOURS + ("",)}
        log(f"[cnn] quality dot ({os.path.basename(spk_path)}, <= {a.dot_n} spikes a unit): "
            + "  ".join(f"{col or 'no value'} {k}" for col, k in cnt.items() if k)
            + f" -> {len(dot_train)} train")
    try:
        train_ids, explain_ids, untouched = curation(
            clu, noise_ids, quality=quality, train_quality=a.train_quality, explain_quality=a.explain_quality,
            train_ids=a.train_ids, explain_ids=a.explain_ids, explain_rest=a.explain_rest, dot_train=dot_train)
    except ValueError as e:
        raise SystemExit(f"fiber-cnn: {e} ({os.path.basename(cli_path)})") from None
    curated = None
    if train_ids is not None:
        def nsp(ids):
            return int(np.isin(clu, list(ids)).sum())
        log(f"[cnn] curated: {len(train_ids)} units train ({nsp(train_ids):,} spikes), {len(explain_ids)} are "
            f"explained ({nsp(explain_ids):,}), {len(untouched)} left as they are ({nsp(untouched):,}, no class)")
        role = {**dict.fromkeys(train_ids, "train"), **dict.fromkeys(explain_ids, "explain"),
                **dict.fromkeys(untouched, "untouched")}
        curated = [(c, role[c], int((clu == c).sum()), dots.get(c, (float("nan"), ""))[0],
                    dots.get(c, (0, ""))[1], (quality or {}).get(c, "")) for c in sorted(role)]
        noise_ids = tuple(noise_ids) + explain_ids
    todo = np.isin(clu, list(noise_ids))
    rejected = np.zeros(n, bool)
    if a.skip_rejected != "off" or a.rejected_from:
        srcs = []
        if a.skip_rejected != "off":
            for man_p, rej_p in prior_manifests(base, a.elec, a.clu_method, a.clu_stage):
                srcs += [(man_p, REJECT_KINDS), (rej_p, None)]
        for p_ in a.rejected_from:
            srcs.append((p_, None if p_.endswith(".rejected.tsv") else REJECT_KINDS))
        rejected, rrep = rejected_rows(res, clu, bin_ids, srcs)
        for p_, (nr, nh, why) in rrep.items():
            log(f"[cnn] {os.path.basename(p_)}: " + (f"not used -- {why}" if why else
                f"{nh:,} of its {nr:,} spikes are in {'/'.join(map(str, bin_ids))} now: turned down, not explained"))
        if not rrep and a.skip_rejected != "off":
            log(f"[cnn] no earlier fiber-cnn manifest for stage '{a.clu_stage}': nothing turned down to skip")
        todo &= ~rejected
    kept = fu.kept_mask(clu, noise_ids) if train_ids is None else np.isin(clu, list(train_ids))
    tidy = np.zeros(n, np.int8)
    tidy_per = {}
    if a.tidy != "none":
        tspk = a.spk or nio.method_spk_path(base, a.elec, a.clu_method)[0]
        if not tspk or not os.path.exists(tspk):
            raise SystemExit(f"fiber-cnn: --tidy needs the .spk Klusters shows for '{a.clu_method}' (--spk)")
        tsp = nio.open_spk_file(tspk, NS, len(cfg["channels"]))
        nio.check_spk_count(n, tsp, tspk, NS, len(cfg["channels"]))
        L = max(1, int(round(a.block_min * 60 * sr)))
        tidy, tidy_per = tidy_units(tsp, clu, np.unique(clu[kept]), res, L, sr, how=a.tidy, k=a.tidy_k, log=log)
        t = tidy > 0
        top = sorted(tidy_per.items(), key=lambda kv: -sum(kv[1]))[:6]
        log(f"[cnn] tidy ({a.tidy}, {os.path.basename(tspk)}): {int((tidy == 1).sum()):,} past the core cut, "
            f"{int((tidy == 2).sum()):,} residual outliers, of {int(kept.sum()):,} spikes in {len(tidy_per)} units "
            f"-> no class examples, explained | most from " + ", ".join(f"{c} ({cc + rr:,})" for c, (cc, rr) in top))
        todo |= t
    tag = a.out_tag or (f"{a.clu_stage}_cnn" if a.clu_stage else "cnn")
    jax, _, _ = _jax()
    log(f"[cnn] {os.path.basename(base)} group {a.elec}: {n:,} spikes, stage '{a.clu_stage}' | "
        f"{int(kept.sum()):,} in {len(np.unique(clu[kept]))} kept units, {int(todo.sum()):,} to explain | "
        f"{os.path.basename(sig)}, {NS} samples, peak {peak} | JAX on {device_line(jax)}")
    u = cnn(read_raw, res, clu, NS, peak, sr, todo=todo, noise_ids=noise_ids, n_samples=mm.shape[0],
            block_min=a.block_min, block_step=a.block_step or None, blocks=fu._block_set(a.blocks), min_n=a.min_n, equiv_cos=a.equiv_cos,
            steps=a.steps, batch=a.batch, width=a.width, thr=a.thr, resid_q=a.resid_q, on_dt=a.on_dt,
            calib_n=a.calib_n, seed=a.seed, log=log, train_ids=train_ids, exclude=tidy > 0)
    tidy_out = None
    if a.tidy != "none":
        t = tidy > 0
        vouch = t & (u["kind"] == ONE) & (u["k1"] == clu)
        tidy_out = {c: dict(vouched=int((vouch & (clu == c)).sum()),
                            **{KIND_NAMES[k]: int((t & ~vouch & (clu == c) & (u["kind"] == k)).sum())
                               for k in (ONE, COLLISION, SHADOW, UNEXPLAINED)}) for c in tidy_per}
        u["kind"][vouch] = NONE                         # named as its own unit: it stays where it was
        log(f"[cnn] tidy: of {int(t.sum()):,} spikes taken out, {int(vouch.sum()):,} named as their own unit "
            f"(stay), {int((t & (u['kind'] == ONE)).sum()):,} as another unit, "
            f"{int((t & (u['kind'] == COLLISION)).sum()):,} collisions, {int((t & (u['kind'] == SHADOW)).sum()):,} "
            f"shadows, {int((t & (u['kind'] == UNEXPLAINED)).sum()):,} unexplained (stay in their unit)")
    done = u["kind"] != NONE
    nd = max(1, int(done.sum()))
    log("[cnn] " + "  ".join(f"{KIND_NAMES[k]} {int((u['kind'] == k).sum()):,} ({(u['kind'] == k).sum() / nd:.1%})"
                             for k in (ONE, COLLISION, SHADOW, UNEXPLAINED)) + f"  of {int(done.sum()):,} explained")
    new, ids = relabel(clu, u, one_as=a.one_as, collision_as=a.collision_as)
    path = nio.write_clu(base, a.elec, new, variant=a.clu_method, tag=tag)
    if dbt is not None:
        fdb.write(base, a.elec, a.clu_method, tag, fdb.carry(dbt, new))
    man = write_manifest(nio.session_path(base, "cnn", a.elec, variant=a.clu_method, tag=tag) + ".tsv", res, u)
    where = {"cluster": f"one-unit spikes -> cluster {ids['one']}",
             "units": f"one-unit spikes -> clusters {ids['one'] + 3}.. (one per unit)",
             "assign": "one-unit spikes -> their unit"}[a.one_as]
    cw = "collisions -> the unit on the detection" if a.collision_as == "unit" else f"collisions -> {ids['collision']}"
    log(f"[cnn] wrote {os.path.basename(path)}: {int((new != clu).sum()):,} spikes left the noise | {where}, "
        f"{cw}, shadows -> {ids['shadow']}; unexplained keep their label")
    log(f"[cnn] wrote {os.path.basename(man)}")
    if rejected.any() or a.skip_rejected != "off":
        rpath = nio.session_path(base, "cnn", a.elec, variant=a.clu_method, tag=tag) + ".rejected.tsv"
        with nio.atomic_write(rpath, "w") as f:
            f.write("row\tres\n")
            for r_ in np.flatnonzero(rejected):
                f.write(f"{int(r_)}\t{int(res[r_])}\n")
        log(f"[cnn] wrote {os.path.basename(rpath)} ({int(rejected.sum()):,} spikes turned down so far: the next "
            f"round skips them while they stay in the noise)")
    if tidy_out is not None:
        tpath = nio.session_path(base, "cnn", a.elec, variant=a.clu_method, tag=tag) + ".tidy.tsv"
        with nio.atomic_write(tpath, "w") as f:
            f.write("cluster\tspikes\tcore_cut\tresidual\tvouched\tone\tcollision\tshadow\tunexplained\n")
            for c, (cc, rr) in sorted(tidy_per.items()):
                o = tidy_out[c]
                f.write(f"{c}\t{int((clu == c).sum())}\t{cc}\t{rr}\t{o['vouched']}\t{o['one']}\t{o['collision']}\t"
                        f"{o['shadow']}\t{o['unexplained']}\n")
        log(f"[cnn] wrote {os.path.basename(tpath)} (per unit: what --tidy took out and what became of it)")
    if curated is not None:
        cpath = nio.session_path(base, "cnn", a.elec, variant=a.clu_method, tag=tag) + ".curation.tsv"
        with nio.atomic_write(cpath, "w") as f:
            f.write("cluster\trole\tspikes\tdot\tcolour\tquality\n")
            for c, r, k, v, col, q in curated:
                f.write(f"{c}\t{r}\t{k}\t{'' if not np.isfinite(v) else f'{v:.4f}'}\t{col}\t{q}\n")
        big = sorted((r for r in curated if r[1] != "train" and r[4] and r[4] != "green"), key=lambda r: -r[2])[:8]
        log(f"[cnn] wrote {os.path.basename(cpath)} (each unit's role, dot and mark)"
            + ("; largest units not training: " + ", ".join(f"{c} ({k:,}, {col} {v:.2f})" for c, _, k, v, col, _ in big)
               if big else ""))
    if a.children:
        htag = f"{tag}_h"
        clc_in = nio.session_path(base, "clc", a.elec, variant=a.clu_method, tag=a.clu_stage) if a.clu_stage else ""
        child_in = None
        if clc_in and os.path.exists(clc_in):
            _, child_in = nio.read_clu_file(clc_in)
            child_in = np.asarray(child_in, np.int64)
            if child_in.size != n or not fuc.check_nesting(clu, child_in):
                log(f"[cnn] {os.path.basename(clc_in)} does not fit the input .clu -- its children are not carried")
                child_in = None
            else:
                log(f"[cnn] the input is a hierarchy: kept and unexplained spikes keep their child of "
                    f"{os.path.basename(clc_in)}")
        acc = accepted(clu, u, a.accept_p, a.accept_min_n)
        if a.accept_p > 0:
            log(f"[cnn] accepted onto their unit (p1 >= {a.accept_p}, unit >= {a.accept_min_n} spikes): "
                f"{int(acc.sum()):,} of {int(np.isin(u['kind'], (ONE, COLLISION)).sum()):,} one-unit and collision spikes")
        tid = np.where((tidy > 0) & (u["kind"] == UNEXPLAINED), tidy, 0) if a.tidy != "none" else None
        parent, child, clp, table, P = build_children(clu, u, child_in, acc, tid)
        if not fuc.check_nesting(parent, child):                     # cannot happen; refuse rather than write
            raise SystemExit("fiber-cnn: a child spans two parents -- nothing written under " + htag)
        paths = [nio.write_clu_file(nio.session_path(base, t, a.elec, variant=a.clu_method, tag=htag), ids)
                 for t, ids in (("clu", parent), ("clc", child), ("clp", clp))]
        if dbt is not None:
            fdb.write(base, a.elec, a.clu_method, htag, fdb.carry(dbt, parent))
        tpath = nio.session_path(base, "cnn", a.elec, variant=a.clu_method, tag=htag) + ".children.tsv"
        with nio.atomic_write(tpath, "w") as f:
            f.write("child\tparent\tkind\tunit\tspikes\n")
            for ch, kind, k, nsp in table:
                f.write(f"{ch}\t{k if kind.endswith('accepted') or kind in TIDY_KINDS.values() else P}\t{kind}\t"
                        f"{'' if k < 0 else k}\t{nsp}\n")
        nk = {kn: sum(1 for t in table if t[1] == kn) for kn in ("one", "collision", "shadow")}
        nacc = sum(t[3] for t in table if t[1].endswith("accepted"))
        if nacc:
            log(f"[cnn] {nacc:,} accepted spikes are children of their unit (kinds 'one accepted' / 'collision "
                f"accepted' in the children table): move them back to {P} in Klusters to undo")
        log(f"[cnn] wrote {', '.join(os.path.basename(x) for x in paths)}: {sum(t[3] for t in table):,} explained "
            f"spikes under collision cluster {P} as {len(table)} children ({nk['one']} one-unit, "
            f"{nk['collision']} collision, {nk['shadow']} shadow; ids {fuc.FREE_CHILD_BASE}..) | "
            f"{os.path.basename(tpath)} names them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
