#!/usr/bin/env python3
"""
fiber_cnn.py -- explain the spikes outside the kept units with a small CNN trained, per block, on
synthetic sums of the block's own clean spikes, and accept an answer only when subtracting the
units it names leaves a residual as small as a kept spike's own.
==================================================================================================

The question is the one fiber-unmix answers: which kept units, at which lags, make up the window of
a detection in the noise cluster (0, 1 and the doubtful clusters by default)?  The answer here
comes from a network that learnt it from examples instead of a greedy pursuit.

Per block of --block-min minutes of the .fil:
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
  shadow       residual clean, but no class on the detection (a flank of a neighbour)
  unexplained  nothing named, or the residual not clean
The .clu: one-unit spikes go to one new cluster (--one-as cluster, default), one new cluster per
unit (units), or into the unit (assign); collisions into the unit on the detection (--collision-as
unit, default) or one new cluster; shadows to one new cluster; unexplained keep their label.  Kept
spikes are never moved.  The manifest <base>.cnn.<method>.<g>.<out>.tsv holds every explained row.
With --children 1 (default) the stage is also written as a hierarchy under <out>_h (.clu/.clc/.clp):
every explained detection under ONE new collision cluster, as a child per kind and unit (the one-unit
spikes named for unit k; the collisions whose first unit is k) and one child for the shadows, to
look at and move onto their units in Klusters; <base>.cnn.<method>.<g>.<out>_h.children.tsv names
each child.

Needs JAX and optax: pip install "fiber-kit[cnn]" (CPU), "fiber-kit[cnn-gpu]" (NVIDIA GPU, CUDA 13
driver) or "fiber-kit[cnn-gpu-cuda12]" (CUDA 12 driver).

Reference (0312 group 8, minutes 186-196, 18 known units, analysis/cnn-collision): on added pairs
the net found both spikes in 80 % (fiber-unmix 54 %) at fewer wrong extras (24 % vs 32 %); single
spikes 85-90 % vs 87 %.
"""
import argparse
import os
import sys
import time

import numpy as np

try:
    from . import fiber_deconv as fd
    from . import fiber_doubtful as fdb
    from . import fiber_unmix as fu
    from . import fiber_unmix_children as fuc
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:
    import fiber_deconv as fd
    import fiber_doubtful as fdb
    import fiber_unmix as fu
    import fiber_unmix_children as fuc
    import neuro_io as nio
    import session_yaml as sy

NONE, ONE, COLLISION, SHADOW, UNEXPLAINED = 0, 1, 2, 3, 5
KIND_NAMES = {NONE: "none", ONE: "one", COLLISION: "collision", SHADOW: "shadow", UNEXPLAINED: "unexplained"}
WIN = 128                         # samples in a window the net sees
DIL = (1, 2, 4, 8, 1, 2, 4, 8)
MANIFEST_COLS = ("row", "res", "block", "kind", "k1", "dt1", "p1", "k2", "dt2", "p2", "k3", "dt3", "p3",
                 "n_net", "resid", "resid_max")


def _jax():
    # JAX reserves 75 % of the GPU's memory at its first use; fiber-cnn needs a few hundred MB, and a CuPy
    # stage of another run on the same card would be left short.  Allocate on demand unless the caller
    # chose otherwise (set before jax is imported: it reads the variable then).
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    try:
        import jax
        import jax.numpy as jnp
        import optax
    except ImportError:
        raise SystemExit("fiber-cnn needs JAX and optax: `fk install gpu --only cnn` installs the build for "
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
    # one class per group of alike templates (average linkage on the noise-scaled cosine)
    V = np.stack([(meds[c] / sd).ravel() for c in units])
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    if len(units) > 1:
        from scipy.cluster.hierarchy import fcluster, linkage
        grp = fcluster(linkage(V, method="average", metric="cosine"), t=1.0 - equiv_cos, criterion="distance")
    else:
        grp = np.ones(1, int)
    size = {c: int((clu[rk] == c).sum()) for c in units}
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
    for i in range(steps):
        x, y = make_batch(rng, D, batch)
        p, st, l = step(p, st, jnp.asarray(x), jnp.asarray(y))
        run.append(float(l))
    if log:
        log(f"[cnn]   trained {steps} steps x {batch} in {time.time() - t0:.0f}s, loss {np.mean(run[-200:]):.4f} "
            f"(first 200 {np.mean(run[:200]):.4f})")
    return p


def infer(p, D, read_raw, times, batch=512):
    """The net's per-sample class probabilities (n, WIN, K) for windows centred on `times`."""
    jax, jnp, _ = _jax()
    f = jax.jit(lambda x: jax.nn.sigmoid(forward(p, x)))
    out = []
    for i in range(0, len(times), batch):
        X = np.stack([read_raw(int(t) - WIN // 2, int(t) + WIN // 2) for t in times[i:i + batch]]) / D["sd"]
        out.append(np.asarray(f(jnp.asarray(X.astype(np.float32)))))
    return np.concatenate(out) if out else np.zeros((0, WIN, len(D["classes"])), np.float32)


def decode(o, thr, reach):
    """[(class, time relative to the window centre, probability)] for one window's output (WIN, K)."""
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
    """Noise-unit mean square of the window Xw (WIN, C; already in noise units) over the centre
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
    nsamp, peak = D["nsamp"], D["peak"]
    reach = WIN // 4 + peak // 2
    # calibration on kept spikes: what the check leaves on a spike the net does know
    oc = infer(p, D, read_raw, res[rows_calib])
    cal = []
    for i, r in enumerate(rows_calib):
        Xw = read_raw(int(res[r]) - WIN // 2, int(res[r]) + WIN // 2) / D["sd"]
        named = [z for z in decode(oc[i], thr, reach) if abs(z[1]) <= on_dt] or decode(oc[i], thr, reach)[:1]
        if named:
            cal.append(residual(D, Xw, named, nsamp, peak))
    bound = float(np.quantile(cal, resid_q)) if len(cal) >= 20 else float("inf")
    o = infer(p, D, read_raw, res[rows_todo])
    out = []
    for i, r in enumerate(rows_todo):
        Xw = read_raw(int(res[r]) - WIN // 2, int(res[r]) + WIN // 2) / D["sd"]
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
        out.append((kind, [(D["classes"][k], dt, pr) for k, dt, pr in named], rr, bound, len(cal), n_net))
    return out


# ─────────────────────────────── the stage ───────────────────────────────

def cnn(read_raw, res, clu, nsamp, peak, sr, *, todo, noise_ids=(0, 1), n_samples=None, block_min=30.0,
        blocks=None, min_n=30, equiv_cos=0.97, steps=3000, batch=64, width=64, thr=0.7, resid_q=0.95,
        on_dt=3.0, calib_n=400, seed=0, log=None):
    """Explain the rows `todo` (res in any order: rows out of time order, as a realign leaves a few, are
    sorted for the work and the answer given back in the caller's order).  Returns per-row arrays kind, block, k1..k3, dt1..dt3, p1..p3, n_net (units
    the net named before the residual check), resid, resid_max (NONE / -1 / nan where not explained) and
    `blocks`, one dict per block."""
    res = np.asarray(res, np.int64)
    clu = np.asarray(clu, np.int64)
    todo = np.asarray(todo, bool)
    o = np.argsort(res, kind="stable")
    if np.array_equal(o, np.arange(len(res))):
        return _cnn_sorted(read_raw, res, clu, nsamp, peak, sr, todo=todo, noise_ids=noise_ids, n_samples=n_samples,
                           block_min=block_min, blocks=blocks, min_n=min_n, equiv_cos=equiv_cos, steps=steps,
                           batch=batch, width=width, thr=thr, resid_q=resid_q, on_dt=on_dt, calib_n=calib_n,
                           seed=seed, log=log)
    # a realign leaves a few rows out of time order: the work is done in time order, the answer is
    # given back in the caller's row order
    u = _cnn_sorted(read_raw, res[o], clu[o], nsamp, peak, sr, todo=todo[o], noise_ids=noise_ids, n_samples=n_samples,
                    block_min=block_min, blocks=blocks, min_n=min_n, equiv_cos=equiv_cos, steps=steps, batch=batch,
                    width=width, thr=thr, resid_q=resid_q, on_dt=on_dt, calib_n=calib_n, seed=seed, log=log)
    out = {}
    for key, v in u.items():
        if isinstance(v, np.ndarray) and v.shape[:1] == (len(res),):
            w = np.empty_like(v)
            w[o] = v
            out[key] = w
        else:
            out[key] = v
    return out


def _cnn_sorted(read_raw, res, clu, nsamp, peak, sr, *, todo, noise_ids, n_samples, block_min, blocks, min_n,
                equiv_cos, steps, batch, width, thr, resid_q, on_dt, calib_n, seed, log):
    log = log or (lambda s: None)
    n = len(res)
    kept = fu.kept_mask(clu, noise_ids)
    n_samples = int(n_samples if n_samples is not None else res.max() + 4 * nsamp)
    L = max(1, int(round(block_min * 60 * sr)))
    nb = max(1, int(np.ceil(n_samples / L)))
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
        rows = np.where((res >= b * L) & (res < (b + 1) * L))[0]
        rt = rows[todo[rows]]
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
        for r, (kind, named, rr, bound, ncal, n_net) in zip(rt, got):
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


def build_children(clu, u):
    """The stage as a hierarchy: every explained detection (one, collision, shadow) under ONE new parent,
    the collision cluster, as a child per kind and unit -- the one-unit spikes named for unit k, the
    collisions whose first unit (the one on the detection) is k -- and one child for the shadows.  Kept
    and unexplained spikes keep their cluster as their self child.  Returns (parent, child, clp, table)
    with table [(child id, kind, unit or -1, spikes)].  Numbering as fiber-unmix-children (hierarchyfiles.h):
    a parent's self child is p + 10000, other children 20000 and up; parents must be below 10000."""
    clu = np.asarray(clu, np.int64)
    ordinary = clu[~fuc.is_reserved(clu)]
    top = int(ordinary.max()) if ordinary.size else 1
    P = max(top, 1) + 1
    if P >= fuc.SELF_CHILD_BASE:
        raise ValueError(f"cluster ids reach {top}: a new parent must be below {fuc.SELF_CHILD_BASE}; renumber the stage first")
    parent = clu.copy()
    expl = np.isin(u["kind"], (ONE, COLLISION, SHADOW))
    parent[expl] = P
    bad = np.unique(parent[(parent >= fuc.SELF_CHILD_BASE) & ~fuc.is_reserved(parent)])
    if bad.size:
        raise ValueError(f"parent ids of {fuc.SELF_CHILD_BASE} and above cannot carry a child layer "
                         f"({bad.size} of them, from {int(bad[0])}); renumber the stage first")
    child = fuc.self_child(parent)
    table, nxt = [], fuc.FREE_CHILD_BASE
    for kind in (ONE, COLLISION):
        m = u["kind"] == kind
        for k in np.unique(u["k1"][m]):
            rows = m & (u["k1"] == k)
            child[rows] = nxt
            table.append((nxt, KIND_NAMES[kind], int(k), int(rows.sum())))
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


def device_line(jax):
    """'GPU 0: NVIDIA RTX PRO 6000 Blackwell ...' or 'CPU', for the startup line."""
    d = jax.devices()[0]
    if d.platform == "cpu":
        return "CPU"
    kind = getattr(d, "device_kind", "") or d.platform
    n = len(jax.devices())
    return f"{d.platform.upper()} {d.id}: {kind}" + (f" (1 of {n})" if n > 1 else "")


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
    ap.add_argument("--children", type=int, default=1, choices=(0, 1),
                    help="1 (default) = also write the stage as a hierarchy under <out-tag>_h: every explained "
                         "detection under one new collision cluster, a child per kind and unit (and one for the "
                         "shadows), to move onto their units in Klusters; 0 = the flat .clu only")
    ap.add_argument("--out-tag", default=None, help="output stage tag (default <clu-stage>_cnn)")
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
        raise SystemExit(f"the .clu holds {clu.size:,} spikes, the .res {n:,}")
    sig = a.signal or f"{base}.fil"
    if not os.path.exists(sig):
        raise SystemExit(f"fiber-cnn needs the filtered recording: {sig} not found (--signal)")
    mm = nio.open_signal(sig, int(cfg["ntotal"]))
    read_raw = fd.memmap_reader(mm, cfg["channels"])
    noise_ids = fu._id_list(a.noise_ids)
    dbt = fdb.read(base, a.elec, a.clu_method, a.clu_stage) if a.doubtful == "auto" else None
    if dbt:
        present = set(np.unique(clu).tolist())
        dids = tuple(sorted(c for c in dbt if c in present and c not in noise_ids))
        log(f"[cnn] {len(dids)} doubtful clusters of '{a.clu_stage}' "
            f"({int(np.isin(clu, dids).sum()):,} spikes) are explained, not used as classes")
        noise_ids = tuple(noise_ids) + dids
    todo = np.isin(clu, list(noise_ids))
    kept = fu.kept_mask(clu, noise_ids)
    tag = a.out_tag or (f"{a.clu_stage}_cnn" if a.clu_stage else "cnn")
    jax, _, _ = _jax()
    log(f"[cnn] {os.path.basename(base)} group {a.elec}: {n:,} spikes, stage '{a.clu_stage}' | "
        f"{int(kept.sum()):,} in {len(np.unique(clu[kept]))} kept units, {int(todo.sum()):,} to explain | "
        f"{os.path.basename(sig)}, {NS} samples, peak {peak} | JAX on {device_line(jax)}")
    u = cnn(read_raw, res, clu, NS, peak, sr, todo=todo, noise_ids=noise_ids, n_samples=mm.shape[0],
            block_min=a.block_min, blocks=fu._block_set(a.blocks), min_n=a.min_n, equiv_cos=a.equiv_cos,
            steps=a.steps, batch=a.batch, width=a.width, thr=a.thr, resid_q=a.resid_q, on_dt=a.on_dt,
            calib_n=a.calib_n, seed=a.seed, log=log)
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
    if a.children:
        htag = f"{tag}_h"
        parent, child, clp, table, P = build_children(clu, u)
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
                f.write(f"{ch}\t{P}\t{kind}\t{'' if k < 0 else k}\t{nsp}\n")
        nk = {kn: sum(1 for t in table if t[1] == kn) for kn in ("one", "collision", "shadow")}
        log(f"[cnn] wrote {', '.join(os.path.basename(x) for x in paths)}: {sum(t[3] for t in table):,} explained "
            f"spikes under collision cluster {P} as {len(table)} children ({nk['one']} one-unit, "
            f"{nk['collision']} collision, {nk['shadow']} shadow; ids {fuc.FREE_CHILD_BASE}..) | "
            f"{os.path.basename(tpath)} names them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
