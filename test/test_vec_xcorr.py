#!/usr/bin/env python3
"""The shift loops vectorised in 0.87.7 give what the loops gave: each new function against a copy of
the loop it replaced, on random templates (and on tied ones, where the first best must be kept).

  fiber_lib.roll_stack                     np.roll per lag
  fiber_refine._ncorr / _match             the per-lag loops
  fiber_refine._ncorr_matrix               _ncorr over every pair (fiber-consolidate's twin gate)
  fiber_refine._tmpl_scores                the per-lag loop over a template
  fiber_residual_merge.best_lag            the per-lag loop (the first best lag)
  fiber_geometry.ci_xcorr_score            the per-channel, per-lag loop
  fiber_lowmix.best_match                  the per-unit, per-shift loop (the first best)
  (fiber_xcorr_merge.roll_cos_matrix / _row keep their loop over shifts: each pass is already one
   product over all templates, and a single product over all shifts measured no faster)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np                                     # noqa: E402

from fiber_kit import fiber_geometry as fg             # noqa: E402
from fiber_kit import fiber_lib as fl                  # noqa: E402
from fiber_kit import fiber_lowmix as flm              # noqa: E402
from fiber_kit import fiber_refine as frf              # noqa: E402
from fiber_kit import fiber_residual_merge as frm      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += 0 if ok else 1


# ── the loops as they were ─────────────────────────────────────────────────────────────────────
def old_ncorr(a, b, ml=4):
    A = a.ravel(); A = A / (np.linalg.norm(A) + 1e-9); best = -1.0
    for L in range(-ml, ml + 1):
        B = np.roll(b, L, axis=0).ravel(); B = B / (np.linalg.norm(B) + 1e-9)
        best = max(best, float(A @ B))
    return best


def old_match(a, b, ml=4):
    A = a.ravel(); aa = float((A * A).sum()); best = 0.0
    for L in range(-ml, ml + 1):
        B = np.roll(b, L, axis=0).ravel(); num = float((A * B).sum())
        best = max(best, min(num / (aa + 1e-9), num / (float((B * B).sum()) + 1e-9)))
    return best


def old_tmpl_scores(WB, tmpl, mask, ml=4):
    n = len(WB)
    Wm = WB[:, mask, :].reshape(n, -1); Wm = Wm - Wm.mean(1, keepdims=True)
    Wm = Wm / (np.linalg.norm(Wm, axis=1, keepdims=True) + 1e-9)
    best = np.full(n, -1.0)
    for L in range(-ml, ml + 1):
        t = np.roll(tmpl, L, axis=0)[mask].ravel(); t = t - t.mean()
        t = t / (np.linalg.norm(t) + 1e-9)
        best = np.maximum(best, Wm @ t)
    return best


def old_best_lag(A, B, shift):
    best, lag = -2.0, 0
    for s in range(-shift, shift + 1):
        c = float((A["tn"] * np.roll(B["tn"], s, axis=0)).sum())
        if c > best:
            best, lag = c, s
    return best, lag


def old_ci(A, B, template, amp_frac=0.3, maxlag=4):
    _, nc = A.shape
    if template is not None:
        p2p = np.ptp(np.asarray(template, float), axis=0)
        chans = np.flatnonzero(p2p >= amp_frac * p2p.max()) if p2p.max() > 0 else np.arange(0)
        wts = p2p
    else:
        chans = np.flatnonzero((A.std(0) > 1e-9) & (B.std(0) > 1e-9))
        wts = np.ones(nc)
    num = den = 0.0
    for c in chans:
        a = A[:, c] - A[:, c].mean(); b = B[:, c] - B[:, c].mean()
        na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            continue
        best = max(float(a @ np.roll(b, lag)) / (na * nb) for lag in range(-maxlag, maxlag + 1))
        num += wts[c] * best; den += wts[c]
    return float(num / den) if den > 0 else 0.0


def old_best_match(m, templates, exclude, max_shift):
    best = (-1.0, None, 0)
    mv = m.ravel(); nm = np.linalg.norm(mv) + 1e-12
    for v, t in templates.items():
        if v == exclude:
            continue
        for sh in range(-max_shift, max_shift + 1):
            tt = np.roll(t, sh, 0).ravel()
            c = float(mv @ tt / nm / (np.linalg.norm(tt) + 1e-12))
            if c > best[0]:
                best = (c, int(v), sh)
    return best


def main():
    rng = np.random.default_rng(11)
    T = rng.standard_normal((9, 32, 4))
    tol = 1e-12

    print("roll_stack:")
    R = fl.roll_stack(T, 3, 1)
    check(R.shape == (7, 9, 32, 4) and all(np.array_equal(R[i], np.roll(T, L, 1)) for i, L in enumerate(range(-3, 4))),
          "every lag is np.roll's, on any axis")

    print("fiber-refine / fiber-consolidate:")
    d = max(abs(frf._ncorr(T[i], T[j]) - old_ncorr(T[i], T[j])) for i in range(9) for j in range(9))
    check(d < tol, f"_ncorr ({d:.1e})")
    d = max(abs(frf._match(T[i], 1.7 * T[j]) - old_match(T[i], 1.7 * T[j])) for i in range(9) for j in range(9))
    check(d < tol, f"_match ({d:.1e})")
    M = frf._ncorr_matrix(list(T))
    d = max(abs(M[i, j] - old_ncorr(T[i], T[j])) for i in range(9) for j in range(9))
    check(d < tol, f"_ncorr_matrix is _ncorr over every pair ({d:.1e})")
    WB = rng.standard_normal((50, 32, 4))
    mask = np.arange(8, 24)
    d = float(np.abs(frf._tmpl_scores(WB, T[0], mask) - old_tmpl_scores(WB, T[0], mask)).max())
    check(d < tol, f"_tmpl_scores ({d:.1e})")

    print("fiber-residual-merge:")
    A = {"tn": T[0]}
    ok = all(np.isclose(frm.best_lag(A, {"tn": T[j]}, 4)[0], old_best_lag(A, {"tn": T[j]}, 4)[0], atol=tol)
             and frm.best_lag(A, {"tn": T[j]}, 4)[1] == old_best_lag(A, {"tn": T[j]}, 4)[1] for j in range(9))
    check(ok, "best_lag: the same cosine and lag")
    flat = {"tn": np.ones((32, 4))}
    check(frm.best_lag(flat, flat, 3) == old_best_lag(flat, flat, 3) and frm.best_lag(flat, flat, 3)[1] == -3,
          "best_lag on a tie keeps the first lag, as the loop")

    print("fiber-geometry:")
    S1, S2 = np.abs(rng.standard_normal((32, 4))), np.abs(rng.standard_normal((32, 4)))
    for tm in (None, T[0]):
        d = abs(fg.ci_xcorr_score(S1, S2, template=tm) - old_ci(S1, S2, tm))
        check(d < tol, f"ci_xcorr_score, template {'given' if tm is not None else 'none'} ({d:.1e})")
    S3 = S2.copy(); S3[:, 1] = 5.0                                 # a flat channel: skipped by both
    check(abs(fg.ci_xcorr_score(S1, S3, template=T[0]) - old_ci(S1, S3, T[0])) < tol, "ci_xcorr_score skips a flat channel")

    print("fiber-lowmix:")
    tm = {int(k): T[k] for k in range(9)}
    for ex in (None, 3):
        a2 = flm.best_match(T[3], tm, ex, 4)
        b2 = old_best_match(T[3], tm, ex, 4)
        check(abs(a2[0] - b2[0]) < tol and a2[1:] == b2[1:], f"best_match, exclude {ex}: {a2[1:]} {b2[1:]}")
    tie = {5: np.ones((8, 2)), 2: np.ones((8, 2))}
    check(flm.best_match(np.ones((8, 2)), tie, None, 2)[1:] == old_best_match(np.ones((8, 2)), tie, None, 2)[1:],
          "best_match on a tie keeps the first unit and shift, as the loop")
    check(flm.best_match(T[0], {1: T[1]}, 1, 4) == (-1.0, None, 0), "best_match with every unit excluded")

    print(f"test_vec_xcorr: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
