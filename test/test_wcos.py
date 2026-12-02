#!/usr/bin/env python3
"""fiber_lib.wcos_*: the windowed, non-circular template cosine fiber-recluster and fiber-xcorr-merge
score with (0.87.6).

  * inside the record it is exactly the former score (np.roll of the template, the Hamming window
    fixed at the peak, the record's per-channel mean removed) -- the thresholds stand;
  * it never wraps: where a roll would carry the record's far end into the window, the shift is cut
    so the window stays inside the record, and a feature at the far end cannot match;
  * a copy shifted by 5 samples matches at +-6, not at +-4; the matrix is symmetric and its rows are
    wcos_row; fiber-xcorr-merge's cos_matrix / cos_row dispatch on the window;
  * fiber-recluster's _shift0 shifts zeros in."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np                                    # noqa: E402

from fiber_kit import fiber_lib as fl                 # noqa: E402
from fiber_kit import fiber_recluster as frc          # noqa: E402
from fiber_kit import fiber_xcorr_merge as xm         # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += 0 if ok else 1


def spike(ns, nc, peak, rng, width=2.0):
    t = np.arange(ns, dtype=float)
    amp = rng.uniform(0.3, 1.0, nc) * rng.choice([-1, 1], nc)
    lag = rng.uniform(-1.5, 1.5, nc)
    w = -np.exp(-0.5 * ((t[:, None] - peak - lag) / width) ** 2) * amp
    w += 0.4 * np.exp(-0.5 * ((t[:, None] - peak - 6 - lag) / (2 * width)) ** 2) * amp
    return w


def old_score(T, peak, hw, shift):
    """The score as fiber-recluster computed it before 0.87.6 (np.roll, window fixed at the peak)."""
    d = np.arange(T.shape[1]) - peak
    w = np.where(np.abs(d) <= hw, 0.54 + 0.46 * np.cos(np.pi * d / hw), 0.0)

    def flat(t):
        X = (t - t.mean(0)) * w[:, None]
        return X.ravel() / np.linalg.norm(X)
    A0 = np.stack([flat(t) for t in T])
    S = np.full((len(T), len(T)), -1.0)
    for s in range(-shift, shift + 1):
        np.maximum(S, A0 @ np.stack([flat(np.roll(t, s, 0)) for t in T]).T, out=S)
    return np.maximum(S, S.T)


def main():
    rng = np.random.default_rng(3)
    NS, NC, PK = 52, 8, 26
    T = np.stack([spike(NS, NC, PK, rng) + 0.02 * rng.standard_normal((NS, NC)) for _ in range(12)])

    print("the same score as before inside the record:")
    new, old = fl.wcos_matrix(T, PK, 10, 4), old_score(T, PK, 10, 4)
    check(np.abs(new - old).max() < 1e-12, f"52 samples, peak 26, +-10, shift 4: max |difference| {np.abs(new - old).max():.1e}")
    check(np.allclose(new, new.T) and np.allclose(fl.wcos_row(T[3], T, PK, 10, 4), new[3]),
          "symmetric, and wcos_row is the matrix's row")

    print("never wraps:")
    check(fl.wcos_shifts(52, 26, 10, 6) == (10, 6), "52 samples, peak 26: +-10 and shift 6 fit")
    check(fl.wcos_shifts(32, 15, 10, 6) == (10, 5), "32 samples, peak 15: the shift is cut to 5 (window +-10 kept)")
    check(fl.wcos_shifts(32, 15, 20, 6) == (15, 0), "a window wider than the record is cut to it, the shift to 0")
    a = np.zeros((32, 2)); a[15, 0] = -1.0; a[14, 0] = a[16, 0] = -0.5         # a spike at the peak
    b = np.zeros((32, 2)); b[31, 0] = -1.0; b[30, 0] = -0.5; b[0, 0] = -0.5   # one at the far end, wrapping
    rolled = old_score(np.stack([a, b]), 15, 10, 16)[0, 1]
    check(rolled > 0.99, f"np.roll by 16 carries the far-end spike onto the peak (old score {rolled:.3f})")
    win = fl.wcos_row(a, b[None], 15, 10, 16)[0]
    check(win < 0.5, f"the windowed score cannot reach it (shift cut to {fl.wcos_shifts(32, 15, 10, 16)[1]}): {win:.3f}")

    print("the shift range:")
    base = spike(NS, NC, PK, np.random.default_rng(7))
    moved = np.zeros_like(base)
    moved[5:] = base[:-5]                                   # 5 samples later, zeros in front
    s6 = fl.wcos_row(base, moved[None], PK, 10, 6)[0]
    s4 = fl.wcos_row(base, moved[None], PK, 10, 4)[0]
    check(s6 > 0.999 and s4 < s6 - 0.01, f"a copy 5 samples later: {s6:.4f} at +-6, {s4:.4f} at +-4")

    print("fiber-xcorr-merge and fiber-recluster:")
    check(np.allclose(xm.cos_matrix(T, 6, (PK, 10)), fl.wcos_matrix(T, PK, 10, 6))
          and np.allclose(xm.cos_matrix(T, 4, None), xm.roll_cos_matrix(T, 4))
          and np.allclose(xm.cos_row(T[2], T, 6, (PK, 10)), fl.wcos_row(T[2], T, PK, 10, 6)),
          "xcorr-merge: windowed with a window, the full-window roll without (FK_XCM_WINDOW_MS 0)")
    check(np.allclose(frc.windowed_xcorr(T[0], list(T), (PK, 10, 6)), fl.wcos_row(T[0], T, PK, 10, 6))
          and np.array_equal(frc.nearest_good(T[:3], T, (PK, 10, 6), 2)[:, 0], [0, 1, 2]),
          "recluster: windowed_xcorr is wcos_row; nearest_good ranks a template first against itself")
    z = frc._shift0(np.arange(6, dtype=float)[:, None], 2)[:, 0]
    y = frc._shift0(np.arange(6, dtype=float)[:, None], -2)[:, 0]
    check(list(z) == [0, 0, 0, 1, 2, 3] and list(y) == [2, 3, 4, 5, 0, 0], "_shift0 shifts zeros in, both ways")
    print(f"test_wcos: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
