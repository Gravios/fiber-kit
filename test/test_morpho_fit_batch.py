"""fiber-morpho localize's fits in batches (0.191.0): the answers of a scan per unit, to the last bit.

  * PositionTable.nearest: the row, the rmse, the size ratio and the cost of the scan of the whole table (_one, _one_amp),
    with one thread and with three, over more than one block, and in more than one pass; the first of equal entries;
  * the best other morphology as a scan finds it, also where the entry given is not the nearest; none in a table of one;
  * unit_means: the means a unit read whole gives, and split_half_floor's halves; under 40 spikes no halves;
  * a table's names: the list that went in, also from a file with a string per row;
  * klusters_offsets: the same offsets for any pieces and any number of threads;
  * one BLAS thread in the threads and in the workers of a pool, and the setting of before afterwards.
NEGATIVE CONTROLS: the comparison sees one entry changed by 1e-12; without the exact second look the float32 product alone picks
other entries among near-equal ones; OMP_NUM_THREADS set from inside the program leaves a worker's BLAS as it was.
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import cores, fiber_realign as fr, morpho_audit as mau, morpho_localize as mlz      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += not ok


def table(rng, morphs=7, per=1500, nch=8):
    P = rng.random((morphs * per, nch)) ** 2
    P /= P.max(1, keepdims=True)
    P[per + 5] = P[3]; P[2 * per + 1] = P[3]                               # equal entries: the first wins
    G = np.stack([rng.choice([0., 90.], len(P)), rng.integers(-3, 9, len(P)) * 5., rng.integers(1, 9, len(P)) * 5.,
                  rng.integers(-2, 3, len(P)) * 10.], 1)
    return mlz.PositionTable(P, G, np.repeat([f"m{i}" for i in range(morphs)], per).tolist(), amp=np.exp(rng.normal(4, 1, len(P))))


def blas(_=0):
    from threadpoolctl import threadpool_info
    return max([d["num_threads"] for d in threadpool_info() if d["user_api"] == "blas"] or [0])


def env_only():
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"


def main():
    rng = np.random.default_rng(0)
    T = table(rng)
    Q = np.concatenate([T.profiles[[3, 3 + 1500, 9000]], np.abs(T.profiles[rng.choice(len(T), 60)] + rng.normal(0, .08, (60, 8)))])
    A = np.exp(rng.normal(5, 1, len(Q)))
    one = [T._one(q) for q in Q]
    lt, tol = np.log(A) - np.log(2.0), float(np.log(1.5))
    amp = [T._one_amp(q, v, .03, tol) for q, v in zip(Q, lt)]
    check(len(T) > 2 * mlz.BLOCK and all(T.fit_many(Q, jobs=j) == one for j in (1, 3)) and T.fit(Q[5]) == one[5],
          "nearest in shape: the scan's entry and rmse, bit for bit, with one thread and with three")
    check(one[0]["index"] == 3 and T.fit_many(Q)[0]["index"] == 3, "... and the first of equal entries")
    check(all(T.fit_amp_many(Q, A, 2.0, jobs=j) == amp for j in (1, 3))
          and sum(a["index"] != b["index"] for a, b in zip(amp, one)) > 10,
          "nearest in shape and size: the scan's entry, ratio and cost, bit for bit")
    q0 = mlz.QUERIES
    try:
        mlz.QUERIES = 17
        check(T.fit_amp_many(Q, A, 2.0) == amp and T.fit_many(Q) == one, "the same in several passes over the table")
    finally:
        mlz.QUERIES = q0
    P2 = T.profiles.copy(); P2[one[7]["index"]] += 1e-12
    check(mlz.PositionTable(P2, T.grid, T.names).fit_many(Q) != one, "NEGATIVE CONTROL: one entry changed by 1e-12 is seen")
    # near-equal entries: float32 cannot order them
    N = T.profiles[:6000].copy(); N[:] = N[0]; N[:, 0] += rng.permutation(6000) * 1e-12
    near = mlz.PositionTable(N, T.grid[:6000], ["a"] * 6000)
    t32 = N.astype(np.float32); qn = N[0] - 0.01
    j32 = int(np.argmin(((t32 - qn.astype(np.float32)) ** 2).sum(1)))
    check(near.fit(qn) == near._one(qn) and j32 != near._one(qn)["index"],
          "entries 1e-12 apart are told apart (NEGATIVE CONTROL: in float32 alone another one is taken)")

    names = np.array(T.names)

    def brute(q, j):
        e = np.sqrt(((T.profiles - q) ** 2).mean(1))
        k = int(np.argmin(np.where(names != names[j], e, np.inf)))
        return names[k], float(e[k]), float(e[j])
    for what, idx in (("the nearest entry", [f["index"] for f in one]), ("another entry (a fit with the size)", [f["index"] for f in amp])):
        d = mau.fit_details(T, Q, idx, jobs=2)
        check([(x["runner_up"], x["runner_up_rmse"], x["rmse"]) for x in d] == [brute(q, j) for q, j in zip(Q, idx)],
              f"the best other morphology is the scan's, given {what}")
    lone = mlz.PositionTable(T.profiles[:1500], T.grid[:1500], ["m0"] * 1500)
    d = mau.fit_detail(lone, Q[4])
    check(d["runner_up"] == "" and d["margin"] == 0 and d["rmse"] == lone.fit(Q[4])["rmse"], "a table of one morphology has no other")

    ns = 32
    spk = rng.integers(-3000, 3000, (9000, ns, 8)).astype(np.int16)
    rows = [np.sort(rng.choice(9000, k, replace=False)) for k in (6000, 700, 41, 39)]
    for jobs in (1, 3):
        m = mlz.unit_means(spk, rows, n_rep=4, jobs=jobs)
        same = all(np.array_equal(a, spk[r].astype(float).mean(0)) for (a, _), r in zip(m, rows))
        for (_, h), r in zip(m[:3], rows):
            g, w = np.random.default_rng(0), spk[r].astype(float)
            for k in range(4):
                p = g.permutation(len(w)); n = len(p) // 2
                same &= np.array_equal(h[2 * k], w[p[:n]].mean(0)) and np.array_equal(h[2 * k + 1], w[p[n:]].mean(0))
        check(same and m[3][1] is None, f"unit_means: the units' means and split halves, exactly; none of 39 spikes ({jobs} thread(s))")
    af = dict(scale=2.0, rmse_tol=.03, amp_tol=1.5)
    for a in (None, af):
        f = mlz.split_half_floors(T, [h for _, h in m], amp_fit=a)
        g = [mlz.split_half_floor(T, spk[r], n_rep=4, amp_fit=a) for r in rows]
        check(np.array_equal(f, g, equal_nan=True) and np.isnan(f[3]) and np.isfinite(f[:3]).all(), "split_half_floors is split_half_floor for each")

    with tempfile.TemporaryDirectory() as d:
        T.save(os.path.join(d, "t.npz")); T2 = mlz.PositionTable.load(os.path.join(d, "t.npz"))
        mixed = ["b", "a", "a", "", "b", "a"]
        check(T2.names == T.names and T2.fit_many(Q) == one
              and mlz.PositionTable(T.profiles[:6], T.grid[:6], mixed).names == mixed, "the names come back as they were, from a file too")

    from threadpoolctl import threadpool_limits
    import multiprocessing as mp
    with threadpool_limits(limits=2):
        n0 = blas()
        with cores.one_blas_thread():
            n1 = blas()
        check(n0 == 2 and n1 == 1 and blas() == 2, "one BLAS thread inside, the setting of before afterwards")
        if "fork" in mp.get_all_start_methods():
            c = mp.get_context("fork")
            with c.Pool(1, initializer=cores.worker_init) as p:
                w1 = p.map(blas, [0])[0]
            with c.Pool(1, initializer=env_only) as p:
                w2 = p.map(blas, [0])[0]
            check(w1 == 1 and w2 == 2, f"a pool's worker has one BLAS thread (NEGATIVE CONTROL: the variables alone leave {w2})")
    X = np.stack([[0, 20. * i] for i in range(8)])
    a = mau.point_source_rmses(Q[:20], X, jobs=2)
    check(a == [mau.point_source_rmse(q, X) for q in Q[:20]], "the point sources from a pool are those of one after another")
    # the realign at the end of the stage: pieces of a unit, units side by side
    t = np.arange(32)[:, None]
    base = -np.exp(-.5 * ((t - 13) / 2.0) ** 2) * np.linspace(1, .2, 8) * 900
    lab = np.r_[np.full(5000, 5), np.full(300, 3), np.full(10, 7), np.full(500, 0)][rng.permutation(5810)]
    W = np.stack([np.roll(base * rng.normal(1, .1), k, 0) for k in rng.integers(-3, 4, len(lab))]) + rng.normal(0, 60, (len(lab), 32, 8))
    W = np.round(W).astype(np.int16)
    n0 = fr.ALIGN_ROWS
    for kw in (dict(kernel="hann", kernel_width=12, iters=5), dict(iters=2, recenter=True), dict(iters=2, upsample=2)):
        many = [fr.klusters_offsets(W, lab, 13, max_shift=8, jobs=j, **kw) for j in (1, 3)]
        try:
            fr.ALIGN_ROWS = 10 ** 9                                       # every unit whole, one after another
            whole = fr.klusters_offsets(W, lab, 13, max_shift=8, jobs=1, **kw)
        finally:
            fr.ALIGN_ROWS = n0
        small = np.isin(lab, (0, 7))
        check(all(np.array_equal(a, b) for m in many for a, b in zip(m, whole)) and (whole[1][~small] != 0).mean() > .5
              and not whole[1][small].any(), f"realign ({', '.join(kw)}): the offsets do not depend on the pieces or the threads; noise and "
              "a unit under --min-n stay")
    print(f"test_morpho_fit_batch: {'FAIL' if fails else 'PASS'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
