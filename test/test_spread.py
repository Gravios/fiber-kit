"""The spread limit of merges (fiber_spread; fiber-overlap-merge and fiber-autosort --spread).

Two cells of one shape and size whose spikes differ on one channel by several times the cell's own spread:
  * union_spread is near 1 for two halves of a cell, well above for the two cells, nan with too few spikes, and does not
    depend on which side is larger or on a shift of whole samples between the two;
  * a difference after the compared samples is not seen, and is with a longer window (union_spread, autosort, join_chunk);
  * a cell that drifts over the hours looks as wide as two when its early and late spikes are pooled (NEGATIVE CONTROL:
    union_spread of them), and stretch_spread, which only compares spikes of the same minutes, says it is one; nan when
    the two never fire in one stretch;
  * join_chunk, link_chunks and autosort keep the two cells apart with the limit (NEGATIVE CONTROLS: each joins them
    without it; the two halves of one cell are joined with it), and pieces that never fire together pass autosort's.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fiber_kit import fiber_autosort as fa, fiber_overlap_merge as om, fiber_spread as fsp      # noqa: E402

NS, NC, PEAK, SR = 32, 8, 14, 20000
fails = 0


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def cell(rng, n, small=0.0, size=600.0, shift=0, late=0.0):
    s = np.arange(NS) - PEAK - shift
    w = -np.exp(-0.5 * (s / 1.5) ** 2) + 0.35 * np.exp(-0.5 * ((s - 5) / 2.5) ** 2)
    w = w + late * np.exp(-0.5 * ((s - 12) / 1.2) ** 2)
    prof = np.array([1.0, 0.8, 0.5, 0.3 + small, 0.1, 0.05, 0.05, 0.05])
    size = np.broadcast_to(size, n) * rng.normal(1, 0.05, n)
    return size[:, None, None] * np.outer(w, prof)[None] + rng.normal(0, 15, (n, NS, NC))


def main():
    rng = np.random.default_rng(4)
    n = 300
    W = np.concatenate([cell(rng, n), cell(rng, n), cell(rng, n, small=0.2), cell(rng, n, shift=2)]).astype(np.int16)
    a, a2, b, a3 = (np.arange(k * n, (k + 1) * n) for k in range(4))
    one, two = fsp.union_spread(W, a, a2, PEAK), fsp.union_spread(W, a, b, PEAK)
    check("two halves of a cell: near 1; two cells: well above", one < 1.25 < 1.6 < two, (one, two))
    check("a larger side does not hide a smaller one", fsp.union_spread(W, np.r_[a, a2], b[:60], PEAK) > 1.6)
    check("a shift of whole samples is taken out", fsp.union_spread(W, a, a3, PEAK) < 1.25)
    check("too few spikes: nan", np.isnan(fsp.union_spread(W, a, b[:10], PEAK)))

    # two cells that differ only 12 samples after the peak: past the default window, inside a longer one
    Wl = np.concatenate([cell(rng, n), cell(rng, n, late=0.25)]).astype(np.int16)
    near, far = (fsp.union_spread(Wl, a, a2, PEAK, before=6, after=x) for x in (8, 13))
    check("the window: a difference after it is not seen (NEGATIVE CONTROL), a longer one sees it", near < 1.25 < 1.6 < far, (near, far))

    # one drifting cell: size 400 -> 900 over six stretches, its two fragments drawn unevenly in time
    st = SR * 60 * 20
    k = np.repeat(np.arange(6), 200)
    Wd = cell(rng, len(k), size=400.0 + 100 * k).astype(np.int16)
    res = k * st + rng.integers(0, st, len(k))
    early = rng.random(len(k)) < np.array([1, 1, 0.6, 0.4, 0, 0])[k]
    ea, la = np.flatnonzero(early), np.flatnonzero(~early)
    check("NEGATIVE CONTROL: a drifting cell's early and late spikes pooled look like two", fsp.union_spread(Wd, ea, la, PEAK) > 1.35,
          fsp.union_spread(Wd, ea, la, PEAK))
    sp = fsp.stretch_spread(Wd, res, ea, la, PEAK, st)
    check("within stretches they are one", sp < 1.25, sp)
    check("never in one stretch: nan", np.isnan(fsp.stretch_spread(Wd, res, np.flatnonzero(k == 0), np.flatnonzero(k == 5), PEAK, st)))

    rows = {2: a, 3: a2, 4: b}
    t = np.sort(rng.choice(SR * 3600, len(W), replace=False))[rng.permutation(len(W))]
    tm = {c: np.median(W[r], 0) for c, r in rows.items()}

    def join(spread):
        p, rep = om.join_chunk([2, 3, 4], rows, tm, W, t, float(SR * 3600), 40, cos=0.9, wx=(PEAK, 10, 6), spread=spread)
        return sorted(tuple(x["members"]) for x in p), rep
    g, rep = join(1.3)
    check("join_chunk: the halves joined, the other cell apart, the report says why", g == [(2, 3), (4,)]
          and any(r["result"] == "spread" for r in rep), g)
    check("NEGATIVE CONTROL: without the limit all three are one", join(0.0)[0] == [(2, 3, 4)])

    def link(x, y, spread):
        pc = [dict(chunk=0, members=[2], rows=x, T=np.median(W[x], 0)), dict(chunk=1, members=[3], rows=y, T=np.median(W[y], 0))]
        sp_ = [(0, SR * 3600, 0, SR * 1800), (0, SR * 3600, SR * 1800, SR * 3600)]
        return om.link_chunks(pc, sp_, t, 40, cos_alone=0.9, wx=(PEAK, 10, 6), W=W, spread=spread)[0]
    check("link_chunks: two cells not linked, the halves of one linked", link(a, b, 1.3) == [[0], [1]] and link(a, a2, 1.3) == [[0, 1]])
    check("NEGATIVE CONTROL: without the limit the two cells are linked", link(a, b, 0.0) == [[0, 1]])

    clu = np.repeat([2, 3, 4], n)
    kw = dict(thr=0.5, veto_k=0, times=t[:3 * n], peak=PEAK, stretch=st)

    def sort(times=None, **k_):
        r = fa.autosort(clu, W[:3 * n], **{**kw, **({} if times is None else dict(times=times))}, **k_)
        return sorted(tuple(x) for x in r["groups"]), r["wider"]
    g, w = sort(spread=1.3)
    check("autosort: the halves joined, the other cell apart", g == [(2, 3), (4,)] and len(w) > 0, g)
    la = np.repeat([2, 3], n)
    got = [len(fa.autosort(la, Wl, thr=0.5, veto_k=0, times=t[:2 * n], peak=PEAK, stretch=st, spread=1.4, spread_win=x)["groups"])
           for x in ((6, 8), (6, 13))]
    pl = [om.join_chunk([2, 3], {2: a, 3: a2}, {2: np.median(Wl[a], 0), 3: np.median(Wl[a2], 0)}, Wl, t, float(SR * 3600), 40,
                        cos=0.9, wx=(PEAK, 10, 6), spread=1.4, spread_win=x)[0] for x in ((6, 8), (6, 13))]
    check("autosort and join_chunk take the window: one group with the short one, two with the long", got == [1, 2]
          and [len(x) for x in pl] == [1, 2], (got, [len(x) for x in pl]))
    check("NEGATIVE CONTROL: without the limit autosort joins all three", sort()[0] == [(2, 3, 4)], sort()[0])
    later = t[:3 * n] + np.where(clu == 4, SR * 3600 * 5, 0)
    check("groups that never fire in one stretch are not judged by it", sort(times=later, spread=1.3)[0] == [(2, 3, 4)])
    print(f"test_spread: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
