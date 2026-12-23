"""fiber_collided (which spikes have a second spike in their window) and fiber-place-collided (their units).

Synthetic session (32 samples x 8 channels, raw): three cells, one with a late trough of its own; clean spikes, pairs
of two cells at lags of 5-13 samples either way, and spikes with a second spike that is no cell's.
NEGATIVE CONTROLS: a second trough alone flags the cell with the late trough; the partner left out of the fit;
spikes of an unknown cell stay in the reserved cluster; a sort without collided spikes is copied."""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import fiber_chunks as fch, fiber_collided as fcd, fiber_place_collided as fpc, neuro_io as nio   # noqa: E402

NS, NC, PEAK, SR = 32, 8, 14, 32552
fails = 0


def check(cond, name, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def wave(ch, amp, late=0.0):
    t = np.arange(-40, 41)
    s = -np.exp(-0.5 * (t / 1.6) ** 2) + 0.35 * np.exp(-0.5 * ((t - 5) / 2.5) ** 2) - late * np.exp(-0.5 * ((t - 11) / 1.5) ** 2)
    return amp * s[:, None] * np.exp(-0.5 * ((np.arange(NC) - ch) / 1.1) ** 2)[None]


def cut(w, lag=0):
    """The window of a spike `lag` samples after the peak sample."""
    a = 40 - PEAK - lag
    return w[a:a + NS]


def session(seed=0, n=1500, npair=120, nodd=60):
    """(spk int16, res, cell 1..3 or 4 = unknown, collided, lag)."""
    rng = np.random.default_rng(seed)
    cells = {1: wave(1, 700), 2: wave(4, 600, late=0.6), 3: wave(6, 500)}
    odd = wave(3, 900)
    W, cell, coll, lags = [], [], [], []
    for u in cells:
        for _ in range(n):
            W.append(rng.uniform(.9, 1.1) * cut(cells[u])); cell.append(u); coll.append(0); lags.append(0)
    for u in cells:
        for _ in range(npair):
            v = int(rng.choice([c for c in cells if c != u])); d = int(rng.choice([-1, 1]) * rng.integers(5, 13))
            W.append(cut(cells[u]) + 0.9 * cut(cells[v], d)); cell.append(u); coll.append(v); lags.append(d)
    for _ in range(nodd):                                      # an unknown cell at the peak
        W.append(cut(odd) + cut(cells[1], 9)); cell.append(4); coll.append(1); lags.append(9)
    W = np.array(W) + rng.normal(0, 25, (len(W), NS, NC))
    o = rng.permutation(len(W))
    res = np.sort(rng.integers(0, 600 * SR, len(W))) + 100
    return W[o].round().astype(np.int16), res, np.array(cell)[o], np.array(coll)[o], np.array(lags)[o]


def main():
    spk, res, cell, coll, lag = session()
    c = coll > 0
    hit, score = fcd.collided_rows(spk, res, SR, PEAK, thr=9.4, jobs=1)
    known = cell < 4
    check(hit[c & known].mean() > 0.9 and hit[~c].mean() < 0.02, "collided_rows: the planted pairs, not the clean spikes",
          (hit[c].mean(), hit[~c].mean()))
    check(hit[~c & (cell == 2)].mean() < 0.02, "... nor the cell with a late trough of its own")
    sd = fcd.noise_sd(spk, np.random.default_rng(0))
    x = fcd.windows(spk, np.arange(len(spk)), sd)
    plain = (-fcd.smooth3(x)[:, fcd.far_samples(NS, PEAK)]).max((1, 2)) > 9.4
    check(plain[~c & (cell == 2)].mean() > 0.9, "NEGATIVE CONTROL: a second trough alone flags that cell")
    h2, s2 = fcd.collided_rows(spk, res, SR, PEAK, thr=9.4, jobs=2)
    check(np.array_equal(score, s2), "two threads give the same scores")
    ex = np.zeros(len(spk), bool); ex[np.flatnonzero(c)[:50]] = True
    check(not fcd.collided_rows(spk, res, SR, PEAK, exclude=ex, jobs=1)[0][ex].any(), "excluded rows are not judged")
    check(not fcd.collided_rows(spk[:500], res[:500], SR, PEAK, jobs=1)[0].any(), "a stretch of under 1,000 spikes is not judged")

    clu = np.where(cell == 4, 1, cell + 1)
    clu[c] = fch.COLLIDED
    r = fpc.place(clu, spk, res, SR, PEAK)
    rows = r["rows"]
    k = known[rows]
    ok = r["placed"] & (r["unit"] == cell[rows] + 1)
    check(ok[k].mean() > 0.9, "place: the pairs go to the unit at their peak", ok[k].mean())
    par = (r["partner"] == coll[rows] + 1) & (np.abs(r["lag"] - lag[rows]) <= 1)
    check(par[k & r["placed"]].mean() > 0.9, "... with the partner and its lag", par[k & r["placed"]].mean())
    check(not r["placed"][~k].any(), "NEGATIVE CONTROL: spikes of a cell that is no unit are not placed", r["placed"][~k].mean())
    T = np.stack([np.median(x[(cell == u) & ~c], 0) for u in (1, 2, 3)])
    f1 = fpc.fit_two(x[c & known], T, np.full(3, 9e9), PEAK)
    alone = ((x[c & known][:, PEAK - 4:PEAK + 5] - T[f1["own"]][:, PEAK - 4:PEAK + 5]) ** 2).mean((1, 2))
    check(np.median(f1["rest"]) < 0.8 * np.median(alone), "NEGATIVE CONTROL: without the partner the rest about the peak is larger",
          (np.median(f1["rest"]), np.median(alone)))

    with tempfile.TemporaryDirectory() as td:
        b = os.path.join(td, "s")
        with open(b + ".yaml", "w") as fh:
            fh.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                     "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2, 3, 4, 5, 6, 7]\n"
                     f"      nSamples: {NS}\n      peakSampleIndex: {PEAK + 1}\n")
        nio.write_res_file(nio.session_path(b, "res", 1, variant="stderiv"), res)
        spk.tofile(nio.session_path(b, "spk", 1, variant="standard"))
        nio.write_clu(b, 1, clu, variant="stderiv", tag="cur")
        env = dict({k_: v for k_, v in os.environ.items() if not k_.startswith("FK_")}, PYTHONPATH=SRC)
        go = lambda *x_: subprocess.run([sys.executable, "-m", "fiber_kit.fiber_place_collided", b, "1", *x_],   # noqa: E731
                                        capture_output=True, text=True, env=env, cwd=td)
        q = lambda k_, t: np.asarray(nio.read_clu_file(nio.session_path(b, k_, 1, variant="stderiv", tag=t))[1], np.int64)  # noqa: E731
        p = go("--in", "cur")
        check(p.returncode == 0, "fiber-place-collided runs", p.stderr[-800:])
        new, clc, clp = q("clu", "cur_placed"), q("clc", "cur_placed"), q("clp", "cur_placed")
        check(np.array_equal(new[~c], clu[~c]) and (new[c & known] == cell[c & known] + 1).mean() > 0.9
              and (new[cell == 4] == fch.COLLIDED).all(), "stage cur_placed: only collided spikes change cluster, the unknown ones stay")
        check(np.array_equal(clp[clc - 1], new) and all(len(np.unique(clc[c & (new == u)])) == 1 and
                                                        not np.intersect1d(clc[c & (new == u)], clc[~c]).size for u in (2, 3, 4)),
              "... each unit's placed spikes are one child of it")
        check(os.path.exists(nio.session_path(b, "place_collided", 1, variant="stderiv", tag="cur_placed") + ".tsv"), "... the report")
        nio.write_clu(b, 1, np.where(c, 1, clu), variant="stderiv", tag="none")
        p = go("--in", "none")
        check(p.returncode == 0 and np.array_equal(q("clu", "none_placed"), np.where(c, 1, clu)),
              "NEGATIVE CONTROL: a sort without collided spikes is copied", p.stderr[-400:])
        p = go("--in", "cur", "--out", "cur")
        check(p.returncode != 0 and "must differ" in p.stderr, "--out equal to --in is refused")
        p = go("--in", "cur", "--accept-q", "0")
        check(p.returncode != 0, "--accept-q 0 is refused")
    print("test_place_collided:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
