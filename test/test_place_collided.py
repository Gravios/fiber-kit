"""fiber_collided (which spikes have a second spike in their window) and fiber-place-collided (their units).

Synthetic session (32 samples x 8 channels, raw): three cells, one with a late trough of its own; clean spikes, pairs
of two cells at lags of 5-13 samples either way, and spikes with a second spike that is no cell's.
NEGATIVE CONTROLS: a second trough alone flags the cell with the late trough; the partner left out of the fit;
spikes of an unknown cell stay in the reserved cluster; a sort without collided spikes is copied.

The stage's collision record (.eap, .tcl, .spkc): the cells are the fit's, the corrected records are the unit's
own spike to within the noise.  NEGATIVE CONTROLS: --eap 0 writes none of the three; the raw records of the
same rows are far from the unit's spike; a spike of no unit names no class; a sort without collided spikes gets
no record, and the one an earlier run left under the tag names no partner afterwards; --spkc 0 writes no .spkc."""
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


def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def cut(w, lag=0):
    """The window of a spike `lag` samples after the peak sample."""
    a = 40 - PEAK - lag
    return w[a:a + NS]


CELLS = {1: wave(1, 700), 2: wave(4, 600, late=0.6), 3: wave(6, 500)}
NOISE = 25


def session(seed=0, n=1500, npair=120, nodd=60):
    """(spk int16, res, cell 1..3 or 4 = unknown, collided, lag)."""
    rng = np.random.default_rng(seed)
    cells = CELLS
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
    W = np.array(W) + rng.normal(0, NOISE, (len(W), NS, NC))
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
    x1 = x[~c & (cell == 1)][:300]
    sh = [fpc.fit_two(np.roll(x1, d, 1), T, np.full(3, 9e9), PEAK)["own_shift"] for d in (-1, 0, 1)]
    check((sh[0] == -1).mean() > 0.95 and (sh[2] == 1).mean() > 0.95, "fit_two: a spike one sample early or late is fitted at that shift",
          [float((v == d).mean()) for v, d in zip(sh, (-1, 0, 1))])
    check((sh[1] == 0).mean() > 0.95, "NEGATIVE CONTROL: as cut, at none", float((sh[1] == 0).mean()))

    with tempfile.TemporaryDirectory() as td:
        b = os.path.join(td, "s")
        with open(b + ".yaml", "w") as fh:
            fh.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                     "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2, 3, 4, 5, 6, 7]\n"
                     f"      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n")
        nio.write_res_file(nio.session_path(b, "res", 1, variant="stderiv"), res)
        spk.tofile(nio.session_path(b, "spk", 1, variant="standard"))
        nio.write_clu(b, 1, clu, variant="stderiv", tag="cur")
        env = dict({k_: v for k_, v in os.environ.items() if not k_.startswith("FK_")}, PYTHONPATH=SRC)
        go = lambda *x_: subprocess.run([sys.executable, "-m", "fiber_kit.fiber_place_collided", b, "1", *x_],   # noqa: E731
                                        capture_output=True, text=True, env=env, cwd=td)
        q = lambda k_, t: np.asarray(nio.read_clu_file(nio.session_path(b, k_, 1, variant="stderiv", tag=t))[1], np.int64)  # noqa: E731
        eap = lambda t: nio.session_path(b, "eap", 1, variant="", tag=t)                   # noqa: E731
        spkc = lambda t: nio.session_path(b, "spkc", 1, variant="standard", tag=t)        # noqa: E731
        raw = read_bytes(nio.session_path(b, "spk", 1, variant="standard"))
        p = go("--in", "cur", "--out", "off", "--eap", "0")
        check(p.returncode == 0 and os.path.exists(nio.session_path(b, "clu", 1, variant="stderiv", tag="off"))
              and not any(os.path.exists(f) for f in (eap("off"), spkc("off"), nio.session_path(b, "tcl", 1, variant="", tag=""))),
              "NEGATIVE CONTROL: --eap 0 writes the stage and no .eap, .tcl or .spkc", p.stderr[-400:])
        p = go("--in", "cur")
        check(p.returncode == 0, "fiber-place-collided runs", p.stderr[-800:])
        new, clc, clp = q("clu", "cur_placed"), q("clc", "cur_placed"), q("clp", "cur_placed")
        check(np.array_equal(new[~c], clu[~c]) and (new[c & known] == cell[c & known] + 1).mean() > 0.9
              and (new[cell == 4] == fch.COLLIDED).all(), "stage cur_placed: only collided spikes change cluster, the unknown ones stay")
        check(np.array_equal(clp[clc - 1], new) and all(len(np.unique(clc[c & (new == u)])) == 1 and
                                                        not np.intersect1d(clc[c & (new == u)], clc[~c]).size for u in (2, 3, 4)),
              "... each unit's placed spikes are one child of it")
        check(os.path.exists(nio.session_path(b, "place_collided", 1, variant="stderiv", tag="cur_placed") + ".tsv"), "... the report")
        e, tcl = nio.read_eap(b, 1, tag="cur_placed"), nio.read_tcl(b, 1)
        act = [t for t in tcl["entries"] if t.get("status") == "active"] if tcl["ok"] else []
        col = {int(t["provenance_clu"]): int(t["col"]) for t in act}
        check(e["ok"] and e["nSpikes"] == len(clu) and sorted(col) == [2, 3, 4] and len(set(col.values())) == 3
              and all(t["provenance_stage"] == "cur_placed" for t in act), ".eap and .tcl: a class per unit, made by this stage",
              (e["ok"], col))
        pl, hp = r["placed"], r["placed"] & (r["partner"] >= 0)
        if e["ok"] and sorted(col) == [2, 3, 4]:
            cells = e["cells"]
            want = np.full_like(cells, nio.EAP_ABSENT)
            for u in (2, 3, 4):
                want[clu == u, col[u]] = 0
            want[rows[pl], [col[u] for u in r["unit"][pl]]] = r["own_shift"][pl]
            want[rows[hp], [col[u] for u in r["partner"][hp]]] = r["lag"][hp]
            pres = cells != nio.EAP_ABSENT
            check(np.array_equal(cells, want), ".eap: a unit's spikes name its class at 0, a placed spike its unit's at the fitted "
                  "shift and the partner's at the lag", int((cells != want).sum()))
            two = pres.sum(1) == 2
            good = c & known & two
            check(hp.sum() > 300 and two.sum() == hp.sum() and (pres[~c].sum(1) <= 1).all()
                  and (np.abs(cells[good, [col[v + 1] for v in coll[good]]].astype(int) - lag[good]) <= 1).mean() > 0.9,
                  "... two classes only where a partner was fitted, the planted one at the planted lag", (int(two.sum()), int(hp.sum())))
            check(not pres[cell == 4].any() and not pres[new == fch.COLLIDED].any(),
                  "NEGATIVE CONTROL: a spike of no unit, and one left in the reserved cluster, names no class")
        sc = nio.read_spkc(b, 1, variant="standard", tag="cur_placed")
        check(sc["ok"] and sc["nSpikes"] == len(clu) and set(sc["rows"].tolist()) <= set(rows[hp].tolist())
              and len(sc["rows"]) >= 0.9 * hp.sum(), ".spkc: its rows are placed spikes that name a partner, nine in ten of them or more",
              (sc["ok"], len(sc["rows"]), int(hp.sum())))
        if sc["ok"] and len(sc["rows"]):
            i = sc["rows"][known[sc["rows"]]]
            own = np.stack([cut(CELLS[int(u)]) for u in cell[i]])
            rms = lambda w: float(np.median(np.sqrt(((w.astype(float) - own) ** 2).mean((1, 2)))))   # noqa: E731
            k_ = np.flatnonzero(known[sc["rows"]])
            e_cor, e_raw = rms(sc["waves"][k_]), rms(spk[i])
            check(e_cor < 1.2 * NOISE, "... the corrected record is the unit's own spike to within the noise", (e_cor, NOISE))
            check(e_raw > 2.5 * NOISE, "NEGATIVE CONTROL: the raw records of the same rows are far from it", (e_raw, NOISE))
        check(read_bytes(nio.session_path(b, "spk", 1, variant="standard")) == raw, "the .spk is not changed")
        p = go("--in", "cur", "--out", "half", "--spkc", "0")
        h = nio.read_eap(b, 1, tag="half")
        check(p.returncode == 0 and h["ok"] and e["ok"] and np.array_equal(h["cells"], e["cells"]) and not os.path.exists(spkc("half")),
              "NEGATIVE CONTROL: --spkc 0 writes the .eap and no .spkc", p.stderr[-400:])
        nio.write_clu(b, 1, np.where(c, 1, clu), variant="stderiv", tag="none")
        p = go("--in", "none")
        check(p.returncode == 0 and np.array_equal(q("clu", "none_placed"), np.where(c, 1, clu)),
              "NEGATIVE CONTROL: a sort without collided spikes is copied", p.stderr[-400:])
        check(not os.path.exists(eap("none_placed")) and not os.path.exists(spkc("none_placed")), "... and gets no .eap or .spkc")
        p = go("--in", "none", "--out", "cur_placed")
        e2, s2 = nio.read_eap(b, 1, tag="cur_placed"), nio.read_spkc(b, 1, variant="standard", tag="cur_placed")
        pres2 = e2["cells"] != nio.EAP_ABSENT if e2["ok"] else np.zeros((0, 0), bool)
        check(p.returncode == 0 and e2["ok"] and (pres2.sum(1) <= 1).all() and not pres2[c].any()
              and (pres2[~c & known].sum(1) == 1).all() and s2["ok"] and not len(s2["rows"]),
              "NEGATIVE CONTROL: the record an earlier run left under the tag is made anew: no partner named, an empty .spkc",
              (p.returncode, e2["ok"], int((pres2.sum(1) == 2).sum()), len(s2["rows"])))
        p = go("--in", "cur", "--out", "cur")
        check(p.returncode != 0 and "must differ" in p.stderr, "--out equal to --in is refused")
        p = go("--in", "cur", "--accept-q", "0")
        check(p.returncode != 0, "--accept-q 0 is refused")
        p = go("--in", "cur", "--eap", "2")
        check(p.returncode != 0 and "0 or 1" in p.stderr, "--eap 2 is refused")
    print("test_place_collided:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
