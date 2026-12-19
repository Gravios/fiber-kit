"""fiber-footprint: a unit's average on every channel, with co-firing taken out.

Synthetic session, two groups of four channels, 32552 Hz, 60 s of white noise (sigma 20 counts):
  unit 2 (group 1): amplitude 120 on channel 0 falling across group 1, and 6 counts on channel 4
                    (group 2) -- 0.3 sigma, invisible in one spike, clear in the average of 3000;
  unit 3 (group 1): elsewhere on group 1 only, with no far-field signal;
  co-firing cell:   on group 2 only, LOCKED to unit 3: fires 0.3-0.6 ms after half of its spikes,
                    so it sits inside unit 3's window; it is detected on group 2 (its times in .res.2);
  group 2 .res:     the co-firing cell, 10 Hz of unrelated detections, and 30 % of unit 2's spikes 2
                    samples late (unit 2 seen on the second shank as the same spike).
Checks:
  * unit 2 carries signal on group 2 (two_shank), on channel 4 and not on 5-7, and keeps its spikes
    for group 2 except those near unrelated detections (~9 %): its own detections there are the
    same spike, not a neighbour;
  * without isolation (--isolate-ms 0) the locked cell makes unit 3 look two-shank -- the shifted
    control cannot remove it; with isolation (default) it is gone and unit 3 is one-shank;
  * the control fraction on the peak channel is small (the unit's own spike is not in the control);
  * files: the .npz holds A, C, F for every unit and every channel, the .tsv a row per unit.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import neuro_io as nio                                    # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def spike(ns=42, peak=21):
    t = np.arange(ns) - peak
    return -np.exp(-0.5 * (t / 2.0) ** 2) + 0.35 * np.exp(-0.5 * ((t - 6) / 4.0) ** 2)


def main():
    rng = np.random.default_rng(3)
    sr, T, nch, ns, peak = 32552, 60, 8, 42, 21
    n = sr * T
    x = rng.normal(0, 20, size=(n, nch))
    w = spike(ns, peak)
    gain2 = np.array([120, 80, 45, 25, 6, 0, 0, 0], float)                 # unit 2, incl. 6 on ch 4
    gain3 = np.array([30, 70, 110, 60, 0, 0, 0, 0], float)                 # unit 3, group 1 only
    gainc = np.array([0, 0, 0, 0, 60, 50, 30, 15], float)                  # the co-firing cell
    t2 = np.sort(rng.choice(np.arange(500, n - 500), 3000, replace=False))
    t3 = np.sort(rng.choice(np.arange(500, n - 500), 3000, replace=False))
    for t, g in ((t2, gain2), (t3, gain3)):
        for ti in t:
            x[ti - peak:ti - peak + ns] += np.outer(w, g)
    half = rng.random(t3.size) < 0.5
    tc = t3[half] + rng.integers(int(0.0003 * sr), int(0.0006 * sr), size=int(half.sum()))
    for ti in tc:
        x[ti - peak:ti - peak + ns] += np.outer(w, gainc)
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "syn")
        x.astype(np.int16).tofile(base + ".fil")
        res = np.concatenate([t2, t3]); clu = np.concatenate([np.full(t2.size, 2), np.full(t3.size, 3)])
        o = np.argsort(res)
        nio.write_res_file(base + ".res.1", res[o])
        nio.write_clu_file(base + ".clu.standard.1", clu[o])
        bg = rng.integers(500, n - 500, size=10 * T)
        seen2 = t2[rng.random(t2.size) < 0.3] + 2
        nio.write_res_file(base + ".res.2", np.sort(np.concatenate([tc, bg, seen2])))
        Path(base + ".yaml").write_text(f"acquisitionSystem: {{nBits: 16, nChannels: {nch}, samplingRate: {sr}}}\n"
            "spikeDetection:\n  channelGroups:\n"
            f"    - channels: [0, 1, 2, 3]\n      nSamples: {ns}\n      peakSampleIndex: {peak}\n"
            f"    - channels: [4, 5, 6, 7]\n      nSamples: {ns}\n      peakSampleIndex: {peak}\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["PYTHONPATH"] = os.path.join(HERE, "..", "src")
        def run(*extra):
            r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_footprint", base, "1",
                                "--clu-method", "standard", "--max-spikes", "3000"] + list(extra),
                               capture_output=True, text=True, env=env, timeout=600)
            if r.returncode:
                print(r.stdout[-2000:], r.stderr[-2000:])
            rows = [ln.rstrip("\n").split("\t") for ln in Path(base + ".footprint.standard.1.tsv").read_text().splitlines(keepends=True)]
            hdr = rows[0]
            return r.returncode, np.load(base + ".footprint.standard.1.npz"), \
                {int(rr[0]): dict(zip(hdr, rr)) for rr in rows[1:]}

        rc, z, rows = run("--isolate-ms", "0")
        check(rc == 0, "runs without isolation")
        check(rows[3]["two_shank"] == "1", "without isolation the locked co-firing cell fools the average "
                                           "(unit 3 called two-shank)")
        rc, z, rows = run()
        check(rc == 0, "runs with isolation (default)")
        check(list(z["units"]) == [2, 3] and z["F"].shape == (2, ns, nch), "npz: 2 units x 42 samples x 8 channels")
        check(list(z["chan_group"]) == [1, 1, 1, 1, 2, 2, 2, 2], "channels carry their group")
        s2 = z["sig"][0]
        check(bool(s2[4]) and not s2[5:].any(), f"unit 2: the 6-count far field on channel 4 found, 5-7 clean "
                                                f"(ptp {z['ptp'][0][4]:.1f} vs noise {z['noise_ptp'][0][4]:.1f})")
        check(rows[2]["two_shank"] == "1" and rows[2]["other_groups"] == "2", "unit 2 is a two-shank unit")
        g2 = list(z["groups"]).index(2)
        # Expected loss: ~1,500 locked-cell + 600 background detections over 60 s, each excluding
        # +-1.3 ms around it: ~9 % of unit 2's spikes.  Its own detections (2 samples late) cost nothing.
        check(z["n"][0][g2] > 0.85 * 3000, f"unit 2 keeps its spikes for group 2 ({z['n'][0][g2]}): "
                                           "its own detections there are the same spike")
        check(0.4 * 3000 < z["n"][1][g2] < 0.6 * 3000, f"unit 3 keeps the half without the locked cell "
                                                       f"({z['n'][1][g2]})")
        check(not z["sig"][1][4:].any() and rows[3]["two_shank"] == "0",
              "with isolation unit 3 is one-shank: no signal on group 2")
        check(float(rows[2]["control_frac"]) < 0.1, f"control fraction on the peak channel small "
                                                    f"({float(rows[2]['control_frac']):.3f})")
    print(f"test_footprint: {'FAIL' if fails else 'PASS'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
