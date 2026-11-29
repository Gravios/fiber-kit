"""morpho_probes + morpho_identify (fiber-morpho identify).

  * geometries: Buzsaki64 64 sites on 8 shanks 200 um apart, 20 um vertical, depth from the top site;
    Neuropixels 2.0 four-shank 96x4 (4 x 96, columns 32 um, rows 15 um, shanks 250 um) and 384
    (one shank, 2,865 um of depth); shank ids recovered from x alone;
  * identify on a hand-made table: two "morphologies" with almost the same profile are confused,
    a third far away is resolved; the tolerance grows with the model error and shrinks with spikes;
  * the sub-command end to end on two small archetypes and Buzsaki64 (seconds).
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import morpho_probes as mpr, morpho_identify as mid      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def main():
    b = mpr.buzsaki64()
    check(len(b) == 64 and b.n_shanks == 8, "buzsaki64: 64 sites, 8 shanks")
    check(np.allclose(np.diff(b.shank_x()), 200, atol=1), "buzsaki64: shanks 200 um apart")
    d0 = np.sort(b.xy[b.shank == 0, 1])
    check(d0[0] == 0 and np.allclose(np.diff(d0), 20), "buzsaki64: depth from the top site, 20 um steps")
    n4 = mpr.np2_four_shank("96x4")
    check(len(n4) == 384 and n4.n_shanks == 4 and np.allclose(np.diff(n4.shank_x()), 250),
          "np2 96x4: 384 sites, 4 shanks 250 um apart")
    s0 = n4.xy[n4.shank == 0]
    check(sorted(set(s0[:, 0] - s0[:, 0].min())) == [0, 32] and np.isclose(s0[:, 1].max(), 47 * 15),
          "np2 96x4: two columns 32 um apart, 48 rows of 15 um")
    n1 = mpr.np2_four_shank("384")
    check(len(n1) == 384 and n1.n_shanks == 1 and np.isclose(n1.xy[:, 1].max(), 191 * 15),
          "np2 384: one shank, 192 rows (2,865 um)")
    check((mpr.shanks_from_x(b.xy) == b.shank).all() and (mpr.shanks_from_x(n4.xy) == n4.shank).all(),
          "shank ids from x alone")

    # hand-made table: A and A' differ by 0.5 % of the profile, B by 40 %
    geom = mpr.Geometry("t", np.array([[0, 0], [0, 20], [0, 40], [200, 0]], float), [0, 0, 0, 1])
    base = np.array([1.0, 0.6, 0.3, 0.05])
    profs = np.stack([base, base * np.array([1, 1.005, 1.005, 1.0]), np.array([1.0, 0.2, 0.1, 0.4])])
    amp = np.array([100.0, 100.0, 100.0])
    table = dict(amp=amp, prof=profs.astype(np.float32), ptp=(profs * amp[:, None]).astype(np.float32),
                 grid=np.array([[0, 0, 20, 0], [0, 10, 20, 0], [0, 50, 20, 0]], float),
                 name=np.array(["A", "A2", "B"]))
    rows, meta = mid.identify(table, geom, noise_uv=10, n_spikes=2000, dprime=3, detect_uv=50, n_test=3)
    by = {r["name"]: r for r in rows}
    check(not by["A"]["morph_ok"] and not by["A2"]["morph_ok"] and by["B"]["morph_ok"],
          "A and A' (0.5 % apart) confused, B resolved")
    check(by["A"]["dd"] == 10 and by["B"]["dd"] == 0, "the confused pair's depths spread by their 10 um")
    rows2, _ = mid.identify(table, geom, noise_uv=10, n_spikes=200000, dprime=3, detect_uv=50, n_test=3)
    check(all(r["morph_ok"] for r in rows2), "with 100x more spikes A and A' separate")
    rows3, _ = mid.identify(table, geom, noise_uv=10, n_spikes=200000, dprime=3, detect_uv=50, n_test=3,
                            model_err=0.05)
    check(not {r["name"]: r for r in rows3}["A"]["morph_ok"], "...and a model error larger than their "
                                                                "difference confuses them again")
    check(by["A"]["shanks"] == 2, "a cell seen on both shanks of the table counts 2")

    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "src"))
    r = subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "identify", "--geometries", "buzsaki64",
                        "--cells", "archetype:pyramidal,archetype:bipolar", "--dx", "50", "--dd", "40",
                        "--d-span", "40", "--zs", "20,40", "--rots", "0", "--n-test", "50", "--detect", "10"],
                       capture_output=True, text=True, env=env, timeout=600)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
    check(r.returncode == 0 and "buzsaki64: 64 sites" in r.stdout and "morph ok" in r.stdout,
          "fiber-morpho identify runs end to end")
    print(f"test_morpho_identify: {'FAIL' if fails else 'PASS'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
