"""fiber-cluster's band-overlap record (--overlap-record 1), on test_cluster's synthetic group of six units:
  * the stage writes <base>.cluster_overlap.<method>.<g>.<out>.npz without pickles; every recorded cluster
    is of a band below the first, its rows are rows of the .res inside its band's energy range, and holds
    at least one spike the band above had labeled;
  * the spikes it marks as labeled above lie in the band above as well: the overlap of the two bands;
  * read_overlap refuses a record of another spike count and a file that is not one;
  * NEGATIVE CONTROL: --overlap-record 0 writes none and removes an earlier run's record at the tag.

"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from fiber_kit import fiber_cluster as fc          # noqa: E402
from fiber_kit import npz_safe as nz               # noqa: E402

import test_cluster as tc                          # noqa: E402

SR, NS, NC, PEAK = tc.SR, tc.NS, tc.NC, tc.PEAK
fails = 0


def check(name, cond):
    global fails
    print(("  ok    " if cond else "  FAIL  ") + name)
    fails += not cond


def env():
    e = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    e["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), e.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return e


def write_session(d, W, T):
    base = os.path.join(d, "s")
    np.asarray(T, np.int64).tofile(f"{base}.res.1")
    np.clip(np.rint(W), -32768, 32767).astype(np.int16).tofile(f"{base}.spk.standard.1")
    with open(f"{base}.yaml", "w") as f:
        f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                "spikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n"
                "      nFeatures: 3\n")
    return base


def the_record():
    rng = np.random.default_rng(3)
    W, T, G = tc.make(rng, n_per=500)
    n = len(T)
    with tempfile.TemporaryDirectory() as d:
        base = write_session(d, W, T)

        def run(*args):
            return subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cluster", base, "1", "--clu-method", "standard",
                                   "--fet", "", "--k-per", "150", "--lock-iso", "20", "--dump-coh", "0",
                                   "--out-tag", "fcl", *args], capture_output=True, text=True, env=env(), timeout=1200)
        r = run("--overlap-record", "1")
        check("fiber-cluster --overlap-record 1 exits 0", r.returncode == 0)
        if r.returncode:
            print((r.stdout + r.stderr)[-3000:])
            return
        op = fc.overlap_path(base, 1, "standard", "fcl")
        check("the record is <base>.cluster_overlap.<method>.<g>.<out>.npz, without pickles",
              os.path.exists(op) and nz.object_members(op) == [])
        groups, above, band, target, meta = fc.read_overlap(op, n=n)
        check(f"it holds clusters ({len(groups)}) of the bands below the first, each with a spike labeled above",
              len(groups) > 0 and bool(np.all(band >= 2)) and all(a.any() and len(a) == len(g) for g, a in zip(groups, above)))
        # the energies of the windows as written (int16), which is what the stage read: a spike at a band's edge
        # falls on the other side of it before the rounding
        logE = fc.log_energy(np.clip(np.rint(W), -32768, 32767).astype(np.int16))
        edges = meta["bands"]
        inside = all(bool(np.all((logE[g] >= edges[b - 1][0] - 1e-9) & (logE[g] < edges[b - 1][1] + 1e-9)))
                     for g, b in zip(groups, band))
        check("every recorded spike is a row of the .res inside its band's energy range",
              inside and all(int(g.min()) >= 0 and int(g.max()) < n for g in groups))
        above_ok = all(bool(np.all((logE[g[a]] >= edges[b - 2][0] - 1e-9) & (logE[g[a]] < edges[b - 2][1] + 1e-9)))
                       for g, a, b in zip(groups, above, band))
        check("the spikes marked as labeled above lie in the band above too (the overlap of the two bands)", above_ok)
        check("the meta names the stage and the spike count", meta["stage"] == "fcl" and meta["n_spikes"] == n)
        for bad_n, what in ((n + 1, "another spike count"),):
            try:
                fc.read_overlap(op, n=bad_n)
                check(f"read_overlap refuses {what}", False)
            except ValueError:
                check(f"read_overlap refuses {what}", True)
        other = os.path.join(d, "other.npz")
        nz.savez(other, x=np.arange(3), meta=nz.text(dict(kind="something else")))
        try:
            fc.read_overlap(other)
            check("read_overlap refuses a file that is not a record", False)
        except ValueError:
            check("read_overlap refuses a file that is not a record", True)
        r = run("--overlap-record", "0")
        check("NEGATIVE CONTROL: --overlap-record 0 writes none and removes the earlier record",
              r.returncode == 0 and not os.path.exists(op))



def main():
    the_record()
    print(f"test_cluster_overlap: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
