#!/usr/bin/env python3
"""test_edge_groups.py -- groups at the edges of what a sort gets (audit of the klusters profile,
2026-12-11).

  - fiber-pipeline on a group with no spikes (an empty .res), or too few (under
    FK_GROUP_MIN_SPIKES, default 400): no stage runs, exit 0, and every plan step's `out:` .clu
    is written with every spike in the noise cluster (0).  Every stage stopped on an empty group
    (fiber-flag-artifacts: an IndexError), and one group's failure failed ndm_fiber-kit and the
    pipeline behind it;
  - NEGATIVE CONTROL: a group without a .res is still an error;
  - NEGATIVE CONTROL: at or above the minimum the plan runs (no "not sorted");
  - fiber-flag-artifacts' saturation test reads the stored samples: a window at the rail (a long
    clip, its mean near the rail) is saturated; it read as flat (the peak was taken after the mean
    was removed);
  - NEGATIVE CONTROL: a large spike below the rail is not saturated.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_flag_artifacts as ffa   # noqa: E402
from fiber_kit import neuro_io as nio               # noqa: E402

RUNNER = os.path.join(HERE, "..", "scripts", "fiber-pipeline")
fails = 0


def check(ok, what, detail=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok and detail:
        print("        " + str(detail)[-800:])
    fails += not ok


def env(d):
    src = os.path.join(HERE, "..", "src")
    return dict(os.environ, FK_DIR=d, FK_SESS="s", FK_CONFIG="",
                PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))


def main():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "s.yaml"), "w") as f:
            f.write("acquisitionSystem: {nChannels: 8, samplingRate: 20000, nBits: 16}\n"
                    "spikeDetection:\n  channelGroups:\n"
                    "    - {channels: [0, 1, 2, 3], nSamples: 32, peakSampleIndex: 16}\n"
                    "    - {channels: [4, 5, 6, 7], nSamples: 32, peakSampleIndex: 16}\n")
        open(os.path.join(d, "s.res.cmstd.1"), "wb").close()
        open(os.path.join(d, "s.spk.standard.1"), "wb").close()
        r = subprocess.run(["bash", RUNNER, "1", "fiber-flag-artifacts"], capture_output=True, text=True,
                           env=env(d), cwd=d, timeout=300)
        check(r.returncode == 0 and "has 0 spike(s)" in r.stderr and "Traceback" not in r.stdout + r.stderr,
              "a group with an empty .res: not sorted, exit 0, no stage run", r.stdout + r.stderr)
        # a group of 10 spikes under a two-step plan: both outs written, every spike in cluster 0
        np.arange(1000, 11000, 1000, dtype=np.int64).tofile(os.path.join(d, "s.res.cmstd.3"))
        with open(os.path.join(d, "s.yaml"), "a") as f:
            f.write("    - {channels: [0, 1, 2, 3], nSamples: 32, peakSampleIndex: 16}\n")
        plan = os.path.join(d, "plan.yaml")
        with open(plan, "w") as f:
            f.write("pipeline:\n  - {stage: fiber-flag-artifacts, name: flag}\n"
                    "  - {stage: fiber-session, name: session, out: fc_session}\n"
                    "  - {stage: fiber-clean, name: clean, in: fc_session, out: fc_clean}\n")
        r = subprocess.run(["bash", RUNNER, "3", "--plan", plan], capture_output=True, text=True,
                           env=env(d), cwd=d, timeout=300)
        outs = [os.path.join(d, f"s.clu.stderiv.3.{t}") for t in ("fc_session", "fc_clean")]
        got = [nio.read_clu_file(p)[1] if os.path.exists(p) else None for p in outs]
        check(r.returncode == 0 and "not sorted" in r.stderr
              and all(g is not None and len(g) == 10 and not np.any(g) for g in got),
              "10 spikes (under 400): not sorted, every plan out written with the 10 spikes in cluster 0",
              r.stdout + r.stderr)
        r = subprocess.run(["bash", RUNNER, "3", "--plan", plan], capture_output=True, text=True,
                           env=dict(env(d), FK_GROUP_MIN_SPIKES="5"), cwd=d, timeout=300)
        check("not sorted" not in r.stderr and "flag" in r.stdout + r.stderr,
              "NEGATIVE CONTROL: at or above FK_GROUP_MIN_SPIKES the plan runs", r.stdout + r.stderr)
        r = subprocess.run(["bash", RUNNER, "2", "fiber-flag-artifacts"], capture_output=True, text=True,
                           env=env(d), cwd=d, timeout=300)
        check(r.returncode != 0 and "not sorted" not in r.stderr,
              "NEGATIVE CONTROL: a group without a .res is still an error", r.stdout + r.stderr)

    t = np.arange(32)
    spike = (-np.exp(-0.5 * ((t - 16) / 1.3) ** 2))[:, None] * np.array([1.0, .6, .3, .1])[None, :]
    big = np.rint(spike * 20000).astype(np.int16)                 # a large spike, below the rail
    clip = np.full((32, 4), 32767, np.int16)                      # a window at the rail
    clip[:3] = 31000
    W = np.stack([big, clip])
    _, _, pk = ffa.spike_features(W, 2, 32, 4)
    check(pk[1] >= 32000, f"a window at the rail is saturated (peak {pk[1]:.0f})")
    check(pk[0] < 32000, f"NEGATIVE CONTROL: a large spike below the rail is not (peak {pk[0]:.0f})")
    print("test_edge_groups: " + ("PASS" if not fails else "FAIL") + f" ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
