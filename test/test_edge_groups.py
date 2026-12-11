#!/usr/bin/env python3
"""test_edge_groups.py -- groups at the edges of what a sort gets (audit of the klusters profile,
2026-12-11).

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
