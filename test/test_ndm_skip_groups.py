#!/usr/bin/env python3
"""test_ndm_skip_groups.py -- ndm_fiber-kit logs a failed group and skips it (2026-12-11).

One group's error failed the node, and ndmanager then skipped every step after it (the gate of a
two-round pipeline included) although the other groups were sorted.

  - a session of two groups, one failing (no .res), one not: exit 0, a warning naming the group,
    and <session>.fiber-kit.failed.tsv listing it;
  - a later run with no failure removes the listing;
  - NEGATIVE CONTROL: every group failing fails the run.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
fails = 0


def check(what, ok, detail=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok and detail:
        print("        " + str(detail)[-1500:])
    fails += not ok


def run(d, yaml_groups):
    with open(os.path.join(d, "s.yaml"), "w") as f:
        f.write("acquisitionSystem: {nChannels: 8, samplingRate: 20000, nBits: 16}\n"
                "spikeDetection:\n  channelGroups:\n" + "".join(
                    f"    - {{channels: [{4 * (g - 1)}, {4 * (g - 1) + 1}, {4 * (g - 1) + 2}, {4 * (g - 1) + 3}], "
                    "nSamples: 32, peakSampleIndex: 16}\n" for g in yaml_groups))
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = os.pathsep.join([SRC, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return subprocess.run([sys.executable, "-m", "fiber_kit.ndm_fiber_kit", "s.yaml", "fiber-flag-artifacts"],
                          capture_output=True, text=True, env=env, cwd=d, timeout=600)


def main():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "s.res.cmstd.2"), "wb").close()        # group 2: empty, not sorted, ends well
        listing = os.path.join(d, "s.fiber-kit.failed.tsv")
        r = run(d, [1, 2])                                           # group 1: no .res, fails
        out = r.stdout + r.stderr
        rows = open(listing).read().splitlines() if os.path.exists(listing) else []
        check("one group failing of two: exit 0, a warning naming it, the listing has it",
              r.returncode == 0 and "1 of 2 group(s) failed and were skipped: g1" in out
              and len(rows) == 2 and rows[1].startswith("1\t"), out + str(rows))
        open(os.path.join(d, "s.res.cmstd.1"), "wb").close()
        r = run(d, [1, 2])
        check("a run with no failure removes the listing", r.returncode == 0 and not os.path.exists(listing),
              r.stdout + r.stderr)
        os.remove(os.path.join(d, "s.res.cmstd.1"))
        r = run(d, [1])
        check("NEGATIVE CONTROL: every group failing fails the run",
              r.returncode != 0 and "every group failed" in r.stdout + r.stderr, r.stdout + r.stderr)
    print("test_ndm_skip_groups: " + ("PASS" if not fails else "FAIL") + f" ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
