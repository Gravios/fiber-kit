#!/usr/bin/env python3
"""test_ndm_skip_groups.py -- ndm_fiber-kit logs a failed group and skips it (2026-12-11).

One group's error failed the node, and ndmanager then skipped every step after it (the gate of a
two-round pipeline included) although the other groups were sorted.

  - a session of two groups, one failing (no .res), one not: exit 0, a warning naming the group,
    and <session>.fiber-kit.failed.tsv listing it;
  - a later run with no failure removes the listing;
  - under neurosuite-3's ndm_start (NDM_PARTLY_DONE=13) some groups failed: exit 13, partly done
    (the next run retries them); NEGATIVE CONTROL: none failed: 0;
  - (without NDM_PARTLY_DONE, some failed: exit 0, above);
  - NEGATIVE CONTROL: every group failing fails the run;
  - the node's parameter prefix (0.199.0) reaches fiber-pipeline as $FK_PREFIX; an empty one changes
    nothing (NEGATIVE CONTROL); one with a slash is refused.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
fails = 0


def check(what, ok, detail=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok and detail:
        print("        " + str(detail)[-1500:])
    fails += not ok


def run(d, yaml_groups, extra=None, prefix=None):
    with open(os.path.join(d, "s.yaml"), "w") as f:
        if prefix is not None:
            f.write("programs:\n  - name: ndm_fiber-kit\n    parameters:\n"
                    f"      - {{name: prefix, value: '{prefix}', status: Optional}}\n")
        f.write("acquisitionSystem: {nChannels: 8, samplingRate: 20000, nBits: 16}\n"
                "spikeDetection:\n  channelGroups:\n" + "".join(
                    f"    - {{channels: [{4 * (g - 1)}, {4 * (g - 1) + 1}, {4 * (g - 1) + 2}, {4 * (g - 1) + 3}], "
                    "nSamples: 32, peakSampleIndex: 16}\n" for g in yaml_groups))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FK_", "NDM_"))}
    env["PYTHONPATH"] = os.pathsep.join([SRC, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.update(extra or {})
    return subprocess.run([sys.executable, "-m", "fiber_kit.ndm_fiber_kit", "s.yaml", "fiber-flag-artifacts"],
                          capture_output=True, text=True, env=env, cwd=d, timeout=600)


def main():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "s.res.cmstd.2"), "wb").close()        # group 2: empty, not sorted, ends well
        listing = os.path.join(d, "s.fiber-kit.failed.tsv")
        r = run(d, [1, 2])                                           # group 1: no .res, fails
        out = r.stdout + r.stderr
        rows = Path(listing).read_text().splitlines() if os.path.exists(listing) else []
        check("one group failing of two: exit 0, a warning naming it, the listing has it",
              r.returncode == 0 and "1 of 2 group(s) failed and were skipped: g1" in out
              and len(rows) == 2 and rows[1].startswith("1\t"), out + str(rows))
        open(os.path.join(d, "s.res.cmstd.1"), "wb").close()
        r = run(d, [1, 2])
        check("a run with no failure removes the listing", r.returncode == 0 and not os.path.exists(listing),
              r.stdout + r.stderr)
        os.remove(os.path.join(d, "s.res.cmstd.1"))
        r = run(d, [1, 2], {"NDM_PARTLY_DONE": "13"})
        check("under an ndm_start that knows exit 13 (NDM_PARTLY_DONE=13), some groups failed: exit 13",
              r.returncode == 13 and "partly done" in r.stdout + r.stderr, r.stdout + r.stderr)
        open(os.path.join(d, "s.res.cmstd.1"), "wb").close()
        r = run(d, [1, 2], {"NDM_PARTLY_DONE": "13"})
        check("NEGATIVE CONTROL: none failed: exit 0 there too", r.returncode == 0, r.stdout + r.stderr)
        os.remove(os.path.join(d, "s.res.cmstd.1"))
        r = run(d, [1])
        check("NEGATIVE CONTROL: every group failing fails the run",
              r.returncode != 0 and "every group failed" in r.stdout + r.stderr, r.stdout + r.stderr)
    # the node's prefix parameter reaches the runner as $FK_PREFIX (fk run --prefix): a runner that
    # only writes down what it was given
    code = ("import os, sys\nsys.path.insert(0, sys.argv[1])\nfrom fiber_kit import ndm_fiber_kit as n\n"
            "n._runner = lambda: os.path.join(os.getcwd(), 'stub.sh')\nsys.exit(n.main(['s.yaml']))\n")
    with tempfile.TemporaryDirectory() as d:
        Path(d, "stub.sh").write_text('echo "group=$1 prefix=[${FK_PREFIX:-}] skip=[${FK_SKIP_DONE:-}]" >> seen.txt\n')
        env = {k: v for k, v in os.environ.items() if not k.startswith(("FK_", "NDM_"))}

        def node(prefix):
            run(d, [], prefix=prefix)                                  # writes s.yaml only (no group: nothing runs)
            with open(os.path.join(d, "s.yaml"), "a") as f:
                f.write("    - {channels: [0, 1, 2, 3], nSamples: 32, peakSampleIndex: 16}\n")
            Path(d, "seen.txt").unlink(missing_ok=True)
            r = subprocess.run([sys.executable, "-c", code, SRC], capture_output=True, text=True, env=env, cwd=d, timeout=120)
            return r, (Path(d, "seen.txt").read_text() if Path(d, "seen.txt").exists() else "")

        r, seen = node("r9_")
        check("prefix: r9_ reaches the runner as $FK_PREFIX, with the skip of sorted groups still asked",
              r.returncode == 0 and seen == "group=1 prefix=[r9_] skip=[1]\n", seen + r.stderr)
        r, seen = node("")
        check("NEGATIVE CONTROL: an empty prefix sets none", r.returncode == 0 and seen == "group=1 prefix=[] skip=[1]\n", seen + r.stderr)
        r, seen = node("r9/x")
        check("a prefix that is no part of a file name is refused before anything runs",
              r.returncode == 2 and "letters, digits" in r.stderr and not seen, seen + r.stderr)
    print("test_ndm_skip_groups: " + ("PASS" if not fails else "FAIL") + f" ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
