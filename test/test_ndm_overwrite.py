#!/usr/bin/env python3
"""test_ndm_overwrite.py -- ndm_fiber-kit skips a spike group already sorted unless flagged for
overwrite (2026-12-12).

"Sorted": every .clu the plan writes is there, the newest newer than the group's .res.

  - a second run skips the sorted group ("already sorted"), and its files are not touched;
  - a .res rewritten during the plan (fiber-session's realign commit: newer than the first step's
    .clu, older than the last's) is still sorted (0.109.0 sorted every group again on every run);
  - the group detected again (its .res newer) is sorted again;
  - overwrite: yes (the programs entry), --overwrite, FK_OVERWRITE=1 and NDM_OVERWRITE=1 (ndm_start
    runs the step again: its parameters changed, or NDM_RERUN=1) each sort it again;
  - a config rewritten after the sort: still skipped (the .clu may be curated), with a warning that says so;
    NEGATIVE CONTROL: no warning while the config is older than the sort;
  - a stage whose command is not on PATH (installed editable, pulled, not reinstalled) runs as its module;
  - NEGATIVE CONTROL: a stage list on the command line is run, sorted or not;
  - NEGATIVE CONTROL: a plan with a .clu missing (another profile's plan) is run.

The group has 10 spikes, under FK_GROUP_MIN_SPIKES: a "sort" writes the plan's outs as noise,
quickly, through the same runner.
"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
fails = 0


def check(what, ok, detail=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok and detail:
        print("        " + str(detail)[-1500:])
    fails += not ok


def session(d, overwrite=None):
    with open(os.path.join(d, "s.yaml"), "w") as f:
        f.write("acquisitionSystem: {nChannels: 4, samplingRate: 20000, nBits: 16}\n"
                "spikeDetection:\n  channelGroups:\n"
                "    - {channels: [0, 1, 2, 3], nSamples: 32, peakSampleIndex: 16}\n")
        if overwrite is not None:
            f.write("programs:\n  - name: ndm_fiber-kit\n    parameters:\n"
                    f"      - {{name: overwrite, value: '{overwrite}', status: Optional}}\n")


def run(d, *extra, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FK_", "NDM_"))}
    env["PYTHONPATH"] = os.pathsep.join([SRC, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.update(env_extra or {})
    r = subprocess.run([sys.executable, "-m", "fiber_kit.ndm_fiber_kit", "s.yaml", *extra],
                       capture_output=True, text=True, env=env, cwd=d, timeout=600)
    return r, r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as d:
        np.arange(1000, 11000, 1000, dtype=np.int64).tofile(os.path.join(d, "s.res.cmstd.1"))
        plan = ("pipeline:\n  - {stage: fiber-session, name: session, out: fc_session}\n"
                "  - {stage: fiber-clean, name: clean, in: fc_session, out: fc_clean}\n")
        with open(os.path.join(d, "fiber-kit.yaml"), "w") as f:
            f.write(plan)
        session(d)
        clu = os.path.join(d, "s.clu.stderiv.1.fc_clean")
        r, out = run(d)
        check("the first run sorts the group", r.returncode == 0 and os.path.exists(clu)
              and "already sorted" not in out, out)
        t0 = os.path.getmtime(clu)
        time.sleep(1.1)
        r, out = run(d)
        check("a second run skips it, its files untouched",
              r.returncode == 0 and "already sorted" in out and os.path.getmtime(clu) == t0, out)
        # fiber-session's realign commit rewrites the .res after its own .clu: the first step's file is
        # older than the .res, the last step's newer -- sorted all the same
        res = os.path.join(d, "s.res.cmstd.1"); first = os.path.join(d, "s.clu.stderiv.1.fc_session")
        os.utime(first, (t0 - 20, t0 - 20)); os.utime(res, (t0 - 10, t0 - 10))
        r, out = run(d)
        check("the .res rewritten during the plan (newer than the first step's .clu, older than the last's): "
              "still sorted, skipped", r.returncode == 0 and "already sorted" in out, out)
        os.utime(os.path.join(d, "s.res.cmstd.1"))                  # detected again
        r, out = run(d)
        check("the group detected again (.res newer) is sorted again",
              "already sorted" not in out and os.path.getmtime(clu) > t0, out)
        for what, extra, env_extra, ow in (("overwrite: yes", (), None, "yes"),
                                           ("--overwrite", ("--overwrite",), None, None),
                                           ("FK_OVERWRITE=1", (), {"FK_OVERWRITE": "1"}, None),
                                           ("NDM_OVERWRITE=1 (ndm_start: parameters changed, NDM_RERUN)", (),
                                            {"NDM_OVERWRITE": "1"}, None)):
            session(d, ow)
            r, out = run(d, *extra, env_extra=env_extra)
            check(f"{what} sorts it again", r.returncode == 0 and "already sorted" not in out
                  and "not sorted" in out, out)
        session(d)
        cfg = os.path.join(d, "fiber-kit.yaml"); t1 = os.path.getmtime(clu)
        r, out = run(d, env_extra={"FK_CONFIG": cfg})
        check("NEGATIVE CONTROL: a config older than the sort: skipped, no warning",
              "already sorted" in out and "newer than this sort" not in out, out)
        os.utime(cfg, (t1 + 60, t1 + 60))
        r, out = run(d, env_extra={"FK_CONFIG": cfg})
        check("a config rewritten after the sort: skipped, its files untouched, and said",
              "already sorted" in out and "newer than this sort" in out and os.path.getmtime(clu) == t1, out)
        r, out = run(d, "fiber-flag-artifacts")
        check("NEGATIVE CONTROL: a stage list given is run", "already sorted" not in out, out)
        # an editable install after a `git pull`: the module of a new stage is there, its command is not
        bare = os.path.join(d, "bin"); os.mkdir(bare); os.symlink(sys.executable, os.path.join(bare, "python3"))
        r, out = run(d, "fiber-flag-artifacts", env_extra={"PATH": bare + ":/usr/bin:/bin", "FK_PYTHON": sys.executable,
                                                              "FK_GROUP_MIN_SPIKES": "1"})
        check("a stage whose command is not on PATH runs as its module, and says so",
              "fiber-flag-artifacts is not on PATH: running fiber_kit.fiber_flag_artifacts" in out
              and "command not found" not in out and "No module named" not in out, out)
        with open(os.path.join(d, "fiber-kit.yaml"), "a") as f:
            f.write("  - {stage: fiber-xcorr-merge, name: merge, in: fc_clean, out: fc_xcm}\n")
        r, out = run(d)
        check("NEGATIVE CONTROL: a plan with a .clu missing is run", "already sorted" not in out
              and os.path.exists(os.path.join(d, "s.clu.stderiv.1.fc_xcm")), out)
    print("test_ndm_overwrite: " + ("PASS" if not fails else "FAIL") + f" ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
