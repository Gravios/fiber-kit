#!/usr/bin/env python3
"""test_plugin_profile.py -- ndm_fiber-kit writes the session's fiber-kit config from a profile
(ndm plugin protocol 2).

  - init_config.materialize: written; current on a second run; updated when the overrides change and
    when the profile text changes (a new release); kept, with a warning, when edited by hand or not a
    managed file; force rewrites; never leaves an existing file; an override sets a knob the profile
    has in place (its comment kept) and appends one it has not; the file loads with the overrides
    (config.load_global_config); fk list config names its profile.
  - ndm_fiber-kit run: the profile, profileOverrides and profileFile of programs[ndm_fiber-kit] give the
    file and $FK_CONFIG of the run; a pipeline node's own values ($NDM_NODE_PARAMS) win; the run on a
    signal base (rat01-es1) sets FK_SESS to it.
  - NEGATIVE CONTROLS: no profile -> no file and no FK_CONFIG; a node file for another program is
    ignored; a bad override stops the run (exit 2) before the runner starts.
"""
import io
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from fiber_kit import init_config as ic        # noqa: E402
from fiber_kit import ndm_fiber_kit as plugin  # noqa: E402
from fiber_kit import config                   # noqa: E402

fails = 0


def check(ok, what, detail=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok and detail:
        print("        " + str(detail)[-800:])
    fails += not ok


SESSION = """acquisitionSystem: {nChannels: 4, samplingRate: 20000, nBits: 16}
spikeDetection:
  channelGroups:
    - {channels: [0, 1, 2, 3], nSamples: 32, peakSampleIndex: 16}
programs:
  - name: ndm_fiber-kit
    parameters:
%s
"""


def session_file(d, params, name="rat01"):
    rows = "\n".join(f"      - {{name: {k}, value: '{v}'}}" for k, v in params.items()) or "      []"
    with open(os.path.join(d, name + ".yaml"), "w") as fh:
        fh.write(SESSION % rows)


def run_plugin(d, session, env_extra=None):
    """Run ndm_fiber-kit on `session` with a stand-in runner that records its environment."""
    log = os.path.join(d, "runner.log")
    runner = os.path.join(d, "runner.sh")
    with open(runner, "w") as fh:
        fh.write(f'#!/bin/bash\necho "FK_CONFIG=${{FK_CONFIG:-}} FK_SESS=$FK_SESS args=$*" >> "{log}"\n')
    old_runner, old_env = plugin._runner, dict(os.environ)
    plugin._runner = lambda: runner
    os.environ.update(env_extra or {})
    err, real = io.StringIO(), sys.stderr
    sys.stderr = err
    try:
        rc = plugin.main([os.path.join(d, session + ".yaml")])
    finally:
        sys.stderr = real
        plugin._runner = old_runner
        os.environ.clear()
        os.environ.update(old_env)
    got = Path(log).read_text().strip() if os.path.exists(log) else ""
    if os.path.exists(log):
        os.remove(log)
    return rc, got, err.getvalue()


def main():
    print("materialize")
    with tempfile.TemporaryDirectory() as d:
        t = os.path.join(d, "fiber-kit.yaml")
        e = io.StringIO()
        st = [ic.materialize("best", "FK_SESSION_RKK_DIMS=9; FK_NEW_KNOB=on", t, err=e)[0],
              ic.materialize("best", "FK_SESSION_RKK_DIMS=9; FK_NEW_KNOB=on", t, err=e)[0],
              ic.materialize("best", "FK_SESSION_RKK_DIMS=8", t, err=e)[0]]
        check(st == ["written", "current", "updated"], f"written, current, updated on new overrides: {st}")
        text = Path(t).read_text()
        line = [ln for ln in text.splitlines() if ln.startswith("FK_SESSION_RKK_DIMS:")]
        check(len(line) == 1 and line[0].split()[1] == "8" and "SVD components" in line[0],
              "a knob the profile has is set in place, its comment kept", line)
        g = config.load_global_config(t)
        check(str(g.get("FK_SESSION_RKK_DIMS")) == "8" and "FK_NEW_KNOB" not in g,
              "the file loads with the override; the dropped override is gone")
        ic.materialize("best", "FK_NEW_KNOB=on", t, err=e)
        check(config.load_global_config(t).get("FK_NEW_KNOB") in ("on", True),
              "a knob the profile has not is appended")
        check(ic.current_profile(t) == ("best", "managed"),
              f"fk list config: the profile with overrides, not 'edited': {ic.current_profile(t)}")
        e2 = io.StringIO()
        ic.materialize("best", "FK_SESION_RKK_DIMS=9", t, err=e2)
        check("FK_SESION_RKK_DIMS" in e2.getvalue() and "misspelled" in e2.getvalue(),
              "an override no shipped profile sets: warned", e2.getvalue())
        e3 = io.StringIO()
        ic.materialize("best", "FK_SESSION_RKK_DIMS=9", t, err=e3)
        check("misspelled" not in e3.getvalue(), "NEGATIVE CONTROL: a known knob: no warning", e3.getvalue())
        ic.materialize("best", "FK_NEW_KNOB=on", t, err=io.StringIO())
        # a new release: the managed file's recorded text no longer is what the profile gives
        with open(t) as fh:
            lines = fh.read().split("\n")
        body = "\n".join(lines[4:]) + "# a knob an older release had\n"
        lines[3] = "# text: sha1 " + ic._digest(body)
        Path(t).write_text("\n".join(lines[:4]) + "\n" + body)
        check(ic.materialize("best", "FK_NEW_KNOB=on", t, err=e)[0] == "updated",
              "an unedited file of an older release is updated")
        Path(t).write_text(Path(t).read_text() + "FK_MY_EDIT: 1\n")
        e = io.StringIO()
        check(ic.materialize("best", "", t, err=e)[0] == "kept" and "edited by hand" in e.getvalue(),
              "a hand-edited file is kept, with a warning")
        check(ic.materialize("best", "", t, "never", err=e)[0] == "unchanged", "never: an existing file is left")
        check(ic.materialize("best", "", t, "force", err=e)[0] == "updated" and "FK_MY_EDIT" not in Path(t).read_text(),
              "force: rewritten")
        Path(t).write_text("FK_PLAIN: 1\n")
        e = io.StringIO()
        check(ic.materialize("exp", "", t, err=e)[0] == "kept" and "not a managed config" in e.getvalue(),
              "an unmanaged fiber-kit.yaml is kept")
        for bad in ("FK_X", "fk_x=1", "X=1"):
            try:
                ic.parse_overrides(bad)
                check(False, f"bad override {bad!r} refused")
            except ValueError:
                check(True, f"bad override {bad!r} refused")

    print("ndm_fiber-kit")
    with tempfile.TemporaryDirectory() as d:
        session_file(d, {"profile": "best", "profileOverrides": "FK_SESSION_RKK_DIMS=7"})
        rc, got, err = run_plugin(d, "rat01")
        cfg = os.path.join(d, "fiber-kit.yaml")
        check(rc == 0 and got == f"FK_CONFIG={cfg} FK_SESS=rat01 args=1" and os.path.isfile(cfg)
              and str(config.load_global_config(cfg).get("FK_SESSION_RKK_DIMS")) == "7",
              "programs: profile best + override -> fiber-kit.yaml beside the session, the run reads it", (got, err))

        # a pipeline node of round 2 on the signal base rat01-es1, its own profile and file
        os.symlink("rat01.yaml", os.path.join(d, "rat01-es1.yaml"))
        node = os.path.join(d, "node.params")
        Path(node).write_text("program: ndm_fiber-kit\nprofile\texp\nprofileFile\tfiber-kit-r2.yaml\n"
                              "profileOverrides\t\n")
        rc, got, err = run_plugin(d, "rat01-es1", {"NDM_NODE_PARAMS": node})
        cfg2 = os.path.join(d, "fiber-kit-r2.yaml")
        check(rc == 0 and got == f"FK_CONFIG={cfg2} FK_SESS=rat01-es1 args=1"
              and ic.read_managed(cfg2)[0] == "exp" and ic.read_managed(cfg2)[1] == "FK_SESSION_RKK_DIMS=7",
              "a node's own profile and file win; its empty override does not; FK_SESS is the signal base",
              (got, err))

        Path(node).write_text("program: ndm_klustakwik\nprofile\tklusters\n")
        rc, got, err = run_plugin(d, "rat01", {"NDM_NODE_PARAMS": node})
        check(ic.read_managed(cfg)[0] == "best", "NEGATIVE CONTROL: a node file of another program is ignored")

        session_file(d, {"profile": "best", "profileOverrides": "FK_SESSION_RKK_DIMS"})
        rc, got, err = run_plugin(d, "rat01")
        check(rc == 2 and got == "" and "is not <FK_ knob>=value" in err,
              "NEGATIVE CONTROL: a bad override stops the run before the runner", (rc, got, err))

    with tempfile.TemporaryDirectory() as d:
        session_file(d, {})
        rc, got, err = run_plugin(d, "rat01")
        check(rc == 0 and got == "FK_CONFIG= FK_SESS=rat01 args=1" and not os.path.exists(os.path.join(d, "fiber-kit.yaml")),
              "NEGATIVE CONTROL: no profile -> no file, no FK_CONFIG", (got, err))

    print("test_plugin_profile: " + ("PASS" if fails == 0 else f"FAIL ({fails})"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
