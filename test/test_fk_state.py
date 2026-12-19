#!/usr/bin/env python3
# test_fk_state.py -- `fk status`, `fk knob`, `fk doctor` (fk_state.py).
#
#   * status: a step whose out-stage exists is done, stale when its in-stage is newer (control: touching the
#     input makes a done step stale), missing without its output; the next step to run is named;
#   * knob: the comment, every profile's value and the code that reads it (fiber_autosort.py for
#     FK_AUTOSORT_THR; fiber_cluster.py by its prefix for FK_CLUSTER_K_PER); prefixes, globs and substrings
#     match; an exported value is reported; an unknown name is refused; every knob of the shipped profiles has
#     a reader (none of them a stale name);
#   * doctor: the runner's version is checked against the package's (a mismatch fails), the completion script's
#     stamp (an old one warns).
import io
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fk_state as fs, neuro_io as nio, init_config as ic, __version__   # noqa: E402

fails = 0


def check(cond, what):
    global fails
    print(f"  {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        fails += 1


def main():
    tmp = tempfile.mkdtemp(prefix="fkstate-")
    old_cwd = os.getcwd()
    try:
        d = os.path.join(tmp, "rat01")
        os.makedirs(d)
        base = os.path.join(d, "rat01")
        with open(base + ".yaml", "w") as fh:
            fh.write("x: 1\n")
        shutil.copy(ic.profile_path("cluster"), base + ".fk.cluster.yaml")
        ids = np.zeros(100, np.int64)
        t0 = 1_700_000_000
        for k, tag in enumerate(("fc_cluster", "fc_cluster_autoclean", "fc_cluster_sparse")):
            p = f"{base}.clu.stderiv.7.{tag}"
            nio.write_clu_file(p, ids)
            os.utime(p, (t0 + 10 * k, t0 + 10 * k))
        os.chdir(d)
        out = io.StringIO()
        fs.cmd_status(7, out=out)
        txt = out.getvalue()
        row = {ln.split()[1]: ln for ln in txt.splitlines() if ln[:1].isdigit()}
        check("done" in row["fiber-cluster-1"] and "done" in row["fiber-sparse-1"], "status: steps with outputs are done")
        check("missing" in row["fiber-lowmix-1"] and "next: fk run 7 --from lowmix" in txt, "status: missing, and the next step")
        os.utime(f"{base}.clu.stderiv.7.fc_cluster_autoclean", (t0 + 100, t0 + 100))     # the input written later
        out = io.StringIO()
        fs.cmd_status(7, out=out)
        row = {ln.split()[1]: ln for ln in out.getvalue().splitlines() if ln[:1].isdigit()}
        check("stale" in row["fiber-sparse-1"] and "done" in row["fiber-autoclean-1"],
              "status: an input newer than the output is stale (control)")

        out = io.StringIO()
        fs.cmd_knob(["autosort_thr"], out=out)
        txt = out.getvalue()
        check(txt.startswith("FK_AUTOSORT_THR\n") and "cluster=0.12" in txt and "read by: fiber_autosort.py" in txt,
              "knob: comment, profiles, reader")
        check("rat01.fk.cluster.yaml: 0.12" in txt, "knob: the value in this folder's config")
        out = io.StringIO()
        fs.cmd_knob(["CLUSTER_K_PER"], out=out)
        check("fiber_cluster.py (by its prefix FK_CLUSTER_)" in out.getvalue(), "knob: a table-built knob found by its prefix")
        out = io.StringIO()
        fs.cmd_knob(["*_JOBS"], names_only=True, out=out)
        names = out.getvalue().split()
        check(names and all(n.endswith("_JOBS") for n in names) and "FK_AUTOSORT_JOBS" in names, "knob: a glob")
        out = io.StringIO()
        fs.cmd_knob(["AUTOSORT"], names_only=True, out=out)
        check(set(out.getvalue().split()) >= {"FK_AUTOSORT_THR", "FK_AUTOSORT_VETO_K"}, "knob: a prefix")
        os.environ["FK_AUTOSORT_THR"] = "0.2"
        out = io.StringIO()
        fs.cmd_knob(["FK_AUTOSORT_THR"], out=out)
        del os.environ["FK_AUTOSORT_THR"]
        check("environment: FK_AUTOSORT_THR=0.2" in out.getvalue(), "knob: an exported value")
        try:
            fs.cmd_knob(["no_such_knob_x"], out=io.StringIO())
            check(False, "knob: an unknown name is refused")
        except fs.StateError:
            check(True, "knob: an unknown name is refused")
        prof = {s: fs.profile_knobs(ic.profile_text(s)[2]) for s in ic.PROFILES}
        allk = sorted({k for v in prof.values() for k in v})
        orphans = [k for k in allk if not fs.readers(k)]
        check(not orphans, f"knob: every knob of the shipped profiles has a reader ({len(allk)}; none: {orphans[:5]})")

        home = os.path.join(tmp, "home")
        os.makedirs(os.path.join(home, ".zfunc"))
        with open(os.path.join(home, ".zfunc", "_fk"), "w") as fh:
            fh.write("#compdef fk\n# zsh completion for fiber-kit 0.1.0 (fk ...)\n")
        out = io.StringIO()
        fs.cmd_doctor(out=out, home=home, environ={})
        txt = out.getvalue()
        check(f"fiber-kit {__version__}" in txt and "ok   fiber-pipeline" in txt, "doctor: the runner matches the package")
        check("warn tab completion" in txt and "0.1.0" in txt, "doctor: an old completion script warns")
        runner = fs.ps.runner_path()
        fake = os.path.join(tmp, "fiber-pipeline")
        with open(runner) as fh, open(fake, "w") as gh:
            gh.write(fh.read().replace(f'FK_RUNNER_VERSION="{__version__}"', 'FK_RUNNER_VERSION="0.0.1"'))
        real = fs.ps.runner_path
        fs.ps.runner_path = lambda: fake
        try:
            out = io.StringIO()
            rc = fs.cmd_doctor(out=out, home=home, environ={})
        finally:
            fs.ps.runner_path = real
        check(rc == 1 and "FAIL fiber-pipeline" in out.getvalue(), "doctor: a runner of another version fails (control)")
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    print(f"test_fk_state: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    sys.exit(1 if fails else 0)
