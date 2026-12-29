#!/usr/bin/env python3
"""
run_all.py — one entry point for every check in this repo.

Six independent checks accumulated here with no way to run them together, which
is how a suite rots: a check nobody runs is a check nobody notices failing.

Tests are DISCOVERED, not listed.  Any test/test_*.py is picked up, so adding one
needs no edit here -- the same rule the doc generator and the startup smoke test
use for their own inputs.  The contract is the one the existing tests already
follow: exit non-zero on failure.

Also runs the checks that are not test files:
  * tools/gen_stages_doc.py --check --template  (docs/plans match the parsers)
  * tools/gen_config_doc.py --check  (docs/config.md matches the yaml; every knob read is listed)
  * tools/gen_best_profile.py --check  (fiber-kit-best.yaml is generated from fiber-kit-exp.yaml)
  * ruff, when installed, using the config already in pyproject.toml: a finding fails the suite
    (--advisory-lint only reports it)

The checks are independent processes with their own temporary folders, so they run side by side
(-j, default: the cores).  Every run writes a REPORT to send back when something fails
(--report DIR, default test-report/ in the repo; in .gitignore):
  * report.txt   the machine and versions, the table, and for each failure its KIND (below),
                 the lines that name what failed and the end of its output -- made to be pasted;
  * report.json  the same, for a program;
  * logs/<check>.log  the whole output of every check that did not pass.
The kinds: `check failed` (a test's own FAIL lines), `exception: <Type>` (a traceback),
`missing package: <name>`, `timeout`, `crash (signal N)`, `generated file out of date`, `lint`,
`exit code N`.

Usage:
    python3 test/run_all.py              # everything, on every core
    python3 test/run_all.py --fast       # skip the slow ones (see SLOW below)
    python3 test/run_all.py -j 1         # one after the other, as before 0.198.2
    python3 test/run_all.py -k collide   # only the checks with "collide" in their name
    python3 test/run_all.py --failed     # only what did not pass in the last report
    python3 test/run_all.py -v           # show each check's output
    NS3_ROOT=/path/to/neurosuite-3 python3 test/run_all.py
        # lets test_shared_contract compare the cross-repo tables directly
        # instead of only printing their hashes
"""
import argparse
import concurrent.futures
import glob
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# The tests compare against numpy results, some bit for bit.  Since 0.87.5 the GPU backend is on by
# default wherever CuPy sees a device, so the suite pins numpy unless FIBER_KIT_GPU is set already
# (test/verify_optimizations.py --gpu is the GPU-vs-numpy check).
os.environ.setdefault("FIBER_KIT_GPU", "0")

# Each spawns one interpreter per stage, so they cost about a minute.  Worth it
# in CI, not worth it on every save -- hence --fast.
SLOW = {"test_stage_startup.py", "test_consensus.py", "test_cluster.py", "test_session_deconv.py", "test_session_exclude_units.py",
        # over 100 s each on two cores (0.198.2): the runner's knobs (12 min), the CNN, every profile and plan
        "test_runner_knobs.py", "test_cnn.py", "test_cnn_curated.py", "test_cnn_tidy.py", "test_config_file.py", "test_profiles.py",
        "test_rounds.py", "test_ndm_overwrite.py"}   # consensus: ~3 min of t-SNE runs; cluster: ~40 s, 13 stage runs and a CNN; deconv: three fiber-session runs
SLOW_EXTRA = {"gen_stages_doc --check"}
TAIL = 25                     # lines of a failed check's output in report.txt (all of it is in logs/)


def classify(code, out):
    """What kind of failure an exit code and an output are (the report's KIND), most specific first."""
    if code == 0:
        return ""
    if code == 124:
        return "timeout"
    if code < 0 or code > 128:
        n = -code if code < 0 else code - 128
        try:
            return f"crash (signal {n}, {signal.Signals(n).name})"
        except ValueError:
            return f"crash (signal {n})"
    m = re.findall(r"^(?:ModuleNotFoundError: No module named|ImportError: cannot import name) ['\"]?([\w.]+)", out, re.M)
    if m:
        return f"missing package: {m[-1]}"
    lines = out.splitlines()
    if any(ln.lstrip().startswith("FAIL") for ln in lines):
        return "check failed"
    m = re.findall(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)):? ", out, re.M)
    if m and "Traceback (most recent call last)" in out:
        return f"exception: {m[-1].split('.')[-1]}"
    if any(ln.lstrip().startswith("DRIFT") for ln in lines):
        return "generated file out of date"
    if re.search(r"^Found \d+ errors?\.", out, re.M):
        return "lint"
    return f"exit code {code}"


def run(name, cmd, verbose, timeout=1800):
    """One check -> dict(name, status ok|FAIL|skip, kind, seconds, last, detail [lines], output)."""
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, errors="replace")
        out, code = (r.stdout + r.stderr), r.returncode
    except subprocess.TimeoutExpired as e:
        got = e.stdout or ""
        out = (got if isinstance(got, str) else got.decode(errors="replace")) + f"\ntimed out after {timeout}s"
        code = 124
    except FileNotFoundError as e:
        return dict(name=name, status="skip", kind="not installed", seconds=0.0, last=str(e), detail=[], output=str(e))
    dt = time.time() - t0
    if verbose and out.strip():
        print("─" * 72)
        print(f"{name}\n{out.rstrip()}")
        print("─" * 72)
    lines = [ln.rstrip() for ln in out.strip().splitlines() if ln.strip()]
    # On failure the summary line is the least useful thing to show -- it says how many failed,
    # not which.  Keep the lines that name them: a test's FAIL lines, a generator's DRIFT lines,
    # and of a traceback the place in this repo and the exception.
    detail = []
    if code != 0:
        detail = [ln.strip() for ln in lines if ln.lstrip().startswith(("FAIL", "DRIFT", "ERROR"))][:12]
        if "Traceback (most recent call last)" in out:
            tb = lines[max(i for i, ln in enumerate(lines) if ln.startswith("Traceback")):]
            here = [ln.strip() for ln in tb if ln.lstrip().startswith("File ") and ROOT in ln][-2:]
            detail += here + [ln.strip() for ln in tb[-1:]]
    return dict(name=name, status="ok" if code == 0 else "FAIL", kind=classify(code, out), seconds=dt,
                last=lines[-1] if lines else "", detail=detail, output=out)


def versions():
    """The machine and what the checks ran with: the first lines of the report."""
    v = {"python": platform.python_version(), "platform": platform.platform(), "cores": os.cpu_count()}
    for mod in ("numpy", "scipy", "sklearn", "yaml", "torch", "cupy"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:                       # noqa: BLE001 - absent or broken: the report says which
            v[mod] = "-"
    for key, cmd in (("fiber-kit", ["git", "-C", ROOT, "describe", "--always", "--dirty"]), ("ruff", ["ruff", "--version"])):
        try:
            v[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip() or "-"
        except (OSError, subprocess.TimeoutExpired):
            v[key] = "-"
    try:
        with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as fh:
            v["version"] = re.search(r'^version = "([^"]+)"', fh.read(), re.M).group(1)
    except (OSError, AttributeError):
        v["version"] = "-"
    return v


def write_report(folder, results, info, seconds, argv):
    """report.txt, report.json and logs/<check>.log of what did not pass; returns report.txt's path."""
    logs = os.path.join(folder, "logs")
    os.makedirs(logs, exist_ok=True)
    for f in glob.glob(os.path.join(logs, "*.log")):       # the last run's
        os.remove(f)
    bad = [r for r in results if r["status"] == "FAIL"]
    for r in bad:
        with open(os.path.join(logs, re.sub(r"[^A-Za-z0-9_.-]+", "_", r["name"]) + ".log"), "w", encoding="utf-8") as fh:
            fh.write(r["output"])
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(info=info, argv=argv, seconds=round(seconds, 1),
                       checks=[{k: (round(v, 2) if k == "seconds" else v) for k, v in r.items() if k != "output"}
                               for r in results]), fh, indent=1)
    kinds = {}
    for r in bad:
        kinds.setdefault(r["kind"], []).append(r["name"])
    path = os.path.join(folder, "report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("fiber-kit test report\n" + "  ".join(f"{k} {v}" for k, v in info.items()) + "\n")
        fh.write(f"run_all.py {' '.join(argv)}: {len(results) - len(bad)} of {len(results)} passed, {len(bad)} failed, "
                 f"{sum(r['status'] == 'skip' for r in results)} skipped, {seconds:.0f} s\n")
        for kind, names in sorted(kinds.items()):
            fh.write(f"\n{kind} ({len(names)}): {' '.join(names)}\n")
        for r in bad:
            fh.write(f"\n=== {r['name']}  [{r['kind']}]  {r['seconds']:.1f} s\n")
            for ln in r["detail"]:
                fh.write(f"  {ln[:300]}\n")
            tail = [ln for ln in r["output"].rstrip().splitlines() if ln.strip()][-TAIL:]
            fh.write(f"  --- the last {len(tail)} lines ---\n" + "".join(f"  | {ln[:300]}\n" for ln in tail))
    return path


def main():
    ap = argparse.ArgumentParser(prog="run_all")
    ap.add_argument("--fast", action="store_true", help="skip the slow checks")
    ap.add_argument("-v", "--verbose", action="store_true", help="show each check's output")
    ap.add_argument("--advisory-lint", action="store_true",
                    help="report ruff findings without failing the suite")
    ap.add_argument("--strict-lint", action="store_true", help=argparse.SUPPRESS)   # the default since 0.152.0
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1,
                    help="checks run side by side (default: the cores; 1 = one after the other)")
    ap.add_argument("-k", dest="only", action="append", default=[], metavar="TEXT",
                    help="only the checks with TEXT in their name (repeat for more)")
    ap.add_argument("--failed", action="store_true", help="only the checks that did not pass in the last report")
    ap.add_argument("--report", default=os.path.join(ROOT, "test-report"), metavar="DIR",
                    help="where report.txt, report.json and logs/ go (default: test-report/ in the repo)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds one check may take (default 1800)")
    a = ap.parse_args()
    if a.jobs < 1 or a.timeout < 1:
        ap.error("-j and --timeout are 1 or more")

    checks = []
    for path in sorted(glob.glob(os.path.join(HERE, "test_*.py"))):
        name = os.path.basename(path)
        if a.fast and name in SLOW:
            continue
        checks.append((name, [sys.executable, path]))

    gen = os.path.join(ROOT, "tools", "gen_stages_doc.py")
    if os.path.exists(gen) and not (a.fast and "gen_stages_doc --check" in SLOW_EXTRA):
        checks.append(("gen_stages_doc --check",
                       [sys.executable, gen, "--check", "--template"]))
    gcd = os.path.join(ROOT, "tools", "gen_config_doc.py")
    if os.path.exists(gcd):
        checks.append(("gen_config_doc --check", [sys.executable, gcd, "--check"]))
    gbp = os.path.join(ROOT, "tools", "gen_best_profile.py")
    if os.path.exists(gbp):     # fiber-kit-best.yaml is generated from fiber-kit-exp.yaml
        checks.append(("gen_best_profile --check", [sys.executable, gbp, "--check"]))

    if subprocess.run(["which", "ruff"], capture_output=True).returncode == 0:
        # A finding fails the suite: the tree is clean against the house rules since 0.152.0
        # (pyproject.toml), so a new one is a regression.  --advisory-lint reports without failing.
        checks.append(("ruff" + (" (advisory)" if a.advisory_lint else ""),
                       ["ruff", "check", "."]))

    if a.failed:
        try:
            with open(os.path.join(a.report, "report.json"), encoding="utf-8") as fh:
                last = {c["name"] for c in json.load(fh)["checks"] if c["status"] == "FAIL"}
        except (OSError, ValueError, KeyError):
            print(f"--failed: no report in {a.report}", file=sys.stderr)
            return 2
        checks = [c for c in checks if c[0] in last]
    if a.only:
        checks = [c for c in checks if any(t in c[0] for t in a.only)]
    if not checks:
        print("no check to run" + (" (--failed: the last report has no failure)" if a.failed else ""))
        return 0

    # The longest first, by the last report: the cores are then busy to the end instead of one of
    # them finishing a 10-minute check alone.  The table keeps the listed order.
    took = {}
    try:
        with open(os.path.join(a.report, "report.json"), encoding="utf-8") as fh:
            took = {c["name"]: c.get("seconds", 0) for c in json.load(fh)["checks"]}
    except (OSError, ValueError, KeyError):
        pass
    order = sorted(range(len(checks)), key=lambda i: -took.get(checks[i][0], 1e9 if checks[i][0] in SLOW else 0))
    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(a.jobs, len(checks))) as pool:
        jobs = [None] * len(checks)
        for i in order:
            jobs[i] = pool.submit(run, checks[i][0], checks[i][1], a.verbose, a.timeout)
        if sys.stderr.isatty():
            for _ in concurrent.futures.as_completed(jobs):
                done += 1
                print(f"\r{done}/{len(checks)}", end="", file=sys.stderr, flush=True)
            print("\r" + " " * 12 + "\r", end="", file=sys.stderr)
        results = [j.result() for j in jobs]                  # in the order they were listed
    wall = time.time() - t0

    print(f"\n{'check':38s} {'result':7s} {'time':>7s}  last line")
    print("-" * 100)
    failed = 0
    for r in results:
        if r["status"] == "FAIL" and "advisory" in r["name"]:
            r["status"], r["kind"] = "ok", "advisory: " + r["kind"]
        failed += r["status"] == "FAIL"
        print(f"{r['name']:38s} {r['status']:7s} {r['seconds']:6.1f}s  {(r['kind'] + ': ' if r['status'] == 'FAIL' else '') + r['last'][:78]}")

    # Name the failures.  Without this a red suite tells you only that something
    # broke, and the next step is re-running the check by hand to find out what.
    for r in results:
        if r["status"] == "FAIL":
            print(f"\n  --- {r['name']}  [{r['kind']}] ---")
            for ln in r["detail"]:
                print(f"    {ln[:96]}")

    if not os.environ.get("NS3_ROOT"):
        print("\nNS3_ROOT unset: test_shared_contract only printed its hashes rather than\n"
              "comparing them against the neurosuite-3 checkout.")
    path = write_report(a.report, results, versions(), wall, sys.argv[1:])
    print(f"\n{len(results) - failed}/{len(results)} passed"
          + (f", {failed} FAILED" if failed else "") + f" in {wall:.0f} s on {min(a.jobs, len(checks))} at a time")
    print(f"report: {os.path.relpath(path)}" + (" (send this file; the whole outputs are in logs/ beside it)" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        # Ctrl-C during a subprocess otherwise dumps a traceback through
        # subprocess.communicate, which reads like the runner crashed.
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
