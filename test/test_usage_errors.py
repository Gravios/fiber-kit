#!/usr/bin/env python3
"""test_usage_errors.py -- a wrong command line exits 2 and every stopping message names its command
(audit 2026-12-19, S1; the shared command-line lexicon: 0 ok, 1 a failure, 2 a wrong command line).

  * usage.UsageError: the message on stderr, exit status 2, str() the message;
  * fiber-realign --recut --check: exit 2, "fiber-realign: --recut writes, --check does not";
  * fiber-adlp with --out-variant equal to --in-variant reaches ap.error (exit 2) -- shown with a
    session whose .spk exists;
  * a run-time failure still exits 1 (fiber-realign on a session that is not there: the control);
  * in the source: no SystemExit message starts with "[tag] ", "{_LP} · " or "fiber-x " any more.
"""
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
from fiber_kit.usage import UsageError                   # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += not ok


err = io.StringIO()
try:
    with redirect_stderr(err):
        raise UsageError("fiber-x: --a and --b are mutually exclusive")
except SystemExit as e:
    check(e.code == 2 and str(e) == "fiber-x: --a and --b are mutually exclusive"
          and err.getvalue().strip() == "fiber-x: --a and --b are mutually exclusive",
          "UsageError: the message on stderr, exit 2")


def run(mod, *args, cwd):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-m", mod, *args], cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=300)


with tempfile.TemporaryDirectory() as d:
    r = run("fiber_kit.fiber_realign", "s", "1", "--recut", "--check", cwd=d)
    check(r.returncode == 2 and r.stderr.strip().endswith("fiber-realign: --recut writes, --check does not: pick one"),
          f"fiber-realign --recut --check: exit 2, named ({r.returncode})")
    r = run("fiber_kit.fiber_realign", "nosuch", "1", cwd=d)
    check(r.returncode == 1, f"a run-time failure (no session) still exits 1 ({r.returncode}; the control)")
    with open(os.path.join(d, "s.yaml"), "w") as fh:
        fh.write("acquisitionSystem: {nBits: 16, nChannels: 2, samplingRate: 20000}\n"
                 "spikeDetection:\n  channelGroups:\n    - channels: [0, 1]\n      nSamples: 32\n"
                 "      peakSampleIndex: 16\n")
    with open(os.path.join(d, "s.spk.a.1"), "wb") as fh:
        fh.write(b"\0" * (32 * 2 * 2 * 4))
    r = run("fiber_kit.fiber_adlp", "s", "1", "--in-variant", "a", "--out-variant", "a", cwd=d)
    check(r.returncode == 2 and "--out-variant must differ from --in-variant" in r.stderr,
          f"fiber-adlp: the same variant in and out is a usage error ({r.returncode}: {r.stderr.strip()[-120:]})")

bad = []
rx = re.compile(r'raise SystemExit\(f?["\'](\[[a-z-]+\] |\{_LP\} · |fiber-[a-z-]+ (?!·|[a-z]+: ))')   # "fiber-morpho pack: " is fine
for f in sorted(os.listdir(os.path.join(SRC, "fiber_kit"))):
    if f.endswith(".py"):
        for no, line in enumerate(Path(os.path.join(SRC, "fiber_kit", f)).read_text(encoding="utf-8").splitlines(), 1):
            if rx.search(line):
                bad.append(f"{f}:{no}")
check(not bad, "every SystemExit message starts with 'name: ': " + (", ".join(bad[:8]) or "all do"))

print(f"test_usage_errors: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
