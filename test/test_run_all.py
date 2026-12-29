#!/usr/bin/env python3
# test_run_all.py -- the suite's runner (test/run_all.py): the KIND it gives a failure, and its report.
#
#   * classify(): a test's FAIL lines, a traceback's exception, a missing package, a timeout, a signal,
#     a generator's DRIFT lines, ruff's findings, a bare exit code; NEGATIVE CONTROL: exit 0 has no kind;
#   * run(): a check that fails names its FAIL lines; one that raises, the exception and the place;
#     one that passes neither (NEGATIVE CONTROL); one that outlives its timeout is `timeout`;
#   * write_report(): report.txt names each failure under its kind with the end of its output,
#     report.json lists every check, logs/ holds the output of the failed ones only.
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_all as ra            # noqa: E402

fails = 0


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def main():
    tb = "Traceback (most recent call last):\n  File \"x.py\", line 3, in <module>\n    d['a']\nKeyError: 'a'\n"
    cases = [(1, "  ok   one\n  FAIL two  [3 != 4]\n", "check failed"),
             (1, tb, "exception: KeyError"),
             (1, tb.replace("KeyError: 'a'", "ModuleNotFoundError: No module named 'torch'"), "missing package: torch"),
             (124, "timed out after 5s", "timeout"),
             (-11, "", "crash (signal 11, SIGSEGV)"),
             (139, "", "crash (signal 11, SIGSEGV)"),
             (1, "DRIFT docs/stages.md differs from the parsers\n", "generated file out of date"),
             (1, "F401 unused import\nFound 1 error.\n", "lint"),
             (3, "something else\n", "exit code 3")]
    for code, out, want in cases:
        got = ra.classify(code, out)
        check(f"classify: {want}", got == want, got)
    check("NEGATIVE CONTROL: exit 0 has no kind, whatever the output says", ra.classify(0, "FAIL\n" + tb) == "")
    with tempfile.TemporaryDirectory() as d:
        def script(name, body):
            p = os.path.join(d, name)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(body)
            return [sys.executable, p]
        bad = ra.run("bad", script("bad.py", "print('  ok   a')\nprint('  FAIL b  [1 != 2]')\nraise SystemExit(1)\n"), False)
        boom = ra.run("boom", script("boom.py", "import json\njson.loads('{')\n"), False)
        good = ra.run("good", script("good.py", "print('FAILURES: none')\n"), False)
        slow = ra.run("slow", script("slow.py", "import time\nprint('started', flush=True)\ntime.sleep(30)\n"), False, timeout=1)
        check("a failing check: FAIL, `check failed`, its FAIL line kept",
              bad["status"] == "FAIL" and bad["kind"] == "check failed" and bad["detail"] == ["FAIL b  [1 != 2]"], str(bad["detail"]))
        check("a check that raises: the exception is the kind and the last detail line",
              boom["status"] == "FAIL" and boom["kind"] == "exception: JSONDecodeError" and boom["detail"][-1].startswith("json.decoder.JSONDecodeError"),
              str((boom["kind"], boom["detail"])))
        check("NEGATIVE CONTROL: a passing check is ok, without kind or detail", good["status"] == "ok" and not good["kind"] and not good["detail"])
        check("a check that outlives its timeout is `timeout`, with what it had printed",
              slow["status"] == "FAIL" and slow["kind"] == "timeout" and "started" in slow["output"], str(slow["kind"]))
        rep = os.path.join(d, "rep")
        path = ra.write_report(rep, [bad, boom, good, slow], {"python": "3.x"}, 2.0, ["--fast"])
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        check("report.txt: the counts, each failure under its kind, the end of its output",
              "1 of 4 passed, 3 failed" in text and "check failed (1): bad" in text and "=== boom  [exception: JSONDecodeError]" in text
              and "| " in text and "=== good" not in text, text[:400])
        with open(os.path.join(rep, "report.json"), encoding="utf-8") as fh:
            js = json.load(fh)
        check("report.json: every check with its status and kind, no output", [c["name"] for c in js["checks"]] == ["bad", "boom", "good", "slow"]
              and all("output" not in c for c in js["checks"]) and js["checks"][3]["kind"] == "timeout")
        check("logs/: the failed checks' whole output, NEGATIVE CONTROL: none for the one that passed",
              sorted(os.listdir(os.path.join(rep, "logs"))) == ["bad.log", "boom.log", "slow.log"])
    print(f"test_run_all: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
