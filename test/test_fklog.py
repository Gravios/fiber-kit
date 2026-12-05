#!/usr/bin/env python3
"""test_fklog.py -- the run log's look (fiber_kit/fklog.py and fiber-pipeline's frame).

  * Formatter (0.98.0, compact): a "[tag] text" line becomes a head "▸ tag" on its own line and its text
    under it at FK_LOG_INDENT (4); the next line of the same tag joins it, another tag starts a new block;
    "fiber-x: text" the same; a native "▸ name · text" head the same, and its details keep their indent past
    the block's; a native head of the open block's name is not repeated; a plain line ends the block --
    NEGATIVE CONTROLS: a "[1, 2]" list, a "note: x" line and an indented line with no block before it are
    left as they are;
  * wrap: lines past FK_LOG_WIDTH (80) break after ' · ', ', ', ... outside brackets, hanging 2 in or under
    a "key   value" line's value; a "key  path" too long for the room is not broken after its key; a short
    line is not touched;
  * colour: none when FK_COLOR=0 or NO_COLOR is set or the stream is not a terminal, forced with FK_COLOR=1;
  * filter_stream: carriage-return progress segments pass through untouched, bytes that are not UTF-8 do not
    stop it, a last line without a newline is written;
  * fiber-pipeline with stand-in stages: a step's rule line names the step, the stage and in -> out; the
    stage's own header becomes a detail line; its bracket lines are blocks; stderr stays on stderr; a failing
    step's exit status is the run's; FK_COLOR=1 colours, the default (not a terminal) does not;
    FK_LOG=plain gives the old "== [plan n/N] id (name) ==" headers and the stage's lines untouched.
"""
import io
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fiber_kit import fklog   # noqa: E402

PIPE = os.path.join(ROOT, "scripts", "fiber-pipeline")
fails = 0


def check(ok, what, extra=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what + (("\n        " + str(extra)) if (not ok and extra) else ""))
    fails += not ok


def fmt(lines):
    f = fklog.Formatter()
    return [f.line(s) for s in lines]


def main():
    print("Formatter:")
    out = fmt(["[polish] loop 1: strip", "[polish] loop 2: pool", "  islands: 12 moved", "[pca] basis resolved",
               "fiber-pcatree: x.pct: 3 new node(s)", "fiber-pcatree: written"])
    check(out[0] == "▸ polish\n    loop 1: strip" and out[1] == "    loop 2: pool",
          "a bracket line is a head on its own line, its text under it; the next of the same tag joins it", out[:2])
    check(out[2] == "      islands: 12 moved", "an indented line in that block keeps its own indent past the block's", out[2])
    check(out[3] == "▸ pca\n    basis resolved", "another tag starts a new block", out[3])
    check(out[4] == "▸ fiber-pcatree\n    x.pct: 3 new node(s)" and out[5] == "    written",
          "a 'fiber-x: text' line the same", out[4:])
    nat = fmt(["▸ fiber-session · group 8 · 815,728 spikes", "                  exclude       48,299 spikes",
               "▸ fiber-session · clustering 5 chunks"])
    check(nat == ["▸ fiber-session\n    group 8 · 815,728 spikes", "    exclude       48,299 spikes",
                  "    clustering 5 chunks"],
          "a native ▸ head the same; its details at the block's indent; its own name again is not repeated", nat)
    keep = ["[1, 2] are the ids", "note: x", "   an indented line with no block"]
    check(fmt(keep) == keep, "NEGATIVE CONTROL: a list, a 'note:' line, an indented line with no block are left as they are",
          fmt(keep))
    check(fmt(["[a] one", "plain line", "  indented"]) == ["▸ a\n    one", "plain line", "  indented"],
          "a plain line ends the block")

    print("wrap:")
    long_ = ("flagged 3,537 (5.5%): 3,441 by the score, 196 with another detection within 21 samples "
             "(100 both; the score alone flags 51% of those)")
    w = fklog.wrap(long_, "    ", 80)
    check(all(len(x) <= 80 for x in w) and len(w) == 3 and w[1].startswith("      ") and w[2].startswith("      (")
          and " ".join(x.strip() for x in w) == long_,
          "a long line breaks at separators outside brackets, the rest 2 further in, nothing lost", w)
    kv = fklog.wrap("exclude       3,658 spikes (5.7002%) from a.clu.standard.8.artifact -- emitted as cluster 0",
                    "    ", 60)
    check(len(kv) >= 2 and all(x.startswith(" " * 18) for x in kv[1:]), "a 'key   value' line hangs under its value", kv)
    path = "probe     /data/testing/kke/fkf/sirotaA-jg-000005-20120316/sirotaA-jg-000005-20120316.probe.0.probe"
    check(fklog.wrap(path, "    ", 80) == ["    " + path], "a key and one long word: left long, not broken after the key")
    check(fklog.wrap("short line, fine", "    ", 80) == ["    short line, fine"], "NEGATIVE CONTROL: a short line is untouched")

    print("colour:")
    tty = type("T", (), {"isatty": lambda self: True})()
    env0 = dict(os.environ)
    try:
        for k in ("FK_COLOR", "NO_COLOR"):
            os.environ.pop(k, None)
        check(fklog.use_colour(tty) and not fklog.use_colour(io.StringIO()), "on a terminal only")
        os.environ["NO_COLOR"] = ""
        check(not fklog.use_colour(tty), "NO_COLOR turns it off")
        os.environ.pop("NO_COLOR")
        os.environ["FK_COLOR"] = "0"
        check(not fklog.use_colour(tty), "FK_COLOR=0 turns it off")
        os.environ["FK_COLOR"] = "1"
        check(fklog.use_colour(io.StringIO()), "FK_COLOR=1 forces it")
    finally:
        os.environ.clear()
        os.environ.update(env0)
    c = fklog.Formatter(fklog.Style(True)).line("[clean] WARNING odd")
    check("\x1b[1;36mclean\x1b[0m" in c and "\x1b[33m" in c, "coloured: the name, and a warning", repr(c))

    print("filter_stream:")
    src = io.BytesIO(b"[a] one\nprogress 10%\rprogress 90%\r[a] two\n\xff\xfe bad\n[b] last")
    dst = io.BytesIO()
    fklog.filter_stream(src, dst)
    got = dst.getvalue().decode("utf-8", "replace")
    check(got.startswith("▸ a\n    one\nprogress 10%\rprogress 90%\r") and "    two\n" in got,
          "a progress segment passes through untouched, between the lines of a block", repr(got))
    check("bad" in got and got.endswith("▸ b\n    last"), "bytes that are not UTF-8 pass; the last line without a newline is written",
          repr(got))

    runner()
    print(f"test_fklog: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


def runner():
    print("fiber-pipeline:")
    tmp = tempfile.mkdtemp()
    try:
        bindir, sess = os.path.join(tmp, "bin"), os.path.join(tmp, "sess")
        os.mkdir(bindir)
        os.mkdir(sess)
        stage = ('echo "[clean] group 1: 100 spikes"\necho "[clean] cut 5 spikes"\n'
                 'echo "fiber-clean: WARNING odd" >&2\n[ -n "${FAILME:-}" ] && exit 3\nexit 0\n')
        for name, body in (("fiber-clean", stage), ("fiber-pcatree", "exit 0\n")):
            with open(os.path.join(bindir, name), "w") as fh:
                fh.write("#!/usr/bin/env bash\n" + body)
            os.chmod(os.path.join(bindir, name), 0o755)
        for method in ("stderiv", "standard"):
            with open(os.path.join(sess, f"sess.clu.{method}.1.t0"), "wb") as fh:
                fh.write(b"\0" * 8)
        with open(os.path.join(sess, "plan.yaml"), "w") as fh:
            fh.write("pipeline:\n  - {stage: fiber-clean, name: tidy, in: t0, out: t1}\n")
        base = {k: v for k, v in os.environ.items() if not k.startswith(("FK_", "FIBER_")) and k != "NO_COLOR"}
        base.update(PYTHONPATH=os.path.join(ROOT, "src"), PATH=bindir + os.pathsep + os.environ["PATH"], COLUMNS="80")

        def run(**extra):
            return subprocess.run(["bash", PIPE, "1", "--plan", "plan.yaml"], cwd=sess, env=dict(base, **extra),
                                  capture_output=True, text=True, timeout=120)

        r = run()
        lines = r.stdout.splitlines()
        rule = [ln for ln in lines if ln.startswith("── step 1/1 · tidy ")]
        check(r.returncode == 0 and len(rule) == 1 and rule[0].endswith("fiber-clean · t0 → t1 ──") and len(rule[0]) == 80,
              "off a terminal the step's rule line: step, name, stage, in -> out, 80 wide", (rule, r.stderr[-300:]))
        check("    fiber-clean  (.t0 -> .t1)" in lines and any(ln.startswith("    started ") for ln in lines)
              and not any(ln.startswith("== ") for ln in lines),
              "the stage's own header and the start time are lines at the block indent", lines[:6])
        i = lines.index("▸ clean") if "▸ clean" in lines else -1
        check(i >= 0 and lines[i + 1] == "    group 1: 100 spikes" and lines[i + 2] == "    cut 5 spikes",
              "the stage's bracket lines are a block: the head, then its lines under it", lines)
        check("▸ fiber-clean\n    WARNING odd" in r.stderr and "WARNING" not in r.stdout, "stderr stays on stderr", r.stderr)
        check("\x1b[" not in r.stdout + r.stderr and any(ln.startswith("✓ tidy took ") for ln in lines),
              "no colour off a terminal; the step ends with ✓ and its time")
        r = run(FK_COLOR="1")
        ban = [ln for ln in r.stdout.splitlines() if "step 1/1 · tidy" in ln]
        check("\x1b[1;36mclean\x1b[0m" in r.stdout and "\x1b[32m✓\x1b[0m" in r.stdout and ban
              and ban[0].startswith("\x1b[1;97;44m ") and len(fklog._ANSI.sub("", ban[0])) == 80,
              "FK_COLOR=1 colours; the step's title is a banner (white on blue) 80 wide", ban)
        r = run(FK_LOG_WIDTH="100")
        rule = [ln for ln in r.stdout.splitlines() if ln.startswith("── step 1/1 · tidy ")]
        check(rule and len(rule[0]) == 100, "FK_LOG_WIDTH sets the width", rule)
        r = run(FAILME="1")
        check(r.returncode == 3 and "✗ tidy stopped after" in r.stderr, "a failing step's exit status is the run's",
              (r.returncode, r.stderr[-300:]))
        r = run(FK_LOG="plain", FK_COLOR="1")
        check(r.returncode == 0 and "== [plan 1/1] fiber-clean-1 (tidy) ==" in r.stdout and "[clean] cut 5 spikes" in r.stdout
              and "== fiber-clean  (.t0 -> .t1) ==" in r.stdout and "== timing ==" in r.stdout and "\x1b[" not in r.stdout,
              "FK_LOG=plain: the old headers and the stage's own lines, no colour", r.stdout[:400])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
