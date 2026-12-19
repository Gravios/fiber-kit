#!/usr/bin/env python3
# test_fk_dispatch.py -- `fk <stage> ...` runs fiber-<stage> ...; `fk help [topic]`.
#
#   * fk autosort --help is fiber-autosort --help (its usage, exit 0); fk fiber-autosort the same;
#   * fk clean stays fk's own subcommand (fiber-clean is reached by its full name);
#   * fk help lists fk's subcommands and the stages; fk help <subcommand> / <stage> prints its help;
#     an unknown topic exits 2 (control);
#   * an unknown word is still an fk error, not a stage.
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
fails = 0


def check(cond, what):
    global fails
    print(f"  {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        fails += 1


def fk(*args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (os.path.join(ROOT, "src"), os.environ.get("PYTHONPATH", "")) if x))
    return subprocess.run([sys.executable, "-c", "import sys; from fiber_kit.plan_steps import main; "
                           "sys.exit(main(sys.argv[1:]))", *args], capture_output=True, text=True, env=env)


def main():
    r = fk("autosort", "--help")
    check(r.returncode == 0 and "usage: fiber-autosort" in r.stdout and "--drift" in r.stdout,
          "fk autosort --help = fiber-autosort --help")
    r2 = fk("fiber-autosort", "--help")
    check(r2.returncode == 0 and r2.stdout == r.stdout, "fk fiber-autosort --help: the same")
    r = fk("clean", "--help")
    check(r.returncode == 0 and "usage: fk clean" in r.stdout, "fk clean is fk's subcommand")
    r = fk("fiber-clean", "--help")
    check(r.returncode == 0 and "usage: fiber-clean" in r.stdout, "fk fiber-clean is the stage")
    r = fk("help")
    check(r.returncode == 0 and "fk help" in r.stdout and "fiber-autosort" in r.stdout and "other commands:" in r.stdout,
          "fk help: the subcommands and the stages")
    r = fk("help", "copy")
    check(r.returncode == 0 and "usage: fk copy" in r.stdout, "fk help copy")
    r = fk("help", "lowmix")
    check(r.returncode == 0 and "usage: fiber-lowmix" in r.stdout, "fk help lowmix")
    r = fk("help", "no-such-thing")
    check(r.returncode == 2 and "no fk subcommand or stage" in r.stderr, "fk help: an unknown topic exits 2 (control)")
    r = fk("no-such-thing")
    check(r.returncode == 2 and "invalid choice" in r.stderr, "an unknown word is an fk error")


if __name__ == "__main__":
    main()
    print(f"test_fk_dispatch: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    sys.exit(1 if fails else 0)
