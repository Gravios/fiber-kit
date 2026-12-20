#!/usr/bin/env python3
# test_cli_lexicon.py -- fk keeps the shared command-line lexicon (cli-lexicon, cli-lexicon.toml):
#   * `cli-lexicon check` on fk's parser: no error;
#   * control: the same check on a parser with -p for --profile (what fk set config had before 0.145.0) fails;
#   * fk version / doctor / list / ls / status take --json (L5 has nothing to report);
#   * pyproject.toml pins cli-lexicon to the commit of the submodule external/cli-lexicon
#     (`cli-lexicon pin --check`; control: a stale pin fails it).
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

fails = 0


def check(cond, what):
    global fails
    print(f"  {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        fails += 1


try:
    import tomllib
except ImportError:              # Python < 3.11: the tomli backport (a cli-lexicon dependency there)
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None


def pin_check(root):
    """`cli-lexicon pin --check` on a checkout: (returncode, output), None when it cannot run here
    (not a git checkout, or a cli-lexicon older than 0.7.0 and no submodule checked out)."""
    if not os.path.exists(os.path.join(root, ".git")) or not shutil.which("git"):
        return None
    env = dict(os.environ)
    sub = os.path.join(ROOT, "external", "cli-lexicon", "src")
    if os.path.isdir(sub):
        env["PYTHONPATH"] = sub + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-m", "cli_lexicon", "pin", "--check", "--repo", root],
                       capture_output=True, text=True, env=env, check=False)
    if r.returncode == 2 or "No module named" in r.stderr:
        return None
    return r.returncode, r.stdout + r.stderr


def pins():
    """pyproject.toml pins the submodule's commit; a copy with a stale pin does not."""
    got = pin_check(ROOT)
    if got is None:
        print("  SKIP the pin check: not a git checkout, or no cli-lexicon >= 0.7.0 "
              "(git submodule update --init external/cli-lexicon)")
        return
    check(got[0] == 0, f"pyproject.toml pins cli-lexicon to the submodule's commit ({got[1].strip()})")
    with tempfile.TemporaryDirectory() as tmp:
        g = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", tmp]
        subprocess.run(["git", "init", "-q", tmp], check=True)
        sha = subprocess.run(["git", "-C", ROOT, "ls-files", "--stage", "--", "external/cli-lexicon"],
                             capture_output=True, text=True, check=True).stdout.split()[1]
        subprocess.run(g + ["update-index", "--add", "--cacheinfo", f"160000,{sha},external/cli-lexicon"], check=True)
        with open(os.path.join(tmp, "pyproject.toml"), "w") as fh:
            fh.write('dependencies = ["cli-lexicon @ git+https://github.com/Gravios/cli-lexicon.git@0000000"]\n')
        stale = pin_check(tmp)
        check(stale is not None and stale[0] == 1 and "pinned to 0000000" in stale[1], "control: a stale pin fails")

def main():
    try:
        from cli_lexicon import load, check as chk, model
    except ImportError:
        print("  SKIP cli-lexicon is not installed (pip install 'cli-lexicon @ git+https://github.com/Gravios/cli-lexicon.git')")
        return
    if tomllib is None:
        print("  SKIP no TOML reader (Python < 3.11 without tomli)")
        return
    with open(os.path.join(ROOT, "cli-lexicon.toml"), "rb") as fh:
        decl = tomllib.load(fh)
    lex = load()
    root = model.from_argparse(model.capture("fiber_kit.plan_steps:main", "fk"), ["fk"])
    f = chk.check(root, lex, decl)
    errors = [(x.rule, x.where, x.spelling) for x in f if x.level == "error" and not x.exempt]
    check(not errors, f"fk keeps lexicon {lex['version']}: no error ({errors[:4]})")
    l5 = [(x.where, x.spelling) for x in f if x.rule == "L5"]
    check(not l5, f"--json on version, doctor, list, ls, status ({l5})")
    check(decl.get("lexicon") == lex["version"], "cli-lexicon.toml names the lexicon's version")
    ap = argparse.ArgumentParser(prog="fk")
    sub = ap.add_subparsers()
    p = sub.add_parser("set", help="set")
    p.add_argument("-p", "--profile")
    bad = chk.check(model.from_argparse(ap, ["fk"]), lex, decl)
    check(any(x.rule == "L2" and x.spelling == "-p" and x.level == "error" for x in bad), "control: -p for --profile is an error")


if __name__ == "__main__":
    main()
    pins()
    print(f"test_cli_lexicon: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    sys.exit(1 if fails else 0)
