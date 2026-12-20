#!/usr/bin/env python3
# test_cli_lexicon.py -- fk keeps the shared command-line lexicon (cli-lexicon, cli-lexicon.toml):
#   * `cli-lexicon check` on fk's parser: no error;
#   * control: the same check on a parser with -p for --profile (what fk set config had before 0.145.0) fails;
#   * fk version / doctor / list / ls / status take --json (L5 has nothing to report).
import argparse
import os
import sys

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
    print(f"test_cli_lexicon: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    sys.exit(1 if fails else 0)
