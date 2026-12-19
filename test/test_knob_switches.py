#!/usr/bin/env python3
"""test_knob_switches.py -- every 0/1 FK_* switch is read as the runner reads it, from the environment and
from $FK_CONFIG (audit 2026-12-19, L2).

  * config.knob_switch: 1/on/yes/true and 0/off/no/false in any case, the environment over the yaml, the
    fallback when neither sets it, and anything else stopping with the knob's name;
  * fiber-link took FK_LINK_DR_CANDIDATES / FK_LINK_COMPLETE_EDGE `off` for ON (`not in ("", "0")`), while
    the runner, reading the same value, passed no flag; a run by hand ignored the yaml for them;
  * fiber-session stopped on `FK_SESSION_SKIP_EXTANT: off` (int("off")), and read FK_SESSION_FEAT_LAG from
    the yaml only when the environment did not set it to something int() could read;
  * fiber_chunks (FK_CHUNKS) and fiber-morpho drift (FK_MORPHO_APICAL) ignored $FK_CONFIG on a run by hand;
  * no stage reads a switch with `not in ("", "0")` or `== "1"` any more (the source, as a control on new
    code).
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
from fiber_kit import config as cfgmod                  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += not ok


def stops(fn, needle):
    try:
        fn()
    except SystemExit as e:
        return needle in str(e.code)
    return False


# ── config.knob_switch ──
for word, on in (("1", True), ("on", True), ("Yes", True), ("TRUE", True),
                 ("0", False), ("off", False), ("No", False), ("false", False)):
    check(cfgmod.knob_switch("FK_X", env={"FK_X": word}, gcfg={}) is on, f"environment {word!r} -> {on}")
    check(cfgmod.knob_switch("FK_X", env={}, gcfg={"FK_X": word}) is on, f"$FK_CONFIG {word!r} -> {on}")
check(cfgmod.knob_switch("FK_X", env={"FK_X": "0"}, gcfg={"FK_X": "1"}) is False, "the environment wins over the yaml")
check(cfgmod.knob_switch("FK_X", env={}, gcfg={}) is False and cfgmod.knob_switch("FK_X", True, {}, env={}) is True,
      "neither sets it: the fallback")
check(cfgmod.knob_switch("FK_X", True, {"FK_X": ""}, env={"FK_X": ""}) is True, "blank at both levels: the fallback")
check(stops(lambda: cfgmod.knob_switch("FK_X", env={"FK_X": "maybe"}, gcfg={}), "FK_X"),
      "a value that is not a switch stops, naming the knob")


# ── the stages, each in a process of its own with $FK_CONFIG (a run by hand) ──
def run(code, env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    e.update(env)
    e["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=300)


CAPTURE = r"""
import argparse, sys
real = argparse.ArgumentParser.parse_args
class Got(Exception): pass
def grab(self, *a, **k):
    if self.prog.split()[0] in ("{prog}",):
        ns = real(self, {argv!r})
        print(repr({{k: getattr(ns, k) for k in {keys!r}}})); raise Got()
    return real(self, *a, **k)
argparse.ArgumentParser.parse_args = grab
sys.argv = ["{prog}"] + {argv!r}
from fiber_kit import {mod} as m
try:
    m.main()
except Got:
    pass
"""


def defaults(mod, prog, argv, keys, env):
    r = run(CAPTURE.format(mod=mod, prog=prog, argv=argv, keys=keys), env)
    line = (r.stdout.strip().splitlines() or [""])[-1]
    try:
        return eval(line), r                                   # noqa: S307 - our own repr of a dict
    except SyntaxError:
        return None, r


with tempfile.TemporaryDirectory() as d:
    cfg = os.path.join(d, "fiber-kit.yaml")

    def yaml(text):
        with open(cfg, "w") as fh:
            fh.write(text)

    # fiber-session: SKIP_EXTANT off/on from the yaml, FEAT_LAG from the yaml, the environment over it
    yaml("FK_SESSION_SKIP_EXTANT: off\nFK_SESSION_FEAT_LAG: 3\n")
    got, r = defaults("fiber_session", "fiber-session", ["s", "1"], ["skip_extant", "feat_lag"], {"FK_CONFIG": cfg})
    check(got == {"skip_extant": 0, "feat_lag": 3},
          f"fiber-session: SKIP_EXTANT off and FEAT_LAG 3 from $FK_CONFIG ({got}{'' if got else r.stderr[-300:]})")
    got, _ = defaults("fiber_session", "fiber-session", ["s", "1"], ["skip_extant", "feat_lag"],
                      {"FK_CONFIG": cfg, "FK_SESSION_SKIP_EXTANT": "yes", "FK_SESSION_FEAT_LAG": "0"})
    check(got == {"skip_extant": 1, "feat_lag": 0}, f"fiber-session: the environment wins ({got})")

    # fiber-link: the two switches and the drift method, off from the yaml stays off
    code = r"""
import sys
from fiber_kit import config as c
print(int(c.knob_switch("FK_LINK_DR_CANDIDATES")), int(c.knob_switch("FK_LINK_COMPLETE_EDGE")),
      c.knob_value("FK_LINK_DRIFT_METHOD", str, ""))
"""
    yaml("FK_LINK_DR_CANDIDATES: off\nFK_LINK_COMPLETE_EDGE: no\nFK_LINK_DRIFT_METHOD: anchor\n")
    r = run(code, {"FK_CONFIG": cfg})
    check(r.stdout.split() == ["0", "0", "anchor"], f"fiber-link's knobs: off and no are off, the method from the yaml ({r.stdout.strip()})")
    r = run(code, {"FK_CONFIG": cfg, "FK_LINK_DR_CANDIDATES": "on"})
    check(r.stdout.split()[:1] == ["1"], "fiber-link: on in the environment is on")
    src = Path(os.path.join(SRC, "fiber_kit", "fiber_link.py")).read_text()
    check('knob_switch("FK_LINK_DR_CANDIDATES")' in src and 'knob_switch("FK_LINK_COMPLETE_EDGE")' in src,
          "fiber-link reads them with knob_switch")

    # fiber-morpho drift: --apical from the yaml
    yaml("FK_MORPHO_APICAL: surface\n")
    r = run(r"""
import argparse, sys
from fiber_kit import morpho_study as m
real = argparse.ArgumentParser.parse_args
def grab(self, *a, **k):
    for act in self._actions:
        if isinstance(act, argparse._SubParsersAction) and "drift" in act.choices:
            print([x.default for x in act.choices["drift"]._actions if x.dest == "apical"][0]); sys.exit(0)
    return real(self, *a, **k)
argparse.ArgumentParser.parse_args = grab
m.main(["drift", "--help"])
""", {"FK_CONFIG": cfg})
    check(r.stdout.strip() == "surface", f"fiber-morpho drift --apical from $FK_CONFIG ({r.stdout.strip() or r.stderr[-200:]})")

    # fiber_chunks: FK_CHUNKS from the yaml
    yaml("FK_CHUNKS: 3,7\n")
    r = run("from fiber_kit import config as c; print(c.knob_value('FK_CHUNKS', str, ''))", {"FK_CONFIG": cfg})
    src = Path(os.path.join(SRC, "fiber_kit", "fiber_chunks.py")).read_text()
    check(r.stdout.strip() == "3,7" and 'knob_value("FK_CHUNKS"' in src and 'environ.get("FK_CHUNKS"' not in src,
          "fiber_chunks reads FK_CHUNKS through knob_value")

# ── the control on new code: no switch read as `not in ("", "0")` / `== "1"` from the environment ──
bad = []
rx = re.compile(r'environ\.get\("FK_[A-Z0-9_]+"[^)]*\)[^\n]*(not in \("", "0"\)|== "1"|!= "0")')
for dirpath, _, files in os.walk(os.path.join(SRC, "fiber_kit")):
    for f in files:
        if f.endswith(".py"):
            p = os.path.join(dirpath, f)
            for no, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines(), 1):
                if rx.search(line):
                    bad.append(f"{f}:{no}")
check(not bad, "no FK_* switch read with not in (\"\", \"0\") / == \"1\": " + (", ".join(bad) or "none"))

print(f"test_knob_switches: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
