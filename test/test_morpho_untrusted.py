"""A downloaded morphology is not trusted (security review 2026-12-21).

1. morpho_fetch.download refuses a neuron_name with a path in it (`../x`, `/x`, `a\\b`, `.x`), so the
   archive's answer cannot put a file outside dest; nothing is written outside.  Control: a plain
   name is written in dest.
2. An index in a geometry file is arithmetic without `**`: `dend[9**9**9**9]` is left as written
   (and returns at once).  Control: `dend[2*3]` becomes `dend[6]`.
3. A `for` loop longer than MAX_SECTIONS, and a `create dend[N]` with N above it, are refused with a
   ValueError instead of running out of memory.  Control: a short loop unrolls and a small create
   loads.
"""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import morpho_fetch as mf  # noqa: E402
from fiber_kit import morpho_geom as mg  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += not ok


def raises(fn, *a):
    try:
        fn(*a)
    except ValueError as e:
        return str(e)
    return None


SWC = b"# a reconstruction\n1 1 0 0 0 5 -1\n2 2 0 10 0 1 1\n"

print("1. download: neuron_name is a file name")
mf._get = lambda url, **k: SWC                       # no network: every URL answers with an SWC
with tempfile.TemporaryDirectory() as tmp:
    dest = os.path.join(tmp, "cells")
    for bad in ("../escaped", "/tmp/abs", "sub/dir", "a\\b", ".hidden", ""):
        msg = raises(mf.download, {"neuron_name": bad, "archive": "x"}, dest)
        check(msg is not None and "not a plain file name" in msg, f"{bad!r} is refused")
    check(not os.path.exists(os.path.join(tmp, "escaped.CNG.swc")), "nothing was written outside dest")
    path, _ = mf.download({"neuron_name": "int27_3_1", "archive": "Hamad"}, dest)
    with open(path, "rb") as fh:
        check(os.path.dirname(path) == dest and fh.read() == SWC, "control: a plain name is written in dest")

print("2. an index is arithmetic without **")
t0 = time.time()
out = mg._expand_for("for i=0,0 { connect dend[9**9**9**9](0), soma(1) }")
check("dend[9**9**9**9]" in out and time.time() - t0 < 1.0, f"dend[9**9**9**9] is left as written ({time.time() - t0:.2f} s)")
out = mg._expand_for("for i=0,0 { connect dend[2*3](0), soma(1) }")
check("dend[6]" in out, "control: dend[2*3] becomes dend[6]")

print("3. a loop or a create too long to be a cell is refused")
big = mg.MAX_SECTIONS + 1
msg = raises(mg._expand_for, f"for i=0,{big} {{ connect dend[i+1](0), dend[i](1) }}")
check(msg is not None and "not a cell" in msg, f"for i=0,{big}: {msg}")
out = mg._expand_for("for i=0,3 { connect dend[i+1](0), dend[i](1) }")
check(out.count("connect") == 4 and "dend[4](0), dend[3](1)" in out, "control: for i=0,3 unrolls to 4 connects")
with tempfile.TemporaryDirectory() as tmp:
    hoc = os.path.join(tmp, "c.hoc")
    with open(hoc, "w") as fh:
        fh.write(f"create soma, dend[{big}]\n")
    msg = raises(mg.load_hoc, hoc)
    check(msg is not None and "not a cell" in msg, f"create dend[{big}]: {msg}")
    with open(hoc, "w") as fh:
        fh.write("create soma, dend[2]\nsoma { pt3dadd(0,0,0,10) pt3dadd(0,10,0,10) }\n"
                 "dend[0] { pt3dadd(0,10,0,2) pt3dadd(0,50,0,2) }\n"
                 "dend[1] { pt3dadd(0,50,0,2) pt3dadd(0,90,0,2) }\n"
                 "connect dend[0](0), soma(1)\nconnect dend[1](0), dend[0](1)\n")
    try:
        mg.load_hoc(hoc)
        loaded = True
    except Exception as e:                            # noqa: BLE001
        loaded = f"{type(e).__name__}: {e}"
    check(loaded is True, f"control: a small create loads ({loaded})")

print("PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
