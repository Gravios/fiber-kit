#!/usr/bin/env python3
"""test_lineage_conformance.py -- neuro_io.parse_signal_base against lineage_vectors.tsv, the table
neurosuite-3's ndm_lineage and lineage.hpp (Klusters, NeuroScope) run too: which part of a cleaned
recording's name (rat01-es1) is the session and which the cleaning codes.

Usage: test_lineage_conformance.py [path-to-lineage_vectors.tsv]
"""
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import neuro_io as nio   # noqa: E402


def make(d, spec):
    for f in [x for x in spec.split(",") if x]:
        if ">" in f:
            n, t = f.split(">", 1)
            os.symlink(t + ".yaml", os.path.join(d, n + ".yaml"))
        else:
            with open(os.path.join(d, f if "." in f else f + ".yaml"), "w") as fh:
                fh.write("generalInfo: {}\n")


def main():
    table = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "lineage_vectors.tsv")
    fails = rows = 0
    for line in Path(table).read_text(encoding="utf-8").splitlines(keepends=True):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) != 4:
            print("FAIL: malformed row:", line); fails += 1; continue
        rows += 1
        d = tempfile.mkdtemp(prefix="lineage_")
        try:
            make(d, f[1])
            root, codes = nio.parse_signal_base(os.path.join(d, f[0]))
            got = (os.path.basename(root), ",".join(codes))
            if got != (f[2], f[3]):
                print(f"FAIL: {f[0]} [{f[1]}]: {got}, expected {(f[2], f[3])}"); fails += 1
        finally:
            shutil.rmtree(d)
    if rows < 20:
        print(f"FAIL: the table has {rows} rows"); fails += 1
    print("test_lineage_conformance: " + ("PASS" if not fails else "FAIL") + f" ({rows} rows, {fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
