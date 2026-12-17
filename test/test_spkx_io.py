"""neuro_io.read_spkx / write_spkx against neurosuite-3's golden .spkx (written by neurofileio::writeSpkx).

  - the golden file reads as its header says, and written back is the same bytes;
  - NEGATIVE CONTROLS: a wrong magic and a short file are refused on read; rows not strictly
    ascending, a row at or beyond n_spikes and records of the wrong length are refused on write.
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import neuro_io as nio  # noqa: E402

GOLDEN = os.path.join(HERE, "golden", "golden.spkx.standard.1")


def main():
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("  ok   " if cond else "  FAIL ") + name)
        fails += not cond

    def refused(f):
        try:
            f()
        except ValueError:
            return True
        return False

    x = nio.read_spkx(GOLDEN)
    check("golden: 2 records of 4 samples + 2 x 2, 2 channels, 9 spikes, group 1",
          len(x["rows"]) == 2 and x["records"].shape == (2, 8, 2) and x["n_spikes"] == 9 and x["group"] == 1
          and x["margin"] == 2)
    with open(GOLDEN, "rb") as fh:
        gold = fh.read()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.spkx.standard.1")
        nio.write_spkx(p, x["rows"], x["times"], x["sources"], x["records"], n_spikes=x["n_spikes"],
                       n_samples=x["n_samples"], group=x["group"], margin=x["margin"], flags=x["flags"])
        with open(p, "rb") as fh:
            check("written back: the same bytes", fh.read() == gold)
        bad = os.path.join(d, "bad")
        with open(bad, "wb") as fh:
            fh.write(b"SPX\x02" + gold[4:])
        check("NEGATIVE CONTROL: another version is refused", refused(lambda: nio.read_spkx(bad)))
        with open(bad, "wb") as fh:
            fh.write(gold[:-3])
        check("NEGATIVE CONTROL: a short file is refused", refused(lambda: nio.read_spkx(bad)))
        kw = dict(n_spikes=9, n_samples=4, group=1, margin=2)
        rec = np.zeros((2, 8, 2), np.int16)
        check("NEGATIVE CONTROL: rows not ascending refused",
              refused(lambda: nio.write_spkx(bad, [5, 3], [0, 0], [-1, -1], rec, **kw)))
        check("NEGATIVE CONTROL: a row beyond n_spikes refused",
              refused(lambda: nio.write_spkx(bad, [3, 9], [0, 0], [-1, -1], rec, **kw)))
        check("NEGATIVE CONTROL: records of the wrong length refused",
              refused(lambda: nio.write_spkx(bad, [3, 5], [0, 0], [-1, -1], rec[:, :6], **kw)))
    print("test_spkx_io:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
