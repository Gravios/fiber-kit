"""The .rsf (the sub-sample part of each spike time) and windows cut at res + offset.

  * read_rsf / write_rsf: round trip; a newer version, another magic, a body of another length, a
    count the file cannot hold, an offset beyond 0.5, NaN and infinity are refused (write_rsf raises);
  * rsf_path_for_res: the name beside a .res (tag kept); rsf_offsets_for: zeros without a .rsf of
    these rows;
  * cut_fractional: offset 0 is the recording itself (also with a leading sample); on a smooth signal
    a window cut at t + f is the signal at those times, and its leading sample (a stderiv's seed) the
    signal one sample before.  Byte-for-byte parity with neurosuite-3's cut: test_golden_formats.py
    (rsf_cut_case).
"""
import os
import struct
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import neuro_io as nio        # noqa: E402

fails = 0


def check(ok, what, extra=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what + ("" if ok or not extra else "\n        " + str(extra)))
    fails += not ok


def raw(path, magic, n, body):
    with open(path, "wb") as fh:
        fh.write(magic + struct.pack("<QII", n, 8, 0) + b"\x00" * 12)
        np.asarray(body, "<f4").tofile(fh)


def main():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.rsf.stderiv.8")
        off = np.array([0, 0.25, -0.5, 0.5, -0.125], np.float32)
        nio.write_rsf(p, off, group=8)
        r = nio.read_rsf(p)
        check(r["ok"] and r["group"] == 8 and np.array_equal(r["offsets"], off) and os.path.getsize(p) == 32 + 20,
              "round trip: 32-byte header, group, every offset")
        for name, magic, n, body in (("v2", b"RSF\x02", 2, [0, 0]), ("magic", b"RSX\x01", 2, [0, 0]),
                                     ("short", b"RSF\x01", 3, [0, 0]), ("long", b"RSF\x01", 1, [0, 0]),
                                     ("huge", b"RSF\x01", 2 ** 63, [0]), ("range", b"RSF\x01", 2, [0, -0.75]),
                                     ("nan", b"RSF\x01", 1, [np.nan]), ("inf", b"RSF\x01", 1, [np.inf])):
            raw(os.path.join(d, name), magic, n, body)
            check(not nio.read_rsf(os.path.join(d, name))["ok"], f"read_rsf refuses: {name}")
        for bad in ([0.51], [np.nan]):
            try:
                nio.write_rsf(os.path.join(d, "w"), bad); refused = False
            except ValueError:
                refused = True
            check(refused and not os.path.exists(os.path.join(d, "w")), f"write_rsf refuses {bad}")
        check(nio.rsf_path_for_res("/a/x.res.stderiv.8.U_h") == "/a/x.rsf.stderiv.8.U_h"
              and nio.rsf_path_for_res("x.res.3") == "x.rsf.3" and nio.rsf_path_for_res("/a.res.d/x.clu.3") == "",
              "rsf_path_for_res: the name beside a .res, its tag kept")
        z, found = nio.rsf_offsets_for(os.path.join(d, "x.res.stderiv.8"), 6)
        check(not found and not z.any() and z.size == 6, "rsf_offsets_for: a .rsf of other rows gives zeros")

    # cut_fractional
    sig = lambda t, ch: 2000 * np.sin(0.11 * t + ch) + 700 * np.cos(0.031 * t * (ch + 1))   # noqa: E731
    T = np.arange(3000)
    fil = np.stack([np.rint(sig(T, ch)) for ch in range(3)], 1).astype(np.int16)
    res = np.array([300, 301, 1200, 2000])
    w0 = nio.cut_fractional(fil, [2, 0], res, 12, 4, lead=1)
    want = np.stack([fil[r - 5:r + 8][:, [2, 0]] for r in res])
    check(np.array_equal(w0, want), "cut_fractional: offset 0 cuts the recording itself (with a leading sample)")
    fr = np.array([0.25, -0.5, 0.5, 0.125], np.float32)
    w = nio.cut_fractional(fil, [2, 0], res, 12, 4, offsets=fr).astype(float)
    exact = np.stack([np.stack([sig(r - 4 + np.arange(12) + f, ch) for ch in (2, 0)], 1) for r, f in zip(res, fr)])
    check(np.abs(w - exact).max() <= 2.0, f"cut_fractional: a window at t + f is the signal there (worst "
                                          f"{np.abs(w - exact).max():.2f})")
    ext = nio.cut_fractional(fil, [0, 1, 2], res, 12, 4, offsets=fr, lead=1)
    check(np.array_equal(ext[:, 1:], nio.cut_fractional(fil, [0, 1, 2], res, 12, 4, offsets=fr))
          and np.abs(ext[:, 0].astype(float) - np.stack([[sig(r - 5 + f, ch) for ch in range(3)]
                                                          for r, f in zip(res, fr)])).max() <= 2.0,
          "the leading sample (a stderiv's seed) is the signal one sample before the fractional window")

    print("test_rsf:", "PASS" if not fails else f"{fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
