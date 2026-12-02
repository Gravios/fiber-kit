#!/usr/bin/env python3
# test_golden_formats.py — the template-library formats against reference files.
#
# test/golden/ is shared with neurosuite-3 (byte-identical copies, hashes in
# contract.yaml):
#
#   golden.*  written by neurosuite-3's C++ writers (core_test_golden_formats):
#             golden.wti.1 (v1), golden.wti.2 (v2, parents), golden.wtf.standard.1,
#             golden.wtl.1 (v2 summaries), golden.eap.1, golden.tcl.1,
#             golden.spkc.standard.1 (sparse corrected waveforms), golden.pct.1 (a tree
#             of local PCA spaces, every value exact in float32)
#   fk.*      written by the neuro_io writers here: fk.wti.1, fk.wti.2 (with the
#             src_clu_* columns) and fk.wtl.1 (v1, spike lists).  neurosuite-3's
#             test reads them with the C++ readers.
#
# Checked here:
#   - neuro_io reads every field of every golden.* file;
#   - write_wtf, write_eap and write_tcl reproduce the golden.* bytes (the same
#     format, so the same bytes);
#   - the neuro_io writers still produce the committed fk.* bytes;
#   - spkc_fit_cases.bin (tools/gen_spkc_fit_cases.py): collision records with the
#     partner fit both repositories must make.  fiber_spkc reproduces it exactly;
#     neurosuite-3's decollide_fit.hpp is run on the same file by its test;
#   - pct_fit_case.spk / .pct: integer records from a formula and pcatree::fitNode's fit of a
#     ROOT and an aligned node on them.  fiber_pcatree.fit_node fits them again within tolerance.
#
#     python3 test/test_golden_formats.py            check
#     python3 test/test_golden_formats.py --write    regenerate fk.* (then update
#                                                    both contract.yaml files and
#                                                    neurosuite-3's copies)
#
# The content is spelled out once here and once in neurosuite-3's
# golden_formats_test.cpp; keep the two in step.
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "golden")
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import neuro_io as nio   # noqa: E402
from fiber_kit import fiber_pcatree as fpt   # noqa: E402

NS, NCH = 4, 2
A = nio.EAP_ABSENT

# golden.spkc.standard.1: rows 1, 4 and 8 of 9 spikes, with the extreme sample values
SPKC_ROWS = np.array([1, 4, 8], np.int64)
SPKC_WAVES = ((np.arange(3 * NS * NCH) * 37) % 211 - 100).astype(np.int16)
SPKC_WAVES[5], SPKC_WAVES[18] = -32768, 32767
SPKC_WAVES = SPKC_WAVES.reshape(3, NS, NCH)

# golden.pct.1: a ROOT, a node from it (children layer, undone), an alias of both made by fiber-kit
def _pct_basis(s):
    return dict(nCh=NCH, data2use=3, recShift=1, nComp=2, method=0, nInputChannels=0,
                means=np.array([[1.5 * s + ch, -2.25 * s, 0.125 * s - ch] for ch in range(NCH)], np.float32),
                evec=np.array([[[0.5, -0.5, 0.75], [0.25 * s, 0.625, -0.125 * ch]] for ch in range(NCH)], np.float32))


def pct_tree():
    ident = dict(layer=0, status=0, maxShift=0, meanAbsShift=0.0)
    root = dict(ident, id=0, parents=[], source="klusters", session="ab12cd34", action="ROOT", step=-1, cluster=-1,
                nSpikes=9, members=fpt.members_hash(range(9)), nFit=9, tFirst=100, tLast=900, **_pct_basis(1.0),
                evalAligned=np.array([[9.5, 2.25, 0.5], [4.0, 1.0, 0.25]], np.float32))
    root["evalStored"] = root["evalAligned"].copy()
    grp = dict(ident, id=1, parents=[0], source="klusters", session="ab12cd34", action="GROUP", step=3, cluster=5,
               nSpikes=4, members=fpt.members_hash([1, 4, 6, 8]), nFit=4, tFirst=200, tLast=800, **_pct_basis(-2.0),
               evalAligned=np.array([[3.5, 0.5, 0.125], [2.0, 0.75, 0.0]], np.float32),
               evalStored=np.array([[12.0, 0.5, 0.125], [6.5, 0.75, 0.0]], np.float32))
    grp.update(layer=1, status=1, maxShift=4, meanAbsShift=0.75)
    alias = dict(ident, id=2, parents=[1, 0], source="fiber-kit", session="polish", action="fiber-polish", step=0,
                 cluster=7, nSpikes=4, members=grp["members"], nFit=0, tFirst=200, tLast=800)
    return {"method": "standard", "group": 1, "nChannels": NCH, "nSamples": NS, "nodes": [root, grp, alias]}


def same_node(x, y):
    for k in set(x) | set(y):
        a, b = x.get(k), y.get(k)
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if not np.array_equal(np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel()):
                return False
        elif a != b:
            return False
    return True


# pct_fit_case.spk: neurosuite-3's golden_formats_test.cpp fitRecords(), integers only
FIT_N, FIT_NS, FIT_NC = 120, 24, 4


def fit_records():
    r = np.zeros((FIT_N, FIT_NS, FIT_NC), np.int16)
    amp = (16, 5, 1, 1)
    for i in range(FIT_N):
        jit = (i * 37 % 5) - 2
        for s in range(FIT_NS):
            t = s - 10 - jit
            base = -(64 - 4 * t * t) if -4 <= t <= 4 else 2 * (t - 4) * (10 - t) if 4 < t <= 10 else 0
            for ch in range(FIT_NC):
                v = amp[ch] * base
                u = s - 18 - jit
                if ch == 3 and i % 4 == 0:
                    v += 24 if u == 0 else 12 if u in (1, -1) else 0
                v += (i * 7 + s * 3 + ch * 5) % 11 - 5
                r[i, s, ch] = v
    return r


fails = 0
ran = 0


# golden.rsf.1: neurosuite-3's golden_formats_test.cpp rsf()
RSF_OFFSETS = [0.0, 0.25, -0.5, 0.5, -0.125, 0.375, 0.0]


def check(ok, what):
    global fails, ran
    ran += 1
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok:
        fails += 1


def wti_rows(with_parents):
    rows = [dict(row=0, unit=7, link="drift", bin=0, a=0.0, b=120.5, nSpikes=540, parent=-1),
            dict(row=1, unit=7, link="drift", bin=1, a=120.5, b=241.25, nSpikes=0,
                 parent=0 if with_parents else -1),
            dict(row=2, unit=9, link="adapt", bin=0, a=1.5, b=2.75, nSpikes=33, parent=-1)]
    if with_parents:
        rows.append(dict(row=3, unit=7, link="collision", bin=0, a=0.0, b=120.5, nSpikes=12, parent=0))
    return rows


WTF = np.array([[0, 1, -1, 32767, -32768, 100, -100, 7],
                [-5, -4, -3, -2, -1, 0, 1, 2],
                [1000, -2000, 3000, -4000, 5000, -6000, 7000, -8000]],
               dtype=np.int16).reshape(3, NS, NCH)

WTL_NODES = [
    dict(node=0, cls=7, kind="drift-root", parent=-1, a=0.0, b=120.5, count=540,
         mean=[0.1, -1.5, 1e-3, 1234.5678, -0.0, 3.0, -250.25, 1e-7],
         std=[2.1, 3.0, 0.5, 10.75, 0.0, 1e-4, 7.0, 0.333333]),
    dict(node=1, cls=7, kind="adapt-leaf", parent=0, a=1.5, b=2.75, count=0, mean=[], std=[]),
    dict(node=2, cls=9, kind="drift-root", parent=-1, a=241.25, b=360.0, count=3,
         mean=[-1.0, -2.0, -3.0, -4.0, 5.0, 6.0, 7.0, 8.0],
         std=[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]),
]

EAP = np.array([[0, A, A, A],
                [A, 2, A, A],
                [-3, A, 127, A],
                [A, A, A, -127],
                [1, -1, A, 0]], dtype=np.int8)
EAP_GROUP, EAP_FLAGS = 1, 3

TCL = [dict(col=0, status="active", label="CA1 pyr a", provenance_clu=23, provenance_stage="gt",
            created="2026-10-02", merged_into=-1),
       dict(col=1, status="free", label="", provenance_clu=-1, provenance_stage="", created="",
            merged_into=-1),
       dict(col=2, status="tomb", label="old", provenance_clu=4, provenance_stage="", created="",
            merged_into=-1),
       dict(col=3, status="merged", label="x", provenance_clu=-1, provenance_stage="", created="",
            merged_into=0),
       dict(col=4, status="active", label="", provenance_clu=0, provenance_stage="", created="",
            merged_into=-1)]

# What fiber-kit writes: the same rows plus its provenance columns; a v1 .wtl.
FK_SRC = dict(src_clu_variant="stderiv_C5", src_clu_tag="")
FK_WTL = [dict(node=0, **{"class": 7}, kind="drift-root", parent=-1, a=0.0, b=120.5, spikes=[3, 5, 8]),
          dict(node=1, **{"class": 7}, kind="adapt-leaf", parent=0, a=1.5, b=2.75, spikes=[]),
          dict(node=2, **{"class": 9}, kind="collision-leaf", parent=-1, a=241.25, b=360.0,
               spikes=[0, 1])]


def write_fk(d):
    base = os.path.join(d, "fk")
    for elec, wp in ((1, False), (2, True)):
        rows = [dict(r, lo=r["a"], hi=r["b"], nspk=r["nSpikes"], **FK_SRC) for r in wti_rows(wp)]
        for r in rows:
            r.pop("a"), r.pop("b"), r.pop("nSpikes"), r.pop("row")
            if not wp:
                r.pop("parent")
        nio.write_wti(base, elec, rows, NS, NCH, peak=1, sr=20000.0)
    nio.write_wtl(base, 1, FK_WTL)


def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def check_wti(got, version, with_parents, name):
    check(got["version"] == version, f"{name}: version {got['version']}")
    check((got["nSamples"], got["nChannels"], got["peakSample"], got["sr"]) == (NS, NCH, 1, 20000.0),
          f"{name}: header")
    keys = ("row", "unit", "link", "bin", "a", "b", "nSpikes", "parent")
    check([{k: r[k] for k in keys} for r in got["rows"]] == wti_rows(with_parents),
          f"{name}: every row")


def main():
    if sys.argv[1:] == ["--write"]:
        write_fk(GOLDEN)
        print(f"wrote fk.* into {GOLDEN}")
        return 0

    g = os.path.join(GOLDEN, "golden")
    print("neuro_io reads the C++-written files:")
    check_wti(nio.read_wti(g, 1), 1, False, "golden.wti.1")
    check_wti(nio.read_wti(g, 2), 2, True, "golden.wti.2")
    w = nio.read_wtf(g, 1, NS, NCH, variant="standard")
    check(w.shape == WTF.shape and np.array_equal(w, WTF), "golden.wtf.standard.1: every sample")

    t = nio.read_wtl(g, 1)
    check((t["version"], t["nSamples"], t["nChannels"]) == (2, NS, NCH), "golden.wtl.1: header")
    check(len(t["nodes"]) == len(WTL_NODES), "golden.wtl.1: node count")
    for got, want in zip(t["nodes"], WTL_NODES):
        same = (got["node"], got["class"], got["kind"], got["parent"], got["a"], got["b"], got["count"]) \
            == (want["node"], want["cls"], want["kind"], want["parent"], want["a"], want["b"], want["count"])
        check(same, f"golden.wtl.1: node {want['node']} fields")
        # The file holds float32 values at round-trip precision.
        check(np.array_equal(np.float32(got["mean"]), np.float32(want["mean"]))
              and np.array_equal(np.float32(got["std"]), np.float32(want["std"])),
              f"golden.wtl.1: node {want['node']} mean/std as float32")

    e = nio.read_eap(g, 1)
    check(e["ok"] and (e["nSpikes"], e["nClasses"], e["group"], e["flags"]) == (5, 4, EAP_GROUP, EAP_FLAGS)
          and np.array_equal(e["cells"], EAP), "golden.eap.1: header and every cell")

    c = nio.read_tcl(g, 1)
    check(c["ok"] and c["version"] == 1 and c["nClasses"] == 5, "golden.tcl.1: header")
    keys = ("col", "status", "label", "provenance_clu", "provenance_stage", "created", "merged_into")
    check([{k: x[k] for k in keys} for x in c["entries"]] == TCL, "golden.tcl.1: every entry")

    k = nio.read_spkc(g, 1)
    check(k["ok"] and (k["nSpikes"], k["nSamples"], k["nChannels"], k["group"], k["flags"]) == (9, NS, NCH, 1, 2),
          "golden.spkc.standard.1: header")
    check(np.array_equal(k["rows"], SPKC_ROWS) and np.array_equal(k["waves"], SPKC_WAVES),
          "golden.spkc.standard.1: the index and every sample")

    # The partner fit of a collision row on the cases shared with neurosuite-3
    # (tools/gen_spkc_fit_cases.py; decollide_fit.hpp runs the same file there).
    import struct
    from fiber_kit import fiber_spkc as fsp
    raw = read_bytes(os.path.join(GOLDEN, "spkc_fit_cases.bin"))
    n_cases, ns, nc = struct.unpack("<III", raw[4:16]) if raw[:4] == b"SFC\x01" else (0, 0, 0)
    rec = ns * nc
    each = 4 + 2 * rec + 8 * rec + 8 + 2 * rec
    check(n_cases > 0 and len(raw) == 16 + n_cases * each, "spkc_fit_cases.bin: header and size")
    agree = exact = accepted = 0
    for i in range(n_cases if len(raw) == 16 + n_cases * each else 0):
        at = 16 + i * each
        tau = struct.unpack_from("<i", raw, at)[0]
        w = np.frombuffer(raw, np.int16, rec, at + 4).reshape(ns, nc)
        own = np.frombuffer(raw, np.float32, rec, at + 4 + 2 * rec).reshape(ns, nc)
        q = np.frombuffer(raw, np.float32, rec, at + 4 + 6 * rec).reshape(ns, nc)
        want_acc, want_tau = struct.unpack_from("<Ii", raw, at + 4 + 10 * rec)
        want = np.frombuffer(raw, np.int16, rec, at + 12 + 10 * rec).reshape(ns, nc)
        f = fsp.fit_partner(w.astype(np.float32), own, q, tau)
        c = w.astype(np.float32)
        if f["accepted"]:
            c = c - np.float32(f["amp"]) * fsp.shifted(q, f["shift"])
        agree += bool(f["accepted"]) == bool(want_acc) and f["tau"] == want_tau
        exact += np.array_equal(fsp.to_int16(c), want)
        accepted += bool(f["accepted"])
    print(f"  spkc_fit_cases.bin: {n_cases} cases, {accepted} accepted, {agree} agree, {exact} records identical")
    check(agree == n_cases and exact == n_cases,
          "spkc_fit_cases.bin: fiber_spkc gives the file's result for every case (accepted, offset, corrected record)")
    check(0 < accepted < n_cases, "spkc_fit_cases.bin: the cases hold both accepted and refused partners")

    t = fpt.read(os.path.join(GOLDEN, "golden.pct.1"))
    w = pct_tree()
    check({k: t[k] for k in ("method", "group", "nChannels", "nSamples")} == {k: w[k] for k in ("method", "group", "nChannels", "nSamples")}
          and len(t["nodes"]) == 3 and all(same_node(x, y) for x, y in zip(t["nodes"], w["nodes"])),
          "golden.pct.1: every field of every node")
    check(fpt.basis_of(t, 2) is t["nodes"][1], "golden.pct.1: the alias uses its first parent's basis")

    # pct_fit_case: the records are the formula's, and fit_node fits the committed nodes again
    # (golden_formats_test.cpp checks pcatree::fitNode on the same files).
    rec = fit_records()
    check(read_bytes(os.path.join(GOLDEN, "pct_fit_case.spk")) == bytearray(rec.astype("<i2").tobytes()),
          "pct_fit_case.spk: the formula's records")
    want = fpt.read(os.path.join(GOLDEN, "pct_fit_case.pct"))["nodes"]
    kw = dict(n_comp=3, rec_shift=2, data2use=20, align_channels=2, max_spikes=3000)
    got = [fpt.fit_node(rec, np.arange(FIT_N), max_shift=0, **kw),
           fpt.fit_node(rec, np.array([i for i in range(FIT_N) if i % 3]), max_shift=3, **kw)]
    close = len(want) == 2
    for x, y in zip(got, want):
        close = close and (x["nFit"], x["members"], x["maxShift"], x["meanAbsShift"], x["nComp"]) == \
            (y["nFit"], y["members"], y["maxShift"], y["meanAbsShift"], y["nComp"])
        for key in ("evalAligned", "evalStored"):
            close = close and bool(np.all(np.abs(x[key] - y[key]) <= 1e-4 * np.maximum(1, np.abs(y[key][:, :1]))))
        close = close and bool(np.all(np.abs(x["means"] - y["means"]) <= 1e-3))
        for ch in range(y["nCh"]):
            e = y["evalAligned"][ch]
            for c in range(y["nComp"]):
                if c + 1 < e.size and e[c] < 1.01 * e[c + 1]:
                    continue                      # not separated from the next: its axis is not fixed
                close = close and float(x["evec"][ch, c] @ y["evec"][ch, c]) > 0.9999
    check(close, "pct_fit_case.pct: fit_node fits the committed nodes again (spectra, means, separated components)")
    check(want[1]["meanAbsShift"] > 0.5 and want[0]["meanAbsShift"] == 0,
          "pct_fit_case.pct: the aligned node moved its spikes, ROOT (not aligned) none")

    print("\nThe neuro_io writers give the same bytes for the same format:")
    with tempfile.TemporaryDirectory() as d:
        b = os.path.join(d, "golden")
        nio.write_wtf(b, 1, WTF, variant="standard")
        nio.write_eap(b, 1, EAP, group=EAP_GROUP, flags=EAP_FLAGS)
        nio.write_tcl(b, 1, TCL, n_classes=5)
        nio.write_spkc(b, 1, SPKC_ROWS, SPKC_WAVES, 9, flags=2)
        for name in ("golden.wtf.standard.1", "golden.eap.1", "golden.tcl.1", "golden.spkc.standard.1"):
            check(read_bytes(os.path.join(d, name)) == read_bytes(os.path.join(GOLDEN, name)),
                  f"{name}: neuro_io writes the C++ bytes")

        fpt.write(os.path.join(d, "golden.pct.1"), pct_tree())
        check(read_bytes(os.path.join(d, "golden.pct.1")) == read_bytes(os.path.join(GOLDEN, "golden.pct.1")),
              "golden.pct.1: fiber_pcatree writes the C++ bytes")

        # golden.rsf.1 / rsf_cut_case: the .rsf, and the windows cut at its fractional times
        nio.write_rsf(os.path.join(d, "golden.rsf.1"), RSF_OFFSETS, group=3)
        check(read_bytes(os.path.join(d, "golden.rsf.1")) == read_bytes(os.path.join(GOLDEN, "golden.rsf.1")),
              "golden.rsf.1: neuro_io writes the C++ bytes")
        r = nio.read_rsf(os.path.join(GOLDEN, "golden.rsf.1"))
        check(r["ok"] and r["group"] == 3 and r["flags"] == 0 and np.array_equal(r["offsets"], np.float32(RSF_OFFSETS)),
              "golden.rsf.1: header and every offset")
        fil = np.fromfile(os.path.join(GOLDEN, "rsf_cut_case.fil"), np.int16).reshape(-1, 5)
        res = np.fromfile(os.path.join(GOLDEN, "rsf_cut_case.res"), np.int64)
        rc = nio.read_rsf(os.path.join(GOLDEN, "rsf_cut_case.rsf"))
        want = np.fromfile(os.path.join(GOLDEN, "rsf_cut_case.spk"), np.int16).reshape(res.size, 16, 3)
        got = nio.cut_fractional(fil, [4, 1, 2], res, 16, 6, rc["offsets"])
        check(rc["ok"] and np.array_equal(got, want),
              "rsf_cut_case.spk: cut_fractional cuts the C++ windows at the fractional times, byte for byte")

        print("\nread_mti/read_mtf read the committed-model names (same schemas):")
        shutil.copy(os.path.join(GOLDEN, "golden.wti.2"), os.path.join(d, "m.mti.3.final"))
        shutil.copy(os.path.join(GOLDEN, "golden.wtf.standard.1"), os.path.join(d, "m.mtf.standard.3.final"))
        m = os.path.join(d, "m")
        check_wti(nio.read_mti(m, 3, tag="final"), 2, True, "m.mti.3.final")
        check(np.array_equal(nio.read_mtf(m, 3, NS, NCH, variant="standard", tag="final"), WTF),
              "m.mtf.standard.3.final: every sample")

        print("\nThe neuro_io writers still produce the committed fk.* files:")
        write_fk(d)
        for name in ("fk.wti.1", "fk.wti.2", "fk.wtl.1"):
            check(read_bytes(os.path.join(d, name)) == read_bytes(os.path.join(GOLDEN, name)),
                  f"{name}: unchanged")

    print(f"\ntest_golden_formats: {ran} checks, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
