"""fiber-kit runner for the databank layout vectors (test/databank_vectors.tsv).

The table is neurosuite-3's, byte for byte (test_shared_contract.py): databank.hpp,
ndm_resolve_io and ndm_custody are held to it there, neuro_io's Session /
locate_session / group_files here.  Then: neuro_io reads each spike group's probe from
the session YAML, and Session.path / resolve place a group's files in its directory.

    python3 test/test_databank_conformance.py [vectors]
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
VECTORS = os.path.join(HERE, "databank_vectors.tsv")

from fiber_kit import neuro_io as cst  # noqa: E402

ran = fail = 0


def check(ok, what):
    global ran, fail
    ran += 1
    if not ok:
        print("FAIL: " + what)
        fail += 1


def touch(path, text="x"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def rel(c, p):
    r = os.path.relpath(p, c).replace(os.sep, "/")
    return "" if r == "." else r


def csv(s):
    return [x for x in s.split(",") if x] if s else []


def run_row(f, c):
    kind = f[0]
    if kind == "databank":
        d = cst.read_databank_text(f[1].replace("\\n", "\n"))
        known = d.ok and cst.make_layout(d.layout, d.version) is not None
        got = [str(int(d.present)), str(int(d.ok)), d.layout, str(d.version), str(int(known))]
        check(got == f[2:7], "databank [%s] -> %s (got %s)" % (f[1], f[2:7], got))
    elif kind == "group_dir":
        layout = cst.make_layout(f[1], int(f[2]))
        got = layout.group_dir(int(f[3]), int(f[4])) if layout else "?"
        check(got == f[5], "group_dir %s %s/%s -> '%s' (got '%s')" % (f[1], f[3], f[4], f[5], got))
    elif kind == "session_dir_of":
        layout = cst.make_layout(f[1], 1)
        sd = layout.session_dir_of(f[2]) if layout else None
        got = "-" if sd is None else sd
        check(got == f[3], "session_dir_of %s %s -> %s (got %s)" % (f[1], f[2], f[3], got))
    elif kind == "locate":
        if f[1] != "-":
            touch(os.path.join(c, f[1]), f[2].replace("\\n", "\n"))
        touch(os.path.join(c, f[3]))
        s = cst.locate_session(os.path.join(c, f[3]))
        got = [rel(c, s.dir), s.name, s.layout.name, str(int(s.ok))]
        check(got == f[4:8], "locate %s -> %s (got %s)" % (f[3], f[4:8], got))
    elif kind == "group_base":
        touch(os.path.join(c, "s.yaml"), f[1].replace("\\n", "\n"))
        for d in csv(f[2]):
            os.makedirs(os.path.join(c, d), exist_ok=True)
        s = cst.session_of_base(os.path.join(c, "s"))
        s.probe_of_group = {int(g): int(p) for g, p in (x.split(":") for x in csv(f[4]))}
        got = rel(c, s.group_base(int(f[3])))
        check(got == f[5], "group_base [%s] [%s] %s {%s} -> %s (got %s)" % (f[1], f[2], f[3], f[4], f[5], got))
    elif kind == "group_files":
        touch(os.path.join(c, "s.yaml"), f[1].replace("\\n", "\n"))
        for p in csv(f[2]):
            touch(os.path.join(c, p))
        s = cst.session_of_base(os.path.join(c, "s"))
        got = ",".join(os.path.basename(p) for p in cst.group_files(s, int(f[3])))
        check(got == f[4], "group_files [%s] %s -> %s (got %s)" % (f[2], f[3], f[4], got))
    elif kind == "group_of_file":
        g = cst.group_of_file(f[1], f[2])
        got = "-" if g < 0 else str(g)
        check(got == f[3], "group_of_file %s (%s) -> %s (got %s)" % (f[1], f[2], f[3], got))
    elif kind == "flat_files":
        for p in csv(f[1]):
            touch(os.path.join(c, p))
        got = cst.flat_group_files_exist(c, f[2])
        check(got == (f[3] == "1"), "flat_files [%s] %s -> %s" % (f[1], f[2], f[3]))
    else:
        check(False, "unknown vector kind '%s'" % kind)


def main():
    vpath = sys.argv[1] if len(sys.argv) > 1 else VECTORS
    with tempfile.TemporaryDirectory() as root:
        row = 0
        with open(vpath) as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                row += 1
                c = os.path.join(root, "r%d" % row)
                os.makedirs(c)
                run_row(line.split("\t"), c)

        # Python reads the probes from the YAML: group 2 on probe 1 goes to probe_0002.
        c = os.path.join(root, "probes")
        touch(os.path.join(c, "s.yaml"), "databank: {layout: units, version: 1}\nspikeDetection:\n  channelGroups:\n"
              "    - channels: [0, 1]\n      nSamples: 32\n    - channels: [2, 3]\n      probeId: 1\n")
        s = cst.session_of_base(os.path.join(c, "s"))
        check(s.probe_of_group == {1: 0, 2: 1}, "the probe of each group is read from spikeDetection (%s)"
              % s.probe_of_group)
        check(cst.probes_from_yaml({"spikeDetection": {"channelGroups": [{"probeId": 1.0}, {"probeId": "x"}, {}]}})
              == {1: 1, 2: 0, 3: 0}, "a probe id as the session reader takes it: 1.0 is 1, not a number is 0")
        check(rel(c, s.group_base(2)) == "units/probe_0002/spk_group_0002/s", "group 2 on probe 1 -> probe_0002")
        s2 = cst.locate_session(os.path.join(c, "units", "probe_0002", "spk_group_0002", "s.clu.standard.2"))
        check(s2.probe_of_group == {1: 0, 2: 1} and rel(c, s2.group_base(1)) == "units/probe_0001/spk_group_0001/s",
              "locate_session reads them too")
        # the custody functions, through the session: shared .res falls back within the group's directory
        gd = s.group_dir(2)
        os.makedirs(gd)
        touch(os.path.join(gd, "s.res.standard.2"))
        r = s.resolve("res", 2, "stderiv")
        check(r.found and rel(c, r.path) == "units/probe_0002/spk_group_0002/s.res.standard.2",
              "Session.resolve: a shared file resolves in the group's directory (%s)" % r.path)
        check(rel(c, s.base_for("fil", 2)) == "s" and rel(c, s.path("clu", 2, "standard", "refine"))
              == "units/probe_0002/spk_group_0002/s.clu.standard.2.refine",
              "Session.path: a group's file (a stage included) in its directory; session-wide files at the top")
    print("databank conformance (fiber-kit): %d checks, %d failed" % (ran, fail))
    if fail == 0:
        print("ALL DATABANK CONFORMANCE TESTS PASS")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
