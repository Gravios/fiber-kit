#!/usr/bin/env python3
# test_fk_files.py -- `fk ls`, `fk copy`, `fk diff`, `fk clean` (fk_files.py).
#
#   * names: <base>.<type>[.<method>].<group>[.<tag>][.<suffix>] parsed, backups not taken for stages;
#   * fk copy: the triplet and the stage's per-row files under the new name, byte-identical; --triplet; --all
#     takes the reports; refuses a name with '.', an existing destination (unless --force), an unknown stage
#     (naming the stages there); a databank units/ folder is copied in place;
#   * fk diff: a stage against itself is all kept, ARI 1 (control); merges, splits and moves to noise found;
#     .clu files of different lengths refused; a stage in several methods needs --method;
#   * fk clean: lists, asks (no = nothing deleted), refuses the curated sort of the .lineage without --force;
#   * fk ls: one row per stage with spikes / clusters, the curated sort marked.
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fk_files as ff, neuro_io as nio   # noqa: E402

fails = 0


def check(cond, what):
    global fails
    print(f"  {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        fails += 1


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ff.FilesError as e:
        return str(e)
    return None


def main():
    tmp = tempfile.mkdtemp(prefix="fkfiles-")
    try:
        d = os.path.join(tmp, "rat01")
        os.makedirs(os.path.join(d, "units", "probe_0001", "spk_group_0009"))
        base = os.path.join(d, "rat01")
        with open(base + ".yaml", "w") as fh:
            fh.write("x: 1\n")
        rng = np.random.default_rng(0)
        a = rng.integers(0, 8, 1000)
        a[a == 7] = 6
        b = a.copy()
        b[a == 3] = 2                                    # 3 merged into 2
        b[(a == 5) & (np.arange(1000) % 2 == 0)] = 9     # 5 split
        b[a == 4] = 1                                    # 4 to noise
        nio.write_clu_file(base + ".clu.stderiv.7.fc_a", a)
        nio.write_clu_file(base + ".clc.stderiv.7.fc_a", a + 20000)
        nio.write_clu_file(base + ".clp.stderiv.7.fc_a", np.arange(7))
        nio.write_clu_file(base + ".clu.stderiv.7.fc_b", b)
        nio.write_clu_file(base + ".clu.cmstd.7.fc_b", b)
        nio.write_clu_file(base + ".clu.stderiv.7.fc_short", a[:900])
        nio.write_clu_file(base + ".clu.stderiv.7.bak", a)            # a backup, not a stage
        with open(base + ".res.stderiv.7.fc_a", "wb") as fh:
            fh.write(b"\1" * 8000)
        with open(base + ".autosort.stderiv.7.fc_a.tsv", "w") as fh:
            fh.write("report\n")
        g9 = os.path.join(d, "units", "probe_0001", "spk_group_0009", "rat01")
        nio.write_clu_file(g9 + ".clu.stderiv.9.fc_a", a)

        check(ff.parse_name("clu.stderiv_C5.7.fc_a") == ("clu", "stderiv_C5", 7, "fc_a", ""), "parse: method, group, tag")
        check(ff.parse_name("cpos.stderiv.7.fc_a.clusters.npz") == ("cpos", "stderiv", 7, "fc_a", "clusters.npz"),
              "parse: a suffix after the tag")
        check(ff.parse_name("clu.7.bak") == ("clu", "", 7, "", "bak"), "parse: a backup is not a stage")
        check(ff.parse_name("yaml") is None, "parse: no group, no stage file")
        files = ff.scan(base)
        check(ff.tags_of(files) == ["fc_a", "fc_b", "fc_short"], f"scan: the stages ({ff.tags_of(files)})")
        check(any(f.group == 9 for f in files), "scan: the databank folder")

        out = io.StringIO()
        ff.cmd_copy(base, "fc_a", "fc_c", out=out)
        for t in ("clu", "clc", "clp"):
            same = Path(f"{base}.{t}.stderiv.7.fc_c").read_bytes() == Path(f"{base}.{t}.stderiv.7.fc_a").read_bytes()
            check(same, f"copy: .{t} byte-identical")
        check(os.path.isfile(base + ".res.stderiv.7.fc_c"), "copy: the stage's own .res")
        check(not os.path.exists(base + ".autosort.stderiv.7.fc_c.tsv"), "copy: reports left out by default")
        check(os.path.isfile(g9 + ".clu.stderiv.9.fc_c"), "copy: group 9 in its databank folder")
        check(raises(ff.cmd_copy, base, "fc_a", "fc_c", out=io.StringIO()) is not None, "copy: refuses an existing stage")
        ff.cmd_copy(base, "fc_a", "fc_c", force=True, out=io.StringIO())
        check(True, "copy --force overwrites")
        # the collision record: no method (.eap) or the waveform space's (.spkc, .spkr, .fetr), not the sort's
        rec = [".eap.7.", ".spkc.standard.7.", ".spkr.standard.7.", ".fetr.stderiv.7."]
        for k, r in enumerate(rec):
            with open(base + r + "fc_a", "wb") as fh:
                fh.write(bytes([k]) * 40)
        with open(base + ".eap.7", "wb") as fh:                              # the group's base table: another sort's
            fh.write(b"base")
        ff.cmd_copy(base, "fc_a", "fc_m", groups=[7], method="stderiv", out=io.StringIO())
        got = []
        for r in rec:
            with open(base + r + "fc_m", "rb") as fh:
                got.append(fh.read())
        check(got == [bytes([k]) * 40 for k in range(len(rec))],
              "copy --method: the stage's .eap, .spkc, .spkr and .fetr go with the sort, whatever their method")
        e = raises(ff.cmd_copy, base, "fc_a", "fc_o", groups=[7], method="nomethod", out=io.StringIO())
        check(e is not None and not os.path.exists(base + ".eap.7.fc_o"), "NEGATIVE CONTROL: no sort of that method, nothing copied")
        ff.cmd_copy(base, "fc_a", "fc_t", groups=[7], triplet_only=True, out=io.StringIO())
        check(os.path.isfile(base + ".clu.stderiv.7.fc_t") and not os.path.exists(base + ".res.stderiv.7.fc_t")
              and not os.path.exists(g9 + ".clu.stderiv.9.fc_t") and not os.path.exists(base + ".eap.7.fc_t"),
              "copy --triplet -g 7: the triplet of group 7 only, NEGATIVE CONTROL: no collision record")
        ff.cmd_copy(base, "fc_a", "fc_all", groups=[7], everything=True, out=io.StringIO())
        check(os.path.isfile(base + ".autosort.stderiv.7.fc_all.tsv"), "copy --all: the reports too")
        e = raises(ff.cmd_copy, base, "fc_a", "x.y", out=io.StringIO())
        check(e is not None and "'.'" in e, "copy: refuses a '.' in the new name")
        e = raises(ff.cmd_copy, base, "nope", "x", out=io.StringIO())
        check(e is not None and "fc_a" in e, "copy: an unknown stage names the stages there")
        out = io.StringIO()
        ff.cmd_copy(base, "fc_a", "fc_dry", dry_run=True, out=out)
        check(not os.path.exists(base + ".clu.stderiv.7.fc_dry") and "would copy" in out.getvalue(), "copy -n copies nothing")

        out = io.StringIO()
        ff.cmd_diff(base, "fc_a", "fc_c", 7, "stderiv", out=out)
        check("ARI 1.0000" in out.getvalue() and "5 kept, 2 noise" in out.getvalue(), "diff: a stage against its copy is all kept (control)")
        rows, kinds, into = ff.diff_table(a, b)
        check(kinds[2] == kinds[3] == "merged" and sorted(into[2]) == [2, 3], "diff: 2 + 3 merged")
        check(kinds[5] == "split" and kinds[4] == "to noise" and kinds[6] == "kept", "diff: 5 split, 4 to noise, 6 kept")
        check(abs(ff.ari(a, b) - ff.ari(b, a)) < 1e-12 and ff.ari(a, a) == 1.0, "ARI: symmetric, 1 for the same labels")
        perm = np.array([5, 3, 0, 1, 2, 6, 4])[a]
        check(abs(ff.ari(a, perm) - 1.0) < 1e-12, "ARI: 1 under a renaming")
        e = raises(ff.cmd_diff, base, "fc_a", "fc_short", 7, "stderiv", out=io.StringIO())
        check(e is not None and "not the same spikes" in e, "diff: different lengths refused")
        e = raises(ff.cmd_diff, base, "fc_a", "fc_b", 7, None, out=io.StringIO())
        check(e is not None and "--method" in e, "diff: a stage in two methods needs --method")

        with open(base + ".lineage", "w") as fh:
            fh.write("- {kind: curated, base: rat01, group: 7, clu: rat01.clu.stderiv.7.fc_c}\n")
        out = io.StringIO()
        ff.cmd_ls(base, out=out)
        lines = out.getvalue().splitlines()
        row = [ln for ln in lines if "fc_c" in ln and ln.startswith("7")]
        check(row and "*" in row[0] and "1,000" in row[0], "ls: the curated sort marked, its spike count")
        check(not any("bak" in ln for ln in lines), "ls: no backup rows")
        e = raises(ff.cmd_clean, base, ["fc_c"], [7], yes=True, out=io.StringIO())
        check(e is not None and "curated" in e and os.path.isfile(base + ".clu.stderiv.7.fc_c"),
              "clean: refuses the curated sort")
        out = io.StringIO()
        rc = ff.cmd_clean(base, ["fc_t"], ask=lambda q: "n", out=out)
        check(rc == 1 and os.path.isfile(base + ".clu.stderiv.7.fc_t"), "clean: no = nothing deleted")
        ff.cmd_clean(base, ["fc_all"], yes=True, out=io.StringIO())
        check(not os.path.exists(base + ".clu.stderiv.7.fc_all") and not os.path.exists(base + ".autosort.stderiv.7.fc_all.tsv"),
              "clean --yes: the stage and its reports")
        ff.cmd_clean(base, ["fc_c"], [9], yes=True, out=io.StringIO())
        check(not os.path.exists(g9 + ".clu.stderiv.9.fc_c") and os.path.isfile(base + ".clu.stderiv.7.fc_c"),
              "clean -g 9: that group only")
        check(raises(ff.cmd_clean, base, ["nope"], yes=True, out=io.StringIO()) is not None, "clean: unknown stage refused")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    print(f"test_fk_files: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    sys.exit(1 if fails else 0)
