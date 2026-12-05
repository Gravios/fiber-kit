"""fiber-cnn --skip-rejected: spikes an earlier run named and the curator put in the noise are not explained
again (0316 group 8: the same 30 spikes were re-proposed, and deleted, three rounds running).

Checked, without a net:
  prior_manifests finds the run whose output the stage curates: <stage>, and <stage> less a trailing _h;
  rejected_rows: of the rows a manifest named (one / collision / shadow), those in a noise cluster now are
    turned down; those the curator moved onto a unit are not; an 'unexplained' row is not (the earlier run
    did not name it); a .rejected.tsv list is carried; the union over sources;
  NEGATIVE CONTROLS: a manifest with a row past the .res, or whose rows are no longer at the spike they
    named (re-detected), is not used and says why; a missing file is silent; a row in a noise cluster that
    no earlier run named is not turned down.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fiber_kit import fiber_cnn as fc   # noqa: E402
from fiber_kit import neuro_io as nio   # noqa: E402

ok = 0


def check(name, cond):
    global ok
    assert cond, name
    ok += 1
    print("  ok ", name)


def manifest(path, rows):
    with open(path, "w") as f:
        f.write("\t".join(fc.MANIFEST_COLS) + "\n")
        for r, t, kind in rows:
            v = dict.fromkeys(fc.MANIFEST_COLS, "")
            v.update(row=r, res=t, block=0, kind=kind, n_net=1)
            f.write("\t".join(str(v[c]) for c in fc.MANIFEST_COLS) + "\n")


res = np.arange(100, dtype=np.int64) * 1000
clu = np.full(100, 5, np.int64)
clu[[10, 11, 12, 13, 14, 40]] = 0       # in the artefact cluster now
clu[[15]] = 1                           # in the noise cluster now
clu[[16]] = 7                           # the curator moved it onto unit 7

with tempfile.TemporaryDirectory() as td:
    base = os.path.join(td, "rat")
    stem = lambda t: nio.session_path(base, "cnn", 8, variant="m", tag=t)   # noqa: E731
    manifest(stem("fc_cnn_2") + ".tsv", [(10, 10000, "one"), (11, 11000, "collision"), (12, 12000, "shadow"),
                                         (13, 13000, "unexplained"), (15, 15000, "one"), (16, 16000, "one")])
    with open(stem("fc_cnn_2") + ".rejected.tsv", "w") as f:
        f.write("row\tres\n14\t14000\n")
    pm = fc.prior_manifests(base, 8, "m", "fc_cnn_2_h")
    check("prior_manifests: the stage fc_cnn_2_h curates the run written as fc_cnn_2",
          [os.path.basename(m) for m, _ in pm] == [os.path.basename(stem("fc_cnn_2") + ".tsv")])
    check("NEGATIVE CONTROL: a stage no run wrote has none", fc.prior_manifests(base, 8, "m", "other_h") == [])
    srcs = [(m, fc.REJECT_KINDS) for m, _ in pm] + [(r, None) for _, r in pm]
    rej, rep = fc.rejected_rows(res, clu, (0, 1), srcs)
    check("named, then put in 0 or 1 by the curator: turned down (one, collision, shadow, and noise cluster 1)",
          rej[[10, 11, 12, 15]].all())
    check("the carried .rejected.tsv list is turned down too (row 14)", rej[14])
    check("NEGATIVE CONTROLS: moved onto a unit (16), named unexplained earlier (13), in the noise but never "
          "named (40) -- none turned down; nothing else", not rej[16] and not rej[13] and not rej[40]
          and int(rej.sum()) == 5)
    check("the report counts each source", rep[stem("fc_cnn_2") + ".tsv"][:2] == (5, 4)
          and rep[stem("fc_cnn_2") + ".rejected.tsv"][:2] == (1, 1))

    manifest(os.path.join(td, "past.tsv"), [(10, 10000, "one"), (150, 1, "one")])
    rej2, rep2 = fc.rejected_rows(res, clu, (0, 1), [(os.path.join(td, "past.tsv"), fc.REJECT_KINDS)])
    check("NEGATIVE CONTROL: a manifest with a row past the .res is not used, and says so",
          not rej2.any() and "past this .res" in rep2[os.path.join(td, "past.tsv")][2])
    manifest(os.path.join(td, "moved.tsv"), [(r, r * 1000 + 500, "one") for r in (10, 11, 12)])
    rej3, rep3 = fc.rejected_rows(res, clu, (0, 1), [(os.path.join(td, "moved.tsv"), fc.REJECT_KINDS)])
    check("NEGATIVE CONTROL: rows no longer at the spike they named (re-detected) -- not used, and says so",
          not rej3.any() and "not at the spike" in rep3[os.path.join(td, "moved.tsv")][2])
    rej4, rep4 = fc.rejected_rows(res, clu, (0, 1), [(os.path.join(td, "none.tsv"), None)])
    check("a missing file is silent", not rej4.any() and rep4 == {})
print(f"\ntest_cnn_rejected: {ok} checks, 0 failed")
