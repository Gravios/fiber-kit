"""fiber-kit's .npz files hold no pickles, and a file that does is refused, not unpickled (0.156.0).

1. The encodings round-trip: a dict as JSON text, lists of arrays of unequal length as
   KEY__flat + KEY__offsets (1-d, 2-d items, empty), strings and paths as <U.
2. npz_safe.savez refuses an object array (control: plain arrays are written).
3. npz_safe.load refuses a file holding a pickle and does not run it.  NEGATIVE CONTROL: the same
   file opened with allow_pickle=True runs the code in it (it writes a marker file).
4. What the stages write loads with allow_pickle=False: Envelope, Recovery, PositionTable (meta
   kept), and a .units.npz (fiber_intrachunk.units_arrays: members, times, feat ragged).
5. fk upgrade: an old .units.npz (members/times/feat as object arrays) and an old position table
   (meta as (key, value) pairs) are rewritten without objects, read back equal, the original kept
   as FILE.pickled with its mode; a second run has nothing to do; -n writes nothing; with no FILE
   it finds them in the session's folder and units/ tree.
6. No module but npz_safe passes allow_pickle=True.
"""
import glob
import io
import os
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import fiber_intrachunk as ic  # noqa: E402
from fiber_kit import fk_files  # noqa: E402
from fiber_kit import morpho_envelope as mv  # noqa: E402
from fiber_kit import morpho_localize as ml  # noqa: E402
from fiber_kit import npz_safe  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += not ok


def eq_lists(a, b):
    return len(a) == len(b) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


class Payload:
    """Writes a marker file when unpickled: what a hostile .npz could do."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (Path.write_text, (Path(self.marker), "ran"))


tmp = tempfile.mkdtemp(prefix="npzsafe-")

print("1. encodings")
d = {"geometry": "bd86b6", "n_pos": "3124", "q": 0.99, "cells": ["a", "b"], "k": np.int64(3), "arr": np.arange(2)}
back = npz_safe.from_text(npz_safe.text(d))
check(back == {"geometry": "bd86b6", "n_pos": "3124", "q": 0.99, "cells": ["a", "b"], "k": 3, "arr": [0, 1]},
      "a dict round-trips through its JSON (numpy numbers and arrays as plain ones)")
for name, items in (("1-d", [np.arange(3), np.arange(0), np.arange(5) * 1.5]),
                    ("2-d items", [np.ones((2, 4)), np.zeros((0, 4)), np.full((3, 4), 7.0)]),
                    ("empty", [])):
    arrs = npz_safe.pack_ragged("x", items)
    f = os.path.join(tmp, f"r{len(items)}{name[0]}.npz")
    np.savez(f, **arrs)
    with np.load(f, allow_pickle=False) as z:
        check(eq_lists(npz_safe.ragged(z, "x"), items), f"ragged {name}: the same arrays back")
pl = npz_safe.plain("p", np.array(Path("/a/b c"), dtype=object))
check(pl["p"].dtype.kind == "U" and str(pl["p"]) == "/a/b c", "a path becomes a <U string")
pl = npz_safe.plain("m", np.array([np.arange(2), np.arange(3)], dtype=object))
check(set(pl) == {"m__flat", "m__offsets"} and pl["m__offsets"].tolist() == [0, 2, 5], "an object array of arrays is packed")
pl = npz_safe.plain("e", np.array([[1, 2], [3, 4]], dtype=object))
check(pl["e"].dtype.kind == "i" and pl["e"].shape == (2, 2), "numbers stored as objects become numbers")

print("2. savez refuses objects")
try:
    npz_safe.savez(os.path.join(tmp, "bad.npz"), m=np.array([{"a": 1}], dtype=object))
    check(False, "an object array is refused")
except TypeError as e:
    check("pickle" in str(e), f"an object array is refused ({e})")
npz_safe.savez(os.path.join(tmp, "good.npz"), a=np.arange(3), s=np.array(["x", "yz"]))
check(os.path.exists(os.path.join(tmp, "good.npz")), "control: plain arrays are written")

print("3. load refuses a pickle and does not run it")
marker = os.path.join(tmp, "PWNED")
hostile = os.path.join(tmp, "hostile.npz")
np.savez(hostile, x=np.arange(3), meta=np.array([Payload(marker)], dtype=object))
try:
    npz_safe.load(hostile)
    check(False, "a file holding a pickle is refused")
except npz_safe.PickledFile as e:
    check("meta" in str(e) and "fk upgrade" in str(e), "a file holding a pickle is refused, naming fk upgrade")
check(not os.path.exists(marker), "and its code did not run")
with np.load(hostile, allow_pickle=True) as z:
    z["meta"]
check(os.path.exists(marker), "control: allow_pickle=True runs the code in the file")
os.remove(marker)

print("4. what the stages write has no objects")
env = mv.Envelope(np.array([1.0, 1.5, 2.0]), np.array([0.01, 0.02]), 0.99, 1.8, 0.3,
                  meta=dict(cells=["c1", "c2"], q="0.99"))
ef = os.path.join(tmp, "env.npz")
env.save(ef)
e2 = mv.Envelope.load(ef)
check(not npz_safe.object_members(ef) and e2.meta == env.meta and np.array_equal(e2.edges, env.edges),
      "Envelope: no objects, meta and arrays back")
rec = mv.Recovery(0.2, 5.0, 0.1, 50.0, 0.7, 2.0, isi=[3.0, 10.0], ratio=[0.6, 0.9], meta={"fit": "ok"})
rf = os.path.join(tmp, "rec.npz")
rec.save(rf)
r2 = mv.Recovery.load(rf)
check(not npz_safe.object_members(rf) and r2.meta == {"fit": "ok"} and np.array_equal(r2.isi, rec.isi),
      "Recovery: no objects, meta and arrays back")
tab = ml.PositionTable(np.random.default_rng(0).random((4, 8)), np.zeros((4, 3)), ["a", "a", "b", "b"],
                       meta={"geometry": "x1", "n_pos": "4"}, amp=np.ones(4))
tf = os.path.join(tmp, "tab.npz")
tab.save(tf)
t2 = ml.PositionTable.load(tf)
check(not npz_safe.object_members(tf) and t2.meta == tab.meta and t2.names == tab.names, "PositionTable: no objects, meta back")
rng = np.random.default_rng(1)
members = [np.array([3, 7]), np.array([9]), np.array([1, 2, 4, 5])]
times = [np.sort(rng.random(k)) for k in (40, 3, 17)]
feat = [rng.random((k, 5)) for k in (8, 2, 11)]
units = dict(unit=np.arange(3), template=rng.random((3, 6, 4)).astype(np.float32), n=np.array([40, 3, 17]),
             members=members, times=np.array(times, dtype=object), feat=np.array(feat, dtype=object))
uf = os.path.join(tmp, "s.clu.x.1.units.npz")
npz_safe.savez(uf, compressed=False, **ic.units_arrays(units), backbone=np.zeros((0, 2), int))
with npz_safe.load(uf) as z:
    check(eq_lists(npz_safe.ragged(z, "members"), members) and eq_lists(npz_safe.ragged(z, "times"), times)
          and eq_lists(npz_safe.ragged(z, "feat"), feat), ".units.npz: members, times, feat back, without pickles")

print("5. fk upgrade")
sess = os.path.join(tmp, "sess")
os.makedirs(os.path.join(sess, "units", "probe_0001", "spk_group_0001"))
old_units = os.path.join(sess, "units", "probe_0001", "spk_group_0001", "sess.clu.x.1.intrachunk.units.npz")
np.savez(old_units, **{k: v for k, v in units.items() if k not in ("members",)},
         members=np.array(members, dtype=object))                      # as fiber-intrachunk wrote it before
old_tab = os.path.join(sess, "sess.morpho-table.1.npz")
np.savez_compressed(old_tab, profiles=tab.profiles, grid=tab.grid, names=np.array(tab.names),
                    meta=np.array(sorted(tab.meta.items()), dtype=object), amp=tab.amp)
os.chmod(old_tab, 0o444)
plain_file = os.path.join(sess, "sess.position.1.npz")
np.savez(plain_file, s=np.arange(4.0))
elsewhere = os.path.join(sess, "other", "x.npz")
os.makedirs(os.path.dirname(elsewhere))
np.savez(elsewhere, m=np.array([{"a": 1}], dtype=object))
check(sorted(npz_safe.candidates(sess)) == sorted([old_units, old_tab]),
      "the session's files holding pickles: its folder and units/, not other folders, not plain files")
out = io.StringIO()
rc = fk_files.cmd_upgrade(os.path.join(sess, "sess"), [], dry_run=True, out=out)
check(rc == 0 and "would convert" in out.getvalue() and not glob.glob(os.path.join(sess, "**", "*.pickled"), recursive=True),
      "-n: says what it would convert, writes nothing")
out = io.StringIO()
rc = fk_files.cmd_upgrade(os.path.join(sess, "sess"), [], out=out)
check(rc == 0 and out.getvalue().count("converted") == 2, "fk upgrade converts both")
with npz_safe.load(old_units) as z:
    check(eq_lists(npz_safe.ragged(z, "members"), members) and eq_lists(npz_safe.ragged(z, "times"), times)
          and eq_lists(npz_safe.ragged(z, "feat"), feat) and np.array_equal(z["template"], units["template"]),
          "the old .units.npz reads back equal, without pickles")
t3 = ml.PositionTable.load(old_tab)
check(t3.meta == tab.meta and np.array_equal(t3.profiles, tab.profiles), "the old table reads back, meta as it was")
check(os.path.exists(old_tab + ".pickled") and os.path.exists(old_units + ".pickled"), "the originals are kept as .pickled")
check(stat.S_IMODE(os.stat(old_tab).st_mode) == 0o444, "a read-only table stays read-only")
out = io.StringIO()
fk_files.cmd_upgrade(os.path.join(sess, "sess"), [old_tab], out=out)
check("nothing to do" in out.getvalue(), "a second run: nothing to do")
with zipfile.ZipFile(old_units) as zz:
    check(not any(n.startswith("members.") for n in zz.namelist()), "the old object array is gone from the file")

print("6. only npz_safe unpickles")
hits = [f for f in glob.glob(os.path.join(SRC, "fiber_kit", "*.py"))
        if "allow_pickle=True" in Path(f).read_text(encoding="utf-8") and not f.endswith("npz_safe.py")]
check(not hits, f"no other module passes allow_pickle=True {[os.path.basename(h) for h in hits]}")

shutil.rmtree(tmp, ignore_errors=True)
print("PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
