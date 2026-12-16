"""morpho_diam + the diameter gate of fiber-morpho-fetch.

  * the tree: terminal tips below a point and path distance, on a tree counted by hand; an axon
    leaving a dendrite does not add to the dendrite's tips;
  * the gate: one stored diameter is a placeholder, diameters that follow the branching are traced,
    a file this module wrote is `estimated`; diameters unrelated to the branching cannot calibrate
    (negative control) although they are not a placeholder;
  * the estimate: the rule is recovered from synthetic cells built with it, placeholder files are
    left out of a fit and named, the estimate of a placeholder copy is close to the truth, never
    grows away from the soma, and a wrong class's rule is measurably worse (negative control);
  * the file: the source is never overwritten, the header says the diameters are estimated, a
    three-point soma is resized with its satellite points;
  * fetch: `--diam gate` refuses a placeholder and passes a traced file, `off` adopts and records
    it, `estimate` adopts the copy under <name>.diam-est with the source's metadata and needs a
    calibration; `verify` reports a placeholder a manifest does not own up to; a manifest from
    before the column still reads.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_diam as md, morpho_fetch as mfe      # noqa: E402

fails = 0
RULE = dict(apical=(-0.5, 0.36, -0.01), basal=(-0.5, 0.25, -0.03))


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def grow(rng, n_branch=14, seg=6, step=8.0):
    """A random binary dendritic tree on a three-point soma: (type, xyz, parent) lists."""
    typ = [1, 1, 1]; xyz = [[0, 0, 0], [0, 5, 0], [0, -5, 0]]; par = [-1, 0, 0]

    def branch(start, t, direction, depth):
        cur = start
        for _ in range(seg):
            direction = direction + rng.normal(0, 0.15, 3); direction /= np.linalg.norm(direction)
            xyz.append(list(np.asarray(xyz[cur]) + step * direction)); typ.append(t); par.append(cur)
            cur = len(typ) - 1
        if depth > 0 and rng.random() < 0.8:
            for _ in range(2):
                branch(cur, t, direction + rng.normal(0, 0.6, 3), depth - 1)

    for t, d0, depth in ((4, [0, 1, 0], 4), (3, [0.6, -1, 0], 3), (3, [-0.6, -1, 0], 3)):
        branch(0, t, np.asarray(d0, float), depth)
    return typ, xyz, par


def cell(rng, rule=RULE, noise=0.15, soma=14.0):
    typ, xyz, par = grow(rng)
    t = md.Tree(np.arange(1, len(typ) + 1), typ, xyz, np.ones(len(typ)), par)
    tips, dist = md.features(t)
    r = np.ones(len(t))
    for k, name in ((4, "apical"), (3, "basal")):
        a, b, c = rule[name]
        m = t.type == k
        r[m] = 0.5 * np.exp(a + b * np.log(tips[m]) + c * dist[m] / 100.0 + rng.normal(0, noise, m.sum()))
    r[t.type == 1] = soma / 2.0
    t.r = r
    return t


def placeholder_of(t):
    q = md.Tree(t.ids, t.type, t.xyz.copy(), np.where(t.type == 1, 2.8, 0.125), t.parent)
    for i in np.flatnonzero((q.type == 1) & (q.parent == 0)):          # satellites at the small radius
        v = q.xyz[i] - q.xyz[0]; q.xyz[i] = q.xyz[0] + v / np.linalg.norm(v) * 2.8
    return q


def text(path):
    with open(path) as fh:
        return fh.read()


def run(args):
    return subprocess.run([sys.executable, "-m", "fiber_kit.morpho_fetch"] + args,
                          env=dict(os.environ, PYTHONPATH=SRC), capture_output=True, text=True)


def main():
    rng = np.random.default_rng(0)

    # ── the tree, counted by hand ──
    #   soma(0) - a(1) - b(2) -< c(3), d(4) - e(5);  axon f(6) leaves a(1)
    t = md.Tree([1, 2, 3, 4, 5, 6, 7], [1, 3, 3, 3, 3, 3, 2],
                [[0, 0, 0], [10, 0, 0], [20, 0, 0], [20, 10, 0], [30, 0, 0], [40, 0, 0], [10, -7, 0]],
                [5, 1, 1, 1, 1, 1, .3], [-1, 0, 1, 2, 2, 4, 1])
    tips, dist = md.features(t)
    check(list(tips[1:6]) == [2, 2, 1, 1, 1], "tips below each dendrite point: 2 2 1 1 1")
    check(tips[6] == 1 and tips[1] == 2, "the axon leaving a dendrite adds no dendrite tip")
    check(np.allclose(dist, [0, 10, 20, 30, 30, 40, 17]), "path distance from the root")

    with tempfile.TemporaryDirectory() as tmp:
        # ── the gate ──
        cells = [cell(rng) for _ in range(10)]
        paths = []
        for i, c in enumerate(cells):
            p = os.path.join(tmp, f"t{i}.CNG.swc"); md.write_swc(p, c); paths.append(p)
        ph = placeholder_of(cells[0]); php = os.path.join(tmp, "ph.CNG.swc"); md.write_swc(php, ph)
        rt = md.read_swc(paths[0])
        check(len(rt) == len(cells[0]) and np.allclose(rt.r, cells[0].r, atol=1e-4)
              and np.array_equal(rt.parent, cells[0].parent), "write_swc / read_swc round trip")
        s_tr = md.status(paths[0]); s_ph = md.status(php)
        check(s_tr["status"] == "traced" and s_tr["rho"] > 0.5 and md.can_calibrate(s_tr),
              f"diameters that follow the branching: traced, can calibrate (rho {s_tr['rho']:.2f})")
        check(s_ph["status"] == "placeholder" and s_ph["distinct"] == 1 and not md.can_calibrate(s_ph),
              "one stored diameter: placeholder")
        two = md.Tree(ph.ids, ph.type, ph.xyz, np.where(ph.type == 4, 0.4, ph.r), ph.parent)
        check(md.status(two)["status"] == "placeholder", "two stored values (trunk and the rest): still a placeholder")
        rnd = md.Tree(rt.ids, rt.type, rt.xyz, np.where(rt.type == 1, 7.0, rng.uniform(0.3, 1.5, len(rt))), rt.parent)
        s_rnd = md.status(rnd)
        check(s_rnd["status"] == "traced" and not md.can_calibrate(s_rnd),
              f"diameters unrelated to the branching: not a placeholder, cannot calibrate (rho {s_rnd['rho']:.2f})")
        nod = md.Tree([1, 2], [1, 2], [[0, 0, 0], [5, 0, 0]], [5, .3], [-1, 0])
        check(md.status(nod)["status"] == "no-dendrite", "no dendrite points: said so")

        # ── the estimate ──
        cal = md.fit(paths + [php], label="synthetic")
        q = cal["types"]
        check(cal["n_cells"] == 10 and any(n == "ph.CNG.swc" and w == "placeholder" for n, w in cal["left_out"]),
              "fit: the placeholder file is left out and named")
        check(abs(q["apical"]["b"] - 0.36) < 0.03 and abs(q["basal"]["b"] - 0.25) < 0.03
              and abs(q["apical"]["a"] + 0.5) < 0.06, f"fit recovers the rule (apical b {q['apical']['b']:.3f}, basal b {q['basal']['b']:.3f})")
        check(abs(cal["soma_um"] - 14.0) < 1e-6 and q["apical"]["c"] <= 0, "fit: soma median, taper not positive")
        new = cell(rng)                                              # a cell the fit never saw
        r_est, n_ch = md.estimate(placeholder_of(new), cal)
        m = (new.type == 3) | (new.type == 4)
        err = float(np.sqrt(np.mean(np.log(r_est[m] / new.r[m]) ** 2)))
        e_ph = float(np.sqrt(np.mean(np.log(0.125 / new.r[m]) ** 2)))
        check(err < 0.25 and e_ph > 1.0 and n_ch == len(new), f"estimate of a placeholder copy: log error {err:.2f} (the placeholder itself {e_ph:.2f})")
        par = new.parent
        d_ok = all(r_est[i] <= r_est[par[i]] + 1e-12 for i in np.flatnonzero(m) if par[i] >= 0 and new.type[par[i]] == new.type[i])
        check(d_ok, "the estimate never grows away from the soma")
        wrong = json.loads(json.dumps(cal))
        for k in wrong["types"]:
            wrong["types"][k]["a"] += 1.0                             # a class three times as thick
        e_wrong = md.compare(new, wrong)["log_rmse"]; e_right = md.compare(new, cal)["log_rmse"]
        check(e_wrong > 3 * e_right, f"compare: another class's rule is worse ({e_wrong:.2f} against {e_right:.2f}; negative control)")
        cmp_ = md.compare(new, cal)
        check(0.8 < cmp_["area_est_um2"] / cmp_["area_true_um2"] < 1.25, "compare: membrane area within a quarter of the truth")
        try:
            md.fit([php]); check(False, "fit on placeholders only must fail")
        except ValueError:
            check(True, "fit on placeholders only fails")

        # ── the file ──
        out = os.path.join(tmp, md.estimated_name(php))
        check(os.path.basename(out) == "ph.diam-est.CNG.swc", "estimated_name keeps the archive suffix")
        try:
            md.estimate_file(php, php, cal); check(False, "estimate_file must not overwrite its source")
        except ValueError:
            check(True, "estimate_file refuses to overwrite its source")
        before = text(php)
        info = md.estimate_file(php, out, cal)
        check(text(php) == before, "the source file is untouched")
        e = md.read_swc(out); st = md.status(out)
        check(st["status"] == "estimated" and text(out).startswith(md.MARK), "the copy is marked in its header and read back as estimated")
        sat = np.flatnonzero((e.type == 1) & (e.parent == 0))
        check(np.allclose(np.linalg.norm(e.xyz[sat] - e.xyz[0], axis=1), 7.0, atol=1e-3) and np.allclose(e.r[e.type == 1], 7.0),
              "three-point soma resized: radius and satellite points")
        check(info["area_after_um2"] > 2.5 * info["area_before_um2"], f"membrane {info['area_before_um2']:.0f} -> {info['area_after_um2']:.0f} um2")
        check(md.load_calibration("ca1-pyramidal")["n_cells"] == 82 and 0.3 < md.load_calibration("ca1-pyramidal")["types"]["apical"]["b"] < 0.45,
              "the shipped ca1-pyramidal calibration loads")
        try:
            md.load_calibration("no-such"); check(False, "an unknown calibration must fail")
        except ValueError:
            check(True, "an unknown calibration name fails")

        # ── fetch ──
        try:
            mfe.validate(php, diam="gate"); check(False, "validate(diam=gate) must refuse a placeholder")
        except ValueError as ex:
            check("placeholder diameters" in str(ex), "validate(diam='gate') refuses a placeholder and says why")
        v = mfe.validate(paths[0], diam="gate")
        check(v["diam"] == "traced", "validate(diam='gate') passes a traced file (negative control)")
        check(mfe.validate(php)["diam"] == "placeholder", "validate() without a policy reports and does not refuse")
        man = os.path.join(tmp, "m.tsv")
        added, failed = mfe.adopt([paths[0], php], man, diam="gate")
        check(len(added) == 1 and len(failed) == 1 and "placeholder" in failed[0][1], "adopt --diam gate: traced adopted, placeholder rejected")
        man2 = os.path.join(tmp, "m2.tsv")
        added, failed = mfe.adopt([php], man2, diam="off")
        rows = mfe.read_manifest(man2)
        check(len(added) == 1 and rows[0]["diam"] == "placeholder", "adopt --diam off: adopted, recorded as placeholder")
        added, failed = mfe.adopt([php], os.path.join(tmp, "m3.tsv"), diam="estimate")
        check(not added and "needs --diam-cal" in failed[0][1], "adopt --diam estimate without a calibration is refused")
        calp = os.path.join(tmp, "cal.json")
        with open(calp, "w") as fh:
            json.dump(cal, fh)
        man4 = os.path.join(tmp, "m4.tsv"); os.remove(out)
        added, failed = mfe.adopt([php, paths[1]], man4, meta={"ph": {"cell_type": "principal cell,pyramidal"}},
                                  diam="estimate", diam_cal=calp)
        rows = {r["neuron_name"]: r for r in mfe.read_manifest(man4)}
        check(set(rows) == {"ph.diam-est", "t1"} and rows["ph.diam-est"]["diam"] == "estimated:synthetic"
              and rows["t1"]["diam"] == "traced" and os.path.exists(out),
              "adopt --diam estimate: the copy is adopted as <name>.diam-est, a traced file as it is")
        check(rows["ph.diam-est"]["cell_type"] == "principal cell,pyramidal", "the copy keeps the source's metadata")
        check(mfe.infer_kind(rows["ph.diam-est"]["cell_type"]) == "pyramidal", "and so its biophysics preset")

        # an old manifest: no diam column
        old = os.path.join(tmp, "old.tsv")
        with open(old, "w") as fh:
            fh.write("\t".join(mfe.FIELDS[:-1]) + "\n" + "\t".join(["ph", "X", "rat", "CA1", "pyramidal", "", "0", "100", "3", "9",
                                                                 mfe.sha1_of(php), "local"]) + "\n")
        check(mfe.read_manifest(old)[0].get("diam", "") == "", "a manifest from before the column still reads")
        d1 = os.path.join(tmp, "d1"); os.makedirs(d1)
        import shutil
        shutil.copy(php, os.path.join(d1, "ph.CNG.swc"))
        r = run(["verify", "--manifest", old, "--dir", d1])
        check(r.returncode == 1 and "PLACEHOLDER" in r.stdout, "verify: a placeholder the manifest does not own up to fails")
        shutil.copy(php, os.path.join(tmp, "ph2.CNG.swc"))
        r = run(["adopt", os.path.join(tmp, "ph2.CNG.swc"), "--manifest", os.path.join(tmp, "m5.tsv")])
        check(r.returncode == 1 and "placeholder diameters" in r.stdout, "the command line gates by default")
        r = run(["adopt", os.path.join(tmp, "ph2.CNG.swc"), "--manifest", os.path.join(tmp, "m5.tsv"), "--diam", "off"])
        r2 = run(["verify", "--manifest", os.path.join(tmp, "m5.tsv"), "--dir", tmp])
        check(r.returncode == 0 and r2.returncode == 0 and "diameters placeholder" in r2.stdout,
              "verify: a placeholder adopted with --diam off is on record and passes")
        r = run(["diameters", "status", php, paths[0]])
        check(r.returncode == 1 and "placeholder" in r.stdout and "can calibrate" in r.stdout, "diameters status: lists both, exit 1 with a placeholder")
        r = run(["diameters", "status", paths[0]])
        check(r.returncode == 0, "diameters status: exit 0 without one (negative control)")
        r = run(["diameters", "fit"] + paths + ["--out", os.path.join(tmp, "c2.json"), "--label", "syn"])
        c2 = json.loads(text(os.path.join(tmp, "c2.json"))) if r.returncode == 0 else {}
        check(c2.get("label") == "syn" and c2.get("n_cells") == 10, "diameters fit writes the calibration")
        dest = os.path.join(tmp, "est")
        r = run(["diameters", "estimate", php, paths[0], "--cal", os.path.join(tmp, "c2.json"), "--dest", dest, "--manifest", old])
        rows = mfe.read_manifest(os.path.join(dest, "morphologies.tsv"))
        check(r.returncode == 0 and len(rows) == 1 and rows[0]["neuron_name"] == "ph.diam-est" and rows[0]["archive"] == "X"
              and rows[0]["diam"] == "estimated:syn" and "kept as traced" in r.stdout,
              "diameters estimate: placeholder copied with the source row, the traced file left alone")
        r = run(["verify", "--manifest", os.path.join(dest, "morphologies.tsv"), "--dir", dest])
        check(r.returncode == 0 and "diameters estimated" in r.stdout, "verify: the estimated copy passes and is named as such")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
