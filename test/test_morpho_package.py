"""Morphology packages and their contracts (0.125.0).

  * a package of pyramidal cells with traced diameters meets ca1-pyramidal; the cells used are the
    manifest's, with the manifest's presets, and a file the manifest does not list is not used;
  * broken contracts, each refused with its reason: no manifest, a package with cells of another
    class (mixed), a listed file that is missing, too few usable cells;
  * cells left out without breaking it: placeholder diameters, a type without a preset;
  * ca1-interneurons takes interneurons and refuses a pyramidal cell among them;
  * modes: strict stops, warn prints and goes on, off says nothing;
  * `fiber-morpho pack --contract`: the interneuron directory given as the pyramidal package is
    refused; the right one runs and uses the manifest's cells only (negative control: without
    --contract the wrong directory runs).
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_package as mpk      # noqa: E402

fails = 0
COLS = ["neuron_name", "archive", "species", "brain_region", "cell_type", "note", "axon_um", "dend_um", "n_sections", "n_points", "sha1", "url"]
PYR, PV, OLM, ODD = "principal cell,pyramidal", "interneuron,basket,Parvalbumin (PV)-positive", "interneuron,oriens-lacunosum moleculare", "glia,astrocyte"


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def swc(path, placeholder=False):
    rows = [(1, 1, 0, 0, 0, 7.0, -1)]
    k = 2; parent = 1
    for i in range(30):
        rows.append((k, 4, 0, 10.0 * (i + 1), 0, 0.125 if placeholder else 1.6 - 0.035 * i, parent)); parent = k; k += 1
    parent = 1
    for i in range(8):
        rows.append((k, 2, 0, -10.0 * (i + 1), 0, 0.4, parent)); parent = k; k += 1
    with open(path, "w") as fh:
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")


def package(root, name, cells, manifest=True, extra=()):
    """cells: [(name, cell_type, placeholder, write_file)]"""
    d = os.path.join(root, name); os.makedirs(d)
    for nm, _, ph, wr in cells:
        if wr:
            swc(os.path.join(d, nm + ".CNG.swc"), ph)
    for nm in extra:
        swc(os.path.join(d, nm + ".CNG.swc"))
    if manifest:
        with open(os.path.join(d, "morphologies.tsv"), "w") as fh:
            fh.write("# test manifest\n" + "\t".join(COLS) + "\n")
            for nm, ct, _, _ in cells:
                fh.write("\t".join([nm, "T", "rat", "hippocampus,CA1", ct, "", "80", "300", "3", "39", "0", "-"]) + "\n")
    return d


def main():
    with tempfile.TemporaryDirectory() as tmp:
        good = package(tmp, "pyr", [(f"p{i}", PYR, False, True) for i in range(6)], extra=("stray1", "stray2"))
        r = mpk.check(good, "ca1-pyramidal", min_cells=5)
        check(r["ok"] and r["counts"]["usable"] == 6 and set(r["kinds"].values()) == {"pyramidal"}, "six traced pyramidal cells meet ca1-pyramidal")
        check(r["counts"]["unmanifested"] == 2 and not any("stray" in p for p in r["paths"]) and any("not in the manifest" in x for x in r["notes"]),
              "files the manifest does not list are not part of the package, and are counted")
        check(not mpk.check(good, "ca1-pyramidal")["ok"], "the same package is too small for the contract's own 20 cells")
        r = mpk.check(package(tmp, "bare", [("p0", PYR, False, True)], manifest=False), "ca1-pyramidal", min_cells=1)
        check(not r["ok"] and "no manifest" in r["errors"][0], "a directory without a manifest is not a package")
        mixed = package(tmp, "mixed", [(f"p{i}", PYR, False, True) for i in range(6)] + [("i0", PV, False, True), ("i1", OLM, False, True)])
        r = mpk.check(mixed, "ca1-pyramidal", min_cells=5)
        check(not r["ok"] and r["counts"]["wrong_class"] == 2 and "mixed package" in " ".join(r["errors"]) and r["counts"]["usable"] == 6,
              "interneurons listed in a pyramidal package: refused as mixed, not thinned")
        r = mpk.check(package(tmp, "gone", [(f"p{i}", PYR, False, i != 2) for i in range(6)]), "ca1-pyramidal", min_cells=5)
        check(not r["ok"] and r["counts"]["missing"] == 1 and "not in the directory: p2" in " ".join(r["errors"]), "a listed file that is missing breaks the contract")
        ph = package(tmp, "ph", [(f"p{i}", PYR, i < 2, True) for i in range(7)] + [("x0", ODD, False, True)])
        r = mpk.check(ph, "ca1-pyramidal", min_cells=5)
        check(r["ok"] and r["counts"]["placeholder"] == 2 and r["counts"]["unknown_type"] == 1 and r["counts"]["usable"] == 5,
              "placeholder diameters and a type without a preset are left out; the contract holds with the rest")
        check(not mpk.check(ph, "ca1-pyramidal", min_cells=6)["ok"], "and is broken when the rest is too few (negative control)")
        check(mpk.check(ph, "ca1-pyramidal", min_cells=5, diameters=("traced", "estimated", "placeholder"))["counts"]["usable"] == 7, "a contract that accepts placeholders uses them")
        inter = package(tmp, "inter", [("i0", PV, False, True), ("i1", OLM, False, True), ("i2", PV, False, True)])
        r = mpk.check(inter, "ca1-interneurons", min_cells=3)
        check(r["ok"] and sorted(set(r["kinds"].values())) == ["olm", "pvbasket"], "interneurons meet ca1-interneurons, each on its own preset")
        check(not mpk.check(mixed, "ca1-interneurons", min_cells=1)["ok"], "pyramidal cells among interneurons are refused")
        check(not mpk.check(inter, "ca1-pyramidal", min_cells=1)["ok"], "the interneuron package is not a pyramidal package")
        try:
            mpk.check(good, "no-such"); ok = False
        except KeyError:
            ok = True
        check(ok, "an unknown contract name is an error")
        bad = mpk.check(inter, "ca1-pyramidal", min_cells=1)
        try:
            mpk.require(bad, "strict", "t"); ok = False
        except SystemExit as e:
            ok = "does not meet the contract" in str(e)
        check(ok, "strict: a broken contract stops the run")
        check(mpk.require(bad, "warn", "t") is bad and mpk.require(bad, "off", "t") is bad, "warn and off go on")

        probe = os.path.join(tmp, "p.probe")
        with open(probe, "w") as fh:
            fh.write("probeFile:\n  sites:\n    count_per_shank: 8\n    geometry:\n" + "".join(f"    - [{x}, {162 - 20 * i}]\n" for i, x in enumerate([-20.7, 16.6, -16.6, 12.7, -12.7, 8.6, -8.6, 0])))
        env = dict(os.environ, PYTHONPATH=SRC); env.pop("FIBER_PROBE_FLIP_Y", None)
        base = [sys.executable, "-m", "fiber_kit.morpho_study", "pack", "--probe", probe, "--channels", "0,1,2,3,4,5,6,7", "--apical", "tip",
                "--density", "60000", "--thickness", "40", "--radius", "50", "--layer-depth", "60", "--seeds", "1", "--extra-sd", "5", "--min-cells", "3"]
        a = subprocess.run(base + ["--morphologies", inter, "--contract", "ca1-pyramidal"], capture_output=True, text=True, env=env)
        check(a.returncode != 0 and "does not meet the contract ca1-pyramidal" in (a.stderr + a.stdout), "pack: the interneuron directory as the pyramidal package is refused")
        b = subprocess.run(base + ["--morphologies", inter], capture_output=True, text=True, env=env)
        check(b.returncode == 0 and "3 morphologies on preset pyramidal" in b.stdout, "without --contract the same directory runs, as pyramidal cells (negative control: what the contract prevents)")
        c = subprocess.run(base + ["--morphologies", good, "--contract", "ca1-pyramidal", "--inter", inter, "--inter-contract", "ca1-interneurons", "--inter-min-cells", "3",
                                   "--inter-density", "30000"], capture_output=True, text=True, env=env)
        check(c.returncode == 0 and "6 of 6 listed cells usable" in c.stdout and "6 morphologies on preset" in c.stdout and "[ca1-interneurons]: 3 of 3" in c.stdout,
              "pack with both contracts runs on the manifests' cells (the two stray files are not simulated)" + ("" if c.returncode == 0 else ": " + c.stderr[-300:]))
        d = subprocess.run(base + ["--morphologies", inter, "--contract", "ca1-pyramidal", "--contract-mode", "warn"], capture_output=True, text=True, env=env)
        check("[contract]" in d.stdout and "does not meet" not in (d.stderr + d.stdout), "--contract-mode warn prints the breach and does not stop on it")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
