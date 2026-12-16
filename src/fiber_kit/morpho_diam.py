# ════════════════════════════════════════════════════════════════════════════
#  morpho_diam.py — are a reconstruction's diameters measurements, and if they
#  are not, what should they be?
#
#  Many reconstructions are traced for their branching and carry no diameters:
#  the archive stores one placeholder radius on every dendrite point (0.125 um
#  in the Mellor CA1 pyramidal set) and a soma a few um across.  The file loads,
#  forms one tree and passes an axon-length gate, and the cable model then runs
#  a "cell" with a tenth of a neuron's membrane: 3,900 um^2 instead of 30,000-
#  74,000, 1.6-2.3 GOhm instead of 47-74 MOhm, driven to +213 mV by the trigger
#  pulse.  Nothing downstream can tell.
#
#  Two things are done about it here.
#
#  THE GATE.  `status()` reads the diameters as stored and says `traced`,
#  `placeholder` or `estimated` (a file this module wrote).  fiber-morpho-fetch
#  refuses a placeholder file unless told to estimate.
#
#  THE ESTIMATE.  A dendrite's calibre follows its load: a branch that feeds
#  many terminals is thick, a terminal branch is thin, and calibre tapers with
#  distance from the soma.  For every dendrite point
#
#      log d = a + b log(T) + c (s / 100 um)
#
#  T = terminal tips downstream of the point (itself included), s = path
#  distance from the soma.  b = 2/3 is Rall's 3/2 power law with equal tips; the
#  fit leaves it free, because real trees are thinner at the trunk than the
#  power law makes them.  (a, b, c) are fitted per neurite type on
#  reconstructions of the SAME cell class whose diameters were traced, and the
#  soma diameter is their median.  The estimate is monotone along every path by
#  construction (T never grows and s never shrinks going distally, with c <= 0).
#
#  It is an estimate of a population's calibre rule, not of this cell's
#  diameters: every cell of a class gets the same rule, and the cell-to-cell
#  spread of calibre -- which is real -- is gone.  What it restores is the
#  thing the cable model cannot do without: membrane area, input resistance and
#  axial coupling of the right size.  `compare()` measures what is lost, on
#  cells whose true diameters are known.
#
#  A file with estimated diameters says so in its header, and the manifest
#  records it.  Nothing here ever overwrites a reconstruction.
# ════════════════════════════════════════════════════════════════════════════
import json
import os

import numpy as np

SOMA, AXON, BASAL, APICAL = 1, 2, 3, 4
MARK = "# diameters ESTIMATED by fiber-kit morpho_diam"
TYPE_KEY = {BASAL: "basal", APICAL: "apical", AXON: "axon"}

# Placeholder if the dendrite points carry at most this many distinct diameters,
# or their median is at most this (um).  Two, not one: a few archives store one
# value for the trunk and one for everything else.
PLACEHOLDER_DISTINCT = 2
PLACEHOLDER_MEDIAN_UM = 0.3
# A file can calibrate the rule only if its diameters carry the tree's load:
# enough distinct values, and thicker where more terminals hang below.
CAL_MIN_DISTINCT = 4
CAL_MIN_RHO = 0.25

# Shipped calibrations.  Fitted by `fit()` on reconstructions with traced
# diameters; the provenance is part of the record.  See docs/morphology.md,
# "Diameters", for the leave-one-cell-out errors.
CALIBRATIONS = {
    # Rat CA1 pyramidal cells, NeuroMorpho.Org, fetched 2026-12-16 with
    #   --fq brain_region:CA1 --fq cell_type:pyramidal --q species:rat   (first 120 records)
    # 82 of the 120 can calibrate (Arnold_Johnston 18, Epsztein 25, Opitz 10, Turner 29); the others carry placeholder
    # diameters or diameters unrelated to the branching.
    "ca1-pyramidal": dict(
        n_cells=82, soma_um=13.73,
        archives={'Arnold_Johnston': 18, 'Epsztein': 25, 'Opitz': 10, 'Turner': 29},
        types=dict(
            basal=dict(a=-0.5132, b=0.2466, c=-0.03512, sd_log=0.3849, n=131326, d_min=0.2, d_max=2.06),
            apical=dict(a=-0.5254, b=0.3596, c=-0.008225, sd_log=0.3941, n=189178, d_min=0.2, d_max=3.46),
            axon=dict(a=-0.7397, b=0.07343, c=0.0, sd_log=0.5417, n=20881, d_min=0.18, d_max=1.9),
        ),
        cells=(
            "012117B_ECA", "012417B_ECA", "012517A_ECA", "041615C_ECA", "041817A_ECA",
            "041817B_ECA", "042315C_ECA", "052317_ECA", "060315A_ECA", "060315B_ECA",
            "060415B_ECA", "060415C_ECA", "061015C_ECA", "061615B_ECA", "080917D_ECA",
            "092017A_ECA", "092317A_ECA", "101017C_ECA", "150807_PM_TRACE-CA1",
            "150813_PM_TRACE-CA1", "150819_Cellule-droite_Trace-CA1",
            "150819_Cellule-gauche_Trace1", "150820_Trace-CA1", "160913_Trace3", "161004_Trace4",
            "161005_Cellule-droite_Trace3", "161006_Trace4", "161018_gauche_Trace3",
            "170203_Trace1", "170216_PM_TRACE1", "170221_PM_Test_1", "170224_PM_TRACE1",
            "170301_PM_Test_1", "170411_PM_TEST", "170424_PM_Hippdroit_Trace2", "170425_PM_TEST",
            "170510_PM_Test_1", "170511_PM_TEST", "170511_PM_TEST2", "170512_PM_TRACE1",
            "170516_PM_Test_3", "170530_PM_Hippgauche_Trace1", "170620_PM_HIPPGAUCHE_TRACE2",
            "Opitz_cell_1", "cell_10", "cell_2", "cell_3", "cell_4", "cell_5", "cell_6", "cell_7",
            "cell_8", "cell_9", "n120", "n121", "n123", "n125", "n126", "n128", "n129", "n141",
            "n142", "n143", "n145", "n170", "n171", "n172", "n174", "n175", "n177", "n178", "n179",
            "n180", "n181", "n182", "n183", "n184", "n419", "n420", "n421", "n422", "n423",
        )),
}


# ── SWC ─────────────────────────────────────────────────────────────────────
class Tree:
    """An SWC file as arrays, in file order.  parent is an index into them, -1 at a root."""

    __slots__ = ("ids", "type", "xyz", "r", "parent", "header")

    def __init__(self, ids, type_, xyz, r, parent, header=()):
        self.ids = np.asarray(ids, int); self.type = np.asarray(type_, int)
        self.xyz = np.asarray(xyz, float); self.r = np.asarray(r, float)
        self.parent = np.asarray(parent, int); self.header = list(header)

    def __len__(self):
        return len(self.ids)


def read_swc(path):
    ids, typ, xyz, r, par, hdr = [], [], [], [], [], []
    with open(path, errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                hdr.append(s); continue
            f = s.split()
            if len(f) < 7:
                continue
            ids.append(int(float(f[0]))); typ.append(int(float(f[1])))
            xyz.append([float(f[2]), float(f[3]), float(f[4])])
            r.append(float(f[5])); par.append(int(float(f[6])))
    if not ids:
        raise ValueError(f"{path}: no SWC records")
    remap = {v: i for i, v in enumerate(ids)}
    return Tree(ids, typ, xyz, r, [remap.get(p, -1) for p in par], hdr)


def write_swc(path, tree, header=()):
    with open(path, "w") as fh:
        for h in header:
            fh.write(h.rstrip("\n") + "\n")
        for h in tree.header:
            if not h.startswith(MARK):
                fh.write(h + "\n")
        for i in range(len(tree)):
            p = int(tree.ids[tree.parent[i]]) if tree.parent[i] >= 0 else -1
            fh.write("%d %d %.4f %.4f %.4f %.4f %d\n" % (
                tree.ids[i], tree.type[i], tree.xyz[i, 0], tree.xyz[i, 1], tree.xyz[i, 2],
                tree.r[i], p))


def _order(parent):
    """Indices in an order where every parent precedes its children."""
    n = len(parent)
    kids = [[] for _ in range(n)]
    roots = []
    for i, p in enumerate(parent):
        (kids[p] if p >= 0 else roots).append(i)
    out, stack = [], list(reversed(roots))
    while stack:
        i = stack.pop(); out.append(i); stack.extend(reversed(kids[i]))
    return np.asarray(out, int), kids


def features(tree):
    """Per point: terminal tips downstream (itself included) and path distance from the root.

    Tips are counted within the neurite: a dendrite point counts dendrite tips, so
    the axon leaving a dendrite does not thicken it.
    """
    order, kids = _order(tree.parent)
    n = len(tree)
    dist = np.zeros(n)
    for i in order:
        p = tree.parent[i]
        if p >= 0:
            dist[i] = dist[p] + float(np.linalg.norm(tree.xyz[i] - tree.xyz[p]))
    tips = np.zeros(n)
    for i in order[::-1]:
        same = [k for k in kids[i] if tree.type[k] == tree.type[i]]
        tips[i] = sum(tips[k] for k in same) if same else 1.0
    return tips, dist


# ── the gate ────────────────────────────────────────────────────────────────
def status(path_or_tree):
    """What the stored diameters are: dict(status, distinct, median_um, soma_um, rho).

    status: 'estimated'   the file was written by estimate_file()
            'placeholder' at most PLACEHOLDER_DISTINCT distinct dendrite diameters, or a
                          median of at most PLACEHOLDER_MEDIAN_UM
            'traced'      anything else
            'no-dendrite' no dendrite points to judge
    rho is the rank correlation between a dendrite point's diameter and the tips below
    it: what a calibration needs, reported for every file.
    """
    t = read_swc(path_or_tree) if isinstance(path_or_tree, (str, os.PathLike)) else path_or_tree
    dend = (t.type == BASAL) | (t.type == APICAL)
    d = 2.0 * t.r[dend]
    soma = 2.0 * t.r[t.type == SOMA]
    out = dict(distinct=int(len(np.unique(np.round(d, 3)))) if len(d) else 0,
               median_um=float(np.median(d)) if len(d) else float("nan"),
               soma_um=float(soma.max()) if len(soma) else float("nan"), rho=float("nan"))
    if any(h.startswith(MARK) for h in t.header):
        out["status"] = "estimated"; return out
    if not len(d):
        out["status"] = "no-dendrite"; return out
    if out["distinct"] > 1:
        tips, _ = features(t)
        out["rho"] = _spearman(d, tips[dend])
    out["status"] = ("placeholder" if out["distinct"] <= PLACEHOLDER_DISTINCT
                     or out["median_um"] <= PLACEHOLDER_MEDIAN_UM else "traced")
    return out


def _spearman(a, b):
    def rank(x):
        o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
        # average the ranks of ties, or a quantised diameter correlates with nothing
        u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        s = np.zeros(len(u)); np.add.at(s, inv, r)
        return (s / cnt)[inv]
    ra, rb = rank(np.asarray(a, float)), rank(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def can_calibrate(st):
    """True if a file's diameters can teach the rule (see CAL_MIN_*)."""
    return (st["status"] == "traced" and st["distinct"] >= CAL_MIN_DISTINCT
            and np.isfinite(st["rho"]) and st["rho"] >= CAL_MIN_RHO)


# ── the estimate ────────────────────────────────────────────────────────────
def fit(paths, per_cell=3000, rng=None, label=""):
    """Fit the calibre rule on reconstructions with traced diameters.

    Files that cannot calibrate (placeholder, too few distinct values, diameters
    unrelated to the branching) are left out and named in the result.  Every cell
    contributes at most `per_cell` points per neurite type, so that a densely
    sampled reconstruction does not outvote the others.
    """
    rng = rng or np.random.default_rng(0)
    X = {k: [] for k in TYPE_KEY}; Y = {k: [] for k in TYPE_KEY}
    soma, used, left = [], [], []
    for p in paths:
        try:
            t = read_swc(p); st = status(t)
        except Exception as e:                                  # noqa: BLE001
            left.append((os.path.basename(str(p)), "unreadable: " + str(e)[:40])); continue
        if not can_calibrate(st):
            left.append((os.path.basename(str(p)), st["status"] if st["status"] != "traced"
                         else "distinct %d, rho %.2f" % (st["distinct"], st["rho"]))); continue
        tips, dist = features(t)
        for k in TYPE_KEY:
            m = np.flatnonzero((t.type == k) & (t.r > 0))
            if len(m) > per_cell:
                m = rng.choice(m, per_cell, replace=False)
            if len(m):
                X[k].append(np.c_[np.ones(len(m)), np.log(tips[m]), dist[m] / 100.0])
                Y[k].append(np.log(2.0 * t.r[m]))
        s = 2.0 * t.r[t.type == SOMA]
        if len(s):
            soma.append(float(s.max()))
        used.append(os.path.basename(str(p)))
    if not used:
        raise ValueError("no reconstruction with traced diameters to fit on")
    cal = dict(label=label, n_cells=len(used), cells=sorted(used),
               soma_um=float(np.median(soma)) if soma else 15.0, types={})
    for k, name in TYPE_KEY.items():
        if not X[k]:
            continue
        A = np.vstack(X[k]); y = np.concatenate(Y[k])
        if len(y) < 50:
            continue
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if coef[2] > 0:                       # a calibre that GROWS with distance is not a
            coef, *_ = np.linalg.lstsq(A[:, :2], y, rcond=None)   # taper; refit without it
            coef = np.r_[coef, 0.0]
        res = y - A @ coef
        d = np.exp(y)
        cal["types"][name] = dict(a=float(coef[0]), b=float(coef[1]), c=float(coef[2]),
                                  sd_log=float(res.std()), n=int(len(y)),
                                  d_min=float(np.percentile(d, 2)),
                                  d_max=float(np.percentile(d, 99.5)))
    if "apical" not in cal["types"] and "basal" not in cal["types"]:
        raise ValueError("no dendrite points with traced diameters to fit on")
    cal["left_out"] = left
    return cal


def _rule(cal, key):
    t = cal["types"]
    return t.get(key) or t.get("apical") or t.get("basal")


def estimate(tree, cal, axon=False):
    """New radii for a tree from a calibration.  Returns (r, n_changed).

    Dendrites always; the soma to the calibration's median; the axon only if
    asked, and only where the calibration has an axon rule.
    """
    tips, dist = features(tree)
    r = tree.r.copy()
    for k, name in TYPE_KEY.items():
        if k == AXON and (not axon or "axon" not in cal["types"]):
            continue
        m = tree.type == k
        if not m.any():
            continue
        q = _rule(cal, name)
        d = np.exp(q["a"] + q["b"] * np.log(tips[m]) + q["c"] * dist[m] / 100.0)
        r[m] = 0.5 * np.clip(d, q["d_min"], q["d_max"])
    s = tree.type == SOMA
    if s.any():
        r[s] = 0.5 * cal["soma_um"]
    return r, int(np.sum(np.abs(r - tree.r) > 1e-9))


def _resize_soma(tree, r_new):
    """Move the satellite points of a three-point soma out to the new radius.

    The three-point convention stores the soma as a centre and two points one
    radius away.  Leaving them where a 2.8 um soma put them would describe a
    15 um wide, 5.6 um long cylinder.
    """
    s = np.flatnonzero(tree.type == SOMA)
    if len(s) < 2 or len(s) > 3:
        return
    roots = [i for i in s if tree.parent[i] < 0 or tree.type[tree.parent[i]] != SOMA]
    if len(roots) != 1:
        return
    c = roots[0]
    for i in s:
        if i == c or tree.parent[i] != c:
            continue
        v = tree.xyz[i] - tree.xyz[c]
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            tree.xyz[i] = tree.xyz[c] + v / n * r_new


def estimate_file(src, dst, cal, axon=False):
    """Write a copy of `src` with estimated diameters.  Never the same path.

    Returns dict(changed, area_before_um2, area_after_um2, soma_um).
    """
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError("estimate_file refuses to overwrite the reconstruction it read")
    t = read_swc(src)
    before = _area(t)
    r, n = estimate(t, cal, axon=axon)
    t.r = r
    _resize_soma(t, 0.5 * cal["soma_um"])
    write_swc(dst, t, header=[
        f"{MARK}: calibration '{cal.get('label', '')}' on {cal.get('n_cells', '?')} cells; "
        f"source {os.path.basename(src)}",
        "# log d = a + b log(tips below) + c (path distance / 100 um), per neurite type; "
        "soma = the calibration's median.  NOT measurements."])
    return dict(changed=n, area_before_um2=before, area_after_um2=_area(t),
                soma_um=float(cal["soma_um"]))


def _area(tree):
    """Lateral area of the frusta between consecutive points (um^2), soma as a sphere."""
    a = 0.0
    for i in range(len(tree)):
        p = tree.parent[i]
        if p < 0 or tree.type[i] == SOMA:
            continue
        L = float(np.linalg.norm(tree.xyz[i] - tree.xyz[p]))
        rp = tree.r[p] if tree.type[p] != SOMA else tree.r[i]
        a += np.pi * (tree.r[i] + rp) * np.hypot(L, tree.r[i] - rp)
    s = tree.r[tree.type == SOMA]
    if len(s):
        a += 4.0 * np.pi * float(s.max()) ** 2
    return float(a)


def estimated_name(path):
    """<name>.diam-est.swc beside nothing in particular: the caller picks the directory."""
    b = os.path.basename(str(path))
    for ext in (".CNG.swc", ".swc"):
        if b.endswith(ext):
            return b[: -len(ext)] + ".diam-est" + ext
    return b + ".diam-est.swc"


def load_calibration(name_or_path):
    """A shipped calibration by name, or a json file written by `fit`."""
    if name_or_path in CALIBRATIONS:
        return dict(CALIBRATIONS[name_or_path], label=name_or_path)
    if os.path.exists(str(name_or_path)):
        with open(name_or_path) as fh:
            return json.load(fh)
    raise ValueError(f"no calibration {name_or_path!r}: not a file, and not one of "
                     f"{sorted(CALIBRATIONS) or 'the shipped ones (none)'}")


def compare(tree, cal):
    """How the estimate differs from diameters that are known.  For validation only.

    Returns dict(log_rmse, ratio_median, area_true_um2, area_est_um2) over the
    dendrite points.
    """
    r, _ = estimate(tree, cal)
    m = ((tree.type == BASAL) | (tree.type == APICAL)) & (tree.r > 0)
    e = np.log(r[m] / tree.r[m])
    t2 = Tree(tree.ids, tree.type, tree.xyz.copy(), r, tree.parent, tree.header)
    return dict(log_rmse=float(np.sqrt(np.mean(e ** 2))), ratio_median=float(np.exp(np.median(e))),
                area_true_um2=_area(tree), area_est_um2=_area(t2))
