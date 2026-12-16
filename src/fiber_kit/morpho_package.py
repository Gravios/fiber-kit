"""A morphology package, and the contract a stage holds it to.

A package is a directory of reconstructions (.swc) with their manifest
(`morphologies.tsv`, written by `fiber-morpho-fetch`).  The stages that simulate cells
took any directory and one preset for all of it, and nothing said when the directory
was the wrong one: interneurons run through the pyramidal diameter rule and left in
the pyramidal directory were simulated as pyramidal cells, with plausible numbers.

A contract says what a package must be for a role:

  * it has a manifest, and the cells used are the manifest's -- a file the manifest
    does not list is not part of the package, whatever lies in the directory;
  * every listed cell is of the role's class (its `cell_type` maps to one of the
    role's presets): a package with cells of another class is a mixed package and is
    refused, not thinned;
  * every listed file is there;
  * a cell is USABLE when its diameters are of an accepted kind (traced or estimated,
    not placeholders) and its type has a preset; the others are left out and counted;
  * at least `min_cells` usable cells remain.

`check()` reads the package and returns a report; `require()` turns a broken contract
into a refusal (`strict`), a warning (`warn`) or nothing (`off`).
"""
import glob
import os

try:
    from . import morpho_fetch as mfe, morpho_diam as md
except ImportError:                                   # pragma: no cover - script use
    import morpho_fetch as mfe, morpho_diam as md

MANIFEST = "morphologies.tsv"
MODES = ("strict", "warn", "off")

# presets: the CA1_TYPES presets a cell of this role may map to (None = any but `exclude`).
CONTRACTS = {
    "ca1-pyramidal": dict(role="pyramidal", presets=("pyramidal",), exclude=(),
                          diameters=("traced", "estimated"), min_cells=20),
    "ca1-interneurons": dict(role="interneuron", presets=None, exclude=("pyramidal",),
                             diameters=("traced", "estimated"), min_cells=10),
}


def _name(path):
    return os.path.basename(path).replace(".CNG.swc", "").replace(".swc", "")


def check(directory, contract, manifest=None, min_cells=None, diameters=None):
    """Hold the package in `directory` to `contract` (a CONTRACTS name or a dict).

    Returns a dict:
      ok          no error
      errors      what breaks the contract (strings)
      notes       what was left out and why, and what else lies in the directory
      paths       the usable files, in name order
      kinds       {path: preset} for them
      counts      manifested, usable, missing, wrong_class, unknown_type, placeholder,
                  no_dendrite, unmanifested
      contract, directory, manifest
    """
    name = contract if isinstance(contract, str) else contract.get("role", "custom")
    if isinstance(contract, str):
        if contract not in CONTRACTS:
            raise KeyError(f"no morphology contract {contract!r} (known: {', '.join(CONTRACTS)})")
        c = dict(CONTRACTS[contract])
    else:
        c = dict(contract)
    if min_cells is not None:
        c["min_cells"] = int(min_cells)
    if diameters is not None:
        c["diameters"] = tuple(diameters)
    man = manifest or os.path.join(directory, MANIFEST)
    rep = dict(ok=False, errors=[], notes=[], paths=[], kinds={}, contract=name,
               directory=directory, manifest=man,
               counts=dict(manifested=0, usable=0, missing=0, wrong_class=0, unknown_type=0,
                           placeholder=0, no_dendrite=0, unmanifested=0))
    n = rep["counts"]
    if not os.path.isdir(directory):
        rep["errors"].append(f"no such directory: {directory}")
        return rep
    files = {_name(p): p for p in sorted(glob.glob(os.path.join(directory, "*.swc")))}
    if not os.path.exists(man):
        rep["errors"].append(f"no manifest ({man}): a directory of .swc files is not a package; "
                             "fiber-morpho-fetch adopt writes one")
        n["unmanifested"] = len(files)
        return rep
    rows = mfe.read_manifest(man)
    n["manifested"] = len(rows)
    listed = set()
    missing, wrong, unknown, placeholder, nodend = [], [], [], [], []
    for r in rows:
        nm = r.get("neuron_name", "")
        listed.add(nm)
        if nm not in files:
            missing.append(nm); continue
        kind = mfe.infer_kind(r.get("cell_type", ""), None)
        if kind is None:
            unknown.append((nm, r.get("cell_type", ""))); continue
        if (c.get("presets") is not None and kind not in c["presets"]) or kind in c.get("exclude", ()):
            wrong.append((nm, kind)); continue
        st = md.status(files[nm])["status"]
        if st == "no-dendrite":
            nodend.append(nm); continue
        if st not in c["diameters"]:
            placeholder.append(nm); continue
        rep["paths"].append(files[nm]); rep["kinds"][files[nm]] = kind
    n.update(missing=len(missing), wrong_class=len(wrong), unknown_type=len(unknown),
             placeholder=len(placeholder), no_dendrite=len(nodend), usable=len(rep["paths"]),
             unmanifested=len([k for k in files if k not in listed]))

    def few(v):
        v = [x if isinstance(x, str) else f"{x[0]} ({x[1]})" for x in v]
        return ", ".join(v[:3]) + (f", ... ({len(v)})" if len(v) > 3 else "")

    if wrong:
        rep["errors"].append(f"{len(wrong)} of {len(rows)} listed cells are not {c['role']} cells: "
                             f"{few(wrong)} -- a mixed package")
    if missing:
        rep["errors"].append(f"{len(missing)} listed files are not in the directory: {few(missing)}")
    if n["usable"] < c["min_cells"]:
        rep["errors"].append(f"{n['usable']} usable cells, the contract asks for {c['min_cells']}")
    if placeholder:
        rep["notes"].append(f"{len(placeholder)} left out, diameters are placeholders "
                            f"(fiber-morpho-fetch diameters estimate): {few(placeholder)}")
    if nodend:
        rep["notes"].append(f"{len(nodend)} left out, no dendrite: {few(nodend)}")
    if unknown:
        rep["notes"].append(f"{len(unknown)} left out, cell type without a preset: {few(unknown)}")
    if n["unmanifested"]:
        rep["notes"].append(f"{n['unmanifested']} .swc files in the directory are not in the manifest "
                            "and are not part of the package")
    rep["ok"] = not rep["errors"]
    return rep


def describe(rep):
    """Lines for a run's output."""
    n = rep["counts"]
    kc = {}
    for k in rep["kinds"].values():
        kc[k] = kc.get(k, 0) + 1
    head = (f"package {rep['directory']} [{rep['contract']}]: {n['usable']} of {n['manifested']} "
            f"listed cells usable" + (" (" + ", ".join(f"{k} {v}" for k, v in sorted(kc.items(), key=lambda x: -x[1])) + ")"
                                      if kc else ""))
    return [head] + ["  " + x for x in rep["notes"]] + ["  [contract] " + x for x in rep["errors"]]


def require(rep, mode="strict", who="morpho"):
    """Print the report; refuse a broken contract under `strict`.  Returns rep."""
    if mode not in MODES:
        raise SystemExit(f"[{who}] contract mode is one of {', '.join(MODES)}, not {mode!r}")
    if mode == "off":
        return rep
    for ln in describe(rep):
        print(ln)
    if not rep["ok"] and mode == "strict":
        raise SystemExit(f"[{who}] the morphology package {rep['directory']} does not meet the "
                         f"contract {rep['contract']}: " + "; ".join(rep["errors"]))
    return rep
