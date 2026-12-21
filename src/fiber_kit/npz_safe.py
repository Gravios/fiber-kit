"""Pickle-free .npz files: what fiber-kit writes holds numbers and text, nothing Python has to unpickle.

np.load(..., allow_pickle=True) runs whatever code a file's object arrays carry, so a .npz from
someone else (a shared session folder, a download) could run code when a stage opened it.  Three
encodings replace the objects fiber-kit used to store (security review 2026-12-21):

    a dict of settings (`meta`)         -> one string, its JSON          text(d) / from_text(a)
    a list of arrays of unequal length  -> KEY__flat (the arrays joined  pack_ragged / ragged
       (a unit's member fragments,         on axis 0) and KEY__offsets
       spike times, feature samples)       (int64, n + 1: item i is flat[off[i]:off[i+1]])
    strings, paths                      -> a fixed-width unicode array (dtype <U)

load() opens a file with allow_pickle=False and refuses one that holds objects with a message
that names `fk upgrade`; upgrade() rewrites such a file in these encodings (it reads the pickles,
so it is run only on a file you trust) and keeps the original beside it as FILE.pickled.
"""
import json
import os
import shutil
import zipfile

import numpy as np

FLAT, OFFSETS = "__flat", "__offsets"
BACKUP = ".pickled"


class PickledFile(ValueError):
    """A .npz or .npy that holds Python objects (pickles)."""


# ── encodings ───────────────────────────────────────────────────────────────
def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)                                      # a path, or anything else: its text


def text(obj):
    """obj (a dict, list, number or string) as a 0-d unicode array holding its JSON."""
    return np.array(json.dumps(obj, sort_keys=True, default=_jsonable))


def from_text(a):
    """The object text() stored."""
    return json.loads(str(np.asarray(a)[()]))


def pack_ragged(key, items):
    """{KEY__flat, KEY__offsets} for a list of arrays whose first axes differ (their other axes agree)."""
    items = [np.asarray(x) for x in items]
    off = np.zeros(len(items) + 1, np.int64)
    off[1:] = np.cumsum([len(x) if x.ndim else 1 for x in items])
    flat = np.concatenate([np.atleast_1d(x) for x in items], axis=0) if items else np.zeros(0)
    if flat.dtype.hasobject:
        raise TypeError(f"{key}: the items hold objects, not numbers")
    return {key + FLAT: flat, key + OFFSETS: off}


def has_ragged(z, key):
    return key + OFFSETS in z.files


def ragged(z, key):
    """The list pack_ragged stored under KEY in the open file z; a plain array's rows otherwise."""
    if has_ragged(z, key):
        flat, off = z[key + FLAT], z[key + OFFSETS]
        return [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    return list(z[key])


def _strlike(x):
    return isinstance(x, (str, os.PathLike))


def plain(key, value):
    """{name: array} holding `value` without objects: a dict becomes its JSON text; a string or a
    path <U; a list of arrays, or a 1-d object array of arrays, is packed ragged; numbers stored as
    objects become a numeric array.  TypeError for what has none of these forms."""
    if isinstance(value, dict):
        return {key: text(value)}
    if _strlike(value):
        return {key: np.array(os.fspath(value))}
    if isinstance(value, (list, tuple)) and value and all(isinstance(x, np.ndarray) for x in value):
        return pack_ragged(key, value)
    a = np.asarray(value) if not isinstance(value, np.ndarray) else value
    if not a.dtype.hasobject:
        return {key: a}
    if a.ndim == 0:
        v = a[()]
        if isinstance(v, dict) or v is None:
            return {key: text(v)}
        if _strlike(v):
            return {key: np.array(os.fspath(v))}
        b = np.array(v)                               # a number stored as an object
        if not b.dtype.hasobject:
            return {key: b}
        raise TypeError(f"{key}: a {type(v).__name__} has no plain form")
    flat = a.ravel().tolist()
    if flat and all(_strlike(x) for x in flat):
        return {key: np.array([os.fspath(x) for x in flat]).reshape(a.shape)}
    if all(np.ndim(x) == 0 and not _strlike(x) and x is not None for x in flat):
        b = np.array(flat).reshape(a.shape)
        if not b.dtype.hasobject:
            return {key: b}
    if a.ndim == 1 and all(isinstance(x, (np.ndarray, list, tuple)) for x in flat):
        return pack_ragged(key, [np.asarray(x) for x in flat])
    raise TypeError(f"{key}: {a.dtype} {a.shape} has no plain form")


def check_plain(arrays):
    """TypeError when an array to be written holds objects: what fiber-kit writes loads with
    allow_pickle=False."""
    bad = [k for k, v in arrays.items() if np.asarray(v).dtype.hasobject]
    if bad:
        raise TypeError(f"would write Python objects (a pickle) under {', '.join(sorted(bad))}; "
                        "use npz_safe.text / pack_ragged")


def savez(file, compressed=True, **arrays):
    """np.savez(_compressed) of arrays that hold no objects (check_plain)."""
    check_plain(arrays)
    (np.savez_compressed if compressed else np.savez)(file, **arrays)


# ── reading ─────────────────────────────────────────────────────────────────
def _header_dtype(fh):
    from numpy.lib import format as fmt
    version = fmt.read_magic(fh)
    read = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    return read(fh)[2]


def object_members(path):
    """The names in a .npz (or [''] for a .npy) whose arrays hold objects; read from the headers only."""
    path = os.fspath(path)
    if zipfile.is_zipfile(path):
        out = []
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                with z.open(name) as fh:
                    if _header_dtype(fh).hasobject:
                        out.append(name[:-4] if name.endswith(".npy") else name)
        return out
    with open(path, "rb") as fh:
        return [""] if _header_dtype(fh).hasobject else []


def refusal(path, members):
    names = ", ".join(m for m in members if m) or "its array"
    return (f"{path} holds Python objects ({names}): a pickle, which can run code when it is read. "
            f"fiber-kit before 0.156.0 wrote such files. If the file is yours, `fk upgrade {path}` "
            f"rewrites it without them (the original is kept as {os.path.basename(path)}{BACKUP}).")


def load(path):
    """np.load(path, allow_pickle=False); PickledFile, saying what to do, for a file holding objects."""
    bad = object_members(path)
    if bad:
        raise PickledFile(refusal(path, bad))
    return np.load(path, allow_pickle=False)


def meta(z, key="meta"):
    """The dict text() stored under `key` ({} when there is none)."""
    if key not in z.files:
        return {}
    return dict(from_text(z[key]))


# ── fk upgrade ──────────────────────────────────────────────────────────────
def _upgraded(z):
    out = {}
    for k in z.files:
        v = z[k]
        if k == "meta" and v.dtype.hasobject and v.ndim == 2 and v.shape[1] == 2:
            out[k] = text({str(a): b for a, b in v.tolist()})    # (key, value) pairs of the old tables
        else:
            out.update(plain(k, v))
    return out


def upgrade(path, dry_run=False):
    """Rewrite a .npz that holds objects without them (the encodings above).  It reads the pickles:
    run it only on a file you trust.  The original is kept as PATH.pickled.  Returns the members
    converted ([] when the file needed nothing)."""
    path = os.fspath(path)
    bad = object_members(path)
    if not bad:
        return []
    if not zipfile.is_zipfile(path):
        raise PickledFile(f"{path}: a .npy of objects; fiber-kit does not write those, so there is no "
                          "form to convert it to")
    with np.load(path, allow_pickle=True) as z:         # trusted by the caller: that is what upgrade is
        arrays = _upgraded(z)
    check_plain(arrays)
    if dry_run:
        return bad
    backup = path + BACKUP
    if os.path.exists(backup):
        raise FileExistsError(f"{backup} exists: move it away first")
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), f".{os.path.basename(path)}.upgrade{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    shutil.copymode(path, tmp)                          # a read-only table stays read-only
    os.replace(path, backup)
    os.replace(tmp, path)
    return bad


def candidates(folder):
    """The .npz archives holding objects in `folder` and in its databank tree units/ (not elsewhere
    below it): what `fk upgrade` looks at in a session."""
    def ok(p):
        f = os.path.basename(p)
        if f.endswith(BACKUP) or f.startswith(".") or not os.path.isfile(p):
            return False
        try:
            return zipfile.is_zipfile(p) and bool(object_members(p))
        except (OSError, ValueError, zipfile.BadZipFile):
            return False
    out = [os.path.join(folder, f) for f in sorted(os.listdir(folder))]
    for root, dirs, files in os.walk(os.path.join(folder, "units")):
        dirs.sort()
        out += [os.path.join(root, f) for f in sorted(files)]
    return [p for p in out if ok(p)]
