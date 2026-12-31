#!/usr/bin/env python3
"""stage_rows -- the rows of a stage that holds more spikes than the group's files (0.200.0).

Most stages are another labeling of the group's rows: their .clu carries the stage tag, and the times and
waveforms are the group's .res and .spk.  A stage that ADDS spikes (fiber-pursue, fiber-partner-rows; Klusters'
Add Residual Spikes) keeps only the rows it added, in neurosuite-3's added-rows format (formats/addedrows.md):

    <base>.addrows.<g>.<stage>             where the added rows lie among the stage's
    <base>.<type>add[.<method>].<g>.<stage>   their values, beside the group's .res, .spk and .fet

Until 0.200.0 no fiber-kit stage could read such a stage, so adding spikes was a plan's last step.  This module
gives a stage its rows whichever kind it is:

    res = stage_rows.times(res, res_path, base, elec, tag)       # the group's times -> the stage's
    spk = stage_rows.waves(spk, spk_path, tag)                   # the group's memmap -> the stage's rows

and passes the added rows on to the stage a step writes (carry), so every stage made from one with added rows is
one itself and Klusters opens it.  With no index at <tag> both functions return what they were given.

`Rows` stands in for the .spk memmap where a stage reads waveforms: len(), .shape, and rows by an index array, a
mask, a slice or one number.  It holds no waveform itself; each read takes the group's rows from the group's file
and the added ones from the delta.
"""
import glob
import os
import shutil

import numpy as np

try:
    from . import neuro_io as nio
except ImportError:                                       # pragma: no cover - script use
    import neuro_io as nio

ADDROWS_MAGIC = b"NSAR"
TYPES = ("res", "spk", "fet")


def addrows_path(base, elec, stage):
    return nio.session_path(nio.layout_base(base, "clu", elec), "addrows", elec, tag=stage)


def delta_path(shared, stage):
    """<dir>/<base>.<type>add[.<method>].<g>.<stage> for the group file <dir>/<base>.<type>[.<method>].<g>."""
    d, name = os.path.split(shared)
    for typ in TYPES:
        head, dot, tail = name.rpartition(f".{typ}.")
        if dot:
            return os.path.join(d, f"{head}.{typ}add.{tail}.{str(stage).replace('.', '_')}")
    raise ValueError(f"{shared}: not a .res, .spk or .fet of a group")


def write_addrows(path, n_shared, positions):
    pos = np.asarray(positions, "<i8")
    if len(pos) and (np.any(np.diff(pos) <= 0) or pos[0] < 0 or pos[-1] >= n_shared + len(pos)):
        raise ValueError("write_addrows: positions must ascend, each below n_shared + n_added")
    with nio.atomic_write(path) as fh:
        fh.write(ADDROWS_MAGIC + np.uint32(1).tobytes() + np.array([n_shared, len(pos)], "<i8").tobytes() + pos.tobytes())
    return path


def read_addrows(path):
    """(rows of the group, positions of the added rows among the stage's)."""
    with open(path, "rb") as fh:
        b = fh.read()
    if b[:4] != ADDROWS_MAGIC or len(b) < 24 or int(np.frombuffer(b, "<u4", 1, 4)[0]) != 1:
        raise ValueError(f"{path}: not an added-rows index of version 1")
    n, k = (int(v) for v in np.frombuffer(b, "<i8", 2, 8))
    if len(b) != 24 + 8 * k:
        raise ValueError(f"{path}: holds {len(b)} bytes, its header says {k} added rows")
    return n, np.frombuffer(b, "<i8", k, 24).copy()


def places_among(res, times):
    """Positions of the added rows (`times` ascending) among the stage's: each after the group's last row at
    or before its time."""
    before = np.searchsorted(np.maximum.accumulate(np.asarray(res, np.int64)), np.asarray(times, np.int64), "right")
    return before + np.arange(len(before))


def interleave(shared, added, positions):
    out = np.empty(len(shared) + len(added), np.asarray(shared).dtype)
    is_new = np.zeros(len(out), bool)
    is_new[positions] = True
    out[is_new], out[~is_new] = added, shared
    return out


def _stage_files(base, elec, stage):
    """The index and the deltas at this stage."""
    ix = addrows_path(base, elec, stage)
    found = [ix] if os.path.exists(ix) else []
    for typ in TYPES:
        b = nio.layout_base(base, typ, elec)
        found += glob.glob(f"{glob.escape(b)}.{typ}add.{elec}.{stage}") + glob.glob(f"{glob.escape(b)}.{typ}add.*.{elec}.{stage}")
    return found


def clear_stage(base, elec, stage):
    """Remove the index and the deltas an earlier run left at this stage (they would describe other rows)."""
    gone = _stage_files(base, elec, stage)
    for p in gone:
        os.remove(p)
    return len(gone)


def index(base, elec, tag):
    """(rows of the group, positions) of an added-rows stage, or None when <tag> is a labeling of the group's rows."""
    if not tag:
        return None
    p = addrows_path(base, elec, tag)
    return read_addrows(p) if os.path.exists(p) else None


def group_rows(n_shared, positions):
    """(n_stage,) the group's row of each stage row, -1 for an added one."""
    out = np.full(n_shared + len(positions), -1, np.int64)
    old = np.ones(len(out), bool)
    old[positions] = False
    out[old] = np.arange(n_shared)
    return out


def times(res, res_path, base, elec, tag):
    """The stage's spike times: the group's `res` (read from res_path) with the stage's added rows among them."""
    ix = index(base, elec, tag)
    if ix is None:
        return res
    n, pos = ix
    if n != len(res):
        raise SystemExit(f"stage '{tag}' adds rows to {n:,} of the group's, {os.path.basename(res_path)} holds {len(res):,}")
    dp = delta_path(res_path, tag)
    if not os.path.exists(dp):
        raise SystemExit(f"stage '{tag}' has added rows but no {os.path.basename(dp)}")
    add = np.fromfile(dp, "<i8")
    if len(add) != len(pos):
        raise SystemExit(f"{os.path.basename(dp)} holds {len(add):,} times, the stage's index {len(pos):,} rows")
    return interleave(np.asarray(res, np.int64), add, pos)


class Rows:
    """The stage's waveforms: the group's (a memmap, (n, nsamp, nchan)) with the added rows among them."""

    def __init__(self, shared, added, positions):
        n = len(shared) + len(added)
        self.shape, self.dtype, self.ndim = (n,) + tuple(shared.shape[1:]), shared.dtype, shared.ndim
        self._shared, self._added = shared, added
        self._new = np.zeros(n, bool)
        self._new[positions] = True
        self._at = np.where(self._new, np.cumsum(self._new) - 1, np.cumsum(~self._new) - 1)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        n = self.shape[0]
        one = False
        if isinstance(key, slice):
            idx = np.arange(*key.indices(n))
        else:
            k = np.asarray(key)
            if k.dtype == bool:
                idx = np.flatnonzero(k)
            else:
                one = k.ndim == 0
                idx = np.atleast_1d(k).astype(np.int64)
                idx = np.where(idx < 0, idx + n, idx)
        if len(idx) and (idx.min() < 0 or idx.max() >= n):
            raise IndexError(f"row {int(idx.max())} of {n}")
        out = np.empty((len(idx),) + self.shape[1:], self.dtype)
        new = self._new[idx]
        if (~new).any():
            out[~new] = self._shared[self._at[idx[~new]]]
        if new.any():
            out[new] = self._added[self._at[idx[new]]]
        if rest:
            out = out[(slice(None),) + rest]
        return out[0] if one else out

    def __array__(self, dtype=None, copy=None):
        a = self[:]
        return a if dtype is None else a.astype(dtype)


def waves(spk, spk_path, tag):
    """The stage's waveforms for the group's memmap `spk` of spk_path; `spk` itself when <tag> adds no row."""
    d, name = os.path.split(spk_path)
    head, _, tail = name.rpartition(".spk.")
    elec = tail.split(".")[-1]
    ixp = os.path.join(d, f"{head}.addrows.{elec}.{str(tag).replace('.', '_')}") if tag else ""
    if not ixp or not os.path.exists(ixp):
        return spk
    n, pos = read_addrows(ixp)
    if n != len(spk):
        raise SystemExit(f"stage '{tag}' adds rows to {n:,} of the group's, {name} holds {len(spk):,}")
    dp = delta_path(spk_path, tag)
    if not os.path.exists(dp):
        raise SystemExit(f"stage '{tag}' has added rows but no {os.path.basename(dp)}: its waveforms in this space are not known")
    add = np.memmap(dp, spk.dtype, "r").reshape((-1,) + tuple(spk.shape[1:])) if len(pos) else np.zeros((0,) + tuple(spk.shape[1:]), spk.dtype)
    if len(add) != len(pos):
        raise SystemExit(f"{os.path.basename(dp)} holds {len(add):,} records, the stage's index {len(pos):,} rows")
    return Rows(spk, add, pos)


def carry(base, elec, tag, out):
    """The stage <out> made from <tag> holds the same rows: its index and deltas are those of <tag> (hard links,
    copies where the file system has none).  What an earlier run left at <out> goes first.  Returns the number of
    files passed on; 0 for a stage of the group's own rows."""
    clear_stage(base, elec, out)
    n = 0
    for p in _stage_files(base, elec, tag):
        q = p[:len(p) - len(str(tag))] + str(out).replace(".", "_")
        try:
            os.link(p, q)
        except OSError:
            shutil.copyfile(p, q)
        n += 1
    return n
