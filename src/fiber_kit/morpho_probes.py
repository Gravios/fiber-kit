# ════════════════════════════════════════════════════════════════════════════
#  morpho_probes.py — whole-probe site geometries for the forward model.
#
#  The rest of the morphology code works on ONE spike group's sites, read from
#  the session's .probe file.  Comparing what different probes can resolve needs
#  the whole probe, and a probe that has no session yet (Neuropixels) has no
#  .probe file in a session.  These are the geometries, in the forward model's
#  convention:
#
#      x  across the probe plane, um (shank 0's axis at 0)
#      y  DEPTH, um, increasing downwards from the probe's top recorded site
#         (the model's +y: morpho_geom.orient puts the somato-apical axis along
#         +y, apical = deeper, as on a dorsal CA1 penetration)
#      z  out of the plane: the cell's distance from it (morpho_eap.sites_3d)
#
#  NeuroSuite .probe files store y as height above the shank tip, top site first;
#  fiber_localize.load_geometry reads those (FIBER_PROBE_FLIP_Y for the reversed
#  files).  geometry() below accepts a .probe path too, so a session's real file
#  is always the reference; the built-in tables are for probes without one.
#
#  Sources:
#    Buzsaki64 / Buzsaki64L — NeuroNexus catalogue (August 2025, pp. 101, 104), as
#      in neurosuite-3 nphys-data probes/neuronexus/Buzsaki64.probe: 8 shanks
#      200 um apart, 8 staggered sites per shank 20 um apart vertically, 160 um^2.
#    Neuropixels 2.0 four-shank (NP2014 / NP2013) — Steinmetz et al. 2021, Science
#      372:eabf4588, Methods: 1,280 sites per shank in two columns 32 um apart
#      (centre to centre), 15 um vertical pitch, 12 x 12 um TiN sites, shanks 250 um
#      apart; 384 channels read out at a time, either 384 contiguous sites on one
#      shank or 96 contiguous sites at the same depth on each of the four shanks.
# ════════════════════════════════════════════════════════════════════════════
import numpy as np

# Buzsaki64 shank 0, [x_um, height_above_tip_um], top site first (nphys-data table).
_BUZ64_SHANK0 = [(-20.7, 162), (16.6, 142), (-16.6, 122), (12.7, 102),
                 (-12.7, 82), (8.6, 62), (-8.6, 42), (0.0, 22)]

NP2_ROWS_PER_SHANK = 640          # 1,280 sites in two columns
NP2_ROW_PITCH = 15.0
NP2_COL_PITCH = 32.0
NP2_SHANK_PITCH = 250.0


class Geometry:
    """Sites of a whole probe: xy (n, 2) in the model convention, shank (n,) ids,
    site area, and a name.  Channel j is row j."""

    __slots__ = ("name", "xy", "shank", "site_um2", "note")

    def __init__(self, name, xy, shank, site_um2=None, note=""):
        self.name = name
        self.xy = np.asarray(xy, float)
        self.shank = np.asarray(shank, int)
        self.site_um2 = site_um2
        self.note = note

    def __len__(self):
        return len(self.xy)

    @property
    def n_shanks(self):
        return int(len(np.unique(self.shank)))

    def shank_x(self):
        """Mean x of each shank, in shank order."""
        return np.array([self.xy[self.shank == s, 0].mean() for s in np.unique(self.shank)])

    def describe(self):
        d = self.xy[:, 1]
        return (f"{self.name}: {len(self)} sites on {self.n_shanks} shank(s), depth span "
                f"{d.min():.0f}-{d.max():.0f} um" + (f", {self.site_um2:g} um^2 sites" if self.site_um2 else "")
                + (f"; {self.note}" if self.note else ""))


def buzsaki64(shank_pitch=200.0):
    """NeuroNexus Buzsaki64 (and 64L: the same sites on a 10 mm shank)."""
    top = max(h for _, h in _BUZ64_SHANK0)
    xy, sh = [], []
    for s in range(8):
        for x, h in _BUZ64_SHANK0:
            xy.append((x + s * shank_pitch, top - h)); sh.append(s)
    return Geometry("buzsaki64", xy, sh, site_um2=160.0,
                    note="8 x 8 staggered sites, 20 um vertical, shanks 200 um apart")


def np2_four_shank(layout="96x4", row0=0, shank=1):
    """Neuropixels 2.0 four-shank in one of its two 384-channel read-outs.

    layout "96x4": 48 rows (96 sites) at the same depth on each of the 4 shanks;
                   720 um of depth, 1 mm of width.
    layout "384":  192 rows (384 sites) on one shank (`shank`, 0-3); 2.88 mm of depth.
    row0: the first (top) row of the block, counted from the top of the read-out;
          only an offset here -- depth is measured from the block's top row.
    """
    if layout == "96x4":
        rows, shanks = 48, range(4)
    elif layout == "384":
        rows, shanks = 192, [int(shank)]
    else:
        raise ValueError(f"unknown Neuropixels layout {layout!r}: 96x4 or 384")
    if not 0 <= row0 <= NP2_ROWS_PER_SHANK - rows:
        raise ValueError(f"row0 {row0} leaves no room for {rows} rows on a {NP2_ROWS_PER_SHANK}-row shank")
    xy, sh = [], []
    for s in shanks:
        for r in range(rows):
            for c in range(2):
                xy.append((s * NP2_SHANK_PITCH + c * NP2_COL_PITCH, r * NP2_ROW_PITCH)); sh.append(s)
    return Geometry(f"np2-4shank-{layout}", xy, sh, site_um2=144.0,
                    note=("96 sites at one depth on each of 4 shanks, 250 um apart" if layout == "96x4"
                          else f"384 contiguous sites on shank {shank}") + ", 2 columns 32 um, rows 15 um")


BUILTIN = {
    "buzsaki64": buzsaki64,
    "np2-4shank-96x4": lambda: np2_four_shank("96x4"),
    "np2-4shank-384": lambda: np2_four_shank("384"),
}


def shanks_from_x(xy, gap=100.0):
    """Shank ids for a geometry without them: sites whose x differ by more than `gap`
    are on different shanks (every shank pitch in use is >= 200 um, every within-
    shank spread <= 70 um)."""
    x = np.asarray(xy, float)[:, 0]
    order = np.argsort(x)
    ids = np.zeros(len(x), int)
    k = 0
    for a, b in zip(order[:-1], order[1:]):
        if x[b] - x[a] > gap:
            k += 1
        ids[b] = k
    return ids


def geometry(spec, channels=None):
    """A built-in name (see BUILTIN), or a NeuroSuite .probe path with the global
    channel ids to take from it (all sites if None).  A .probe file is read through
    fiber_localize.load_geometry, so FIBER_PROBE_FLIP_Y applies as everywhere else."""
    if spec in BUILTIN:
        return BUILTIN[spec]()
    try:
        from . import fiber_localize as floc
    except ImportError:
        import fiber_localize as floc
    import yaml
    paths = spec.split(",")
    if channels is None:
        n = 0
        for p in paths:
            with open(p) as fh:
                doc = yaml.safe_load(fh)
            n += len(((doc.get("probeFile", {}) or {}).get("sites", {}) or {}).get("geometry") or [])
        channels = list(range(n))
    xy = floc.load_geometry(paths, channels)
    return Geometry(spec, xy, shanks_from_x(xy), note="from .probe file")
