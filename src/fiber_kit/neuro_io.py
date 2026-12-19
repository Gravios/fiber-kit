# ════════════════════════════════════════════════════════════════════════════
#  neuro_io.py — standardized neurosuite-3 on-disk I/O for fiber-kit.
#
#  Single source of truth for the NeuroSuite binary formats fiber-kit reads and
#  writes, so the naming convention and variant resolution match the C++
#  toolchain exactly instead of being re-implemented (with hardcoded extension
#  lists) in every script.  All artifacts are binary (see below).
#
#  Mirrors:
#    - src/libneurosuite-core/src/neurosuite/core/neurofileio.{h,cpp}
#        readClu / writeClu / readRes / writeRes / readFetBinary /
#        readClusterRes / resolveInput / preferDerived / preferCanonical
#    - src/kiloklustakwik/src/KK_io.cpp
#        LoadData / LoadClu  (the pickInputPath -> resolveInput .fet/.fetD fallback)
#
#  ── Variant-aware naming (NeuroSuite convention) ──────────────────────────────
#  A per-group typed file (res/clu/fet/spk/pca …) may exist in several
#  representation "variants" — most notably the stderiv-derived features.  The
#  group number is ALWAYS the trailing token; the variant, when present, sits
#  between the type and the group:
#
#      <base>.<type>.<group>            canonical (no variant)        e.g. .spk.5
#      <base>.<type>.<variant>.<group>  dotted variant (preferred)   e.g. .spk.stderiv.5
#      <base>.<type><variant>.<group>   legacy glued form (READ-only) e.g. .spkD.5
#
#  The glued form (a single letter glued onto the type token, as the stderiv
#  pipeline historically wrote .fetD/.spkD/.pcaD) is recognised on READ only,
#  for backward compatibility; new writers emit the dotted form.  resolve_input()
#  walks `prefer_variants` in order and returns the first file that exists; ""
#  denotes the canonical (no-variant) form.  fiber-kit operates in stderiv space
#  so it defaults to prefer_derived()  ({"stderiv","D",""}); the .fet reader
#  defaults to prefer_canonical() to match KlustaKwik's pickInputPath.
#
#  ── All artifacts are binary ──────────────────────────────────────────────────
#  fiber-kit reads and writes .res (int64), .clu (int32 nClusters header + int32
#  ids) and .fet (int32 header + int64 body) as raw binary only.  The legacy text
#  format and the first-byte binary/text heuristic have been removed: that
#  heuristic misclassified a binary file whose header low byte lands in 0x30-0x39
#  as text (e.g. a 1332-cluster .clu -> first header byte 0x34 = '4'), which broke
#  reads outright -- it was never the "non-issue in practice" it was assumed to be.
# ════════════════════════════════════════════════════════════════════════════
import contextlib
import glob
import os
import re
import sys
from collections import namedtuple

import numpy as np
from pathlib import Path

__all__ = [
    "ResolvedInput", "resolve_input", "resolve_any", "prefer_derived", "prefer_canonical",
    "VariantSpec", "parse_variant_token", "variant_family", "is_stderiv_variant", "supersampled_token",
    "read_res_file", "write_res_file", "read_res", "write_res",
    "read_clu_file", "write_clu_file", "read_clu", "write_clu", "clu_kind", "clu_header",
    "read_cluster_res",
    "read_fet_file", "read_fet", "write_fet_file", "write_fet",
    "open_spk_file", "open_spk", "open_spkD", "write_spk_file", "write_spk",
    "write_wtf", "read_wtf", "write_wti", "read_wti", "WTI_COLS", "read_mti", "read_mtf",
    "write_eap", "read_eap", "write_tcl", "read_tcl", "EAP_ABSENT",
    "open_signal",
    "fibers_path",
    "add_clu_args",
    "resolve_clu",
    # the databank layout: which directory a session's files are in
    "Databank", "read_databank", "read_databank_text", "databank_line", "make_layout",
    "Session", "session_of_base", "locate_session", "group_files", "probes_from_yaml",
    "flat_group_files_exist", "strip_working_suffix", "group_of_file",
]

# ── dtypes (little-endian, NeuroSuite on-disk) ──────────────────────────────
RES_DTYPE = np.dtype("<i8")   # .res    int64 timestamps, no header
CLU_DTYPE = np.dtype("<i4")   # .clu    int32 header + int32 ids
FET_DTYPE = np.dtype("<i8")   # .fet    int32 header + int64 values, row-major
SPK_DTYPE = np.dtype("<i2")   # .spk    int16 sample-major, no header
FET_HDR_DTYPE = np.dtype("<i4")

# ── versions of the version-tagged formats ──────────────────────────────────
# (read, write): the highest version read (every version from 1 up is read)
# and the version written.  contract.yaml at the repository root states the
# same, test_contract.py holds the two together, and `ndm_fiber-kit
# --ndm-version` prints them so ndmanager can warn on a mismatch.  The PCAE
# basis is fiber_pca's (PCAE_VERSION).
WTI_VERSION = (2, 2)   # "wti <v>"; v2 adds the parent column, written when a row has one
WTL_VERSION = (2, 1)   # "wtl <v>"; v2 node summaries are read, v1 spike lists written
TCL_VERSION = (1, 1)   # "tcl <v>"
EAP_VERSION = (1, 1)   # 4th byte of the b"EAP" magic
SPKC_VERSION = (1, 1)  # 4th byte of the b"SPC" magic
RSF_VERSION = (1, 1)   # 4th byte of the b"RSF" magic
NST_VERSION = (1, 1)   # NSTE header int32 #1 (neurosuite-3 core/noise_stats.hpp kNsteVersion)
NSTE_MAGIC = 0x4E535445


# ── variant-aware input resolution (mirrors neurofileio::resolveInput) ───────
ResolvedInput = namedtuple("ResolvedInput", ["path", "variant", "dotted", "found"])


# lag/dims default to 0 so existing positional unpacking is unaffected.  stem is the family as
# written (stderivex, cmstd; the whole token when opaque) and implied_kind / implied_lag say the kind /
# lag came from an alias, not the name, so the composers rebuild the name as written.
VariantSpec = namedtuple("VariantSpec", "family kind order lag dims supersample stem implied_kind implied_lag",
                         defaults=(0, 0, 1, None, False, False))

# stem -> (kind, order, lag, dims): the tokens that stand for a fixed kind (and lag).
#   stderiv    stderiv_C6      the expression pattern; a written kind wins (stderiv_C5)
#   stderivex  stderiv_C6_D34  its lag feature space; no kind or lag may be written
#   cmstd      stderiv_S3      all-pairs order 3, the detection preset; no kind written
_ALIASES = {"stderiv": ("C", 6, 0, 0), "stderivex": ("C", 6, 3, 4), "cmstd": ("S", 3, 0, 0)}


def _written_kind(s):
    return f"_{s.kind}{s.order}" if s.kind and not s.implied_kind else ""


def _written_lag(s):
    return f"_D{s.lag}{s.dims}" if int(s.lag or 0) >= 1 and not s.implied_lag else ""


def parse_variant_token(variant):
    """Decompose a variant token <family>[_<kind><order>][_U<factor>][_D<lag><dims>], e.g. 'stderiv_C4'.

    Returns VariantSpec(family, kind, order, lag, dims, supersample).  Suffixes peel from the
    RIGHT, so a token may carry more than one: stderiv_C5_D34 is the custom
    sdiffPairs pattern AND the lag feature space this module emits under
    --feat-lag (PC1 at -lag/0/+lag plus PC2, `dims` columns per channel).
    _U<factor> (one digit, 2-9) marks a SUPER-SAMPLED waveform space (Klusters' super-sample
    mode: factor ticks per acquisition sample, the .spk factor x nSamples long, the peak at
    0-based tick (peakSampleIndex - 1) x factor); it belongs to the waveform token.

    kind is 'S' (plain spatial derivative)
    or 'C' (the session's custom sdiffPairs pattern), order is the spatial-derivative
    order actually applied; both are None on bare standard / sdiff.  Aliases: stderiv is
    stderiv_C6, stderivex stderiv_C6_D34 and cmstd stderiv_S3 (family 'stderiv', `stem`
    the written one).

    Mirrors the neurosuite-3 token grammar as implemented in custody.hpp
    (MethodSpec/parseMethodToken), ndm_custody (ndm_parse_method_token) and
    ndm_resolve_io (parse_method_token).  A token that does not match the suffix
    grammar is opaque -- the whole string is the family -- so an unknown token never
    masquerades as a known one.  Kept honest by test/custody_vectors.tsv, an
    identical copy of the canonical table those three are checked against.
    """
    opaque = VariantSpec(variant, None, None, 0, 0, 1, variant)
    rest, kind, order, lag, dims, up = variant, None, None, 0, 0, 1
    while True:
        cut = rest.rfind("_")
        if cut == -1:
            break
        suffix = rest[cut + 1:]
        if len(suffix) < 2 or not all("0" <= c <= "9" for c in suffix[1:]):   # ASCII, as the C++
            break
        if suffix[0] == "D":
            if lag or len(suffix) != 3 or suffix[1] == "0":   # repeated, not _D<lag><dims>, lag 0
                return opaque
            lag, dims = int(suffix[1]), int(suffix[2])
        elif suffix[0] == "U":
            if up != 1 or len(suffix) != 2 or int(suffix[1]) < 2:   # repeated, not one digit, 0 or 1
                return opaque
            up = int(suffix[1])
        elif suffix[0] in ("S", "C"):
            if kind or len(suffix) - 1 > 9:   # repeated, or an order longer than 9 digits
                return opaque
            kind, order = suffix[0], int(suffix[1:])
        else:
            return opaque
        rest = rest[:cut]
    if rest in _ALIASES:
        a_kind, a_order, a_lag, a_dims = _ALIASES[rest]
        if rest != "stderiv" and (kind or (a_lag and lag)):   # stderivex_C5, stderivex_D21, cmstd_S2
            return opaque
        ik, il = kind is None, bool(a_lag)
        if ik:
            kind, order = a_kind, a_order
        if il:
            lag, dims = a_lag, a_dims
        return VariantSpec("stderiv", kind, order, lag, dims, up, rest, ik, il)
    if kind is None and not lag and up == 1:
        return opaque
    return VariantSpec(rest, kind, order, lag, dims, up, rest)


def variant_family(variant):
    """Family of a variant token -- the part before an _S<order>/_C<order> suffix.

    'stderiv_C4' -> 'stderiv';  'stderiv' -> 'stderiv';  'standard' -> 'standard'.
    """
    return parse_variant_token(variant).family


def is_stderiv_variant(variant):
    """True for the stderiv family, including suffixed tokens (stderiv_S3, stderiv_C4).

    Deliberately not a 'stderiv' prefix test: 'stderivfoo' is a different family.
    """
    return variant_family(variant) == "stderiv"


def prefer_derived():
    """Preference order for stderiv-space inputs: derived first, then a raw fallback.
    Mirrors neurofileio::preferDerived().  Under the dotted naming convention raw is the
    'standard' variant (<base>.spk.standard.N), so the raw fallback is 'standard' (with the
    legacy canonical <base>.spk.N last)."""
    return ["stderiv", "D", "standard", ""]


def prefer_standard():
    """Preference order for RAW (standard) inputs: <base>.spk.standard.N first, then the
    legacy canonical <base>.spk.N.  Deliberately does NOT fall back to stderiv -- callers
    that need raw amplitudes (localization, position, raw-PCA) must fail rather than
    silently localize on the stderiv transform (which breaks the amplitude-distance law)."""
    return ["standard", ""]


def prefer_canonical():
    """Preference order for canonical inputs first.  Mirrors
    neurofileio::preferCanonical()  ->  {"", "stderiv", "D"}."""
    return ["", "stderiv", "D"]


# ── the databank layout, at the path functions ───────────────────────────────
# Every path function below that names a group's file asks layout_base() for its base, so a
# tool that passes the SESSION base (<session dir>/<session>) reads and writes a units
# session's group files in units/probe_<PPPP>/spk_group_<GGGG>/ (the databank layout, at the
# end of this module).  A group's base, or any base in a flat session, is returned as it is.

_LAYOUT_SESSIONS = {}


def layout_base(base, type_, group, variant=""):
    """The base under which the session's databank layout keeps group ``group``'s file of
    ``type_``: the group's directory in a units session, ``base`` itself otherwise -- a flat
    session, a base without a session YAML beside it (a group's base, a sub-session), a type
    that is the session's own (.yaml, .evt, the EMG files) or a ``group`` that is not a
    number.  ValueError for a session in a layout or version this program does not know:
    guessing its paths would scatter its files."""
    if base is None:
        return base
    try:
        g = int(group)
    except (TypeError, ValueError):
        return base
    if g < 0 or is_session_type_for_layout(str(type_)) or is_session_method_for_layout(str(variant)):
        return base
    b = os.fspath(base)
    y = b + ".yaml"
    try:
        stamp = os.stat(y).st_mtime_ns
    except OSError:
        return base                      # no session YAML here: flat, or a group's own base
    key = (os.path.abspath(b), stamp)
    s = _LAYOUT_SESSIONS.get(key)
    if s is None:
        s = session_of_base(b)
        if len(_LAYOUT_SESSIONS) > 256:
            _LAYOUT_SESSIONS.clear()
        _LAYOUT_SESSIONS[key] = s
    if not s.ok:
        raise ValueError(f"{b}: {s.problem}")
    if s.layout.name == "flat":
        return base
    return s.group_base(g)


_UNITS_GROUP_DIR = re.compile(r"(^|/)units/probe_\d{4,}/spk_group_\d{4,}$")


def _ensure_units_dir(path):
    """Make the units group directory a writer's ``path`` is in, when it is one that does not
    exist yet (a group's first file).  Any other missing directory is left to fail."""
    d = os.path.dirname(os.path.abspath(os.fspath(path))).replace(os.sep, "/")
    if not os.path.isdir(d) and _UNITS_GROUP_DIR.search(d):
        os.makedirs(d, exist_ok=True)


def resolve_input(base, type_, group, prefer_variants):
    """Return the first existing variant of <base>.<type>[.<variant>].<group>.

    Walks `prefer_variants` in order; "" denotes the canonical (no-variant)
    form.  For each non-empty variant the dotted form (<base>.<type>.<variant>.
    <group>) is probed first, then the legacy glued form (<base>.<type><variant>.
    <group>).  If nothing exists, `found` is False and `path` is the canonical
    path so the caller can emit a sensible "missing input" error.

    Faithful port of neurofileio::resolveInput / KK_io's pickInputPath.
    """
    base = layout_base(base, type_, group)
    g = str(group)
    canonical = f"{base}.{type_}.{g}"
    for v in prefer_variants:
        if v == "":
            if os.path.exists(canonical):
                return ResolvedInput(canonical, "", False, True)
            continue
        dotted = f"{base}.{type_}.{v}.{g}"
        if os.path.exists(dotted):
            return ResolvedInput(dotted, v, True, True)
        glued = f"{base}.{type_}{v}.{g}"
        if os.path.exists(glued):
            return ResolvedInput(glued, v, False, True)
        # A session produced with a SUFFIXED token (stderiv_C4) has no plain
        # <type>.stderiv.<group>.  Match the family here rather than falling
        # through to the next preference: for prefer_derived() the next entry is
        # "standard", so falling through would silently hand back RAW waveforms
        # for a stderiv request.
        if "_" not in v:
            prefix, tail = f"{base}.{type_}.{v}_", f".{g}"
            hits = [m for m in sorted(glob.glob(f"{prefix}*{tail}"))
                    if variant_family(m[len(f"{base}.{type_}."):-len(tail)]) == v]
            if len(hits) == 1:
                token = hits[0][len(f"{base}.{type_}."):-len(tail)]
                return ResolvedInput(hits[0], token, True, True)
            if len(hits) > 1:
                tokens = [h[len(f"{base}.{type_}."):-len(tail)] for h in hits]
                raise ValueError(
                    f"{base}.{type_}.*.{g}: several '{v}' variants exist "
                    f"({', '.join(tokens)}); pass the exact token in prefer_variants "
                    f"rather than the family name so the choice is explicit")
    return ResolvedInput(canonical, "", False, False)


# ── atomic writes ────────────────────────────────────────────────────────────
@contextlib.contextmanager
def atomic_write(path, mode="wb"):
    """Open a temporary file beside `path` and, if the block finishes, move it onto
    `path` with os.replace (atomic on POSIX and Windows).  If the block raises, the
    temporary file is removed and `path` is left as it was.  So a crash, a full disk
    or Ctrl-C never leaves a truncated .res/.clu/.spk/.fet for Klusters or the next
    stage to read.  On POSIX a reader holding a memmap of the old file keeps the old data; on
    Windows the replace of a file another handle has open fails, and the old file stays.  The new
    file gets default permissions, and a symlinked target is replaced by a regular file."""
    path = os.fspath(path)
    _ensure_units_dir(path)
    d = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(d, f".{os.path.basename(path)}.tmp{os.getpid()}")
    f = open(tmp, mode)  # noqa: SIM115 -- closed on both paths below
    try:
        yield f
        f.flush()
        os.fsync(f.fileno())
        f.close()
        os.replace(tmp, path)
    except BaseException:
        f.close()
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


# ── .res.N ───────────────────────────────────────────────────────────────────
def read_res_file(path):
    """Read a binary .res file (int64 spike timestamps; mirrors
    neurofileio::writeRes).  Returns an int64 ndarray."""
    return np.fromfile(path, dtype=RES_DTYPE).astype(np.int64)


def write_res_file(path, times):
    """Write spike timestamps as canonical binary .res (little-endian int64,
    no header).  Mirrors neurofileio::writeRes' binary counterpart."""
    with atomic_write(path) as f:
        np.asarray(times, dtype=RES_DTYPE).tofile(f)
    return path


def read_res(base, elec, prefer=None):
    """Resolve and read <base>.res.<elec>.

    .res is the one artifact that is genuinely SHARED: spike timestamps do not
    depend on which method extracted the waveforms, and detection may have run
    under one token while extraction ran under another.  So by default this
    resolves with resolve_any -- take whichever physical copy exists, whatever
    token it wears -- rather than walking a fixed preference list that cannot
    name a suffixed token and would report a present file as missing.

    Passing `prefer` explicitly keeps the old fixed-list behaviour, for a caller
    that really does want one token's copy or nothing.

    NOTE this is deliberately NOT done for open_spk.  Despite .spk being listed
    alongside .res as Shared, fiber-kit's .spk tokens hold DIFFERENT CONTENT --
    .spk.standard is the raw window and .spk.stderiv_C5 is a spatial-derivative
    transform of it.  Callers needing raw amplitudes (localization, position,
    raw-PCA) pass prefer_standard(), which the docstring there says must FAIL
    rather than silently fall back, because the transform breaks the
    amplitude-distance law.  resolve_any on .spk would hand those callers a
    transformed waveform and call it success.
    """
    r = resolve_any(base, "res", elec) if prefer is None else resolve_input(base, "res", elec, prefer)
    if not r.found:
        raise FileNotFoundError(f"no .res for {base} elec {elec}")
    return read_res_file(r.path)


def read_res_at(base, elec, variant="", tag=""):
    """Read a method-pinned staged .res directly (no resolve_any / probing):
    <base>.res[.<variant>].<elec>[.<tag>], e.g. variant='stderiv', tag='decollided'
    -> <base>.res.stderiv.<elec>.decollided.  Mirrors read_clu_at.

    read_res() treats .res as the SHARED detection artifact and takes whichever
    copy exists.  A STAGED res that DEVIATES from it -- a de-collision adds spikes,
    so its spike set differs -- must be named by its exact (variant, tag) and never
    reached through resolve_any, or the shared-resolve default would conflate the
    staged res with the original.  The detection method rides `variant` (held
    unchanged), the pipeline/curation stage rides `tag`."""
    path = session_path(base, "res", elec, variant=variant, tag=tag)
    if not os.path.exists(path):
        raise FileNotFoundError(
            _pinned_miss_message("res", path, base, "res", elec, variant, tag))
    return read_res_file(path)


# ── signal bases: a cleaned recording's name, <session>-<lineage> ──
# neurosuite-3's ndm_extractemg / ndm_stripdat write a cleaned recording under a base of its own
# (rat01-e, rat01-es1, rat01-es1s2); its parameters stay in the root's file (rat01.yaml).  The
# grammar is neurosuite-3's ndm_lineage.md; ndm_lineage (Python) and lineage.hpp (Klusters,
# NeuroScope) are its other mirrors, all run against test/lineage_vectors.tsv (contract.yaml).
_LINEAGE_RE = re.compile(r"^(?:e|s[1-9][0-9]*|c|a|w)+$")
_LINEAGE_CODE_RE = re.compile(r"e|s[1-9][0-9]*|c|a|w")


def _is_session_root(path):
    """A session root: a real (not linked) <path>.yaml, .yml or .xml."""
    return any(os.path.exists(path + e) and not os.path.islink(path + e) for e in (".yaml", ".yml", ".xml"))


def parse_signal_base(base):
    """(root, [codes]) of a base (<dir>/<name>, no extension).  It is <root>-<codes> only when the part
    after the last '-' is a run of codes (e, s<r> with r >= 1, c, a, w) and <root> has a real parameter
    file beside it; anything else is a root itself (a session name may contain '-')."""
    d, name = os.path.split(base)
    if "-" in name:
        head, tail = name.rsplit("-", 1)
        if head and _LINEAGE_RE.match(tail) and _is_session_root(os.path.join(d, head)):
            return os.path.join(d, head), _LINEAGE_CODE_RE.findall(tail)
    return base, []


def with_lineage(base, lineage):
    """The signal base <base>-<lineage> for a root session `base` and a sequence of cleaning codes
    (neurosuite-3's lineage: e = EMG removed, s<r> = the units of round r subtracted, c, a, w), e.g.
    ("rat01", "es1") -> "rat01-es1".  An empty lineage returns `base` as it is.

    A base that already carries a lineage is accepted when it is this one (the codes are then not
    added twice) and refused when it is another: two answers to which recording is meant.  Codes
    that are not a lineage are refused.  ValueError in both cases.
    """
    lin = str(lineage or "").strip().lstrip("-")
    if not lin:
        return base
    if not _LINEAGE_RE.match(lin):
        raise ValueError(f"'{lineage}' is not a sequence of cleaning codes (e, s<round>, c, a, w; e.g. e, es1)")
    b = base.rstrip("/")
    for ext in (".yaml", ".yml"):
        if b.endswith(ext):
            b = b[:-len(ext)]
    root, codes = parse_signal_base(b)
    if codes:
        if "".join(codes) == lin:
            return b
        raise ValueError(f"{os.path.basename(b)} is already the signal base -{''.join(codes)}; "
                         f"the lineage asked for is -{lin}")
    return f"{root}-{lin}"


def session_path(base, type_, group, variant="", tag=""):
    """Canonical neurosuite-3 path:  <base>.<type>[.<variant>].<group>[.<tag>].

    `variant` (the feature space / method: standard|stderiv|sdiff|...) precedes the
    group; `tag` (the post-group fiber/pipeline STAGE: refine|realigned|...) follows
    it.  Empty slots are omitted.  The tag axis is method-pinned (built directly,
    never probed by resolve_input), so e.g. the refined stderiv sort of group 5 is
        <base>.clu.stderiv.5.refine
    -- variant `stderiv` before the group, fiber stage `refine` after it.
    In a units session the base is the group's directory's (layout_base)."""
    base = layout_base(base, type_, group, variant)
    p = f"{base}.{type_}"
    if variant:
        p += f".{variant}"
    p += f".{group}"
    if tag:
        p += f".{str(tag).replace('.', '_')}"   # Klusters parses '.' as a field separator, so a
    return p                                     # multi-part STAGE must join with '_' (refine_linked)


def write_res(base, elec, times, variant="", tag=None):
    """Write <base>.res[.<variant>].<elec>[.<tag>] as binary int64.  `tag` is the
    post-group fiber-stage / curation axis (e.g. 'refine' -> <base>.res.<variant>.<elec>.refine,
    'realigned' -> ...res.<elec>.realigned), a separate axis from `variant` and never
    touched by resolve_input."""
    return write_res_file(session_path(base, "res", elec, variant=variant, tag=tag or ""), times)


# ── .clu.N ───────────────────────────────────────────────────────────────────
def read_clu_file(path, n_spikes=None):
    """Read a binary .clu -> (header, ids:int64 ndarray): int32 header + int32 ids
    (mirrors neurofileio::writeClu / KK::LoadClu binary path).  The header is
    informational -- the number of distinct ids for what Klusters and fiber-kit write,
    the highest id for KlustaKwik's output, the entry count for a .clp -- so never
    use it as a spike count or as the highest id; take those from `ids`.
    `n_spikes` is the spike count the caller's .res holds: a .clu with a different
    count belongs to another spike set (a stale or foreign sort), and reading it
    row-aligned would label the wrong spikes, so it raises ValueError rather than
    truncating or returning a short array."""
    raw = np.fromfile(path, dtype=CLU_DTYPE)
    n_clu = int(raw[0]) if raw.size else 0
    ids = raw[1:].astype(np.int64)
    if n_spikes is not None and ids.size != n_spikes:
        raise ValueError(f"{path}: {ids.size:,} labels for {int(n_spikes):,} spikes -- "
                         "this .clu does not belong to the .res being used")
    return n_clu, ids


_CLU_KINDS = ("clu", "clc", "clp")


def clu_kind(path):
    """'clu', 'clc' or 'clp': the first of those tokens after the base in
    <base>.<kind>[.<variant>].<elec>[.<tag>] (a suffix after the tag, .tmp say, does not change it).
    'clu' when the name carries none of them (an explicit --in-clu path, say)."""
    for t in os.path.basename(os.fspath(path)).split(".")[1:]:
        if t in _CLU_KINDS:
            return t
    return "clu"


def clu_header(path, ids, kind=None):
    """The int32 header of a cluster-id file, from its ids (the format pages in neurosuite-3,
    doc/ndmanager-plugins/formats/clu.md, clc.md, clp.md):
      .clu / .clc  the number of DISTINCT ids -- what Klusters' Save writes, and what keeps the header in
                   the 0-65536 Klusters accepts once a chunk run's reserved clusters (16777116 + chunk)
                   are in the file.  Until 0.57.3 fiber-kit wrote the highest id + 1, and Klusters
                   refused those files ("Invalid or missing .clu header");
      .clp         its number of entries = the highest atom id (readers take nAtoms from the size).
    `kind` ('clu', 'clc', 'clp') overrides the kind read from the name (clu_kind)."""
    ids = np.asarray(ids)
    if (kind or clu_kind(path)) == "clp":
        return int(ids.size)
    return int(np.unique(ids).size)


def write_clu_file(path, ids, n_clusters=None):
    """Write canonical binary .clu / .clc / .clp (int32 header + int32 ids).  The header is always
    clu_header(path, ids): the number of distinct ids, or the entry count for a .clp.  `n_clusters` is
    ignored -- it is accepted so callers written before 0.57.3 keep working.  Mirrors
    neurofileio::writeCluBinary."""
    ids = np.asarray(ids, dtype=CLU_DTYPE)
    with atomic_write(path, "wb") as f:
        np.array([clu_header(path, ids)], CLU_DTYPE).tofile(f)
        ids.tofile(f)
    return path


def read_clu(base, elec, n_spikes=None, prefer=None):
    """Resolve and read <base>.clu.<elec> -> (nClusters, ids)."""
    r = resolve_input(base, "clu", elec, prefer or prefer_canonical())
    if not r.found:
        raise FileNotFoundError(f"no .clu for {base} elec {elec}")
    return read_clu_file(r.path, n_spikes=n_spikes)



# ── custody contract: classes + resolve() (neurosuite-3 doc/ndmanager-plugins/formats/naming.md) ──
# Mirror of custody.hpp::resolve / ndm_resolve_io.resolve; test/custody_vectors.tsv ("classify" and
# "resolve" rows) is run against it by test_custody_token_conformance.
_SHARED_TYPES = {"res", "spk"}
_METHOD_SPECIFIC_TYPES = {"clu", "clc", "fet", "pca", "col", "model", "klg", "nst"}
_SESSION_WIDE_TYPES = {"fil", "dat", "xml", "yaml", "nrs", "par", "eeg", "lfp"}


def classify_type(type_):
    """'Shared' (res, spk: one physical copy across methods), 'MethodSpecific' (clu, clc, fet, pca,
    col, model, klg, nst: strict, no fallback) or 'SessionWide' (fil, dat, ...: no method, no group)."""
    if type_ in _SHARED_TYPES:
        return "Shared"
    if type_ in _SESSION_WIDE_TYPES:
        return "SessionWide"
    return "MethodSpecific"


def waveform_token(method):
    """Waveform token of a feature-space token: stderiv_C5_D34 -> stderiv_C5, stderiv_D34 -> stderiv,
    stderivex -> stderiv.
    A _D<lag><dims> token names a FEATURE space over the waveforms of the token without it -- there is
    no separate _D waveform set.  Unchanged when the token carries no well-formed single-digit lag, so
    an opaque token is never rewritten.  Mirrors custody::waveformToken / ndm_waveform_token."""
    s = parse_variant_token(method)
    if int(s.lag or 0) < 1:
        return method
    # stderivex: its waveforms are the plain stderiv ones.
    return ((s.family if s.implied_lag else s.stem) + _written_kind(s)
            + (f"_U{s.supersample}" if s.supersample > 1 else ""))


def supersample_of(variant):
    """The super-sampling factor a token carries (1 when none): standard_U4 -> 4,
    stderiv_C5_U4_D34 -> 4.  Mirrors custody::supersampleOf / ndm_supersample_of."""
    return int(parse_variant_token(variant).supersample)


def base_rate_token(variant):
    """The base-rate token of a super-sampled one: the _U<factor> dropped, kind and lag kept
    (stderiv_C5_U4_D34 -> stderiv_C5_D34); unchanged without _U.  A .res under a _U token holds
    timestamps in TICKS (sample x factor + phase: Klusters' super-sampled .res) and a _U .spk another
    geometry, so the SHARED base-rate copy is the one under this token.  Mirrors
    custody::baseRateToken / base_rate_token (ndm_resolve_io) / ndm_base_rate_token."""
    s = parse_variant_token(variant)
    if int(s.supersample) <= 1:
        return variant
    return s.stem + _written_kind(s) + _written_lag(s)


def supersampled_token(variant, factor):
    """The token of the super-sampled space over `variant` by `factor`: _U<factor> after the kind,
    before any lag written (stderiv_C5_D34, 4 -> stderiv_C5_U4_D34; stderivex -> stderivex_U4;
    "" -> standard_U4).  Unchanged when the factor is not 2-9 or the token already carries _U.
    Mirrors custody::supersampledToken / supersampled_token (ndm_resolve_io) / ndm_supersampled_token."""
    variant = variant or "standard"
    s = parse_variant_token(variant)
    if not (2 <= factor <= 9) or int(s.supersample) != 1:
        return variant
    return s.stem + _written_kind(s) + f"_U{factor}" + _written_lag(s)


def waveform_geometry(nsamp, peak, variant):
    """(nsamp, peak) of the .spk of `variant`: the session's, scaled by the token's
    super-sampling factor -- factor x nSamples samples, the peak (1-based) at
    (peak - 1) x factor + 1, as Klusters holds them (Data::applyWaveformSpaceGeometry)."""
    f = supersample_of(variant)
    if f <= 1:
        return int(nsamp), int(peak)
    return int(nsamp) * f, (int(peak) - 1) * f + 1


def resolve(base, type_, group, method):
    """The custody contract's resolve():
      SessionWide     <base>.<type>
      MethodSpecific  <base>.<type>.<method>.<group>, strict (no fallback)
      Shared          first existing of <method>, its waveform token (only for a _D token), standard
                      (only if method != standard), the untagged legacy name; when none exists, the
                      WAVEFORM token's path -- so a writer never makes a _D-named copy of the waveforms.
    A Shared request can fall back to RAW (standard) waveforms; a caller needing a domain must check the
    resolved method (ResolvedInput.variant).  Returns ResolvedInput(path, variant, dotted, found)."""
    k = classify_type(type_)
    if k == "SessionWide":
        path = f"{base}.{type_}"
        return ResolvedInput(path, "", False, os.path.exists(path))
    base = layout_base(base, type_, group, method)
    g = str(group)
    if k == "MethodSpecific":
        path = f"{base}.{type_}.{method}.{g}"
        return ResolvedInput(path, method, True, os.path.exists(path))
    if type_ == "res":                      # a .res is always the BASE-RATE one (a _U res holds ticks)
        method = base_rate_token(method)
    wave = waveform_token(method)
    cands = [method]
    if wave != method and wave != "standard":
        cands.append(wave)
    if method != "standard":
        cands.append("standard")
    for m in cands:
        path = f"{base}.{type_}.{m}.{g}"
        if os.path.exists(path):
            return ResolvedInput(path, m, True, True)
    legacy = f"{base}.{type_}.{g}"
    if os.path.exists(legacy):
        return ResolvedInput(legacy, "", False, True)
    return ResolvedInput(f"{base}.{type_}.{wave}.{g}", wave, True, False)


def resolve_any(base, type_, group, preferred=""):
    """Find the ONE physical copy of a Shared artifact (.res, .spk), whatever
    method token it happens to carry.

    Mirror of custody.hpp::resolveAny and ndm_custody's ndm_resolve_any; the three
    must stay in step, which test/custody_vectors.tsv now enforces.

    resolve_input() is the wrong tool for a Shared artifact: it walks a FIXED
    preference list, so a copy written under a token that list does not name --
    any suffixed token, which no fixed list can enumerate -- is missed, and the
    caller concludes the file is absent when it is sitting right there.

    Order, matching the C++ exactly:
      1. `preferred`, when given
      2. standard, stderiv, sdiff (skipping whichever was preferred)
      3. ANY other method-tagged copy in the directory.  Scanning is what makes a
         suffixed token work without hard-coding it.
      4. the untagged legacy name <base>.<type>.<group>
      5. otherwise not found, with path set to where the preferred copy WOULD be,
         so the caller can name it in an error.

    @return ResolvedInput(path, variant, dotted, found)
    """
    # The ONE base-rate copy: a _U preferred is tried as its base-rate token and a _U-tagged copy is
    # never scanned to (ticks / another geometry; base_rate_token).
    preferred = base_rate_token(preferred) if preferred else preferred
    base = layout_base(base, type_, group, preferred)
    order = [preferred] if preferred else []
    order += [m for m in ("standard", "stderiv", "sdiff") if m != preferred]
    for m in order:
        cand = f"{base}.{type_}.{m}.{group}"
        if os.path.exists(cand):
            return ResolvedInput(cand, m, True, True)

    head = f"{os.path.basename(base)}.{type_}."
    tail = f".{group}"
    d = os.path.dirname(os.path.abspath(base)) or "."
    try:
        names = sorted(os.listdir(d))
    except OSError:
        names = []
    for name in names:
        if not (name.startswith(head) and name.endswith(tail)):
            continue
        tok = name[len(head):len(name) - len(tail)]
        if not tok or "." in tok:            # a longer stage tag, not a bare token
            continue
        if supersample_of(tok) > 1:          # another geometry (a super-sampled copy)
            continue
        return ResolvedInput(os.path.join(d, name), tok, True, True)

    untagged = f"{base}.{type_}.{group}"
    if os.path.exists(untagged):
        return ResolvedInput(untagged, "", False, True)

    m = preferred or "standard"
    return ResolvedInput(f"{base}.{type_}.{m}.{group}", preferred, True, False)

def supersampled_res(base, group, factor, preferred=""):
    """The super-sampled .res of a group at `factor`: ONE file for every _U<factor> space (spike times are
    one thing for all of them), named after the shared base-rate .res -- its token (standard for an
    untagged one) with _U<factor>: <base>.res.<resToken>_U<factor>.<group>, int64 ticks (sample x factor
    + phase).  Mirrors custody::supersampledRes / supersampled_res (ndm_resolve_io) / ndm_supersampled_res.
    Returns ResolvedInput(path, variant, dotted, found)."""
    base = layout_base(base, "res", group)
    shared = resolve_any(base, "res", group, preferred)
    tok = shared.variant if shared.found else base_rate_token(preferred)
    method = supersampled_token(tok, factor)
    path = f"{base}.res.{method}.{group}"
    return ResolvedInput(path, method, True, os.path.exists(path))


def read_res_ticks(base, elec, factor, preferred=""):
    """The super-sampled spike times (ticks) of a group, or None when there is no tick res."""
    r = supersampled_res(base, elec, factor, preferred)
    return np.fromfile(r.path, RES_DTYPE) if r.found else None


def sibling_variants(base, type_, group, tag="", family=None):
    """Method tokens that actually exist on disk for <base>.<type>.*.<group>[.<tag>].

    The tag axis is deliberately method-pinned -- session_path/read_clu_at build the
    path and never probe -- so a stale --clu-method just misses.  This does not add
    a fallback (silently substituting a different method is exactly what
    PROJECT-INSTRUCTIONS warns against); it only lets the FAILURE say what is there.

    Every module still defaults its method flag to the bare 'stderiv', which
    predates the <family>_<kind><order> token grammar: a session extracted under a
    custom sdiffPairs pattern has .clu.stderiv_C5.5, no .clu.stderiv.5, so the
    default misses on every one of them.  Naming the real token in the error turns
    a bare 'file not found' into an instruction.

    @param family  if set, only tokens of that family are returned.
    """
    base = layout_base(base, type_, group)
    g = str(group)
    suffix = f".{str(tag).replace('.', '_')}" if tag else ""
    pat = f"{base}.{type_}.*.{g}{suffix}"
    head = f"{base}.{type_}."
    tail = f".{g}{suffix}"
    out = []
    for m in sorted(glob.glob(pat)):
        if not (m.startswith(head) and m.endswith(tail)):
            continue
        token = m[len(head):-len(tail)]
        if "." in token:                       # a longer tag, not a method token
            continue
        if family and variant_family(token) != family:
            continue
        out.append(token)
    return out


def _pinned_miss_message(kind, path, base, type_, group, variant, tag):
    """Uniform 'method-pinned read missed' error that names the tokens on disk."""
    msg = (f"no .{kind} at {path} (variant={variant!r}, tag={tag!r})")
    same = sibling_variants(base, type_, group, tag=tag, family=variant_family(variant))
    other = [t for t in sibling_variants(base, type_, group, tag=tag) if t not in same]
    if same:
        msg += (f"; this session has {', '.join(same)} for that stage -- "
                f"pass the exact token (e.g. --clu-method {same[0]})")
    elif other:
        msg += f"; tokens present for that stage: {', '.join(other)}"
    else:
        msg += "; no method token exists for that stage at all"
    return msg


def read_clu_at(base, elec, variant="", tag="", n_spikes=None):
    """Read a method-pinned staged .clu directly (no resolve_input probing):
    <base>.clu[.<variant>].<elec>[.<tag>], e.g. variant='stderiv', tag='refine'
    -> <base>.clu.stderiv.<elec>.refine.  Raises with the expected path if absent."""
    path = session_path(base, "clu", elec, variant=variant, tag=tag)
    if not os.path.exists(path):
        raise FileNotFoundError(
            _pinned_miss_message("clu", path, base, "clu", elec, variant, tag))
    return read_clu_file(path, n_spikes=n_spikes)


def write_clu(base, elec, ids, n_clusters=None, variant="", tag=""):
    """Write <base>.clu[.<variant>].<elec>[.<tag>].  `variant` = method (before group),
    `tag` = fiber stage (after group), e.g. variant='stderiv', tag='refine' ->
    <base>.clu.stderiv.<elec>.refine.  The header is clu_header's; `n_clusters` is ignored."""
    return write_clu_file(session_path(base, "clu", elec, variant=variant, tag=tag), ids)


# ── matched .clu + .res pair (mirrors neurofileio::readClusterRes) ───────────
ClusterResData = namedtuple(
    "ClusterResData", ["n_clusters", "ids", "times", "binary", "ok"])


def read_cluster_res(base, elec, prefer=None):
    """Read the matched binary .clu/.res pair.  Returns ClusterResData with ok=False
    on any open/parse/length mismatch (never raises), mirroring the C++ helper."""
    prefer = prefer or prefer_canonical()
    rr = resolve_input(base, "res", elec, prefer)
    rc = resolve_input(base, "clu", elec, prefer)
    if not (rr.found and rc.found):
        return ClusterResData(0, np.empty(0, np.int64), np.empty(0, np.int64), False, False)
    times = read_res_file(rr.path)
    n_clu, ids = read_clu_file(rc.path)
    ok = ids.size == times.size
    return ClusterResData(n_clu, ids, times, True, ok)


def read_cluster_res_at(base, elec, clu_variant="", res_variant="", tag="",
                        n_spikes=None):
    """Read a method-pinned staged .clu/.res PAIR, each at its own variant but the
    SAME stage `tag`.  This is the staging rule made explicit: the res keeps its
    detection method (res_variant) while the clu keeps its feature variant
    (clu_variant), and both move to the derived stage together -- so a de-collided
    pair is <base>.res.<res_variant>.<elec>.<tag> + <base>.clu.<clu_variant>.<elec>.<tag>.

    Unlike read_cluster_res, a single `prefer` cannot name two different variants,
    so this takes them separately and builds both paths directly (no probing).  A
    missing staged file RAISES with the pinned-miss message (an explicitly named
    stage file that is absent is an error worth naming); a length mismatch returns
    ClusterResData.ok=False without raising, mirroring read_cluster_res -- after a
    de-collision adds spikes, that count check is the guard that res and clu grew
    in lockstep."""
    res_path = session_path(base, "res", elec, variant=res_variant, tag=tag)
    clu_path = session_path(base, "clu", elec, variant=clu_variant, tag=tag)
    if not os.path.exists(res_path):
        raise FileNotFoundError(
            _pinned_miss_message("res", res_path, base, "res", elec, res_variant, tag))
    if not os.path.exists(clu_path):
        raise FileNotFoundError(
            _pinned_miss_message("clu", clu_path, base, "clu", elec, clu_variant, tag))
    times = read_res_file(res_path)
    n_clu, ids = read_clu_file(clu_path, n_spikes=n_spikes)
    ok = ids.size == times.size
    return ClusterResData(n_clu, ids, times, True, ok)


# ── .fet.N (binary; mirrors KK::LoadData binary path / readFetBinary) ────────
FetBinaryFile = namedtuple("FetBinaryFile", ["n_features", "n_spikes", "values", "ok"])


def read_fet_file(path):
    """Read a binary .fet: int32 feature-count header, then nSpikes × nFeatures
    int64 values row-major.  Returns FetBinaryFile (values shaped (nSpikes,
    nFeatures)).  Mirrors neurofileio::readFetBinary / KK::LoadData."""
    with open(path, "rb") as f:
        hdr = np.fromfile(f, dtype=FET_HDR_DTYPE, count=1)
        if hdr.size != 1 or int(hdr[0]) < 1:
            return FetBinaryFile(0, 0, np.empty((0, 0), np.int64), False)
        n_feat = int(hdr[0])
        body = np.fromfile(f, dtype=FET_DTYPE)
    if body.size % n_feat != 0:
        return FetBinaryFile(n_feat, 0, np.empty((0, n_feat), np.int64), False)
    n_spk = body.size // n_feat
    return FetBinaryFile(n_feat, n_spk, body.reshape(n_spk, n_feat), True)


def read_fet(base, elec, prefer=None):
    """Resolve and read <base>.fet.<elec> (binary), defaulting to canonical-first
    to match KlustaKwik's pickInputPath (.fet then .fetD)."""
    r = resolve_input(base, "fet", elec, prefer or prefer_canonical())
    if not r.found:
        raise FileNotFoundError(f"no .fet for {base} elec {elec}")
    return read_fet_file(r.path)


def read_fet_at(base, elec, variant="", tag=""):
    """Read a method-pinned staged .fet directly (no resolve_input probing):
    <base>.fet[.<variant>].<elec>[.<tag>].  Mirrors read_clu_at; raises with the
    expected path and the tokens present for that stage if absent."""
    path = session_path(base, "fet", elec, variant=variant, tag=tag)
    if not os.path.exists(path):
        raise FileNotFoundError(
            _pinned_miss_message("fet", path, base, "fet", elec, variant, tag))
    return read_fet_file(path)


def write_fet_file(path, values):
    """Write a binary .fet: int32 feature-count header + nSpikes x nFeatures
    int64 values row-major (inverse of read_fet_file)."""
    values = np.asarray(values, dtype=FET_DTYPE)
    if values.ndim != 2:
        raise ValueError("write_fet_file expects (nSpikes, nFeatures)")
    with atomic_write(path, "wb") as f:
        np.array([values.shape[1]], FET_HDR_DTYPE).tofile(f)
        values.tofile(f)
    return path


def write_fet(base, elec, values, variant="", tag=""):
    """Write <base>.fet[.<variant>].<elec>[.<tag>] (binary), mirroring write_res/write_clu.
    `variant` = method (before group), `tag` = fiber stage (after group)."""
    return write_fet_file(session_path(base, "fet", elec, variant=variant, tag=tag), values)


# ── .spk.N / .spkD.N (int16, sample-major, no header) ────────────────────────
def method_spk_path(base, group, method):
    """The .spk holding `method`'s own waveforms, or None.  A feature-space token (stderiv_C5_D34) has no
    waveforms of its own: its .spk is its waveform token's (stderiv_C5).  Accepts exactly the method's file
    or its waveform token's -- never another waveform family's, and never the raw file a standard-family
    fallback would hand back.  Returns (path, the variant the file carries) or (None, None)."""
    if parse_variant_token(method).family == "standard":
        return None, None
    r = resolve(base, "spk", group, method)
    if r.found and r.variant in (method, waveform_token(method)):
        return r.path, r.variant
    return None, None


def open_spk_file(path, nsamp, nchan, mode="r"):
    """Memmap a .spk/.spkD file as (nSpikes, nsamp, nchan) int16, sample-major.
    Only whole spikes are exposed (trailing partial spike, if any, is dropped)."""
    if os.path.getsize(path) == 0:                 # np.memmap cannot map an empty file
        return np.zeros((0, nsamp, nchan), SPK_DTYPE)
    mm = np.memmap(path, dtype=SPK_DTYPE, mode=mode)
    n = mm.size // (nsamp * nchan)
    return mm[:n * nsamp * nchan].reshape(n, nsamp, nchan)


def open_spk(base, elec, nsamp, nchan, prefer=None, mode="r"):
    """Resolve and memmap waveforms for (base, elec).  Defaults to prefer_derived()
    (stderiv/D before canonical), so a stderiv run picks up .spk.stderiv.N /
    .spk.D.N / legacy .spkD.N before the raw .spk.N — preserving fiber-kit's
    historical '.spkD then .spk' preference while also honouring the dotted form.
    Returns (memmap (n,nsamp,nchan), ResolvedInput)."""
    r = resolve_input(base, "spk", elec, prefer or prefer_derived())
    if not r.found:
        tried = ", ".join(f".spk.{v}.{elec}" if v else f".spk.{elec}" for v in (prefer or prefer_derived()))
        raise FileNotFoundError(f"no waveform file for {base} group {elec} (tried {tried})")
    return open_spk_file(r.path, nsamp, nchan, mode=mode), r


def open_spk_at(base, elec, nsamp, nchan, variant="", tag="", mode="r"):
    """Memmap a method-pinned staged .spk directly (no prefer_derived probing):
    <base>.spk[.<variant>].<elec>[.<tag>] as (nSpikes, nsamp, nchan) int16.
    Mirrors read_clu_at.  Returns the memmap only.

    Unlike open_spk() this does NOT fall back across spk variants -- the (variant,
    tag) names the exact physical file.  That is the point for a staged waveform: a
    de-collided .spk.standard.<elec>.<stage> holds RAW amplitudes and must be read
    as itself, never silently substituted by a transformed variant, because the
    stderiv transform breaks the amplitude-distance law (the same reason read_res's
    resolve_any is deliberately not used for .spk)."""
    path = session_path(base, "spk", elec, variant=variant, tag=tag)
    if not os.path.exists(path):
        raise FileNotFoundError(
            _pinned_miss_message("spk", path, base, "spk", elec, variant, tag))
    return open_spk_file(path, nsamp, nchan, mode=mode)


def open_spkD(base, elec, nsamp, nch, mode="r", prefer=None):
    """Back-compat shim: same contract as the historical fiber_session.open_spkD
    — returns (memmap, path), preferring the derived (stderiv) representation.

    `prefer` (one token or a list) is tried FIRST: a stage that knows its
    --method / --clu-method token passes it here, so a directory holding
    SEVERAL stderiv-family variants (e.g. stderiv_C5 next to stderiv_C5_D34)
    resolves to the caller's token instead of raising resolve_input's
    family-ambiguity error.  With no caller token, $FK_SPK_VARIANT (exported
    by fiber-pipeline from its settled method token) fills the same slot for
    the diagnostics and curation tools that carry no variant flag of their
    own.  The prefer_derived() family walk still follows, so an exact token
    with no waveform file (a _D lag alias, say) degrades to the historical
    behaviour, and a family name left at its default keeps the explicit
    ambiguity error and its guidance."""
    if prefer is None or prefer == "":
        prefer = os.environ.get("FK_SPK_VARIANT") or None
    toks = ([prefer] if isinstance(prefer, str) else list(prefer)) if prefer else []
    toks = [t for t in toks if t]
    # the custody contract's Shared step 2: a _D feature-space token reads its WAVEFORM token's .spk
    # (stderiv_C5_D34 -> stderiv_C5) before any family walk -- there is no _D waveform set.
    exp = []
    for t in toks:
        exp += [t] + ([waveform_token(t)] if waveform_token(t) != t else [])
    toks = list(dict.fromkeys(exp))
    want = toks + [w for w in prefer_derived() if w not in toks]
    mm, r = open_spk(base, elec, nsamp, nch, prefer=want, mode=mode)
    return mm, r.path


def spk_variant(path, base, group):
    """The variant token of a waveform file resolved for (base, group): <base>.spk.<v>.<g> -> v,
    the legacy glued <base>.spk<v>.<g> (.spkD) -> v, the untagged <base>.spk.<g> -> ''.  The
    space of what a stage actually opened, whatever token it asked for (open_spkD may fall back
    along the family walk).  ValueError for a path that is not a waveform file of (base, group)."""
    base = layout_base(base, "spk", group)
    p, head, tail = str(path), f"{base}.spk", f".{group}"
    if not (p.startswith(head) and p.endswith(tail) and len(p) >= len(head) + len(tail)):
        raise ValueError(f"{path} is not a waveform file of {base} group {group}")
    mid = p[len(head):len(p) - len(tail)]
    return mid[1:] if mid.startswith(".") else mid


def check_spk_count(nspk, spk, path, nsamp, nchan, res_name=".res"):
    """Gate a stage on the working spk holding EXACTLY the .res' spike count.

    A mismatch is almost never missing spikes -- it is GEOMETRY: the session
    yaml's nSamples (or a --nsamp override) disagreeing with the window the
    extraction that wrote this .spk actually used, so the same bytes reshape
    into the wrong spike count and open_spk_file silently drops the trailing
    partial (a 42-sample extraction read at nSamples 52 turns 138,319 spikes
    into 111,719).  When the file's size divides exactly as nspk x nchan x
    some other window, say so and name that window; otherwise fall back to
    the per-spike-files-out-of-step reading.  Raises SystemExit; no-op when
    the counts agree."""
    n = int(spk.shape[0])
    if n == nspk:
        return
    msg = f"{res_name} {nspk:,} vs {path} {n:,} spikes"
    hint = (" -- per-spike files out of step: was the .res or this .spk "
            "regenerated without the other?")
    try:
        total = os.path.getsize(path) // SPK_DTYPE.itemsize       # samples in the file
        if nspk > 0 and nchan > 0 and total % (nspk * nchan) == 0:
            true_nsamp = total // (nspk * nchan)
            hint = (f" -- the file divides EXACTLY as {nspk:,} spikes x {nchan} ch x "
                    f"{true_nsamp} samples per spike, but the session says nSamples "
                    f"{nsamp}: this .spk was extracted at {true_nsamp}.  Fix the "
                    f"group's nSamples/peakSampleIndex in the session yaml (or pass "
                    f"--nsamp {true_nsamp}), or re-extract this variant at {nsamp}.")
    except OSError:
        pass
    raise SystemExit(msg + hint)


def open_spk_raw(base, elec, nsamp, nchan, mode="r"):
    """Resolve and memmap the RAW (standard) waveforms: <base>.spk.standard.N (then legacy
    <base>.spk.N).  For position/amplitude work — never returns the stderiv .spk.  Returns
    (memmap (n,nsamp,nchan), ResolvedInput); raises if the resolved file is a stderiv form."""
    mm, r = open_spk(base, elec, nsamp, nchan, prefer=prefer_standard(), mode=mode)
    if r.variant == "D" or is_stderiv_variant(r.variant):
        raise FileNotFoundError(f"no raw/standard .spk for {base} elec {elec} "
                                f"(resolved {r.path}; refusing stderiv for amplitude work)")
    return mm, r


def write_spk_file(path, waves):
    """Write a .spk/.spkD: int16, sample-major, no header (inverse of
    open_spk_file).  `waves` is (nSpikes, nsamp, nchan)."""
    with atomic_write(path) as f:
        np.asarray(waves, dtype=SPK_DTYPE).tofile(f)
    return path


def read_nst(path):
    """Read a .nst (NSTE v1: neurosuite-3 core/noise_stats.hpp, written by ndm_extractspikes -R -N):
    the noise statistics of one group in the waveform space of the .spk of the same method.

    Returns a dict: nsamp, nchan, peak, guard, passes, n_requested, n_drawn, n_kept,
    n_rejected_flat, n_rejected_outlier, zmax, seed, sigma (nchan,), mean (nsamp, nchan) and
    cov (nsamp*nchan, nsamp*nchan) -- both in the .spk row layout, element t*nchan + c.
    Raises ValueError on a wrong magic, a newer version or a short file."""
    raw = Path(path).read_bytes()
    if len(raw) < 88:
        raise ValueError(f"{path}: too short for an NSTE header")
    h = np.frombuffer(raw, "<i4", 8, 0)
    if int(h[0]) != NSTE_MAGIC:
        raise ValueError(f"{path}: not an NSTE file (magic {int(h[0]):#x})")
    if not 1 <= int(h[1]) <= NST_VERSION[0]:
        raise ValueError(f"{path}: NSTE version {int(h[1])} (this reader: <= {NST_VERSION[0]})")
    ns, nc = int(h[2]), int(h[3])
    cnt = np.frombuffer(raw, "<i8", 5, 32)
    zmax, seed = np.frombuffer(raw, "<f8", 2, 72)
    D = ns * nc
    body = np.frombuffer(raw, "<f8", offset=88)
    if ns <= 0 or nc <= 0 or body.size != nc + D + D * D:
        raise ValueError(f"{path}: {body.size} doubles for a {ns}x{nc} window (want {nc + D + D * D})")
    return dict(nsamp=ns, nchan=nc, peak=int(h[4]), guard=int(h[5]), passes=int(h[6]),
                n_requested=int(cnt[0]), n_drawn=int(cnt[1]), n_kept=int(cnt[2]),
                n_rejected_flat=int(cnt[3]), n_rejected_outlier=int(cnt[4]),
                zmax=float(zmax), seed=float(seed), sigma=body[:nc].copy(),
                mean=body[nc:nc + D].reshape(ns, nc).copy(), cov=body[nc + D:].reshape(D, D).copy())


def write_nst(path, s):
    """Write `s` (read_nst's dict) as NSTE v1, byte-compatible with core::writeNoiseStats."""
    ns, nc = int(s["nsamp"]), int(s["nchan"])
    D = ns * nc
    mean = np.asarray(s["mean"], "<f8").reshape(D)
    cov = np.asarray(s["cov"], "<f8").reshape(D * D)
    sigma = np.asarray(s["sigma"], "<f8").reshape(nc)
    with atomic_write(path, "wb") as f:
        f.write(np.array([NSTE_MAGIC, NST_VERSION[1], ns, nc, s.get("peak", 0), s.get("guard", 0),
                          s.get("passes", 0), 0], "<i4").tobytes())
        f.write(np.array([s.get(k, 0) for k in ("n_requested", "n_drawn", "n_kept",
                                                 "n_rejected_flat", "n_rejected_outlier")],
                         "<i8").tobytes())
        f.write(np.array([s.get("zmax", 0.0), s.get("seed", 0.0)], "<f8").tobytes())
        f.write(sigma.tobytes()); f.write(mean.tobytes()); f.write(cov.tobytes())
    return path


def write_spk(base, elec, waves, variant="", tag=""):
    """Write <base>.spk[.<variant>].<elec>[.<tag>] (int16, sample-major).  `variant` =
    method (before group), `tag` = fiber stage (after group)."""
    return write_spk_file(session_path(base, "spk", elec, variant=variant, tag=tag), waves)


# ── .spkx — extended records of rows the recording does not hold ─────────────
# neurosuite-3 doc/ndmanager-plugins/formats/spkx.md; mirrors neurofileio::readSpkx / writeSpkx.
# A row of the .spk that is not the recording's window at its time (a residual of a collision, or a
# round-2 spike in a merged sort of the cleaning rounds, whose recording had round 1 subtracted)
# keeps its record over the window and `margin` samples either side; Klusters cuts it from there
# when it moves the row (realign, nudge, re-extract).

SPKX_MAGIC = b"SPX\x01"


def read_spkx(path):
    """dict(rows, times, sources: int64 (n,), records: int16 (n, nSamples + 2 margin, nChannels),
    n_spikes, n_samples, n_channels, group, margin, flags) of a .spkx; ValueError when it is not one
    (the checks readSpkx makes)."""
    with open(path, "rb") as fh:
        b = fh.read()
    if len(b) < 32 or b[:4] != SPKX_MAGIC:
        raise ValueError(f"{os.path.basename(path)}: not a .spkx (magic or version)")
    n, ns, nc, nsp, grp, margin, flags = np.frombuffer(b, "<u4", 7, 4).tolist()
    w = ns + 2 * margin
    if ns == 0 or nc == 0 or len(b) < 32 + n * (24 + w * nc * 2):
        raise ValueError(f"{os.path.basename(path)}: shorter than its header says")
    o = 32
    rows = np.frombuffer(b, "<i8", n, o).copy(); o += 8 * n
    times = np.frombuffer(b, "<i8", n, o).copy(); o += 8 * n
    src = np.frombuffer(b, "<i8", n, o).copy(); o += 8 * n
    rec = np.frombuffer(b, "<i2", n * w * nc, o).reshape(n, w, nc).copy()
    if n and (np.any(np.diff(rows) <= 0) or rows[0] < 0 or rows[-1] >= nsp or np.any(src >= nsp)):
        raise ValueError(f"{os.path.basename(path)}: bad row index or sources")
    return dict(rows=rows, times=times, sources=src, records=rec, n_spikes=nsp, n_samples=ns,
                n_channels=nc, group=grp, margin=margin, flags=flags)


def write_spkx(path, rows, times, sources, records, *, n_spikes, n_samples, group, margin, flags=0):
    """Write a .spkx (byte for byte what neurofileio::writeSpkx writes).  rows strictly ascending,
    below n_spikes; sources -1 or a row; records (n, n_samples + 2 margin, nChannels) int16."""
    rows = np.asarray(rows, "<i8"); times = np.asarray(times, "<i8"); sources = np.asarray(sources, "<i8")
    rec = np.ascontiguousarray(records, "<i2")
    n = rows.size
    if rec.ndim != 3 or rec.shape[0] != n or rec.shape[1] != n_samples + 2 * margin:
        raise ValueError(f"write_spkx: records {rec.shape} for {n} rows of {n_samples} + 2 x {margin} samples")
    if times.size != n or sources.size != n:
        raise ValueError("write_spkx: times and sources must have a value per row")
    if n and (np.any(np.diff(rows) <= 0) or rows[0] < 0 or rows[-1] >= n_spikes or np.any(sources >= n_spikes)
              or np.any(sources < -1)):
        raise ValueError("write_spkx: rows must be strictly ascending below n_spikes; sources -1 or a row")
    with atomic_write(path, "wb") as f:
        f.write(SPKX_MAGIC)
        np.array([n, n_samples, rec.shape[2], n_spikes, group, margin, flags], "<u4").tofile(f)
        rows.tofile(f); times.tofile(f); sources.tofile(f); rec.tofile(f)
    return path


# ── .wtf.N — waveform template file (linked per-unit medians, .spk-style) ─────
# A .wtf is BYTE-IDENTICAL to a .spk slice: int16, sample-major, no header, one
# median waveform per ROW.  Each row is a (unit, link, bin) median, named by the
# companion index (write_wti): a unit's templates are LINKED along an axis --
# "drift" (per time CHUNK, like a fiber's per-chunk `template`) or "adapt" (per
# ENERGY bin).  One .wtf per variant (method) and tag (stage), the same axes as
# .spk, so any .spk reader reads a .wtf and every variant row-aligns to one index.
#
# The companion index is the CANONICAL .wti (defined in the shared C++ library
# neurofileio; this is the fiber-kit writer/reader for the same contract).  It is
# version-tagged text: a `wti 1` line, a geometry header, then one `row` line per
# .wtf ROW with the columns below.  `link` is the axis a unit's templates are
# linked along:
#   "drift" -> bin = time CHUNK index, [a,b] = chunk time range (s)  -- tracks drift
#   "adapt" -> bin = ENERGY bin index, [a,b] = spike-energy range    -- tracks adaptation
# Each (unit, link) is a linked SERIES of per-bin median templates.  The .wti is
# SHARED across variants (the rows align), so callers pass variant="" and it lands
# at a method-less path <base>.wti.<elec>[.<tag>].  The two src_clu_* columns are
# trailing provenance the C++ reader ignores (it reads the first seven fields).
WTI_COLS = ["row", "unit", "link", "bin", "a", "b", "nSpikes", "src_clu_variant", "src_clu_tag"]


def write_wtf(base, elec, templates, variant="", tag=""):
    """Write <base>.wtf[.<variant>].<elec>[.<tag>] -- int16 sample-major (R, nsamp,
    nchan), one median waveform per (chunk,unit) row.  Pair with write_wti."""
    return write_spk_file(session_path(base, "wtf", elec, variant=variant, tag=tag), templates)


def read_wtf(base, elec, nsamp, nchan, variant="", tag=""):
    """Read a .wtf written by write_wtf -> (R, nsamp, nchan) float array (int16 on
    disk).  R is inferred from the file size, as for .spk."""
    return _read_template_stack(session_path(base, "wtf", elec, variant=variant, tag=tag), nsamp, nchan)


def _read_template_stack(path, nsamp, nchan):
    raw = np.fromfile(path, dtype=SPK_DTYPE)
    r = raw.size // (nsamp * nchan)
    return raw[: r * nsamp * nchan].reshape(r, nsamp, nchan).astype(float)


# ── .mti / .mtf — the curator's committed template model ─────────────────────
# Klusters' "Commit lineage" (neurosuite-3 core template_generate.hpp,
# renderLineageToFiles) renders the .wtl forest to <base>.mti.<elec>[.<tag>]
# (the .wti v2 schema, method-less) and <base>.mtf.<variant>.<elec>[.<tag>]
# (the .spk/.wtf schema).  Same bytes as .wti/.wtf; the role differs: the
# .mti/.mtf are the final templates, the .wti/.wtf the auto-generated library.

def read_mti(base, elec, tag=""):
    """Read a committed model index <base>.mti.<elec>[.<tag>] -> the dict
    read_wti returns."""
    return _read_wti_path(session_path(base, "mti", elec, variant="", tag=tag))


def read_mtf(base, elec, nsamp, nchan, variant="", tag=""):
    """Read a committed model stack <base>.mtf[.<variant>].<elec>[.<tag>] ->
    (R, nsamp, nchan) float array, row-aligned to read_mti's rows."""
    return _read_template_stack(session_path(base, "mtf", elec, variant=variant, tag=tag), nsamp, nchan)


def write_wti(base, elec, rows, nsamp, nchan, peak=-1, sr=0.0, variant="", tag=""):
    """Write the CANONICAL template index <base>.wti[.<variant>].<elec>[.<tag>]:
    a version-tagged text file read by read_wti AND by the shared C++ reader
    (neurofileio::readWti).  Shared across variants (callers pass variant=""), one
    `row` line per .wtf ROW; the per-variant .wtf row-aligns to it.  `rows` is a
    list of dicts carrying unit/link/bin/lo/hi/nspk (+ optional parent and
    src_clu_variant/src_clu_tag); lo/hi (or a/b) are the bin's two coordinates
    (written as columns a/b).  Geometry (nsamp/nchan/peak/sr) goes in the header;
    peak=-1 / sr=0 mean unknown.

    A row may carry an optional `parent` — the .wti row index of its manual-lineage
    parent (-1 = tree root).  When any row sets parent >= 0 the file is written as
    VERSION 2, with a `parent` column inserted before the src_clu_* columns, exactly
    as neurofileio's v2; otherwise version 1, byte-identical to before.  `collision`
    is just another `link` value and needs no version."""
    any_parent = any(int(rd.get("parent", -1)) >= 0 for rd in rows)
    ver = WTI_VERSION[1] if any_parent else 1
    path = session_path(base, "wti", elec, variant=variant, tag=tag)
    with atomic_write(path, "w") as f:
        f.write("wti %d\n" % ver)
        f.write("nSamples %d\n" % int(nsamp))
        f.write("nChannels %d\n" % int(nchan))
        f.write("peakSample %d\n" % int(peak))
        f.write("sr %s\n" % repr(float(sr)))
        f.write("nRows %d\n" % len(rows))
        if ver >= 2:
            f.write("# row unit link bin a b nSpikes parent src_clu_variant src_clu_tag\n")
        else:
            f.write("# row unit link bin a b nSpikes src_clu_variant src_clu_tag\n")
        for i, rd in enumerate(rows):
            scv = str(rd.get("src_clu_variant", "")) or "-"
            sct = str(rd.get("src_clu_tag", "")) or "-"
            # In EAP mode the id field is the stable template-class id; in the
            # legacy clu-membership mode it is the cluster id.  Prefer `class`.
            cid = rd.get("class", rd.get("unit", 0))
            lo = rd.get("lo", rd.get("a", 0))          # accept read_wti's a/b keys too
            hi = rd.get("hi", rd.get("b", 0))
            if ver >= 2:
                f.write("row %d %s %s %s %s %s %s %d %s %s\n" % (
                    i, cid, rd.get("link", "drift"), rd.get("bin", 0),
                    lo, hi, rd.get("nspk", 0), int(rd.get("parent", -1)), scv, sct))
            else:
                f.write("row %d %s %s %s %s %s %s %s %s\n" % (
                    i, cid, rd.get("link", "drift"), rd.get("bin", 0),
                    lo, hi, rd.get("nspk", 0), scv, sct))
    return path


def read_wti(base, elec, variant="", tag=""):
    """Read a canonical .wti -> dict(version, nSamples, nChannels, peakSample, sr,
    rows=[dict(row, unit, link, bin, a, b, nSpikes, parent, src_clu_variant,
    src_clu_tag)]).  Mirrors neurofileio::WtiIndex: tolerant of comment/blank lines
    and unknown header keys, rejects a missing `wti 1|2` header ({} rows), reads '-'
    back as '' in a src field.  Accepts VERSION 1 or 2 — v2 has a `parent` column
    before the src_clu_* columns; a v1 row reads back with parent = -1."""
    return _read_wti_path(session_path(base, "wti", elec, variant=variant, tag=tag))


def _read_wti_path(path):
    out = dict(version=0, nSamples=0, nChannels=0, peakSample=-1, sr=0.0, rows=[])
    have_header = False
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            key = parts[0]
            if not have_header:
                if (key != "wti" or len(parts) < 2 or not parts[1].isdigit()
                        or not 1 <= int(parts[1]) <= WTI_VERSION[0]):
                    return dict(version=0, nSamples=0, nChannels=0, peakSample=-1, sr=0.0, rows=[])
                out["version"] = int(parts[1])
                have_header = True
                continue
            if key == "nSamples" and len(parts) > 1:        out["nSamples"] = int(parts[1])
            elif key == "nChannels" and len(parts) > 1:     out["nChannels"] = int(parts[1])
            elif key == "peakSample" and len(parts) > 1:    out["peakSample"] = int(parts[1])
            elif key == "sr" and len(parts) > 1:            out["sr"] = float(parts[1])
            elif key == "nRows":                            pass
            elif key == "row" and len(parts) >= 8:
                # v2 inserts `parent` at column 8, pushing src_clu_* to 9/10.
                if out["version"] >= 2:
                    parent = int(parts[8]) if len(parts) > 8 else -1
                    scv = parts[9] if len(parts) > 9 else ""
                    sct = parts[10] if len(parts) > 10 else ""
                else:
                    parent = -1
                    scv = parts[8] if len(parts) > 8 else ""
                    sct = parts[9] if len(parts) > 9 else ""
                out["rows"].append(dict(
                    row=int(parts[1]), unit=int(parts[2]), link=parts[3], bin=int(parts[4]),
                    a=float(parts[5]), b=float(parts[6]), nSpikes=int(parts[7]), parent=parent,
                    src_clu_variant=("" if scv == "-" else scv),
                    src_clu_tag=("" if sct == "-" else sct)))
    return out


# ── .wtl — manual template-linkage sidecar (claude/template-curation-plan.md) ─
# The curator's hand-built template lineage: where .wti/.wtf are the RENDERED
# library (one median per row), the .wtl is the per-class TREE the generator
# re-medians as the refinement.  One entry per NODE, carrying its class (.eap
# column), its kind (drift-root | adapt-leaf | collision-leaf, verbatim +
# extensible), its parent node (-1 for a tree root), the bin window, and — the
# source of truth — the explicit SPIKE INDICES medianed to build it.  Per-group
# and per-stage, method-less: <base>.wtl.<elec>[.<tag>].
#
# Field-compatible with the shared C++ reader/writer (neurofileio readWtl/
# writeWtl).  Version 1 (written by write_wtl here) keeps the spike indices on
# the node line:
#
#     wtl 1
#     nNodes 3
#     # node class kind parent a b nSpikes spikes...
#     node 0 31 drift-root -1 0.000 120.000 540 12 37 59 ...
#
# Version 2 (what neurosuite-3's writeWtl always writes) keeps a running
# summary instead: the node line ends with the spike count, and `mean <N> ...`,
# `std <N> ...` lines (N = nSamples*nChannels, 0 = placeholder) follow it.
# read_wtl reads both; neurofileio reads both.
WTL_COLS = ["node", "class", "kind", "parent", "a", "b", "nSpikes", "spikes..."]


def write_wtl(base, elec, nodes, tag=""):
    """Write the manual template-linkage sidecar <base>.wtl.<elec>[.<tag>].
    `nodes` is a list of dicts {node, class, kind, parent, a, b, spikes}; `spikes`
    is the index list medianed to build the node (the generator re-medians exactly
    these).  Mirrors neurofileio::writeWtl; pair with read_wtl."""
    path = session_path(base, "wtl", elec, variant="", tag=tag)
    with atomic_write(path, "w") as f:
        f.write("wtl %d\n" % WTL_VERSION[1])
        f.write("nNodes %d\n" % len(nodes))
        f.write("# node class kind parent a b nSpikes spikes...\n")
        for nd in nodes:
            spikes = [int(s) for s in nd.get("spikes", [])]
            cid = int(nd.get("class", nd.get("classId", 0)))
            f.write("node %d %d %s %d %s %s %d%s\n" % (
                int(nd.get("node", 0)), cid, nd.get("kind", "drift-root"),
                int(nd.get("parent", -1)),
                nd.get("a", nd.get("lo", 0)), nd.get("b", nd.get("hi", 0)),
                len(spikes), "".join(" %d" % s for s in spikes)))
    return path


def read_wtl(base, elec, tag=""):
    """Read a .wtl, version 1 or 2, exactly as neurofileio::readWtl does.

    Returns dict(version, nSamples, nChannels, nodes=[...]); each node is
    dict(node, class, kind, parent, a, b, count, mean, std), and a v1 node also
    keeps its `spikes`.

      * v2 (what neurosuite-3 writes): `node ... <count>` followed by
        `mean <N> ...` and `std <N> ...` lines, the running summary.
      * v1 (what write_wtl here writes): `node ... <nSpikes> <spikes...>`;
        count = nSpikes, mean/std empty (a legacy stub, as in the C++ reader).

    Rejections, as in C++: a missing file, a first line that is not
    `wtl 1` / `wtl 2`, or a declared nNodes that disagrees with the nodes
    parsed give dict(version=0, nodes=[]).  A node with malformed fixed fields
    or a negative count is skipped; a v1 node with fewer indices than nSpikes is
    skipped (a long tail is truncated); a mean/std line that is short, declares
    more values than the line could hold, or comes before any node is dropped.
    Unknown keys are ignored."""
    path = session_path(base, "wtl", elec, variant="", tag=tag)
    empty = dict(version=0, nSamples=0, nChannels=0, nodes=[])
    out = dict(version=0, nSamples=0, nChannels=0, nodes=[])
    have_header = False
    declared = None
    try:
        f = open(path)                          # noqa: SIM115 - closed by the `with f:` below
    except OSError:
        return empty
    with f:
        for line in f:
            raw = line.rstrip("\r\n")
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            key = parts[0]
            if not have_header:
                if (key != "wtl" or len(parts) < 2 or not parts[1].isdigit()
                        or not 1 <= int(parts[1]) <= WTL_VERSION[0]):
                    return empty
                out["version"] = int(parts[1])
                have_header = True
                continue
            try:
                if key in ("nSamples", "nChannels", "nNodes"):
                    v = int(parts[1])
                    if key == "nNodes":
                        declared = v
                    else:
                        out[key] = v
                    continue
            except (IndexError, ValueError):
                continue
            if key == "node":
                # node <node> <class> <kind> <parent> <a> <b> <count|nSpikes> [spikes... (v1)]
                try:
                    nd = {"node": int(parts[1]), "class": int(parts[2]), "kind": parts[3],
                          "parent": int(parts[4]), "a": float(parts[5]), "b": float(parts[6]),
                          "count": int(parts[7]), "mean": [], "std": []}
                except (IndexError, ValueError):
                    continue                            # malformed fixed fields: skip
                if nd["count"] < 0:
                    continue
                if out["version"] == 1:
                    spikes = parts[8:8 + nd["count"]]
                    if len(spikes) != nd["count"]:      # short tail -> skip the node
                        continue
                    try:
                        nd["spikes"] = [int(x) for x in spikes]
                    except ValueError:
                        continue
                out["nodes"].append(nd)
                continue
            if key in ("mean", "std"):
                if not out["nodes"]:
                    continue                            # stray summary before any node
                try:
                    n = int(parts[1])
                except (IndexError, ValueError):
                    continue
                if n < 0 or n > len(raw) // 2 + 1:     # more values than the line can hold
                    continue
                vals = parts[2:2 + n]
                if len(vals) != n:                      # short tail -> drop this line
                    continue
                try:
                    out["nodes"][-1][key] = [float(x) for x in vals]
                except ValueError:
                    continue
                continue
            # unknown keys are ignored (the format can gain fields)
    if not have_header:
        return empty
    if declared is not None and declared != len(out["nodes"]):
        return empty
    return out


# ── .eap / .tcl — EAP membership matrix + template-class registry ────────────
# The Python side of the shared contract defined in the C++ neurofileio
# (claude/eap-template-class-design.md); byte-for-byte compatible so a file
# written here is read there and vice versa.  .eap is an N×T int8 matrix (spike
# × template-class) whose column index IS the stable class id; a cell is the
# integer-sample offset of that class's EAP within the spike window relative to
# .res, with EAP_ABSENT (-128) meaning "class not present in this spike".
EAP_ABSENT = -128


def write_eap(base, elec, cells, group=0, flags=0, tag=""):
    """Write the method-less <base>.eap.<elec>[.<tag>]: 32B header (magic
    'EAP'\\x01, nSpikes u32, nClasses u32, group u32, flags u32, pad[12]) + N×T
    int8 row-major.  `cells` is an (N, T) array (EAP_ABSENT = absent).  Mirrors
    neurofileio::writeEap."""
    return write_eap_file(session_path(base, "eap", elec, variant="", tag=tag), cells, group, flags)


def write_eap_file(path, cells, group=0, flags=0):
    """write_eap for an explicit path."""
    import struct
    arr = np.ascontiguousarray(cells, dtype=np.int8)
    n, t = (int(arr.shape[0]), int(arr.shape[1])) if arr.ndim == 2 else (0, 0)
    with atomic_write(path, "wb") as f:
        f.write(b"EAP" + bytes([EAP_VERSION[1]]))
        f.write(struct.pack("<IIII", n, t, int(group), int(flags)))
        f.write(b"\x00" * 12)
        f.write(arr.tobytes())
    return path


# ── .spkc — sparse corrected waveforms (neurosuite-3 doc/ndmanager-plugins/formats/spkc.md) ──
# The records of the FEW spike rows whose .spk record is not what a reader should see: a
# collision row (two or more classes in its .eap row) with its partners' fitted templates
# subtracted (fiber_spkc).  The .spk stays the raw cut of the recording.  Per method and stage:
# <base>.spkc.<method>.<group>[.<stage>].  Header 32 B: b"SPC" + version, nRows u32, nSamples u32,
# nChannels u32, nSpikes u32 (rows of the .spk it overlays), group u32, flags u32, pad[4]; then
# nRows int64 rows (0-based, strictly ascending); then nRows x nSamples x nChannels int16 in the
# .spk record layout.  Mirrors neurofileio::readSpkc / writeSpkc.

def _spkc_index_ok(rows, n_spikes):
    r = np.asarray(rows, np.int64)
    return bool(r.size == 0 or (r[0] >= 0 and r[-1] < int(n_spikes) and (np.diff(r) > 0).all()))


def write_spkc_file(path, rows, waves, n_spikes, group=0, flags=0):
    """Write a .spkc: `rows` (strictly ascending 0-based .spk rows) and their records `waves`
    (len(rows), nSamples, nChannels) int16.  Raises ValueError on an index that is not strictly
    ascending or names a row >= n_spikes, or on records that do not match it."""
    import struct
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    w = np.ascontiguousarray(waves, dtype=SPK_DTYPE)
    if w.ndim != 3 or w.shape[0] != rows.size or w.shape[1] < 1 or w.shape[2] < 1:
        raise ValueError("write_spkc: records must be (len(rows), nSamples, nChannels)")
    if not _spkc_index_ok(rows, n_spikes):
        raise ValueError("write_spkc: rows must be strictly ascending and below n_spikes")
    with atomic_write(path, "wb") as f:
        f.write(b"SPC" + bytes([SPKC_VERSION[1]]))
        f.write(struct.pack("<IIIIII", int(rows.size), int(w.shape[1]), int(w.shape[2]),
                            int(n_spikes), int(group), int(flags)))
        f.write(b"\x00" * 4)
        f.write(rows.tobytes())
        f.write(w.tobytes())
    return path


def write_spkc(base, elec, rows, waves, n_spikes, variant="standard", tag="", flags=0):
    """write_spkc_file at <base>.spkc.<variant>.<elec>[.<tag>]."""
    return write_spkc_file(session_path(base, "spkc", elec, variant=variant, tag=tag), rows, waves,
                           n_spikes, group=int(elec), flags=flags)


def read_spkc_file(path):
    """Read a .spkc -> dict(nSpikes, nSamples, nChannels, group, flags, rows (int64),
    waves (nRows, nSamples, nChannels) int16, ok).  ok=False on a missing or short file, a bad
    magic or version, or an index that is not strictly ascending within nSpikes."""
    import struct
    out = dict(nSpikes=0, nSamples=0, nChannels=0, group=0, flags=0, rows=np.zeros(0, np.int64),
               waves=np.zeros((0, 0, 0), SPK_DTYPE), ok=False)
    try:
        with open(path, "rb") as f:
            hdr = f.read(32)
            if len(hdr) < 32 or hdr[:3] != b"SPC" or not 1 <= hdr[3] <= SPKC_VERSION[0]:
                return out
            n, ns, nc, nsp, grp, flags = struct.unpack("<IIIIII", hdr[4:28])
            if ns < 1 or nc < 1:
                return out
            # the header is untrusted: the file must hold index and body before either is read
            if os.fstat(f.fileno()).st_size - 32 < n * (8 + 2 * ns * nc):
                return out
            rows = np.frombuffer(f.read(8 * n), dtype=np.int64)
            body = np.frombuffer(f.read(2 * n * ns * nc), dtype=SPK_DTYPE)
        if rows.size != n or body.size != n * ns * nc or not _spkc_index_ok(rows, nsp):
            return out
        out.update(nSpikes=int(nsp), nSamples=int(ns), nChannels=int(nc), group=int(grp),
                   flags=int(flags), rows=rows.copy(), waves=body.reshape(n, ns, nc).copy(), ok=True)
    except OSError:
        return out
    return out


def read_spkc(base, elec, variant="standard", tag=""):
    """read_spkc_file at <base>.spkc.<variant>.<elec>[.<tag>]."""
    return read_spkc_file(session_path(base, "spkc", elec, variant=variant, tag=tag))


# ── .rsf: the sub-sample part of each spike time (neurosuite-3 neurofileio readRsf/writeRsf) ─────
# Beside a .res, its name with `res` replaced by `rsf`.  One float32 per .res row: the offset in samples
# from the .res sample (later positive, -0.5 <= offset <= 0.5); the spike's time is res + offset, and
# every waveform space is cut there (cut_fractional).  No .rsf = every offset 0.
# 32-byte header: b"RSF" + version byte, nSpikes u64, group u32, flags u32, 12 zero bytes.

def _rsf_ok(off):
    off = np.asarray(off, np.float32)
    return bool(np.all(np.isfinite(off)) and np.all(np.abs(off) <= 0.5))


def write_rsf(path, offsets, group=0, flags=0):
    """Write a .rsf (atomically).  Raises ValueError on an offset that is not finite or beyond +-0.5."""
    import struct
    off = np.ascontiguousarray(offsets, dtype="<f4").ravel()
    if not _rsf_ok(off):
        raise ValueError("write_rsf: every offset must be finite and within +-0.5 sample")
    with atomic_write(path, "wb") as f:
        f.write(b"RSF" + bytes([RSF_VERSION[1]]))
        f.write(struct.pack("<QII", int(off.size), int(group), int(flags)))
        f.write(b"\x00" * 12)
        f.write(off.tobytes())
    return path


def read_rsf(path):
    """Read a .rsf -> dict(offsets float32 (n,), group, flags, ok).  ok=False on a missing file, a bad
    magic or newer version, a size that is not the header plus nSpikes floats, or a bad offset."""
    import struct
    out = dict(offsets=np.zeros(0, np.float32), group=0, flags=0, ok=False)
    try:
        with open(path, "rb") as f:
            hdr = f.read(32)
            if len(hdr) < 32 or hdr[:3] != b"RSF" or not 1 <= hdr[3] <= RSF_VERSION[0]:
                return out
            n, grp, flags = struct.unpack("<QII", hdr[4:20])
            if os.fstat(f.fileno()).st_size - 32 != 4 * n:
                return out
            off = np.frombuffer(f.read(4 * n), dtype="<f4").astype(np.float32)
    except OSError:
        return out
    if off.size != n or not _rsf_ok(off):
        return out
    out.update(offsets=off, group=int(grp), flags=int(flags), ok=True)
    return out


def rsf_path_for_res(res_path):
    """The .rsf beside a .res: the last ".res." (or a trailing ".res") of the file name becomes
    ".rsf."; "" when the name has no res component.  Mirrors neurofileio::rsfPathForRes."""
    d, name = os.path.split(str(res_path))
    i = name.rfind(".res.")
    if i >= 0:
        return os.path.join(d, name[:i] + ".rsf." + name[i + 5:])
    if name.endswith(".res"):
        return os.path.join(d, name[:-4] + ".rsf")
    return ""


def rsf_offsets_for(res_path, n_spikes):
    """(offsets float32 (n_spikes,), found): the .rsf beside res_path when it holds n_spikes rows,
    else zeros.  Mirrors neurofileio::rsfOffsetsFor."""
    p = rsf_path_for_res(res_path)
    if p and os.path.exists(p):
        r = read_rsf(p)
        if r["ok"] and r["offsets"].size == int(n_spikes):
            return r["offsets"], True
    return np.zeros(int(n_spikes), np.float32), False


def _natural_spline_m(x):
    """Second derivatives of the natural cubic spline through the columns of x (n, k) at unit
    spacing -- supersample.hpp naturalSplineCoeffs, column-wise, the same arithmetic."""
    n = x.shape[0]
    m = np.zeros_like(x)
    if n < 3:
        return m
    l = np.ones(n); mu = np.zeros(n); z = np.zeros_like(x)
    for i in range(1, n - 1):
        alpha = 3.0 * (x[i + 1] - 2.0 * x[i] + x[i - 1])
        l[i] = 4.0 - mu[i - 1]
        mu[i] = 1.0 / l[i]
        z[i] = (alpha - z[i - 1]) / l[i]
    for j in range(n - 2, 0, -1):
        m[j] = z[j] - mu[j] * m[j + 1]
    m[1:n - 1] *= 2.0
    return m


def _spline_at(x, m, t):
    """The spline at fractional position t (scalar) for every column -- supersample.hpp splineAt."""
    n = x.shape[0]
    if n == 1 or t <= 0.0:
        return x[0]
    if t >= n - 1:
        return x[n - 1]
    i = min(int(t), n - 2)
    u = t - i; v = 1.0 - u
    return v * x[i] + u * x[i + 1] + ((v * v * v - v) * m[i] + (u * u * u - u) * m[i + 1]) / 6.0


SUBSAMPLE_MARGIN = 3     # supersample.hpp kSupersampleMargin


def cut_fractional(filmm, gch, res, nsamp, peak, offsets=None, lead=0):
    """Waveform windows cut at res + offsets (the .rsf) from the recording `filmm` ((nSamples, ntotal)
    int16): (n, lead + nsamp, len(gch)) int16, sample-major.  `peak` is the 0-based index of the
    timestamp in the window (the .spk's peakSampleIndex - 1); `lead` extra samples before the window
    (1 for a temporal-difference space's seed).  A spike with offset 0 is the recording's samples
    themselves; another is the natural cubic spline through the raw samples (SUBSAMPLE_MARGIN of them
    on either side, as far as the recording holds them) at the fractional times, rounded half to even
    -- neurosuite-3's extractSpikeWindows with SpikeWindowSpec::offsets, byte for byte.  A window
    outside the recording is clamped to its ends (as fiber_realign.reextract_from_fil)."""
    gch = np.asarray(gch, int)
    res = np.asarray(res, np.int64)
    n, T = res.size, filmm.shape[0]
    off = np.zeros(n, np.float32) if offsets is None else np.asarray(offsets, np.float32)
    width = int(nsamp) + int(lead)
    out = np.empty((n, width, gch.size), np.int16)
    whole = np.flatnonzero(off == 0)
    if whole.size:
        idx = (res[whole][:, None] - int(peak) - int(lead)) + np.arange(width)[None, :]
        np.clip(idx, 0, T - 1, out=idx)
        out[whole] = np.asarray(filmm[idx])[:, :, gch]
    for i in np.flatnonzero(off != 0):
        start = int(res[i]) - int(peak)
        if start < 0 or start + int(nsamp) > T:              # not inside the recording: as a whole-sample cut
            idx = np.clip(start - int(lead) + np.arange(width), 0, T - 1)
            out[i] = np.asarray(filmm[idx])[:, gch]
            continue
        lo = min(SUBSAMPLE_MARGIN, start)
        hi = min(SUBSAMPLE_MARGIN, T - (start + int(nsamp)))
        x = np.asarray(filmm[start - lo:start + int(nsamp) + hi])[:, gch].astype(np.float64)
        m = _natural_spline_m(x)
        f = float(off[i])
        vals = np.stack([_spline_at(x, m, lo + k + f) for k in range(-int(lead), int(nsamp))])
        out[i] = np.clip(np.rint(vals), -32768, 32767).astype(np.int16)
    return out


def read_eap(base, elec, tag=""):
    """Read a .eap -> dict(nSpikes, nClasses, group, flags, cells=(N,T) int8, ok).
    ok=False on a missing/short file or bad magic.  Mirrors neurofileio::readEap."""
    return read_eap_file(session_path(base, "eap", elec, variant="", tag=tag))


def read_eap_file(path):
    """read_eap for an explicit path."""
    import struct
    out = dict(nSpikes=0, nClasses=0, group=0, flags=0,
               cells=np.zeros((0, 0), np.int8), ok=False)
    try:
        with open(path, "rb") as f:
            hdr = f.read(32)
            if len(hdr) < 32 or hdr[:3] != b"EAP" or not 1 <= hdr[3] <= EAP_VERSION[0]:
                return out
            n, t, grp, flags = struct.unpack("<IIII", hdr[4:20])   # hdr[20:32] = pad[12]
            body = np.frombuffer(f.read(int(n) * int(t)), dtype=np.int8)
        if body.size != int(n) * int(t):
            return out
        out.update(nSpikes=int(n), nClasses=int(t), group=int(grp), flags=int(flags),
                   cells=body.reshape(int(n), int(t)).copy(), ok=True)
    except OSError:
        return out
    return out


def write_tcl(base, elec, entries, n_classes=None):
    """Write the stage-independent <base>.tcl.<elec> template-class registry.
    `entries` is a list of dicts {col, status(free|active|tomb|merged), label,
    provenance_clu, provenance_stage, created, merged_into}.  TAB-separated rows
    (labels may contain spaces); empty field -> '-'.  Mirrors neurofileio::writeTcl."""
    path = session_path(base, "tcl", elec, variant="", tag="")
    if n_classes is None:
        n_classes = len(entries)
    def dash(x):
        return "-" if (x is None or x == "") else str(x)
    with atomic_write(path, "w") as f:
        f.write("tcl %d\n" % TCL_VERSION[1])
        f.write("nClasses %d\n" % int(n_classes))
        f.write("# col\tstatus\tlabel\tprovenance_clu\tprovenance_stage\tcreated\n")
        for e in entries:
            st = e.get("status", "free")
            if st == "merged":
                st = "merged:%d" % int(e.get("merged_into", -1))
            clu = e.get("provenance_clu", -1)
            f.write("%d\t%s\t%s\t%s\t%s\t%s\n" % (
                int(e.get("col", 0)), st, dash(e.get("label", "")),
                "-" if (clu is None or int(clu) < 0) else str(int(clu)),
                dash(e.get("provenance_stage", "")), dash(e.get("created", ""))))
    return path


def _tcl_int(t):
    """neurofileio's parseIntStrict: an optional sign and digits only, in int32 range."""
    if not re.fullmatch(r"[+-]?[0-9]+", t):
        return None
    v = int(t)
    return v if -2**31 <= v <= 2**31 - 1 else None


_TCL_STATUSES = {"active", "tomb", "free"}


def read_tcl(base, elec):
    """Read <base>.tcl.<elec> -> dict(version, nClasses, entries=[...], ok).  Each
    entry: {col, status, label, provenance_clu, provenance_stage, created,
    merged_into}; entries[c] is column c.

    Accepts and refuses exactly what neurofileio::readTcl does (doc tcl.md): a
    malformed row, an unknown status, a bad integer, a merged: target outside the
    table or equal to its own column, or anything but one row per column
    0..nClasses-1 makes the whole read fail ({ok: False}), because the
    engines index the entries by column and skipping a row would shift the
    later ones."""
    path = session_path(base, "tcl", elec, variant="", tag="")
    empty = dict(version=0, nClasses=0, entries=[], ok=False)
    version = 0
    declared = -1
    rows = []
    try:
        with open(path, newline="") as f:
            lines = f.read().split("\n")
    except OSError:
        return dict(empty)
    for line in lines:
        if line.endswith("\r"):
            line = line[:-1]
        s = line.lstrip(" \t")
        if not s or s.startswith("#"):
            continue
        if not version:
            p = line.split()
            v = _tcl_int(p[1]) if len(p) >= 2 and p[0] == "tcl" else None
            if v is None or not 1 <= v <= TCL_VERSION[0]:
                return dict(empty)
            version = v
            continue
        if line.startswith("nClasses "):
            p = line.split()
            n = _tcl_int(p[1]) if len(p) == 2 else None
            if n is None or n < 0:
                return dict(empty)
            declared = n
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            return dict(empty)
        col = _tcl_int(parts[0])
        if col is None:
            return dict(empty)
        st = parts[1]
        merged_into = -1
        if st.startswith("merged:"):
            merged_into = _tcl_int(st[7:])
            if merged_into is None:
                return dict(empty)
            st = "merged"
        elif st not in _TCL_STATUSES:
            return dict(empty)

        def und(x):
            return "" if x == "-" else x

        clu = -1
        if len(parts) > 3 and und(parts[3]):
            clu = _tcl_int(parts[3])
            if clu is None:
                return dict(empty)
        rows.append(dict(col=col, status=st,
                         label=und(parts[2]) if len(parts) > 2 else "",
                         provenance_clu=clu,
                         provenance_stage=und(parts[4]) if len(parts) > 4 else "",
                         created=und(parts[5]) if len(parts) > 5 else "",
                         merged_into=merged_into))
    if not version:
        return dict(empty)
    n = declared if declared >= 0 else len(rows)
    if len(rows) != n:
        return dict(empty)
    by_col = [None] * n
    for e in rows:
        c = e["col"]
        if not 0 <= c < n or by_col[c] is not None:
            return dict(empty)
        if e["status"] == "merged" and not (0 <= e["merged_into"] < n and e["merged_into"] != c):
            return dict(empty)
        by_col[c] = e
    return dict(version=version, nClasses=n, entries=by_col, ok=True)


# ── group-wide spike-count edit (dedup propagation) ──────────────────────────
# Stage tokens (the dotted segments AFTER the electrode) that mark a file as NOT a
# live per-spike artefact and so must never be edited by a dedup propagation:
#   * a backup snapshot ('..._bkp')
#   * a byte-split fragment ('.part.aa', ...)
#   * a sidecar with its own row semantics ('.units.npz', ...)
# Dated snapshots ('.06.14.2026.12.35') are caught separately by the all-digit test:
# a frozen backup of the pre-dedup state has exactly n_orig rows, so the row-count
# guard alone CANNOT distinguish it from a live file -- the name must.
_PERSPIKE_SIDECAR = {"npz", "npy", "gz", "zip", "bak", "tmp", "swp", "units"}

# Which files of a spike group hold ONE ROW PER SPIKE, in .res order.  A sweep over a group (the
# dedup below) must rewrite every one of them or none; a type it does not know cannot be left
# behind in silence.  PER_SPIKE_TYPES are the type tokens of <base>.<type>[.<variant>].<group>[.<stage>]
# that are per-spike.  A waveform file's row LENGTH depends on its variant: a super-sampled
# <token>_U<f> .spk holds f x nSamples samples per channel (waveform_geometry).  A .res under a _U
# token is the tick .res: still one int64 per spike.
PER_SPIKE_TYPES = ("res", "clu", "clc", "spk", "spkD", "fet", "fetD", "eap")
# Group files that are NOT per-spike: a basis, a noise model, per-atom / per-cluster / per-template
# tables, logs.  Left alone by a sweep.
NOT_PER_SPIKE_TYPES = frozenset({"pca", "nst", "clp", "cli", "cur", "wti", "wtf", "wtl", "mti", "mtf",
                                 "tcl", "model", "klg", "cpos", "probe"})
# Klusters' sparse tables that name .spk rows (neurosuite-3 doc/ndmanager-plugins/formats/): the
# residual stages' extended records (.spkx) and the residual spikes and their features of collision
# rows (.spkr, .fetr).  fiber-kit writes a .spkx only for fiber-rounds' merged stage (read_spkx /
# write_spkx); after a dedup their row numbers name other spikes, so apply_spike_keep moves the group's aside as <file>.stalebkp and says how Klusters
# rebuilds each.
KLUSTERS_ROW_TABLES = {
    "spkx": "Klusters rebuilds it: Clusters > Rebuild Residual Spikes' Extended Records",
    "spkr": ("Klusters rebuilds it at Save, with Preferences > Cluster view > Subtract the partner "
             "from collision rows on"),
    "fetr": ("Klusters rebuilds it at Save, with Preferences > Cluster view > Subtract the partner "
             "from collision rows on"),
}
# Group files a sweep handles by name (apply_spike_keep: the realign offsets are subset, the
# manifests and Klusters' row tables moved aside).
_SWEEP_NAMED_TYPES = frozenset({"offsets", "deconv", "realign", "spkc"} | set(KLUSTERS_ROW_TABLES))
# Last name token of files that are never binary per-spike data, whatever their type token.
_NOT_DATA_SUFFIX = frozenset({"tsv", "txt", "csv", "json", "yaml", "yml", "log", "md", "png", "pdf", "svg",
                              "npy", "npz", "gz", "zip", "probe", "bak", "old", "tmp", "swp", "stalebkp"})


def perspike_row_samples(nsamp, variant):
    """Samples per channel in one row of the .spk of `variant`: the session's nSamples times the
    token's super-sampling factor (waveform_geometry's first value)."""
    return int(nsamp) * max(1, supersample_of(variant))


def _is_live_perspike(stage):
    """True iff the stage tokens (everything after the electrode) name a live per-spike
    file -- not a dated/explicit backup, byte-split fragment, or non-binary sidecar."""
    for tok in stage:
        if tok.isdigit():                 # dated-snapshot component, e.g. 06.14.2026.12.35
            return False
        if tok == "part":                 # byte-split fragment (.part.aa)
            return False
        if tok in ("tmp", "old"):         # dedup copies left by an interrupted run (.dedup.tmp / .dedup.old)
            return False
        if tok.endswith("bkp"):           # explicit backup (refine_linked_bkp)
            return False
        if tok in _PERSPIKE_SIDECAR:      # .units.npz and friends
            return False
    return True


def apply_spike_keep(base, elec, keep, n_orig, nsamp, nchan,
                     types=PER_SPIKE_TYPES, verbose=True, strict=True,
                     stale=None):
    """Subset EVERY live per-spike file of one spike group to `keep`, in place, so the
    .res / .clu / .spk(/.spkD) / .fet(/.fetD) of the group stay row-aligned after a dedup --
    across all variants (standard|stderiv|...) and post-group stages.

    All per-spike files are BINARY; .clu/.res are read here directly with their fixed binary
    dtype (CLU_DTYPE int32 header+ids, RES_DTYPE int64), never via a text/binary heuristic, so a
    binary file whose header byte happens to be an ASCII digit (e.g. nClusters=1590 -> leading
    byte 0x36 '6') is never mis-parsed as text.

    The unit of work is the STAGE (the tokens after the electrode: '' = the base over-cluster,
    'refine' = the refined stage, ...), not the individual file -- a stage's res/clu/spk/fet are one
    spike set and must move together.  The base stage is the set `keep` is for: its files at `n_orig`
    are subset to `nkeep`, files already at `nkeep` are left (idempotent).  A STAGED stage that is
    internally consistent at `n_orig` is likewise subset (so a derived stage like 'refine' gets
    deduped too, not just the base).  A staged stage at any other count -- or internally inconsistent
    (e.g. clu at n_orig but spk at a third count, a stale leftover from an earlier extraction) -- is
    a different/broken spike set that CANNOT be subset by `keep`; the WHOLE stage is handled together
    so it is never left half-deduped.  By DEFAULT such a stale stage is quarantined aside as
    <file>.stalebkp (non-destructive; the live group stays consistent and the owning stage regenerates
    it).  Pass stale='error' to hard-fail, or stale='skip'/--no-dedup-strict to leave it.  `keep` is a
    boolean mask or index array over the original n_orig spikes.

    The hierarchy's per-spike atom layer (.clc) is subset with its .clu (a .clp maps atom ids, not
    spikes, and is left as it is); it never decides its stage's fate -- a .clc at another count than
    its stage (an earlier dedup left it behind) is quarantined on its own.  Per-spike sidecars follow
    the base stage: the realign offsets (<base>.offsets.<group>.npy) are subset, and every
    deconvolution manifest and realign pair list of the group (<base>.deconv.*.tsv,
    <base>.realign.*.tsv; rows indexed by spike) is moved aside as <file>.stalebkp -- its indices
    would otherwise name other spikes.  So are Klusters' residual tables of the group (.spkx, .spkr,
    .fetr: KLUSTERS_ROW_TABLES), with a line saying how Klusters rebuilds each.

    `nsamp` is the session's nSamples.  A waveform file under a super-sampled token
    (<base>.spk.standard_U4.<g>) holds factor x nsamp samples per channel and is read that way
    (perspike_row_samples); before 0.67.37 it was read at nsamp, came out at factor x the spike
    count, and was quarantined as stale while its .fet / .clu / tick .res were subset.  The EAP
    membership table (<base>.eap.<g>[.<stage>], one row per spike) is subset with its stage.

    Two refusals, before anything is written:
      - a Klusters working copy (<file>.pending) of the group exists: Klusters has the session
        open, or left the copies after a crash.  Subsetting under it would desynchronise both;
      - with stale='error', a binary group file of a type this sweep does not know (neither in
        PER_SPIKE_TYPES nor in NOT_PER_SPIKE_TYPES).  By default such files are listed in a
        warning and left: if one of them is per-spike it is now stale.
    Returns (rewritten_paths, skipped:[(path, rows)])."""
    import glob
    import os
    from collections import OrderedDict
    keep = np.asarray(keep)
    nkeep = int(keep.sum()) if keep.dtype == bool else len(keep)
    policy = stale if stale in ("error", "skip", "quarantine") else ("quarantine" if strict else "skip")
    elec = str(elec)
    base = layout_base(base, "spk", elec)                  # the group's directory in a units session
    bname = os.path.basename(base)

    variant_of = {}                                        # path -> its variant token ('' when none)

    def _row_samples(path):                                # a _U<f> waveform file: f x nsamp per channel
        return perspike_row_samples(nsamp, variant_of.get(path, ""))

    def _rows(path, t):                                    # spike-axis length, fixed binary dtype per type
        if t == "res":
            return int(np.fromfile(path, dtype=RES_DTYPE).size)
        if t in ("clu", "clc"):
            return int(max(np.fromfile(path, dtype=CLU_DTYPE).size - 1, 0))
        if t in ("spk", "spkD"):
            return int(open_spk_file(path, _row_samples(path), nchan).shape[0])
        if t == "eap":
            e = read_eap_file(path)
            return int(e["nSpikes"]) if e["ok"] else None
        if t in ("fet", "fetD"):
            f = read_fet_file(path)
            return int(f.n_spikes) if f.ok else None
        return None

    # Two-phase: every subset is first written beside its file (<file>.dedup.tmp) and only when ALL
    # of them succeeded are they moved onto the live files.  A failure (full disk, unreadable file)
    # raises and leaves the group exactly as it was -- never half-deduped, never a file quarantined
    # because its rewrite failed.
    pending = []                                           # (tmp, live path)
    failed = []                                            # (path, error)

    def _subset(path, t):                                  # write the `keep` rows of path to a temp file
        tmp = path + ".dedup.tmp"
        if t == "res":
            write_res_file(tmp, np.fromfile(path, dtype=RES_DTYPE)[keep])
        elif t in ("clu", "clc"):
            raw = np.fromfile(path, dtype=CLU_DTYPE)
            write_clu_file(tmp, raw[1:][keep].astype(np.int64))
        elif t in ("spk", "spkD"):
            write_spk_file(tmp, np.asarray(open_spk_file(path, _row_samples(path), nchan)[keep]))
        elif t == "eap":
            e = read_eap_file(path)
            write_eap_file(tmp, e["cells"][keep], e["group"], e["flags"])
        elif t in ("fet", "fetD"):
            write_fet_file(tmp, read_fet_file(path).values[keep])
        pending.append((tmp, path))

    def _try_subset(path, t):
        try:
            _subset(path, t)
            return True
        except Exception as e:  # noqa: BLE001 -- collected and raised below, after cleaning up
            failed.append((path, e))
            return False

    # ── group live per-spike files by stage (variant before the electrode is ignored: standard
    #    and stderiv are the same spike set per stage) ──
    stages = OrderedDict()                                 # stage_tuple -> [(path, type)]
    excluded = 0
    seen = set()
    working = []                                           # <file>.pending: Klusters' working copies
    for t in types:
        for path in sorted(glob.glob(f"{glob.escape(base)}.{t}.*")):
            tail = os.path.basename(path)[len(bname) + 1:].split(".")  # <type>[.<variant>].<elec>[.<stage>]
            if not tail or tail[0] != t:
                continue
            # the electrode is the first all-digit token (variants are non-numeric); everything
            # after it is the stage.  Require an EXACT group match so group 5 never picks up 15.
            ei = next((i for i in range(1, len(tail)) if tail[i].isdigit()), None)
            if ei is None or tail[ei] != elec:
                continue
            stage = tail[ei + 1:]
            if "pending" in stage:
                working.append(path)                       # a Klusters working copy: refused below
                continue
            variant_of[path] = ".".join(tail[1:ei])
            if not _is_live_perspike(stage):
                excluded += 1                              # backup / fragment / sidecar -- never touch
                continue
            if path in seen:
                continue
            seen.add(path)
            stages.setdefault(tuple(stage), []).append((path, t))

    if working:
        names = ", ".join(os.path.basename(p) for p in sorted(working))
        raise RuntimeError(
            f"dedup: group {elec} left unchanged -- Klusters working copies exist ({names}). Save and "
            f"close the session in Klusters first; if Klusters is not running they are left from a "
            f"crash: reopen the session to recover them, or remove them.")

    # Binary group files of a type this sweep does not know: one of them may be per-spike.
    unknown = []
    known = set(types) | set(PER_SPIKE_TYPES) | NOT_PER_SPIKE_TYPES | _SWEEP_NAMED_TYPES
    for path in sorted(glob.glob(f"{glob.escape(base)}.*")):
        tail = os.path.basename(path)[len(bname) + 1:].split(".")
        if len(tail) < 2 or tail[0] in known or tail[-1] in _NOT_DATA_SUFFIX:
            continue
        ei = next((i for i in range(1, len(tail)) if tail[i].isdigit()), None)
        if ei is None or tail[ei] != elec or not _is_live_perspike(tail[ei + 1:]):
            continue
        unknown.append(path)
    if unknown and policy == "error":
        names = ", ".join(os.path.basename(p) for p in unknown)
        raise RuntimeError(
            f"dedup: group {elec} left unchanged -- {len(unknown)} file(s) of a type the dedup does not "
            f"know: {names}. If a type is per-spike it must be subset with the group (neuro_io."
            f"PER_SPIKE_TYPES); if not, add it to NOT_PER_SPIKE_TYPES.")

    rewritten = []
    base_changed = False                                   # the base spike set was subset by THIS call
    done = []                                              # already at the deduped count (idempotent)
    orphans = []                                           # whole stale/inconsistent stages, file by file
    for stage, files in stages.items():
        counts = {}
        for path, t in files:
            try:
                counts[(path, t)] = _rows(path, t)
            except Exception as e:  # noqa: BLE001 -- a single unreadable file marks its stage stale, not aborts
                counts[(path, t)] = f"error: {e}"
        vals = set(counts.values())
        is_base = (len(stage) == 0)
        if is_base:
            # the base stage is the set `keep` is for; subset its n_orig files, leave nkeep, orphan the rest
            for (path, t), c in counts.items():
                if c == n_orig:
                    if _try_subset(path, t):
                        rewritten.append(path); base_changed = True
                elif c == nkeep:
                    done.append((path, c))
                else:
                    orphans.append((path, c))
        else:
            # The atom layer (.clc) follows its stage but never decides it: a dedup before 0.51 subset
            # the stage's .clu and left its .clc at the old count, and that must not quarantine a live
            # stage.  A .clc at any other count than its stage is stale on its own.
            core = {k: c for k, c in counts.items() if k[1] != "clc"} or counts
            atoms = {k: c for k, c in counts.items() if k[1] == "clc" and k not in core}
            vals = set(core.values())
            if vals == {n_orig}:
                for (path, t), _c in core.items():          # consistent derived stage -> dedup it too
                    if _try_subset(path, t):
                        rewritten.append(path)
            elif vals == {nkeep}:
                done.extend((path, c) for (path, t), c in core.items())
            else:                                          # stale / inconsistent stage -> whole stage as a unit
                orphans.extend((path, c) for (path, t), c in counts.items())
                continue
            for (path, t), c in atoms.items():
                if c == n_orig and vals == {n_orig}:
                    if _try_subset(path, t):
                        rewritten.append(path)
                elif c == nkeep and vals == {nkeep}:
                    done.append((path, c))
                else:
                    orphans.append((path, c))

    # per-spike sidecars of the base spike set (named outside the type grammar above)
    off = f"{base}.offsets.{elec}.npy"
    if base_changed and not failed and os.path.exists(off):
        try:
            o = np.load(off)
            if o.shape[0] == n_orig:
                with atomic_write(off + ".dedup.tmp") as fh:
                    np.save(fh, o[keep])
                pending.append((off + ".dedup.tmp", off)); rewritten.append(off)
        except Exception as e:  # noqa: BLE001
            failed.append((off, e))
    def _drop_pending():
        for tmp, _ in pending:
            with contextlib.suppress(OSError):
                os.remove(tmp)
    if failed:
        _drop_pending()
        names = "; ".join(f"{os.path.basename(p)}: {e}" for p, e in failed)
        raise RuntimeError(f"dedup: group {elec} left unchanged -- could not write the deduped copy of "
                           f"{len(failed)} file(s): {names}")
    if orphans and policy == "error":                      # refuse BEFORE anything is committed
        _drop_pending()
        names = ", ".join(os.path.basename(p) for p, _ in orphans)
        raise RuntimeError(
            f"dedup: {len(orphans)} live per-spike file(s) of group {elec} are misaligned "
            f"(rows != {n_orig} and != {nkeep}) and cannot be subset by the keep-mask: {names}. "
            f"These are stale from an earlier run -- regenerate, remove, or quarantine them and re-run "
            f"(--dedup-stale quarantine moves them aside as <file>.stalebkp; --no-dedup-strict skips them).")
    # commit with rollback: move every live file aside (<file>.dedup.old), then the subsets in, then drop
    # the old copies.  A rename that fails (on Windows a file another handle maps cannot be renamed) puts
    # every file back, so the group is never left half-deduped.
    aside = []
    try:
        for _tmp, path in pending:
            os.replace(path, path + ".dedup.old"); aside.append(path)
        for tmp, path in pending:
            os.replace(tmp, path)
    except OSError as e:
        for path in aside:
            with contextlib.suppress(OSError):
                os.replace(path + ".dedup.old", path)
        _drop_pending()
        raise RuntimeError(f"dedup: group {elec} left unchanged -- could not move the deduped files in "
                           f"({e}); close other programs holding them (Klusters, a memmap) and re-run") from None
    for path in aside:
        with contextlib.suppress(OSError):                 # a mapped old copy stays; it is never read
            os.remove(path + ".dedup.old")
    if base_changed:
        for kind, how in (("deconv", "re-run fiber-session --deconv to regenerate"),
                          ("realign", "fiber-realign --check lists the pairs again")):
            for man in sorted(glob.glob(f"{glob.escape(base)}.{kind}.*.tsv")):
                toks = os.path.basename(man)[len(bname) + 1:-len(".tsv")].split(".")  # <kind>[.<variant>].<elec>[...]
                ei = next((i for i in range(1, len(toks)) if toks[i].isdigit()), None)
                if ei is None or toks[ei] != elec:
                    continue
                os.replace(man, man + ".stalebkp")
                if verbose:
                    print(f"dedup: {os.path.basename(man)} indexes the old spike set -> "
                          f"{os.path.basename(man)}.stalebkp ({how})")
        # A sparse .spkc names spike ROWS: after the subset every one of the group's is stale.
        for sp in sorted(glob.glob(f"{glob.escape(base)}.spkc.*")):
            if sp.endswith((".stalebkp", ".dedup.old")):
                continue
            toks = os.path.basename(sp)[len(bname) + 1:].split(".")      # spkc[.<variant>].<elec>[.<stage>]
            ei = next((i for i in range(1, len(toks)) if toks[i].isdigit()), None)
            if ei is None or toks[ei] != elec:
                continue
            # A file over the old spike set follows it: the records of the rows kept, under their
            # new row numbers (a record is a row's own corrected waveform, so it stays right when
            # other rows go).  Anything else -- another count, unreadable -- is moved aside.
            d = read_spkc_file(sp)
            if d["ok"] and d["nSpikes"] == n_orig:
                try:
                    mask = np.asarray(keep) if np.asarray(keep).dtype == bool else np.isin(np.arange(n_orig), keep)
                    kept = np.flatnonzero(mask[d["rows"]])
                    new_row = np.cumsum(mask, dtype=np.int64) - 1
                    write_spkc_file(sp, new_row[d["rows"][kept]], d["waves"][kept], nkeep,   # atomic
                                    group=d["group"], flags=d["flags"])
                    rewritten.append(sp)
                    if verbose:
                        print(f"dedup: {os.path.basename(sp)}: {kept.size} of {d['rows'].size} corrected "
                              f"row(s) kept, renumbered")
                    continue
                except Exception as e:  # noqa: BLE001
                    if verbose:
                        print(f"dedup: {os.path.basename(sp)} could not be renumbered ({e})")
            os.replace(sp, sp + ".stalebkp")
            if verbose:
                print(f"dedup: {os.path.basename(sp)} names rows of another spike set -> "
                      f"{os.path.basename(sp)}.stalebkp (fiber-spkc rebuilds it)")
        # Klusters' residual tables name .spk rows too (and .spkr its twins, .spkx its sources);
        # fiber-kit does not write them, so the group's are moved aside for Klusters to rebuild.
        for kind, how in KLUSTERS_ROW_TABLES.items():
            for rt in sorted(glob.glob(f"{glob.escape(base)}.{kind}.*")):
                if rt.endswith((".stalebkp", ".dedup.old")):
                    continue
                toks = os.path.basename(rt)[len(bname) + 1:].split(".")  # <kind>.<method>.<elec>[.<stage>]
                ei = next((i for i in range(1, len(toks)) if toks[i].isdigit()), None)
                if ei is None or toks[ei] != elec:
                    continue
                os.replace(rt, rt + ".stalebkp")
                print(f"dedup: {os.path.basename(rt)} names rows of the old spike set -> "
                      f"{os.path.basename(rt)}.stalebkp ({how})")

    if verbose:
        if rewritten:
            print(f"dedup: rewrote {len(rewritten)} group file(s) to {nkeep} spikes: "
                  + ", ".join(os.path.basename(p) for p in rewritten))
        for p, c in done:
            print(f"dedup: already deduped, left {os.path.basename(p)} (rows={c})")
        if excluded:
            print(f"dedup: left {excluded} backup/fragment/sidecar file(s) untouched")
    if unknown and rewritten:                              # said even when not verbose: it may be data loss
        print(f"dedup: WARNING -- {len(unknown)} file(s) of group {elec} are of a type the dedup does not "
              f"know and were left as they are: " + ", ".join(os.path.basename(p) for p in unknown)
              + ". Any of them that holds one row per spike, or indexes spikes by row, is now stale.",
              file=sys.stderr)
    # stale stages: their rows do not correspond 1:1 to this spike set, so they cannot be subset by `keep`.
    if orphans and policy == "quarantine":
        moved = []
        for p, c in orphans:
            dst = p + ".stalebkp"                 # excluded from _is_live_perspike(): never re-globbed live
            try:
                os.replace(p, dst)
            except OSError as e:
                raise RuntimeError(f"dedup: could not quarantine stale {os.path.basename(p)}: {e} "
                                   f"(would otherwise leave group {elec} half-deduped)") from e
            moved.append((dst, c))
        if verbose:
            for dst, c in moved:
                print(f"dedup: quarantined stale {os.path.basename(dst)[:-9]} (rows={c}) "
                      f"-> {os.path.basename(dst)}")
        orphans = []
    elif verbose:
        for p, c in orphans:
            print(f"dedup: STALE/misaligned {os.path.basename(p)} (rows={c}, expected {n_orig} or {nkeep})")
    return rewritten, done + orphans


# ── .dat / .fil / .lfp (interleaved int16) ───────────────────────────────────
def session_rates(yaml_path):
    """nChannels and the two sampling rates, from the session yaml.

    Needed to turn a .res timestamp into an index in an LFP file, and to pass the
    right nChannels to neurosuite-3's process_extractchannels.  Reading them here
    rather than retyping them is the point: a wrong nChannels does not fail, it
    shears the interleave.
    """
    import yaml as _yaml
    d = _yaml.safe_load(Path(yaml_path).read_text())
    acq = d.get("acquisitionSystem", {})
    fp = d.get("fieldPotentials", {})
    return dict(n_channels=int(acq["nChannels"]),
                sampling_rate=float(acq["samplingRate"]),
                lfp_rate=float(fp.get("lfpSamplingRate", 0)) or None,
                n_bits=int(acq.get("nBits", 16)))


def lfp_index(res, sampling_rate, lfp_rate, first_record=0):
    """Map .res timestamps (acquisition samples) to LFP sample indices.

    first_record is in the OUTPUT file's own samples, not acquisition samples:
    `process_extractchannels -s N` on a .lfp counts LFP records, so the offset is
    subtracted after the rate conversion, never scaled by it.  Scaling it was the
    first version and it is wrong by the rate ratio -- 26x here, which is large
    enough to be obvious in a spike-triggered average and invisible in a spot
    check of one timestamp.
    """
    idx = np.rint(np.asarray(res, np.float64) * (float(lfp_rate) / float(sampling_rate)))
    return (idx - float(first_record)).astype(np.int64)


def open_signal(path, nchan, mode="r"):
    """Memmap an interleaved int16 wideband/LFP file as (nSamples, nchan).
    Used for .fil/.dat baseline reads (neurofileio::readDatWindow analogue)."""
    return np.memmap(path, dtype=SPK_DTYPE, mode=mode).reshape(-1, nchan)


# ── .fibers.<method>.<elec> (dotted-variant npz) ─────────────────────────────

# ── the clu-resolution preamble, once ────────────────────────────────────────
def add_clu_args(ap, *, method_default="stderiv", stage_default="refine",
                 stage_dest="variant", stage_alias="--variant", in_clu=True,
                 method_help=None, stage_help=None, in_clu_help=None):
    """Declare the three flags every clu-consuming stage needs.

    Nineteen stages were declaring --clu-method / --clu-stage / --in-clu by hand
    and then repeating the same four-line resolution below.  That duplication is
    what let the two --variant conventions diverge in the first place: with the
    names, aliases and dests fixed in one place they could not have disagreed.
    Mirrors session_yaml.add_session_args, which already does this for the
    session flags.

    Note --variant aliases the STAGE here, not the method: that is the legacy
    spelling these stages shipped with, and moving it would break every existing
    invocation.  New stages should pass stage_alias=None and use --clu-stage.

    @param stage_dest  attribute the stage tag lands on; "variant" for the
                       existing stages, which read a.variant throughout.
    """
    ap.add_argument("--clu-method", default=method_default,
                    help=method_help or "method the clu stems from: "
                                        "standard | stderiv | stderiv_C5")
    stage_flags = ["--clu-stage"] + ([stage_alias] if stage_alias else [])
    ap.add_argument(*stage_flags, dest=stage_dest, default=stage_default,
                    help=stage_help or "post-fiber stage tag at the end of the .clu name")
    if in_clu:
        ap.add_argument("--in-clu", default=None,
                        help=in_clu_help or "explicit .clu path, overriding "
                                            "--clu-method/--clu-stage")


def resolve_clu(a, base, elec, n_spikes=None, *, stage_dest="variant"):
    """Read the clu a stage was pointed at: --in-clu if given, else the
    method/stage pair.  Returns (n_clusters, labels).

    The explicit path wins because it is the escape hatch for a file that does
    not follow the naming; everything else goes through the method-pinned
    read_clu_at, which refuses rather than guessing and now names the tokens
    present when it misses.
    """
    in_clu = getattr(a, "in_clu", None)
    if in_clu:
        return read_clu_file(in_clu, n_spikes=n_spikes)
    return read_clu_at(base, elec, variant=a.clu_method,
                       tag=getattr(a, stage_dest), n_spikes=n_spikes)

def fibers_path(base, method, elec, stage=""):
    """Path of the per-(chunk,fiber) geometry table, in the canonical form
    <base>.fibers.<method>.<group>[.<stage>].

    `method` is the operation the table's clusters stem from (standard | stderiv |
    stderiv_C5) and occupies the slot BEFORE the group; `stage` is the post-fiber
    tag and follows the group.  Built through session_path so this file obeys the
    same two-slot rule as .clu/.fet/.spk rather than a private one.

    The stage slot exists because both writers of this file were previously
    squeezing two different things into `method`: fiber_session passed the real
    method ('stderiv'), while fiber_stats passed its clu STAGE ('refine') and so
    produced <base>.fibers.refine.<group> -- a stage sitting in the method slot,
    and a name fiber_session's could never be matched against.
    """
    return session_path(base, "fibers", elec, variant=method, tag=stage)



# ── the databank layout: WHICH DIRECTORY a session's files are in ────────────
#
# Mirror of neurosuite-3's databank.hpp (and ndm_resolve_io's Session): the session YAML
# names the layout, ``databank: {layout: units, version: 1}``; without the key a session
# is flat, version 1 (neurosuite-3 doc/ndmanager-plugins/formats/databank.md).
#
#   flat  1   <session dir>/<session>.<type>.<method>.<group>
#   units 1   <session dir>/units/probe_<PPPP>/spk_group_<GGGG>/<session>.<type>.<method>.<group>
#             PPPP = the group's probe id + 1, GGGG = the spike group, 4 digits at least.
#
# Session-wide files (.dat .fil .yaml .nrs ...) stay in the session directory.  The path
# functions above take the session base and find the group's directory themselves
# (layout_base); a tool that builds a group file's name by hand asks layout_base() for its base.
# test/databank_vectors.tsv (shared byte for byte with neurosuite-3) holds it to the same
# answers: test_databank_conformance.py.

DATABANK_KEY = "databank"
Databank = namedtuple("Databank", "layout version present ok")
_PER_GROUP_TYPES = _SHARED_TYPES | _METHOD_SPECIFIC_TYPES
_WORKING_SUFFIXES = (".pending.sync", ".pending.tmp", ".pending", ".saving")


def strip_working_suffix(path):
    """The file a Klusters working copy or staging file stands for (custody.hpp)."""
    for suf in _WORKING_SUFFIXES:
        if len(path) > len(suf) and path.endswith(suf):
            return path[:-len(suf)]
    return path


def _digits(s):
    return bool(s) and all("0" <= c <= "9" for c in s)


_Anchor = namedtuple("_Anchor", "base type method group suffix ok")


def _parse_anchor(path):
    """<base>.<type>[.<method>].<group>[.<suffix>] (custody.hpp parseAnchor)."""
    p = os.path.basename(path).split(".")
    known = _PER_GROUP_TYPES | _SESSION_WIDE_TYPES
    ti = next((i for i in range(len(p) - 2, 0, -1) if p[i] in known), -1)
    if ti < 0:
        return _Anchor("", "", "", -1, "", False)
    idx, method = ti + 1, ""
    if idx < len(p) and not _digits(p[idx]):
        method, idx = p[idx], idx + 1
    if idx >= len(p) or not _digits(p[idx]) or len(p[idx]) > 9:
        return _Anchor(".".join(p[:ti]), p[ti], method, -1, "", False)
    return _Anchor(".".join(p[:ti]), p[ti], method, int(p[idx]), ".".join(p[idx + 1:]), True)


def _databank_of(doc):
    if not isinstance(doc, dict) or DATABANK_KEY not in doc:
        return Databank("flat", 1, False, True)
    v = doc[DATABANK_KEY]
    if not isinstance(v, dict):
        return Databank("flat", 1, True, False)
    layout, version, ok, saw_layout, saw_version = "flat", 1, True, False, False
    if v.get("layout") is not None:
        layout, saw_layout = str(v["layout"]), True
    if "version" in v:
        ver = v["version"]
        if isinstance(ver, int) and not isinstance(ver, bool) and ver >= 0:
            version, saw_version = ver, True
        elif isinstance(ver, str) and _digits(ver) and len(ver) <= 9:
            version, saw_version = int(ver), True
        else:
            ok = False
    if not saw_layout or not saw_version or not layout:
        ok = False
    return Databank(layout, version, True, ok)


def read_databank_text(text):
    """The databank key of a session YAML's text."""
    import yaml
    try:
        doc = yaml.safe_load(text) if text.strip() else None
    except yaml.YAMLError:
        return Databank("flat", 1, False, False)
    return _databank_of(doc)


def read_databank(yaml_path):
    if not os.path.isfile(yaml_path):
        return Databank("flat", 1, False, True)
    with open(yaml_path, encoding="utf-8") as fh:
        return read_databank_text(fh.read())


def databank_line(layout, version):
    """The key as the session YAML writers put it."""
    return "%s: {layout: %s, version: %d}" % (DATABANK_KEY, layout, version)


def set_databank_text(text, layout, version):
    """The YAML text with its databank key set to ``layout``/``version``: the key it has
    (flow form, or block form with its indented lines) replaced in place, else one line
    added at the top; the rest of the text as it is.  Mirror of ndm_resolve_io's."""
    lines = text.split("\n")
    out, i, placed = [], 0, False
    new = databank_line(layout, version)
    while i < len(lines):
        if lines[i].startswith(DATABANK_KEY + ":"):
            i += 1
            while i < len(lines) and lines[i][:1] in (" ", "\t"):
                i += 1
            if not placed:
                out.append(new)
                placed = True
            continue
        out.append(lines[i])
        i += 1
    if not placed:
        out.insert(0, new)
    return "\n".join(out)


def write_flat_copy(src, dst):
    """A copy of the session YAML ``src`` at ``dst`` that names the flat layout: for a
    session of its own whose files are all beside its YAML (a sub-session, a workspace)."""
    with open(src, encoding="utf-8") as fh:
        text = fh.read()
    tmp = dst + ".nstmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(set_databank_text(text, "flat", 1))
    os.replace(tmp, dst)


def _numbered(name, prefix):
    if len(name) < len(prefix) + 4 or not name.startswith(prefix):
        return -1
    d = name[len(prefix):]
    return int(d) if _digits(d) and len(d) <= 9 else -1


def _parent(d):
    return os.path.dirname(d) or "."


class FlatLayout:
    name, version = "flat", 1

    def group_dir(self, group, probe_id):
        return ""

    def existing_group_dirs(self, session_dir, group):
        return [""]

    def session_dir_of(self, d):
        return d


class UnitsLayout:
    name, version = "units", 1

    def group_dir(self, group, probe_id):
        return "units/probe_%04d/spk_group_%04d" % (max(int(probe_id), 0) + 1, max(int(group), 0))

    def existing_group_dirs(self, session_dir, group):
        out = []
        units = os.path.join(session_dir, "units")
        for probe in (os.listdir(units) if os.path.isdir(units) else []):
            pd = os.path.join(units, probe)
            if _numbered(probe, "probe_") < 1 or not os.path.isdir(pd):
                continue
            for leaf in os.listdir(pd):
                if _numbered(leaf, "spk_group_") == group and os.path.isdir(os.path.join(pd, leaf)):
                    out.append("units/%s/%s" % (probe, leaf))
        return sorted(out)

    def session_dir_of(self, d):
        probe_dir = _parent(d)
        units_dir = _parent(probe_dir)
        if (_numbered(os.path.basename(d), "spk_group_") < 0 or _numbered(os.path.basename(probe_dir), "probe_") < 1
                or os.path.basename(units_dir) != "units"):
            return None
        return _parent(units_dir)


_LAYOUTS = {("flat", 1): FlatLayout, ("units", 1): UnitsLayout}


def make_layout(name, version):
    """The layout called ``name`` at ``version``; None when not known here."""
    cls = _LAYOUTS.get((name, version))
    return cls() if cls else None


def probes_from_yaml(doc):
    """{spike group: probe id} from a session YAML document (as neurosuite-3's reader:
    probeId an int or a rounded number, else 0)."""
    out = {}
    try:
        groups = (doc or {}).get("spikeDetection", {}).get("channelGroups") or []
    except AttributeError:
        return out
    for i, g in enumerate(groups, 1):
        pid = g.get("probeId", 0) if isinstance(g, dict) else 0
        if isinstance(pid, bool) or not isinstance(pid, (int, float)) or pid != pid or abs(pid) >= 2.0e9:
            pid = 0
        out[i] = int(round(pid))
    return out


def _join(a, b):
    if not b:
        return a
    if not a or a == ".":
        return b
    return a.rstrip("/") + "/" + b


class Session:
    """Where one session's files are: its directory, name and layout."""

    def __init__(self, dir_, name, layout=None):
        self.dir = dir_
        self.name = name
        self.layout = layout or FlatLayout()
        self.ok = True
        self.problem = ""
        self.probe_of_group = {}

    def base(self):
        """<dir>/<name>: the base of the session-wide files."""
        return _join(self.dir, self.name)

    def yaml_path(self):
        return self.base() + ".yaml"

    def group_dir_rel(self, group):
        if group in self.probe_of_group:
            return self.layout.group_dir(group, self.probe_of_group[group])
        there = self.layout.existing_group_dirs(self.dir, group)
        return there[0] if there else self.layout.group_dir(group, 0)

    def group_dir(self, group):
        return _join(self.dir, self.group_dir_rel(group))

    def group_base(self, group):
        """What the functions above want as the base of group ``group``'s files."""
        return _join(self.group_dir(group), self.name)

    def base_for(self, type_, group):
        return self.base() if type_ in _SESSION_WIDE_TYPES else self.group_base(group)

    def ensure_group_dir(self, group):
        os.makedirs(self.group_dir(group), exist_ok=True)
        return os.path.isdir(self.group_dir(group))

    def path(self, type_, group, variant="", tag=""):
        """session_path() in the session's layout."""
        return session_path(self.group_base(group), type_, group, variant=variant, tag=tag)

    def resolve(self, type_, group, method):
        return resolve(self.base_for(type_, group), type_, group, method)

    def resolve_any(self, type_, group, preferred=""):
        return resolve_any(self.base_for(type_, group), type_, group, preferred)

    def supersampled_res(self, group, factor, preferred=""):
        return supersampled_res(self.group_base(group), group, factor, preferred)


def _apply_databank(s, d):
    if not d.ok:
        s.ok, s.problem = False, "the session's databank key is not understood"
        return
    layout = make_layout(d.layout, d.version)
    if layout is None:
        s.ok = False
        s.problem = "databank layout '%s' version %d is not known to this program" % (d.layout, d.version)
        return
    s.layout = layout


def _load_yaml(path):
    import yaml
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None, ""
    try:
        return (yaml.safe_load(text) if text.strip() else None), text
    except yaml.YAMLError:
        return None, text


def session_of_base(base, read_probes=True):
    """The session whose base is ``base`` (<session dir>/<session>): its layout and (with
    read_probes) each spike group's probe from <base>.yaml."""
    s = Session(os.path.dirname(base) or ".", os.path.basename(base))
    if os.path.isfile(s.yaml_path()):
        doc, text = _load_yaml(s.yaml_path())
        _apply_databank(s, read_databank_text(text))
        if read_probes:
            s.probe_of_group = probes_from_yaml(doc)
    return s


def locate_session(path, read_probes=True):
    """The session a file belongs to: a group's file in any layout, or a session-wide one."""
    p = strip_working_suffix(path)
    d = os.path.dirname(p) or "."
    a = _parse_anchor(p)
    if a.ok:
        name = a.base
    else:
        name = os.path.basename(p)
        if name.rfind(".") > 0:
            name = name[:name.rfind(".")]
    s = Session(d, name)
    # a session YAML beside the file: its directory is the session's (no layout keeps the YAML
    # in a group directory -- a sub-session or a copy there is a session of its own)
    for layout in ([] if os.path.isfile(os.path.join(d, name + ".yaml")) else
                    (UnitsLayout(), FlatLayout())):   # most specific first
        sd = layout.session_dir_of(d)
        if sd is not None:
            s.dir, s.layout = sd, layout
            break
    if os.path.isfile(s.yaml_path()):
        doc, text = _load_yaml(s.yaml_path())
        db = read_databank_text(text)
        if db.present or s.layout.name == "flat":
            _apply_databank(s, db)
        if read_probes:
            s.probe_of_group = probes_from_yaml(doc)
    return s


def is_session_type_for_layout(type_):
    """The session's own types, which stay in the session directory in every layout: the
    session-wide ones, .yml, the probes' geometry (.probe.<id>.probe), NeuroScope's events,
    ndm_extractemg's per-probe .emg.<id>."""
    return type_ in (_SESSION_WIDE_TYPES | {"yml", "probe", "evt", "emg"})


def is_session_method_for_layout(method):
    """A method whose files are the session's whatever their type: emg (.res.emg.<probe>)."""
    return method == "emg"


def group_of_file(file_name, name):
    """The spike group of the file named ``file_name`` in session ``name``, or -1: it is the
    group's when named <name>.<type>[.<method>...].<g>[.<stage>...] -- the type starting with a
    letter and not one of the session's own, the first all-digit token after it the group.
    Custody's types and the writers' own (.shadowmark, .strip, .wti, .eap, ...) alike."""
    fn = strip_working_suffix(file_name)
    if not name or len(fn) <= len(name) + 1 or not fn.startswith(name + "."):
        return -1
    parts = fn[len(name) + 1:].split(".")
    if len(parts) < 2 or not parts[0] or not parts[0][0].isalpha() or not parts[0][0].isascii() \
            or is_session_type_for_layout(parts[0]) or is_session_method_for_layout(parts[1]):
        return -1
    for p in parts[1:]:
        if _digits(p) and len(p) <= 9:
            return int(p)
    return -1


def _group_files_in(d, name, group=None):
    out = []
    for n in (os.listdir(d or ".") if os.path.isdir(d or ".") else []):
        full = os.path.join(d or ".", n)
        if not os.path.isfile(full):
            continue
        g = group_of_file(n, name)
        if g >= 0 and (group is None or g == group):
            out.append(full)
    return sorted(out)


def group_files(session, group):
    """Every file of group ``group`` in its directory, working copies and stages included,
    sorted (full paths)."""
    return _group_files_in(session.group_dir(group), session.name, group)


def flat_group_files_exist(d, name):
    """True when ``d`` holds a group file of session ``name`` in the flat layout: a NEW
    session YAML written there names the flat layout."""
    return bool(_group_files_in(d, name))
