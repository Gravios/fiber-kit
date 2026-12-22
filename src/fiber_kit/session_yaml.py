# ════════════════════════════════════════════════════════════════════════════
#  session_yaml.py  —  read a neurosuite-3 SESSION.yaml so the CLIs only need
#  <script> <session> <group>.  Mirrors the ndmanager-plugins convention:
#  group is 1-based on the command line and indexes spikeDetection.channelGroups
#  at [group-1]; acquisitionSystem gives nChannels / samplingRate.
#
#  Search order for <session>.yaml (per the project layout SESSION/SESSION.yaml):
#    1. <session>.yaml / .yml                 (working directory)
#    2. <session>/<basename>.yaml / .yml      (session folder)
#    3. <session> itself, if it ends in .yaml/.yml
#  The binary files (.res/.spkD/.fil) are taken from the YAML's own location:
#  base = <yaml path without extension>, so files resolve as base.res.<group> etc.
# ════════════════════════════════════════════════════════════════════════════
import os
from dataclasses import dataclass, fields as _dc_fields

# parameters.version of the session YAMLs this code is written against (the
# version neurosuite-3 writes); contract.yaml `session_schema`.  1.1: the databank
# key names the directory layout of the session's files (neuro_io.Session).
SESSION_SCHEMA = "1.1"

_LP = "\u25b8 session"
def _log(m=""): print(f"{_LP} \u00b7 {m}" if m else _LP)
def _det(k, v, w=9): print(f"{' ' * (len(_LP) + 3)}{k:<{w}} {v}")


def find_session_yaml(session):
    """Return the path to <session>.yaml (or .yml), or None if not found."""
    s = session.rstrip("/")
    if s.endswith((".yaml", ".yml")) and os.path.isfile(s):
        return s
    stem = s[:-5] if s.endswith(".yaml") else (s[:-4] if s.endswith(".yml") else s)
    name = os.path.basename(stem)
    cands = [f"{stem}.yaml", f"{stem}.yml",
             os.path.join(stem, f"{name}.yaml"), os.path.join(stem, f"{name}.yml")]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def _safe_load(path):
    try:
        import yaml
    except ImportError as e:
        raise SystemExit("session YAML support needs PyYAML — `pip install pyyaml` "
                         "(or pass --channels/--ntotal/--sr manually).") from e
    with open(path) as f:
        return yaml.safe_load(f)


_PROBE_KEYS = ("probeFile", "probeFiles", "probe", "probeFileName", "probefile", "probes")


def probe_files(doc, yaml_dir, group=None):
    """Resolve the NeuroSuite .probe file path(s) named by a session YAML.

    Searches, in order: top-level probeFile/probeFiles/probe/...; the 'files',
    'general', 'spikeDetection' and 'acquisitionSystem' sub-sections; and the
    per-group entry spikeDetection.channelGroups[group-1].probe.  A value may be a
    single path or a list; relative paths resolve against the YAML's directory.
    Returns a (de-duplicated, order-preserving) list of paths, or [] if none."""
    found = []

    def collect(v):
        if v is None:
            return
        for item in (v if isinstance(v, (list, tuple)) else [v]):
            if isinstance(item, str) and item:
                found.append(item)

    for k in _PROBE_KEYS:
        collect(doc.get(k))
    for sect in ("files", "general", "spikeDetection", "acquisitionSystem"):
        d = doc.get(sect) or {}
        if isinstance(d, dict):
            for k in _PROBE_KEYS:
                collect(d.get(k))
    if group is not None:
        groups = (doc.get("spikeDetection", {}) or {}).get("channelGroups", []) or []
        if 1 <= group <= len(groups):
            for k in _PROBE_KEYS:
                collect((groups[group - 1] or {}).get(k))
    # the canonical ndmanager 'probes:' list: one entry per probe, each with a
    # probeFile; concatenate in channelOffset order so load_geometry's global table
    # lines up with global channel ids (probe 0 @ offset 0, probe 1 @ offset 64, ...)
    probes = doc.get("probes")
    if isinstance(probes, list):
        entries = [p for p in probes if isinstance(p, dict) and p.get("probeFile")]
        entries.sort(key=lambda p: p.get("channelOffset", 0))
        for p in entries:
            collect(p["probeFile"])

    roots = [yaml_dir]
    plp = doc.get("probeLibraryPath")
    if isinstance(plp, str) and plp:
        roots.append(os.path.expanduser(plp))                # ndmanager probe library
    out, seen = [], set()
    for p in found:
        if os.path.isabs(p):
            rp = p
        else:
            rp = next((c for c in (os.path.normpath(os.path.join(r, p)) for r in roots)
                       if os.path.exists(c)), os.path.normpath(os.path.join(yaml_dir, p)))
        if rp not in seen:
            seen.add(rp); out.append(rp)
    return out


def load_session(session, group, path=None):
    """Parse <session>.yaml for `group` (1-based). Returns a dict with base,
    yaml, group, ntotal, sr, nbits, nchan, channels, nsamp, peak, nfeatures."""
    path = path or find_session_yaml(session)
    if path is None:
        raise FileNotFoundError(f"no <session>.yaml found for '{session}' "
                                f"(looked for {session}.yaml and {session}/{os.path.basename(session)}.yaml)")
    doc = _safe_load(path) or {}
    acq = doc.get("acquisitionSystem", {}) or {}
    groups = (doc.get("spikeDetection", {}) or {}).get("channelGroups", []) or []
    if not (1 <= group <= len(groups)):
        raise ValueError(f"group {group} out of range 1..{len(groups)} in {path}")
    g = groups[group - 1]
    channels = [int(c) for c in g.get("channels", [])]
    if not channels:
        raise ValueError(f"group {group} in {path} has no 'channels'")
    base = path[:-5] if path.endswith(".yaml") else path[:-4]
    probe = probe_files(doc, os.path.dirname(os.path.abspath(path)), group)
    return dict(
        base=base, yaml=path, group=group,
        ntotal=int(acq["nChannels"]) if acq.get("nChannels") is not None else None,
        sr=float(acq["samplingRate"]) if acq.get("samplingRate") is not None else None,
        nbits=int(acq.get("nBits", 16)),
        nchan=len(channels), channels=channels,
        nsamp=int(g["nSamples"]) if g.get("nSamples") is not None else None,
        peak=int(g["peakSampleIndex"]) if g.get("peakSampleIndex") is not None else None,
        nfeatures=int(g["nFeatures"]) if g.get("nFeatures") is not None else None,
        # Optional per-group custom spatial-derivative pattern for the stderiv
        # pipeline: "a-b,c-d,..." (order 4, single partner) or "a-b+c+d,..."
        # (order 5, reference sets), in group-local 0-based channel positions.
        # Absent on a session that uses a plain spatial-derivative order.
        sdiff_pairs=(str(g["sdiffPairs"]).strip()
                     if g.get("sdiffPairs") not in (None, "") else None),
        probe=probe,
    )


def refractory_period_samples(session, group, sr=None, path=None, default=16):
    """Imposed DETECTION refractory for `group`, in samples, with its source.

    The detector enforces a minimum inter-event interval; sub-floor ISIs are
    duplicate detections, not contamination.  Looks for, in order:
      spikeDetection.channelGroups[group-1].refractoryPeriod  (samples)
      spikeDetection.refractoryPeriod                         (samples)
      channelGroups[group-1].refractoryMs / spikeDetection.refractoryMs (ms -> samples, needs sr)
    falling back to `default` (16 samples ~= 0.49 ms at 32552 Hz).  Returns
    (samples, source) where source is a short provenance string."""
    path = path or find_session_yaml(session)
    if path is None:
        return int(default), "default (no yaml)"
    doc = _safe_load(path) or {}
    sd = doc.get("spikeDetection", {}) or {}
    groups = sd.get("channelGroups", []) or []
    g = groups[group - 1] if (isinstance(groups, list) and 1 <= group <= len(groups)) else {}
    if isinstance(g, dict) and g.get("refractoryPeriod") is not None:
        return int(g["refractoryPeriod"]), "yaml channelGroup.refractoryPeriod"
    if sd.get("refractoryPeriod") is not None:
        return int(sd["refractoryPeriod"]), "yaml spikeDetection.refractoryPeriod"
    ms = None
    if isinstance(g, dict) and g.get("refractoryMs") is not None:
        ms = float(g["refractoryMs"])
    elif sd.get("refractoryMs") is not None:
        ms = float(sd["refractoryMs"])
    if ms is not None and sr:
        return max(1, int(round(ms * sr / 1000.0))), f"yaml refractoryMs={ms}"
    return int(default), "default (not in yaml)"


# Filled from the dataclass itself immediately after the class body.  It used to
# be a hand-written tuple, i.e. a second copy of the field list that had to be
# edited in step with the first -- and was not: adding sdiff_pairs to SessionCfg
# without adding it here would leave cfg["sdiff_pairs"] raising KeyError while
# cfg.sdiff_pairs worked.  Deriving it removes the possibility.
_SESSION_FIELDS = ()


@dataclass
class SessionCfg:
    """Resolved session parameters.  Supports attribute access (cfg.sr) AND the legacy mapping
    access (cfg["sr"], cfg.get("sr")) so existing callers keep working unchanged — but an unknown
    key now raises KeyError instead of silently returning None.  That is the class of bug that let
    fiber_intrachunk read cfg["samplingRate"] / cfg.get("nSamples", 32) undetected (fixed in 0032):
    with this type those mistakes fail loudly at the read."""
    base: object
    yaml: object
    group: object
    channels: object
    ntotal: object
    nchan: object
    nsamp: object
    sr: object
    peak: object
    probe: object
    # Per-group custom spatial-derivative pattern for the stderiv pipeline
    # ("a-b,c-d,..." order 4, "a-b+c+d,..." order 5), or None when the session
    # uses a plain order.  Defaulted so a caller that builds a SessionCfg without
    # it -- and every construction predating fiber_realign's _C re-extraction
    # does -- keeps working.
    sdiff_pairs: object = None

    def __getitem__(self, k):
        if k not in _SESSION_FIELDS:
            raise KeyError(f"SessionCfg has no field {k!r}; valid: {_SESSION_FIELDS}")
        return getattr(self, k)

    def get(self, k, default=None):
        if k not in _SESSION_FIELDS:
            raise KeyError(f"SessionCfg has no field {k!r}; valid: {_SESSION_FIELDS}")
        return getattr(self, k)

    def __contains__(self, k):
        return k in _SESSION_FIELDS

    def keys(self):
        return _SESSION_FIELDS

_SESSION_FIELDS = tuple(f.name for f in _dc_fields(SessionCfg))


def add_session_args(ap, *, positional=True, channels=True, ntotal=True, nsamp=True,
                     nchan=True, sr=True, probe=False, peak=False, nsamp_default=None, sdiff=False):
    """Register the standard <session>.yaml CLI arguments on `ap` so the ~15 tools that resolve a
    session stop hand-rolling (and occasionally mistyping) them.  Pair with resolve_session_params,
    which returns a SessionCfg.  Keyword flags select which overrides to expose; nsamp_default /
    peak / probe cover the documented per-tool variations; sdiff adds --sdiff-pairs for the tools
    that build a noise model in the .spk's waveform space (a _C token needs the pattern)."""
    if positional:
        ap.add_argument("session", help="session basename or folder (finds <session>.yaml)")
        ap.add_argument("group", type=int, help="1-based spike group")
    if channels:
        ap.add_argument("--channels", default=None, help="override: comma-separated physical channels")
    if ntotal:
        ap.add_argument("--ntotal", type=int, default=None, help="override: total channels in the recording")
    if nchan:
        ap.add_argument("--nchan", "--nch", dest="nchan", type=int, default=None,
                        help="override: channels in this group")
    if nsamp:
        ap.add_argument("--nsamp", type=int, default=nsamp_default,
                        help="override: samples per spike (default from YAML)")
    if sr:
        ap.add_argument("--sr", type=float, default=None, help="override: sampling rate")
    if peak:
        ap.add_argument("--peak", type=int, default=16, help="peak sample index within the window")
    if probe:
        ap.add_argument("--probe", nargs="*", default=None, help="probe file(s) for geometry")
    if sdiff:
        ap.add_argument("--sdiff-pairs", default=None,
                        help="override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was "
                             "built with (default from YAML)")
    return ap


def spike_groups(session):
    """The 1-based spike-group ids in <session>.yaml -- one per spikeDetection.channelGroups entry,
    matching the CLI (group g indexes channelGroups[g-1]).  [] if the session has none."""
    path = find_session_yaml(session)
    if not path:
        return []
    doc = _safe_load(path) or {}
    groups = (doc.get("spikeDetection", {}) or {}).get("channelGroups", []) or []
    return list(range(1, len(groups) + 1))


def node_parameters(program):
    """The parameters ndm_start gave this run of `program` (ndm plugin protocol 2): the file
    $NDM_NODE_PARAMS -- "program: <name>", then "<name><TAB><value>" per line -- when it names
    `program`; only values that are set.  {} otherwise."""
    path = os.environ.get("NDM_NODE_PARAMS", "")
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    if not lines or lines[0].strip() != f"program: {program}":
        return {}
    out = {}
    for ln in lines[1:]:
        name, tab, value = ln.partition("\t")
        if tab and name and value != "":
            out[name] = value
    return out


def program_parameters(session, program):
    """Flatten <session>.yaml programs[program].parameters into {name: value}, or {} if absent.
    The ndmanager convention: a program's parameters live in the session parameter file's `programs:` list,
    each entry `{name: <prog>, parameters: [{name, value, status}, ...]}`.  A pipeline node's own values
    (node_parameters, ndm plugin protocol 2) take precedence."""
    out = {}
    path = find_session_yaml(session)
    if path:
        doc = _safe_load(path) or {}
        for entry in (doc.get("programs") or []):
            if isinstance(entry, dict) and entry.get("name") == program:
                for p in (entry.get("parameters") or []):
                    if isinstance(p, dict) and "name" in p:
                        out[p["name"]] = p.get("value")
                break
    out.update(node_parameters(program))
    return out


def _params_sections(path):
    """{program: {name: value}} of a parameters file of ndm_start: sections "program: <name>", then
    "<name><TAB><value>" lines (NDM_NODE_PARAMS has one section, NDM_UPSTREAM_PARAMS one per step type).
    Empty values are not kept: an empty value does not override."""
    out, cur = {}, None
    if not path or not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for ln in fh.read().split("\n"):
            if ln.startswith("program: "):
                cur = out.setdefault(ln[len("program: "):].strip(), {})
                continue
            name, tab, value = ln.partition("\t")
            if cur is not None and tab and name and value != "":
                cur[name] = value
    return out


def upstream_parameters(program):
    """What the step of type `program` BEFORE this one in the running pipeline was given
    ($NDM_UPSTREAM_PARAMS, written by ndm_start).  {} outside a pipeline run."""
    return dict(_params_sections(os.environ.get("NDM_UPSTREAM_PARAMS", "")).get(program, {}))


def find_pipeline_file(session, name=None):
    """The session's pipeline file <session>.ndm.<name>.pipeline (name: $NDM_PIPELINE, else default):
    beside the parameter file, then in the directory named like the session -- ndm_start's order.  For
    a derived session (<root>-e) without one of its own, the root session's.  None when there is none."""
    yp = find_session_yaml(session)
    name = name or os.environ.get("NDM_PIPELINE") or "default"
    stems = []
    if yp is not None:
        stems.append(yp[:-5] if yp.endswith(".yaml") else yp[:-4])
    s = session.rstrip("/")
    for ext in (".yaml", ".yml"):
        if s.endswith(ext):
            s = s[:-len(ext)]
    stems.append(s)
    for st in list(stems):                      # the root of a derived base: <root>-<codes>
        d, b = os.path.split(st)
        if "-" in b:
            stems.append(os.path.join(d, b.rsplit("-", 1)[0]))
    seen = set()
    for st in stems:
        d, b = os.path.split(st)
        for c in (f"{st}.ndm.{name}.pipeline", os.path.join(d, b, f"{b}.ndm.{name}.pipeline")):
            if c not in seen and os.path.isfile(c):
                return c
            seen.add(c)
    return None


def pipeline_parameters(session, program, name=None):
    """What the pipeline's nodes of type `program` are given, read from the pipeline FILE -- for a run
    by hand, outside ndm_start.  Returns (params, conflicts, path):

      params     {name: value} over the enabled nodes of that type; a parameter counts only when every
                 node that sets it sets the same value (ndm_start's rule for two equally near steps),
                 and an empty value does not count;
      conflicts  {name: [values]} of the parameters the nodes disagree on -- not in params;
      path       the pipeline file, or None.
    """
    path = find_pipeline_file(session, name)
    if path is None:
        return {}, {}, None
    doc = _safe_load(path) or {}
    seen = {}
    for n in (doc.get("nodes") or []):
        if not isinstance(n, dict) or n.get("type") != program or not n.get("enabled", True):
            continue
        sets = [n.get("params") or {}] + [r for r in (n.get("rows") or []) if isinstance(r, dict)]
        for ps in sets:
            for k, v in (ps.items() if isinstance(ps, dict) else []):
                if v is None or str(v) == "":
                    continue
                seen.setdefault(str(k), [])
                if str(v) not in seen[str(k)]:
                    seen[str(k)].append(str(v))
    params = {k: v[0] for k, v in seen.items() if len(v) == 1}
    conflicts = {k: v for k, v in seen.items() if len(v) > 1}
    return params, conflicts, path


def effective_parameters(session, program):
    """The parameters of ANOTHER step, `program`, as that step ran or will run: the pipeline's values
    override the session file's.  Lowest to highest:

      1. the session file's `programs:` entry (the plugin's parameters);
      2. the pipeline file's nodes of that type (pipeline_parameters; a run by hand);
      3. $NDM_UPSTREAM_PARAMS, the step of that type before this one (a run under ndm_start);
      4. $NDM_NODE_PARAMS when it names `program` (the step's own node).

    Returns (params, source, conflicts): source[name] says where each value came from ("session file",
    "pipeline <file>", "pipeline, the step before", "this node"); conflicts as pipeline_parameters.
    """
    out, src = {}, {}
    path = find_session_yaml(session)
    if path:
        doc = _safe_load(path) or {}
        for entry in (doc.get("programs") or []):
            if isinstance(entry, dict) and entry.get("name") == program:
                for p in (entry.get("parameters") or []):
                    if isinstance(p, dict) and "name" in p and p.get("value") not in (None, ""):
                        out[p["name"]] = p.get("value"); src[p["name"]] = "session file"
                break
    pp, conflicts, pfile = pipeline_parameters(session, program)
    for k, v in pp.items():
        out[k] = v; src[k] = f"pipeline {os.path.basename(pfile)}"
    for k, v in upstream_parameters(program).items():
        out[k] = v; src[k] = "pipeline, the step before"
        conflicts.pop(k, None)
    for k, v in node_parameters(program).items():
        out[k] = v; src[k] = "this node"
        conflicts.pop(k, None)
    return out, src, conflicts


def pipeline_section(session, stage, program="ndm_fiber-kit"):
    """The <stage>.* slice of programs[program] (stage prefix stripped) -- one pipeline stage's per-session
    knobs.  e.g. programs[ndm_fiber-kit] {intrachunk.gate: cfiber} -> {gate: cfiber}.  {} if absent."""
    flat = program_parameters(session, program)
    pre = stage + "."
    return {k[len(pre):]: v for k, v in flat.items() if isinstance(k, str) and k.startswith(pre)}


def channel_list(channels):
    """[ints] of a --channels value: a sequence of numbers, or a text of numbers and ranges ("40-47", "40,41,44-47")."""
    if not isinstance(channels, str):
        return [int(x) for x in channels]
    out = []
    for part in (p.strip() for p in channels.split(",")):
        if not part:
            continue
        a, dash, b = part.partition("-")
        lo, hi = int(a), int(b if dash else a)
        if hi < lo:
            raise ValueError(f"channels {part!r}: the range runs backwards")
        out += range(lo, hi + 1)
    return out


def resolve_session_params(session, group, channels=None, ntotal=None, nchan=None,
                           nsamp=None, sr=None, require=("channels", "ntotal"), verbose=True,
                           sdiff_pairs=None):
    """Resolve run parameters from <session>.yaml with CLI overrides taking
    precedence.  If no YAML is found, falls back to treating `session` as the
    file base and relies entirely on the passed overrides.  `require` lists the
    keys that MUST end up set (raises SystemExit otherwise)."""
    yp = find_session_yaml(session)
    if yp is not None:
        info = load_session(session, group, path=yp)
        cfg = dict(base=info["base"], yaml=yp, group=group, channels=info["channels"],
                   ntotal=info["ntotal"], nchan=info["nchan"], nsamp=info["nsamp"],
                   sr=info["sr"], peak=info["peak"], probe=info.get("probe") or None,
                   sdiff_pairs=info.get("sdiff_pairs"))
        if verbose:
            _log(yp)
            _det("channels", f"{info['ntotal']} \u00b7 sr {float(info['sr']):,.0f} Hz")
            _det("group", f"{group} \u2192 {info['nchan']} ch {info['channels']}")
            _det("samples", f"{info['nsamp']} \u00b7 peak {info['peak']}")
            for pr in (info.get("probe") or []):
                _det("probe", pr)
    else:
        base = session.rstrip("/")
        for ext in (".yaml", ".yml"):
            if base.endswith(ext):
                base = base[:-len(ext)]
        cfg = dict(base=base, yaml=None, group=group, channels=None, ntotal=None,
                   nchan=None, nsamp=32, sr=32552.0, peak=None, probe=None,
                   sdiff_pairs=None)
        if verbose:
            _log(f"no YAML for '{session}'; using base='{base}' + explicit flags")

    # CLI overrides win
    if channels is not None:
        ch = channel_list(channels)
        cfg["channels"] = ch; cfg["nchan"] = len(ch)
    if ntotal is not None: cfg["ntotal"] = ntotal
    if nchan is not None: cfg["nchan"] = nchan
    if nsamp is not None: cfg["nsamp"] = nsamp
    if sr is not None: cfg["sr"] = sr
    if sdiff_pairs: cfg["sdiff_pairs"] = str(sdiff_pairs).strip()
    if cfg.get("channels") and cfg.get("nchan") is None:
        cfg["nchan"] = len(cfg["channels"])

    bad = [k for k in require if k not in _SESSION_FIELDS]
    if bad:
        raise ValueError(f"resolve_session_params: unknown require keys {bad}; "
                         f"valid: {_SESSION_FIELDS}")
    missing = [k for k in require if cfg.get(k) in (None, [])]
    if missing:
        raise SystemExit(f"session: missing {missing}: no usable <session>.yaml and no "
                         f"--{'/--'.join(missing)} given.")
    if cfg.get("channels") is not None and cfg.get("nchan") is not None \
            and len(cfg["channels"]) != cfg["nchan"]:
        raise SystemExit(f"session: --channels has {len(cfg['channels'])} entries != nchan={cfg['nchan']}")
    # gentle warning when the mask/offset calibration may not fit
    if verbose and cfg.get("nsamp") not in (None, 32):
        _det("note", f"nSamples {cfg['nsamp']} \u2260 32 \u2192 masks/realign window rebuilt "
                     f"peak-relative (peak={cfg['peak']})")
    return SessionCfg(**cfg)
