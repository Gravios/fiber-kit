<h1><picture>
  <source media="(max-width: 600px)" srcset="docs/images/banner-narrow.png">
  <img src="docs/images/banner.png" width="100%" alt="fiber-kit">
</picture></h1>

![python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![version](https://img.shields.io/badge/version-0.200.3-orange)

Drift-stable **fiber** reorganization of over-split spike sorts, for the
[neurosuite-3](https://github.com/Gravios/neurosuite-3) electrophysiology toolchain.

A **fiber** is an energy-direction manifold in whitened feature space: a single
neuron traces one smooth curve `d(r)` — spike *direction* as a function of
*energy/radius* `r`. Drift, bursting, and amplitude modulation move a unit along
its own curve rather than scattering it, so reorganizing a sort around fibers is
robust to the slow waveform changes that fragment conventional clusters.

fiber-kit clusters chunk spikes into fibers, links them across a recording,
groups fibers into neurons using the validated direction-profile signal, and
emits per-fiber geometry plus quality / firing / drift statistics for curation.

---

## Contents
- [Documentation (docs/)](#documentation)
- [Install](#install)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Inputs & outputs](#inputs--outputs)
- [Per-fiber statistics](#per-fiber-statistics)
- [Curation: merge candidates & validation](#curation-merge-candidates--validation)
- [Cross-chunk linking (drift)](#cross-chunk-linking-drift)
- [Visualization (fiber-view)](#visualization-fiber-view)
- [CLI reference](#cli-reference)
- [Python API](#python-api)
- [Design notes (what was tried and rejected)](#design-notes-what-was-tried-and-rejected)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Requirements](#requirements)
- [License](#license)

See [CHANGELOG.md](CHANGELOG.md) for the version history.

---

## Documentation

The narrative sections below are the overview.  Exhaustive per-stage / per-parameter reference lives in
**[docs/](docs/index.md)**:

- **[docs/pipeline.md](docs/pipeline.md)** — the chunk/variant model, the canonical stage order, the
  alternative drift linkers (`fiber-backbone-link`, `fiber-xcorr-merge`), the matching methods
  ("band matching"), and how to run stages/plans with `fiber-pipeline`.
- **[docs/stages.md](docs/stages.md)** — every `fiber-*` stage with all its positionals, flags,
  defaults and choices (generated from the argument parsers — every fiber-* command, about 2000 options).
- **[docs/config.md](docs/config.md)** — every `FK_*` configuration knob, grouped by stage.
- **[docs/methods.md](docs/methods.md)** — the core primitives: energy-scaled median±σ band overlap,
  the Omlor–Giese drift-warp veto, waveform complexity, and the refractory cross-correlogram gate.
- **[docs/research/](docs/research/README.md)** — the research journal (what was tested, how, and
  what may be wrong with each test), an appendix with the stages of the `cluster-gates` plan as
  formulas and pseudocode, and the references of both.

---

## Install

fiber-kit is not on PyPI: install it from GitHub, or from a checkout.

```bash
pip install git+https://github.com/Gravios/fiber-kit.git
pip install .                    # in a checkout (pip install -e . to work on it)
```

Everything installs by default (NumPy, SciPy, scikit-learn, PyYAML, diptest, PySide6, the
plotting and t-SNE packages, ...). Only the GPU and CNN extras are optional:
`pip install ".[gpu]"` (CuPy, CUDA 13; `.[gpu-cuda12]` for CUDA 12) and `".[cnn]"` (JAX, for
`fiber-cnn`). The extras `dip`, `viz`, `qc`, `editor` and `consensus` are kept as names for older
install lines and add nothing.

Python 3.9 or newer (CI runs 3.9 to 3.13).

### cli-lexicon, a submodule

[cli-lexicon](https://github.com/Gravios/cli-lexicon), the command-line vocabulary fiber-kit shares
with neurosuite-3, FreeDLC, mufasa and ns3-sort-bench (its tab-completion engine and `fk doctor`'s
report), is a git submodule in `external/cli-lexicon`. pip installs it at the same commit:
`pyproject.toml` pins it, and `test/test_cli_lexicon.py` checks that the two agree.
`pip install git+https://github.com/Gravios/fiber-kit.git` needs no submodule.

**A new clone:** the address is needed (`git clone --recurse-submodules` alone only prints git's usage):

```bash
git clone --recurse-submodules https://github.com/Gravios/fiber-kit.git
```

**A clone you already have** (made without `--recurse-submodules`, or from before the submodule), in
its folder:

```bash
git pull
git submodule update --init external/cli-lexicon
git config submodule.recurse true    # once: later pulls and checkouts keep the submodule in step
```

**Update** it to cli-lexicon's newest `main`:

```bash
git submodule update --remote external/cli-lexicon   # cli-lexicon's newest commit
cli-lexicon pin                                      # writes it into pyproject.toml
pip install -e .
git add external/cli-lexicon pyproject.toml
git commit -m "cli-lexicon <version>"
```

`cli-lexicon pin --check` says what is out of step and changes nothing; without cli-lexicon installed,
`PYTHONPATH=external/cli-lexicon/src python3 -m cli_lexicon pin` runs it from the submodule. Offline,
`pip install -e external/cli-lexicon` before `pip install -e .`. cli-lexicon itself is changed in its own
repository, not in `external/cli-lexicon`.

### With neurosuite-3, in one conda environment

fiber-kit and the Python steps of [neurosuite-3](https://github.com/Gravios/neurosuite-3) run in
one environment: neurosuite-3's steps pin no versions, and what they need (NumPy, SciPy, PyYAML;
scikit-learn for one step) is in fiber-kit's own list. They need Python 3.10 or newer.

```bash
conda create -n ns3 python=3.13 numpy scipy pyyaml scikit-learn
conda activate ns3
pip install git+https://github.com/Gravios/fiber-kit.git   # or: pip install .   in a checkout
python3 -c "import numpy, yaml, scipy, fiber_kit"     # prints nothing when all is there
```

Start ndmanager from a shell in which the environment is active (or, for a menu entry, with
`conda run --no-capture-output -n ns3 ndmanager`): its Run Pipeline gives the steps ndmanager's environment.
`ndm_fiber-kit` itself always runs with the Python fiber-kit was installed into, so fiber-kit
in an environment of its own (`pipx install git+https://github.com/Gravios/fiber-kit.git`) beside neurosuite-3 on the system
Python works too. neurosuite-3's `doc/INSTALL.md` has the whole of it.

If `pip` ends with "dependency conflicts" that name a package fiber-kit does not use (one
already in the environment that misses a requirement of its own), fiber-kit is installed all the
same: the line before says `Successfully installed ... fiber-kit`.

## Quick start

**Full session (CLI).** Cluster every chunk, link across chunks, write a `.clu`
and a per-fiber `.fibers` table:

```bash
# channels, sampling rate, nChannels and nSamples are read from <session>.yaml
# (looked up as <session>.yaml or <session>/<session>.yaml); group is 1-based.
fiber-session sirotaA-jg-000005-20120312 5 \
    --chunk-min 12 --overlap-min 4 --min-group 200 \
    --fine-algo rkk --inclusion-k 3 \
    --merge-algo sliding --merge-corr 0.90 \
    --collision-flag --quality-metrics
```

**Python.**

```python
import fiber_kit as fk
from fiber_kit import fiber_lib as fl

# W, nmean: whitener for this chunk (fk.fil_chunk_whitener or fl.chunk_whitener)
fine, geoms = fk.cluster_chunk_fine(
    waves, res, W, nmean, coarse_mg=200, mask=fl.MASK_FULL, sr=32552,
    method="rkk", merge_method="sliding", merge_corr=0.90,
    collision_flag=True, quality_metrics=True)
# fine: per-spike fiber label (-1 = noise); geoms: per-fiber dict of geometry + stats
```

## How it works

The pipeline runs per chunk, then links chunks:

1. **Whitener** — a per-chunk noise whitener from occupancy-masked off-spike
   `.fil` baseline, in the waveform space of the `.spk` being sorted: the same
   transform the extractor applied (all-pairs, a plain spatial order or the
   group's `sdiffPairs` pattern, then the temporal first-difference; the raw
   window for `.spk.standard`).  A `stderiv_C<n>` session needs its
   `sdiffPairs` (session YAML or `--sdiff-pairs`).
2. **Coarse fibers** — mean-shift clustering for stable cross-chunk anchors.
3. **Fine split** — within each coarse fiber: `rkk` (standalone KlustaKwik CEM),
   `gmm` (BIC mixture), `fiber` (mean-shift), or `none`; then an optional
   **DipSplit** pass (Hartigan dip test on lowered dims) catches bimodal
   clusters the BIC penalty left merged.
4. **Inclusion radius** — per fiber, `median + k·MAD` of the whitened residual to
   its own trajectory; outliers go to noise.
5. **Adaptation cleaning** *(optional)* — rejects high-energy-at-short-ISI spikes,
   gated to fibers with a *real* fast-adaptation law (`corr/snr/tau`).
6. **Consolidation** — (a) template / sliding-direction correlation merge, then
   (b) **direction-profile** same-neuron grouping (apply, or emit candidates).
7. **Isolation** — nearest-neighbour direction-profile distance per fiber;
   optional L-ratio / isolation distance.
8. **Collision flag** *(optional)* — routes recoverable collisions out of the
   noise bin into one dedicated collision cluster.
9. **Linking** — overlap-anchor mutual-majority matching joins per-chunk fibers
   into global ids; rows sharing a `gid` are one fiber over time. An optional
   drift-predicted, signature-gated **continuity fallback** (`--link-continuity`)
   then recovers fibers too sparse to share enough overlap spikes — see
   [Cross-chunk linking](#cross-chunk-linking-drift).

## Inputs & outputs

All on-disk I/O goes through `fiber_kit.neuro_io`, a standalone port of the
neurosuite-3 `neurofileio` / `KK_io` conventions (same binary layouts,
binary-vs-text auto-detection, and variant-aware path resolution), so fiber-kit
and the C++ toolchain agree on every format.

**Variant-aware naming** (NeuroSuite convention). A per-group typed file may
exist in representation *variants*; the group is always the trailing token and
the variant, when present, sits between the type and the group:

| Form | Pattern | Example |
|------|---------|---------|
| canonical | `<base>.<type>.<group>` | `…​.spk.5` |
| dotted variant (preferred new) | `<base>.<type>.<variant>.<group>` | `…​.spk.stderiv.5` |
| legacy glued (read-only) | `<base>.<type><variant>.<group>` | `…​.spkD.5` |

`neuro_io.resolve_input(base, type, group, prefer)` walks a preference list
(`prefer_derived() = ["stderiv","D","standard",""]`,
`prefer_canonical() = ["","stderiv","D"]`) and returns the first file that exists,
probing the dotted form before the legacy glued form. Waveform reads default to
`prefer_derived()`; the `.fet` reader defaults to `prefer_canonical()` to match
KlustaKwik's `pickInputPath`.

**Databank layout** (which directory the files are in). The session YAML can
name one: `databank: {layout: units, version: 1}` keeps each spike group's files
in `units/probe_<PPPP>/spk_group_<GGGG>/` (the group's `probeId` + 1 and the
group), with the session-wide files (`.dat`, `.fil`, `.yaml`) at the top. A
session without the key is `flat`, with every file in the session directory.

`neuro_io.session_of_base(base)` and `locate_session(path)` give a `Session`,
and `Session.group_base(g)` is the base the functions above want for a group's
files. neurosuite-3's `formats/databank.md` describes the layout, and
`test/databank_vectors.tsv`, shared with neurosuite-3, holds the two to the
same answers.

The fiber-kit tools do not follow the layout yet: they still build flat paths
from the session base.

**Suffixed variant tokens.** neurosuite-3 qualifies the stderiv variant when the
transform is not the plain all-pairs derivative:

| Token | Meaning |
|-------|---------|
| `stderiv_S<order>` | plain spatial derivative at that order; any `sdiffPairs` deliberately unused |
| `stderiv_C4` | the session's custom `sdiffPairs` single-partner pattern |
| `stderiv_C5` | the session's custom `sdiffPairs` per-channel reference sets |
| `stderiv_C6` | the session's custom `sdiffPairs` expressions over `c0`, `c1`, … (one per channel) |

A bare preference entry matches its whole **family**, so `prefer_derived()` finds
`.spk.stderiv_C5.5` even though the list only names `stderiv`. This matters: the
family match happens *before* the walk moves on, because falling through to
`"standard"` would hand back RAW waveforms for a stderiv request, silently. If
several tokens of one family are present, `resolve_input` raises rather than guess —
pass the exact token.

`variant_family("stderiv_C4") == "stderiv"` and `is_stderiv_variant` test the family,
never a `"stderiv"` prefix (`stderivfoo` is a different family). The grammar mirrors
`custody.hpp` / `ndm_custody` / `ndm_resolve_io` and is held to the same shared table
by `test/custody_token_conformance` against `test/custody_vectors.tsv`.

**Interop notes.**

- The `.spk` on disk is **full width**. neurosuite-3's channel drop happens
  downstream at PCA time, so fiber-kit sees every channel. `.fet` width is read from
  the file's own header, so a dropped-channel (N−1) or kept-channel (N) `.fet` both
  load without configuration.
- `fiber_pca.Method` mirrors `neurosuite::core::Method` **by integer value** — a
  basis written by either repo is read by the other. Values 7 (`STDERIV_CUSTOM`),
  8 (`STDERIV_CUSTOM_CAR`) and 9 (`STDERIV_EXPR`) correspond to the `_C4` / `_C5` /
  `_C6` tokens. Held in step by `test/pca_method_vectors.tsv`, an identical copy of
  neurosuite-3's.
- The `sdiffPairs` grammar (`fiber_stderiv`) mirrors neurosuite-3's: the order-4
  partner map (root wired to its first predecessor, as the extractor writes it),
  order-5 reference sets, and order-6 expressions (`c0 - (c1 + c2)/2, …`, any
  arithmetic, usual precedence). `test/sdiff_expr_vectors.tsv` is an identical copy
  of neurosuite-3's expression vectors, run by `test/test_sdiff_expr.py`.
- fiber-kit **never applies the stderiv transform itself**; it reads whatever the
  extractor wrote.
- `fiber_pca.read_pca` defaults to `prefer_standard()` and deliberately never falls
  back to stderiv: localization depends on the amplitude–distance law the transform
  breaks. A session sorted in a stderiv variant therefore still needs
  `.spk.standard.N` / `.pca.standard.N` on disk for `fiber_localize` and
  `fiber_cpos`, produced by running `ndm_extractspikes --method standard` and
  `ndm_pca --method standard` alongside the stderiv pipeline.

**Inputs** (neurosuite binary formats):

| File | Format |
|------|--------|
| `<base>.res.<elec>` | spike times, little-endian `int64`, no header (text auto-detected) |
| `<base>.spk.<variant>.<elec>` (legacy `.spkD.<elec>` / `.spk.<elec>`) | waveforms, `int16`, sample-major `(n, nsamp, nchan)`, **full channel width** |
| `<base>.fet.<variant>.<elec>` (legacy `.fetD.<elec>`) | `int32` count header + `int64` features, row-major; width taken from the header |
| `<base>.fil` | filtered wideband, `int16`, `ntotal` channels interleaved |
| `<session>.yaml` | session parameters (nChannels, samplingRate, spikeDetection groups) |

**Outputs:**

| File | Contents |
|------|----------|
| `<base>.clu.<elec>` | `int32` header + `int32` cluster ids; the header is the number of distinct ids (`.clc` the same, `.clp` its number of entries; `0` = noise, fiber ids `+1`) |
| `<base>.fibers.<method>.<group>[.<stage>]` | `npz` of per-(chunk,fiber) geometry + statistics (below).  `<method>` is the operation the clusters stem from (`standard`/`stderiv`/`stderiv_C5`); the optional `<stage>` is the post-fiber tag of the clu the table describes, so each stage can keep its own. |
| `<base>.merge_candidates.<elec>.tsv` | proposed same-neuron merges (with `--emit-merge-candidates`) |

## Per-fiber statistics

Every stat in `.fibers` is per chunk, so rows sharing a `gid` form **time series**
across the session (drift, rate stability, isolation over time).

| Group | Columns |
|-------|---------|
| Identity / time | `gid`, `chunk`, `tmin`, `coarse`, `nspk` |
| Geometry | `radius`, `depth`, `width_ms`, `radius_incl`, `n_rejected`, `template`, `grid`, `dir` |
| Firing / cell-type | `rate`, `presence`, `burst`, `isi_cv` |
| Contamination | `refrac` (% ISI<2 ms), `hill_fp` (refractory false-positive fraction; **NaN when too sparse to estimate**) |
| Isolation | `resid_med`, `resid_mad`, `nn_dist` + `nn_gid` (closest fiber in direction-profile space), `lratio`, `iso_dist` (`--quality-metrics` only) |
| Within-chunk drift | `radius_slope` (/min), `depth_slope` (/min), `dir_drift` (first- vs second-half direction change) |
| Adaptation | `adapt_corr`, `adapt_tau`, `adapt_snr`, `adapt_meanabsz`, `adapt_fracz3` |
| Deconvolution (`--deconv` only; NaN otherwise) | `deconv_agree` (fraction of the fiber's spikes the template pursuit explains with its own or an indistinguishable template: a contamination measure), `deconv_partner_frac`, `deconv_n_equiv` |

```python
import numpy as np
f = np.load("sirotaA-jg-000005-20120312.fibers.stderiv.5")   # numbers only: no allow_pickle
for g in np.unique(f['gid'][f['gid'] >= 0]):
    m = f['gid'] == g; o = np.argsort(f['tmin'][m])
    depth_t = f['depth'][m][o]    # drift trajectory across the session
    iso_t   = f['nn_dist'][m][o]  # isolation over time
```

Curation flags: low `nn_dist` → merge candidate; high `hill_fp`/`refrac` →
contamination; low `deconv_agree` → contaminated by a distinguishable cell;
high `|radius_slope|`/`dir_drift` → chunk too long; low `presence` → unit
drifts in/out.

## Curation: merge candidates & validation

Grouping fibers into neurons uses the **direction profile** `d(r)` — the
validated signal (within-fiber halves vs distinct fibers separate at AUC ~0.98).
The threshold auto-calibrates to the within-fiber-half distance floor.

```bash
# 1. consolidate normally, then propose same-neuron merges WITHOUT applying them
fiber-session <base> 5 ... --merge-algo sliding --merge-corr 0.90 \
              --emit-merge-candidates           # -> <base>.merge_candidates.5.tsv

# 2. gather independent full-session evidence per proposed pair
fiber-validate-merges <base> 5 --sr 32552
#    cross-correlogram by band + 30 s rate correlation:
#    - low [2,5] ms vs baseline  -> relative refractory survives -> same neuron
#    - rate_r < 0                -> drift handoff               -> same neuron
#    ([0,2] ms is confounded: cross-neuron coincidences are removed as collisions)

# 3. apply once trusted (auto threshold, or --profile-thr / hand-merge the gids)
fiber-session <base> 5 ... --merge-algo profile
```

## Cross-chunk linking (drift)

In drift-aware chunked mode (`--chunk-minutes M`) each window is sorted
independently, so the per-window fibers must be linked into global identities.

**Backbone — overlap-anchor (always on).** Adjacent windows overlap; the *same
physical spikes* in that overlap carry a label in each window. A mutual-majority
match on those shared spikes links the two fibers. This is drift-proof: it
asks only "are these the same spikes?", never "do these look alike?", so it
holds no matter how much the footprint has moved. Linking on trajectory shape
was tried and rejected (see [Design notes](#design-notes-what-was-tried-and-rejected)) precisely because shape changes under drift.

**Fallback — drift-predicted, signature-gated continuity (`--link-continuity`,
opt-in).** A low-rate fiber may not have `min_anchor` spikes in the overlap and
then fragments across windows. The fallback recovers it *without* trusting shape
alone: coherent drift Δz(t) is estimated from the well-linked multi-chunk
globals, and a track that ends is bridged to one that begins within
`--continuity-max-gap` chunks only if (a) the earlier track's drift-predicted
depth matches the later track's start within `--continuity-depth-gate` per chunk,
**and** (b) their template signatures agree (cosine ≥ `--continuity-sig-thr`).
Bridges may refuse, so genuine discontinuities are preserved.

![hybrid linker](docs/linking/hybrid_linker.png)

*Synthetic coherent-drift validation (`docs/linking/hybrid_linker_prototype.py`).
Dots are per-chunk fibers colored by true unit; gray lines are final global
tracks; green = a continuity bridge between the same unit, red dashed = a wrong
cross-identity bridge. The sparse unit (~0.045 Hz) fails overlap and fragments
into 8 pieces; continuity stitches it back to one. Unit X vanishes at chunk 3 and
unit Y appears at chunk 4 on the **same drift-predicted depth path** but with a
different waveform — the signature gate refuses that bridge (left), while dropping
the gate welds them into one identity (right, red). On this data: overlap-only →
16 globals; signature-gated hybrid → 9 = ground truth, 0 id-mixing; no-gate → 8
with an identity swap.*

> The depth coordinate here is an energy-weighted channel centroid (geometry-free;
> uses true channel positions when available). The signature gate's margin depends
> on how stable a unit's waveform is across drift, so `--continuity-sig-thr` and
> the depth gate want calibrating on real data — this is a validated prototype of
> the mechanism, not a tuned production default.

## Visualization (fiber-view)

`pip install 'fiber-kit[viz]'` adds three front-ends (matplotlib + PySide6 +
pyqtgraph) for inspecting fibers. Static figures come from `fiber-view`; the
rotatable, table-driven explorer and the tour video come from `fiber-view-gui`
and `fiber-view-tour`, fed by the `<base>.bundles.<group>.npz` written by
`fiber-refine --chunk-minutes M --bundles`.

**Per-channel template montage** — `fiber-view <session> <group> --mode templates`

![templates](docs/fiber-view/templates.png)

*Real data (g5 clusters 343, 33). For each fiber (row block) and channel, x = time
(samples), y = position along the fiber (low→high energy), color = amplitude;
each row is the interpolated template `r·d(r)`. A single-cell fiber (343) is
vertically uniform — the footprint only scales with energy — while a multi-cell
footprint (33, bend ~100°) visibly morphs down the fiber.*

**HDR spike-density isosurfaces** — transparent shells around each fiber

![isosurfaces](docs/fiber-view/isosurfaces.png)

*Real data (8 largest g5 fibers). The 50% / 90% shells enclose that fraction of a
fiber's member spikes (highest-density region), in the fiber's own local PCA(3)
frame; the red curve is `d(r)`. Compact smooth blobs are clean single units
(343, 258); elongated or lumpy envelopes are multi-cell / contaminated (33, 309,
75). The retained-variance % is printed per fiber — it is low for isotropic clean
units (so read their 3-D shape cautiously) and higher where the structure is
genuinely low-dimensional.*

**Local fibers as curves through feature space** — `--mode manifold`

![manifold](docs/fiber-view/manifold.png)

*Real data (g5). Each fiber is the curve `r·d(r)` rising from the shared origin
(×, `r=0`) into its own footprint direction; dots mark high-energy tips. PCA(3)
retains ~35% here, so this view separates fibers well but flattens within-fiber
bend — pair it with the template montage.*

**Chunk-spanning bundle + drift manifold** — one global fiber across the session

![bundle](docs/fiber-view/bundle_drift_sheet.png)

*Synthetic, known drift. A bundle is one global fiber's per-chunk trajectories in
a shared frame, colored by time; the transparent sheet is lofted between
consecutive chunks. Left: a stable unit collapses to a thin ribbon. Right: a
drifting unit sweeps a broad sheet from chunk 0 (purple) to chunk N (yellow).
Squares = low-energy start, dots = high-energy tip. In `fiber-view-gui` this is
rotatable, driven by a **selectable bundle table** sorted by a drift score, with
sliders that mix the top-K PCs into the three display axes.*

**Most-interesting projection tour** — `fiber-view-tour <base>.bundles.<group>.npz`

![tour](docs/fiber-view/tour.gif)

*Synthetic. Guided projection pursuit: a smooth path through the shared PC space
of the selected bundles, visiting the projections that best expose between-bundle
separation + drift (`tr(PᵀCP)`), camera slowly spinning. Each color is a bundle;
chunks shade by time. Writes `.gif`, or `.mp4` if ffmpeg is present.*

> The bundle, drift-sheet, and tour figures above are **synthetic** with injected
> drift, purely to illustrate the displays — a meaningful run needs a real
> multi-chunk drifting session and enough spikes per chunk for stable per-chunk
> trajectories (a sparse fiber's "drift" is sampling noise, not structure).

## CLI reference

Every command's flags and defaults are in **[docs/stages.md](docs/stages.md)**, generated from the
argument parsers (`tools/gen_stages_doc.py`; run_all checks it).  `fiber-<stage> --help` prints the same.
The `FK_*` knobs that set those defaults are in **[docs/config.md](docs/config.md)**, generated from the
shipped yaml.  Run stages through the pipeline with `fiber-pipeline <elec> [<stage> ...]`
([docs/pipeline.md](docs/pipeline.md)).

| command | what it does |
|---|---|
| `fiber-session` | Cluster a session group into fibers. |
| `fiber-session-multishank` | Sort several spike groups (shanks) together as one new spike group: adds the super group to the session YAML (backed up once), merges the groups' spike times and waveforms, and runs `fiber-session` on it, so a unit between two shanks keeps the part of its footprint on the neighbor. `--groups 6,7 [-- <fiber-session args>]`. |
| `fiber-stochastic` | Ensemble fibering by resampling: a diagnostic of how stable a sort is (not a pipeline stage). |
| `fiber-raw-vs-stderiv` | Raw .fil vs stderiv discrimination of the original fibers. |
| `fiber-chan-svd` | Per-channel SVD/PCA of cluster mean templates: which channels are invariant vs vary across the clusters (a merge/curation aid). |
| `fiber-validate-merges` | Full-session evidence for proposed same-neuron merges. |
| `fiber-refiber` | Re-fiber microfiber atoms (.clc) into fibers by raw position + template shape. |
| `fiber-microfiberize` | Lift a flat .clu fiber sort into the microfiber triple (.clc atom layer + .clp child->parent map) so it opens in the Klusters hierarchical / ... |
| `fiber-relink` | Geometry-aware re-bundling/re-linking of a .fibers run (no re-run needed). |
| `fiber-realign` | Per-spike Klusters-style realignment + corrected .res spike times, with optional re-extraction from .fil and re-featurisation (commit-and-reextract ... |
| `fiber-localize` | Localize fibers (distance + depth + orientation) from raw waveform spread. |
| `fiber-cpos` | Write a per-spike cluster-position sidecar (.cpos) by localizing each cluster's median RAW template (monopole+dipole). |
| `fiber-decollide` | Write collisions resolved by matching pursuit back to a derived stage. |
| `fiber-envelope` | Collision-robust per-unit variance envelope sigma(t,c) (noise floor from off-spike windows + amplitude + jitter + robust excess) and near-collision ... |
| `fiber-consensus` | Resampled-t-SNE consensus over a neighborhood of similar clusters (the ones a curator would lasso together): many t-SNE runs of random subsets in ... |
| `fiber-lowmix` | Split low-amplitude units that are mixtures of sources; return the parts that copy existing units. |
| `fiber-clean` | Separate the clean part of a sort: Klusters' core cut per cluster and the quality value of what is left; cut-off spikes (a cluster per source), dirty clusters and clusters left too small stay clusters, listed as doubtful for the merge, fiber-unmix and the hierarchy step (flat `.clu` + report + doubtful list). |
| `fiber-autoclean` | The curator's clean-up of messy children: spikes with a zero channel go to cluster 0; every child (or cluster) with a red quality value gets Klusters' core cut and residual-outlier strip, the pieces becoming new children of the same cluster. |
| `fiber-sparse` | Sparse high-amplitude units a sort swallowed: large spikes unlike their cluster are grouped by shape, grown along a line in amplitude, and split off as new clusters. Also splits off groups of odd spikes; a step of the `cluster-gates` plan. |
| `fiber-recluster` | Klusters' Recluster Against References, per cluster of 100–5,000 spikes, in rounds: the cluster is sorted by KlustaKwik (2..12) pooled with 3 random good clusters that overlap it (the references, up to max(1000, 3 x its size) spikes each, coming out unchanged); its largest piece keeps its id, and each new cluster is checked by a windowed waveform xcorr (Hamming ±0.3 ms, ≥ 0.98, refractory CCG veto): it joins its own cluster, is folded into a good existing one after the round's checks (`--no-fold`: reported), or stays; messy clusters are grouped by xcorr into ~300-spike groups and reclustered again (`.clu/.clc/.clp`, a child per piece, + report + doubtful list). In `fiber-kit.yaml`'s plan it is the last-but-one step, followed by a second fiber-xcorr-merge. |
| `fiber-spkc` | Write a stage's sparse `.spkc`: every collision row (two or more classes in its `.eap` row) with its partners' fitted templates subtracted — what Klusters shows for it. The `.spk` is not changed. |
| `fiber-cells` | The cells built from the children of a sort, the pure ones first: put together inside each cluster, where a second cell is let go, then across clusters, by their shape at the same time and drift position and by the spike timing; every child is asked again at the end. Whole children only (`fc_cluster_placed` -> `<in>_cells`). |
| `fiber-divide` | The look-alike units inside each parent taken apart: the parent isolates a small part of the space, and features made from it alone, along the drift, part what the whole session's cannot. Divided only where the spikes lie in two heaps, the spikes of a burst keep to one of them, and the two take turns within the minute; collided spikes are judged with their second spike fitted beside the unit. Then all children are linked to each other along the drift, and one goes to the parent whose children it is linked to. |
| `fiber-sift` | The noisy children of the units, spike by spike: each fitted with the shapes of its unit and of the units most like it, a second spike taken off, then given to the cell whose clean spikes of the same minutes are nearest, the cells' firing history weighed in; what no cell is sure of stays as unclear. Tidies the children: clean ones in one band joined, the sifted ones by time stretch and kind. |
| `fiber-collide` | The second spikes inside the units, down to a lag of 0: every spike fitted as its unit (the medians of its children that fire near in time) plus another unit's spike up to ±10 samples away, accepted against a null (the residual played backwards). A second spike that no unit explains is listed as unnamed, and spikes that another unit fits much better are listed. A cluster that is two units firing together goes to the larger of the two, with the smaller one as the partner; no other spike is moved. Writes a stage with the `.eap` naming the partner at its lag, the `.spkc` with it subtracted, and two tables. |
| `fiber-morpho-drift` | The shank's drift along its axis from the units `fiber-morpho-localize` placed, as a plan stage (`.morpho-drift.<method>.<g>.<in>.tsv`, with the sites for `fiber-autosort --drift`). |
| `fiber-autosort` | Group the small fragments of a sort whose median waveforms agree where the spike is: each realigned to its own median (sub-sample shifts) and pruned, merged greedily while the relative difference stays under `--thr`; a channel outside the comparison that differs vetoes a merge. Stage `<in>_autosort` (+ `.clc/.clp`), or a Klusters plugin (`fiber-autosort.yaml`) on the selected clusters, which come back as children of their groups. |
| `fiber-place-collided` | Give the collided spikes that `fiber-cluster` set aside before its sort (reserved cluster 16777215) to their units, once those are final: each spike fitted as a unit plus a partner at a lag.  The pairs are written as the stage's `.eap` (unit and partner at its lag) and `.spkc` (the spike with the partner taken off), which Klusters reads. |
| `fiber-overlap-merge` | Join fiber-cluster's time chunks: the clusters of one cell inside each chunk, then chunk to chunk one to one by the spikes both hold. Without chunks, merge the clusters its lower bands kept together: its band-overlap record (`fiber-cluster --overlap-record 1`) gives each pair of final clusters that one cluster of a band below held votes; the pairs are merged, best supported first, where they sit at one place (fiber-morpho-localize), have one shape and no refractory conflict. In the `cluster-morpho` profile. |
| `fiber-pursue` | The spikes the detector missed: in every time chunk each cluster's median waveform is the template of a search of the `.fil`. Each cluster gets a cut-off of its own, the lowest correlation at which reversed templates still find next to nothing and the refractory period stays empty; a match near another row (a collision) is left out. Writes `<in>_pursue`, an added-rows stage that Klusters opens: only the new rows are stored, the group's `.res/.spk/.fet` stay as they are, and each cluster's new spikes are one child. The last step of the `cluster-morpho` profile. |
| `fiber-partner-rows` | The second spikes of the collision rows that stand apart from their row become rows. Each is cut from the `.fil` at its own peak with the row's unit taken off, tested against the unit's clean spikes, and given to the unit the `.eap` names when it looks like it, else to one cluster no unit explains. A partner that is not there is no longer named. Writes an added-rows stage that `fiber-cells`, `fiber-divide`, `fiber-sift` and `fiber-collide` read. In the `cluster-gates` profile, after `fiber-pursue`. |
| `fiber-unmix` | Explain the noise cluster's and the doubtful clusters' spikes on the `.fil` as kept units and their sums: one unit, a collision of two, a neighbor's flank, a unit plus a remainder, or nothing known. Kept spikes are a mask; writes a flat `.clu`, a manifest and the `.eap` membership (synthetic recordings only so far). |
| `fiber-cnn` | The same question as `fiber-unmix` (which kept units, at which lags, make up each noise or doubtful detection), answered by a small 1-D CNN trained per block on sums of the block's own clean spikes (real noise windows, 0–3 spikes at random lags, sub-sample shifts, amplitude jitter). An answer counts only when subtracting the units it names leaves a residual within the `--resid-q` quantile of a kept spike's own, which keeps a unit the net never saw from being named as the nearest one it knows. One, collision, shadow or unexplained per detection; flat `.clu` + `.cnn.<method>.<g>.<out>.tsv`, and (`--children 1`, default) `<out>_h`: every explained spike under one collision cluster, a child per kind and unit. On a curated stage, `--train-dot green` / `--train-quality good` train on the good units only and `--explain-quality messy` / `--explain-rest` explain the messy ones; `--auto-quality` needs no marks (green trains, the rest is explained). Needs `fiber-kit[cnn]` (JAX on the CPU) or `fiber-kit[cnn-gpu]` (CUDA 13; `cnn-gpu-cuda12` for CUDA 12). Not in `all`. |
| `fiber-rounds` | Cleaning rounds (neurosuite-3's two-round cleaning), run on round 2's signal base. `--do assign`: each spike round 2 found is given to one of round 1's curated units (same id) when fiber-cnn's net (or, without JAX, the nearest template) names it and the residual is as small as a held-out round-1 spike's own; a refractory guard and a per-unit cap keep residues of the subtraction and over-absorbing units out. Round 1's reserved clusters (spikes it did not sort) are not units. The rest keep their round-2 cluster. `<r2>.clu.<method>.<g>.r1` + a manifest. `--do merge`: both curated rounds as one sort on round 1's base, stage `rounds` (`.res .clu .spk .fet .rnd`). The `rounds` profile runs it alone (`FK_ROUNDS_*`). Not in `all`. |
| `fiber-unmix-children` | A `fiber-unmix` stage as a hierarchical session (`.clu` + `.clc` + `.clp`): every one-unit spike under the unit it was named for, as a child of its own beside the unit's spikes. `fiber-unmix --children 1` runs it. |
| `fiber-polish` | Polish an over-split sort: residual strip + pooled full-dimensional rkk, small-leaf t-SNE islands, and the reverse residual strip as a merge (flat `.clu`; untuned). |
| `fiber-polish-pca` | `fiber-polish` with the islands found by a local per-channel PCA (2 components per channel) and rkk per leaf instead of t-SNE (flat `.clu`; unmeasured). |
| `fiber-manifold` | Refine a unit: fit the field manifold of its off-spike channels in sliding windows (drift-following); children per class × time bin and a `.fet.manifold` feature space for Klusters. |
| `fiber-template` | Linked per-unit median templates (one .wtf per variant, indexed by .wti) along time or energy. |
| `fiber-link` | Link per-chunk fragments into tracked units (position fingerprint + A anchor + template co-gate). |
| `fiber-backbone-link` | Link fiber-session fragments across chunks on the invariant backbone (median+/-sigma CI-overlap) with the Omlor-Giese warp veto. |
| `fiber-anchor-link` | Link fiber-session fragments across chunks, SEEDED by the overlap anchors (links established from the same physical spikes in the chunk overlap, ... |
| `fiber-adlp` | Amplitude-dependent low-pass of the spike snippets, written as a new waveform variant: every spike gets a zero-phase low-pass whose cutoff is a power ... |
| `fiber-flag-collisions` | Flag probable collisions before clustering, from the energy a snippet holds away from its own spike, into the exclusion mask `fiber-session` reads; `fiber-unmix` explains them afterwards. |
| `fiber-flag-artifacts` | Flag acquisition artifacts before clustering from the unwhitened temporal derivative (an exclusion mask .clu). |
| `fiber-xcorr-merge` | Confidence-ordered Klusters roll-shift cosine merge (realign after each merge). |
| `fiber-residual-merge` | Confidence-ordered merge by the reverse residual strip: a pair fuses when each cluster's strip keeps the other's spikes (re-template after each merge); takes `fiber-xcorr-merge`'s place in a plan. |
| `fiber-cluster` | Sort a group from its waveforms in overlapping energy bands, the top band first: a Gaussian-mixture over-split per band joined by windowed cosine, clean clusters locked (spike identity kept), the lower bands attached to the units above, the last band assigned, incoherent leaves to the noise cluster; the merge history as `.clc/.clp` children + a tree table. An alternative to fiber-session and the steps after it; needs no input clu (0.103.0). |
| `fiber-psame-merge` | Merge clusters by a calibrated P(same cell) from history-conditioned cell models (sequential, with refit and a member cannot-link). |
| `fiber-cfiber` | Complex-fiber drift/identity test: per curated unit, bin by time and report whether the affine-invariant loop SHAPE stays flat (identity) while the ... |
| `fiber-intrachunk` | Collapse over-split fragments within each chunk into units (stderiv cosine + offset + depth). |
| `fiber-pca` | neurosuite-3 .pca/.pcaD basis: fit a per-channel PCA basis from .spk+.clu and write the binary, or inspect one. |
| `fiber-branch` | Flag units whose spikes branch off the single fiber d(r) (a second, energy-independent, depth-coherent waveform class). |
| `fiber-drift` | Track probe drift over time from the fiber files of a probe's groups. |
| `fiber-position` | Per-spike drift-independent position along the fiber manifold (from a .fibers file). |
| `fiber-refine` | Dedup at the imposed refractory, then iteratively split/peel a fine sort into clean units. |
| `fiber-peel` | Consolidate over-split refine fragments by footprint cosine gated by the refractory cross-CCG. |
| `fiber-reject` | Reassign per-cluster outlier spikes to a better-fitting cluster or to noise. |
| `fiber-stats` | Extract per-(chunk,cluster) fiber statistics from an existing sort (no re-clustering). |
| `fiber-contam` | Contamination QC for an existing sort: flag two-cell mixtures that ISI checks miss, via the per-channel derivative-distribution bimodality of the ... |
| `fiber-rdr` | Per-cluster contamination score from the RMS of the residual's temporal derivative (a QC table). |
| `fiber-bench` | Run, score and compare pipeline-parameter variants under a config hash. |
| `fiber-tune` | Search a plan's knobs against a ground truth on a subset of chunks (coordinate search on fiber-bench), then confirm the best with the full plan. |
| `fiber-profile` | Sample a command (or a running job) with py-spy, pool workers included, and summarize where the time goes: imports, waiting, pickling, computing by package and function. |
| `fiber-footprint` | Each unit's average waveform on every channel of the probe, less co-firing (isolation from other detections, shifted-time control); which shanks carry the unit. See docs/footprint.md. |
| `fiber-gt-review` | Where a sort and a curated ground truth disagree, with waveform and refractory evidence for which one is wrong; a TSV and a review .clu to step through in Klusters. |
| `fiber-defrag` | De-fragment an over-clustered sort: reunite a neuron's drift/amplitude fragments by mutual-nearest-neighbour template merging, gated by cosine AND ... |
| `fiber-calibrate` | Learn the variance/energy envelope of a curated group's single units and write an .npz budget for `fiber-defrag --var-budget`. |
| `fiber-score` | Score a candidate .clu against a ground-truth .clu (ARI, V-measure, pairwise precision/recall, per-unit and split/merge diagnostics). |
| `fiber-ccg` | Refractory QC for a group's clustering: per-cluster ISI-violation fraction, and the cluster pairs whose refractory cross-correlogram shows a dip ... |
| `fiber-refit` | Refit the fiber model (per-unit, per-chunk templates / positions / signatures) to a MANUALLY CURATED .clu, taking the curator's grouping as final (no ... |
| `fiber-refiberize` | Edit the fiber<-microfiber hierarchy and regenerate the aligned .clu/.clc/.clp from the child->parent map. |
| `fiber-qc` | Per-group QC report (rate, ISI violation, SNR, amplitude, presence) rendered as an interactive HoloViz/Bokeh HTML, with a metrics CSV. |
| `fiber-plan-lint` | Statically check plans: stage names, tag wiring, cycles, unknown or mistyped param flags. |
| `fk` | Plan steps by name (`fk list`, `fk run <elec> <step>...`, `fk run --profile best`), a session's named configs (`fk run <elec> <profile>` reads `<session>[-<lineage>].fk.<profile>.yaml`, since 0.128.0), the config profiles (`fk list profiles`, `fk set config --profile best`), sub-sessions of chosen clusters for a plan to run on (`fk subsession`, `fk run --session --final-clu`), the Klusters plugin descriptor (`fk install klusters-plugin`), the GPU builds that match the machine's NVIDIA driver (`fk install gpu`) the stages of a session (`fk ls`, `fk copy OLD NEW`, `fk diff A B -g G`, `fk clean TAG`, since 0.142.0), a group's plan progress (`fk status G`), the knobs (`fk knob NAME`) and the installation (`fk doctor`, since 0.143.0), every stage as `fk <stage> ...` with `fk help [topic]` (since 0.144.0), `fk version` and `--json` on every listing, following the shared [cli-lexicon](https://github.com/Gravios/cli-lexicon) (since 0.145.0), and tab completion for fk and every fiber-* command, generated from their parsers, with groups, sessions, methods, stage tags, plan steps, profiles and knobs from the session folder (`fk install completion` since 0.147.0, before it `fk completion install`; since 0.141.0; PowerShell on Windows since 0.146.0). |
| `fiber-view` | Visualize fibers: template montages, a 3-D manifold of local fiber curves, and ISI/geometry panels. |
| `fiber-view-gui` | A standalone, rotatable bundle viewer. |
| `fiber-view-tour` | Interesting-projection tour video of the fibers. |
| `fiber-plan-edit` | Qt editor for pipeline plans. |
| `fiber-config-edit` | Qt form editor for a fiber-kit.yaml: the file's sections as drop-downs, typed fields, off knobs greyed, each knob's comment in a help pane on hover; saves losslessly (only the edited values change). |
| `fiber-kit-init` | Write a shipped config profile (`--profile base\|exp\|best`) as `<session>[-<lineage>].fk.<profile>.yaml` in a session folder, else as fiber-kit.yaml; the same as `fk set config`. |
| `fiber-clu-header` | Check or repair the header of .clu/.clc/.clp files (the number of distinct ids); repairs the chunk-run files of 0.56.0-0.57.2 that Klusters refuses. |
| `fiber-pcatree` | The tree of local PCA spaces of a clustering (`.pct`): `record` adds a plan step's nodes (fiber-pipeline runs it after every step), `show` lists a tree's nodes. Klusters moves through the same tree. See docs/pipeline.md. |
| `fiber-morpho` | Morphology modeling experiments (sub-commands; each writes an .npz beside its report), including `identify`: what a probe geometry (Buzsaki64, Neuropixels 2.0 four-shank) can resolve about a cell. |
| `fiber-morpho-fetch` | Acquire, validate and record the provenance of neuron reconstructions. |
| `fiber-morpho-localize` | Pipeline stage of `fiber-morpho localize`: a position per cluster and atom of a sort, fitted from a package of reconstructions held to its contract. Writes `<base>.fk-cpos.<method>.<g>.<tag>`, and (`FK_MORPHO_CLU`, 0.129.0) the sort by place `<base>.clu.<method>.<g>.morpho` and its intersection with the sort `.morpho-<tag>`, each with `.clc/.clp`. In the `morpho` profile. |
| `fiber-morpho-pack` | Pipeline stage of `fiber-morpho pack`: the layer packed with cells around the sorted units; how many cells are missing at each noise level. Writes `<base>.morpho-pack.<method>.<g>.<tag>.tsv`; no `.clu`. In the `morpho` profile. |
| `ndm_fiber-kit` | The ndmanager plugin entry: runs fiber-kit steps from NDManager (`--ndm-version` prints the protocol and format versions); `profile` / `profileOverrides` write the session's fiber-kit.yaml from a profile. |

## Python API

```python
import fiber_kit as fk
fk.cluster_chunk(...)         # coarse mean-shift fibers
fk.cluster_chunk_fine(...)    # full per-chunk pipeline -> (labels, geoms)
fk.fiber_geom(...)            # geometry + stats for one fiber
fk.link_chunks(...)           # cross-chunk overlap-anchor linking
fk.link_continuity(...)       # drift-predicted, signature-gated continuity fallback
fk.trajectory(X); fk.predict(traj, r)     # fiber tracer
fk.read_res(...); fk.open_spkD(...); fk.fil_chunk_whitener(...)
fk.neuro_io.resolve_input(...); fk.read_clu_file(...); fk.read_cluster_res(...)  # standardized I/O
fk.fiber_lib, fk.fiber_tracer, fk.fiber_adapt, fk.fiber_collision, fk.laplacian_link
```

## Design notes (what was tried and rejected)

These choices are baked in; the rejected alternatives are documented so they
aren't re-attempted:

- **Direction only** for same-neuron grouping. Trajectory *curvature* and
  *tangent* are noise-dominated (AUC ~0.65 vs direction's ~0.98) and *degrade*
  the result when combined — deliberately unused.
- **No derivative features.** A temporal/spatial/mixed derivative of the stderiv
  waveform is a linear re-encoding; after re-whitening it is an orthogonal
  rotation, so a whitened-L2 classifier is invariant to it (rank-deficient ones
  only lose information). Confirmed empirically.
- **Collision detection, not decomposition (in the snippet).** Flagging recoverable
  collisions by matching-pursuit gain is reliable; decomposing a collision to a
  specific fiber pair *inside one snippet* is separability-bound (~15–19%) and kept
  advisory only. Amplitude-pinned decomposition is least-squares-dominated and not
  recommended on raw output. `fiber_deconv` (`fiber-session --deconv`) decomposes on
  the continuous signal with sub-sample phases and an amplitude prior instead; its
  labels and partners go to a manifest and never into the `.clu` unless
  `--deconv-assign` (see [methods](docs/methods.md#template-deconvolution-fiber_deconv)).
- **Refractory validation is full-session.** Within one shank the cross-CG
  `[0,2] ms` bin is confounded by collision removal; `fiber-validate-merges`
  keys on the `[2,5] ms` band and the across-session rate handoff instead.
- **`hill_fp` returns NaN** for units too sparse to estimate, rather than a
  misleading 0.5 clamp.
- **The roll-cosine, not Klusters' profile similarity, scores `fiber-xcorr-merge`.**
  A port of `tmProfileSim`, the Profile metric of Klusters' template matrix, as
  `--metric profile` (2026-10-22) was not merged.
  - On sirotaA-jg-000005-20120316 g6 (exp_final of the 2026-10-21 run) it separated
    same-unit halves split in time from distinct units at AUC 0.93, against the
    roll-cosine's 0.985.
  - The case in its test, a unit and a co-located one that differ only off their
    shared dominant channel, is already refused at roll-cosine 0.96: the band-overlap
    co-gate and the residual-variance test each refuse it on their own.
  - On sirotaA-jg-000005-20120312 g7, minutes 168–204, scored against 27 curated
    pyramidal units, the exp plan's merge reaches a mean unit accuracy of 0.308.
    With the profile score in its place the accuracy is 0.245–0.288 (thresholds
    0.97–0.90).  A last profile merge after it makes one merge at 0.97, and joins
    two units at 0.93.
  - To review merges by profile in Klusters, set Preferences ▸ Matrices ▸ Template
    matrix metric to Profile (inter-channel): the template matrix shows it, and
    Auto-Merge Similar Clusters thresholds it.

## Project layout

```
src/fiber_kit/         the package: one module per command (fiber_<stage>.py; see the table above),
                       plus the shared layers --
                         neuro_io.py   neurosuite-3 on-disk formats (atomic writers, variant resolution)
                         config.py     FK_* knobs: precedence, YAML 1.2 loading, validation
                         fiber_lib.py, fiber_geometry.py, fiber_tracer.py   primitives
                         fiber-kit.yaml, fiber-kit-exp.yaml, fiber-kit-best.yaml   the shipped config
                           profiles (with their plans): base, exp, best (= exp + the fiber-tune winner,
                           knobs by relevance; generated by tools/gen_best_profile.py)
scripts/               fiber-pipeline (the runner), fiber-pipeline-editor
plans/                 example plans; TEMPLATE-all-stages.yaml lists every stage's defaults (generated)
docs/                  stages.md and config.md (generated), pipeline.md, methods.md, bench.md, ...
tools/                 gen_stages_doc.py, gen_config_doc.py, and one-off analysis scripts
external/cli-lexicon/  the cli-lexicon submodule (git submodule update --init; see Install)
test/                  run_all.py, test_*.py (one check each), the *_vectors.tsv tables shared with
                       neurosuite-3, verify_optimizations.py (kernel equality / GPU / --bench)
```

## Tests

```sh
python3 test/run_all.py                                   # everything, on every core (-j N for fewer)
python3 test/run_all.py --fast                            # skip the checks of over a minute
python3 test/run_all.py -k collide -k copy                # only the checks with these words in their name
python3 test/run_all.py --failed                          # only what did not pass in the last report
NS3_ROOT=/path/to/neurosuite-3 python3 test/run_all.py    # also compare the shared tables
python3 test/test_wtl.py                                  # one check
```

Every run writes `test-report/report.txt`: the machine and versions, and for each failure its kind
(`check failed`, `exception: <Type>`, `missing package: <name>`, `timeout`, `crash (signal N)`,
`generated file out of date`, `lint`, `exit code N`), the lines that name what failed and the end of
its output. That file is the one to send when something fails; `test-report/logs/` holds the whole
output of each failed check and `report.json` the same for a program.

A new `test/test_*.py` is picked up without editing `run_all.py`; it only has to
exit non-zero on failure. CI (`.github/workflows/ci.yml`) runs `run_all.py` on
every push with a neurosuite-3 checkout, so `test_shared_contract.py` compares
the `*_vectors.tsv` tables against neurosuite-3's copies. A vector change has to
land in both repositories.

`contract.yaml` (repository root) records what fiber-kit promises neurosuite-3
and ndmanager: the ndm plugin protocol, the session-schema version, the
version it reads and writes of each version-tagged format (`.pca`, `.wti`,
`.wtl`, `.tcl`, `.eap`), and the hashes of the shared tables.
`test_contract.py` checks it against the code; `test_shared_contract.py`
checks the hashes and, with `NS3_ROOT`, that each side reads every version the
other writes. `ndm_fiber-kit --ndm-version` prints the same format versions,
so ndmanager can warn about a mismatch.

## Requirements

Python ≥ 3.9 · numpy ≥ 1.21 · scipy ≥ 1.7 · scikit-learn ≥ 1.0 ·
pyyaml ≥ 5.3 · GPU: `fk install gpu` reads the driver's CUDA version from `nvidia-smi` and installs the
matching CuPy, JAX and cuML builds (`--dry-run` to see them first), moving an installed PyTorch of the
other CUDA major to this CUDA's build in the same pip command (`--no-torch` to leave it), then records the machine (GPU, RAM and
its cgroup limit, cores) in `~/.config/fiber-kit/machine-<host>.yaml`; `fk install gpu --check` re-checks and
lists what changed; `FK_AUTO_TUNE: on` in fiber-kit.yaml then sets the worker / thread knobs from that record
(the same sort, sized to the machine) · optional: diptest ≥ 0.5 (for DipSplit), cupy-cuda13x ≥ 14
(for `--gpu`; `pip install "fiber-kit[gpu]"`, or `fiber-kit[gpu-cuda12]` with a CUDA 12 driver),
JAX + optax (for `fiber-cnn`; `fiber-kit[cnn]` on the CPU, `fiber-kit[cnn-gpu]` on a CUDA 13 GPU,
`fiber-kit[cnn-gpu-cuda12]` on CUDA 12), RAPIDS cuML (fiber-consensus t-SNE on the GPU;
`fiber-kit[consensus-gpu]`, CUDA 13, or `consensus-gpu-cuda12`).

## License

MIT — see [LICENSE](LICENSE).
