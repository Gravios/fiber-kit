# fiber_kit — profile-merge testing workflow

Same-neuron fiber grouping by **energy-resolved direction profile** `d(r)`, the
validated signal (AUC ~0.98 same-fiber-halves vs distinct fibers; curvature/
tangent and derivative features were tested and add nothing — see notes).

## Files
- `session_yaml.py` — **new** reads `<session>.yaml`; all CLIs take `<session> <group>`.
- `fiber_lib.py` `fiber_tracer.py` `klustakwik.py` — primitives (unchanged).
- `fiber_session.py` — pipeline; `merge_method="profile"` + `--emit-merge-candidates`.
- `fiber_adapt.py` `fiber_collision.py` `laplacian_link.py` — adaptation / collision / link.
- `validate_merge_candidates.py` — full-session evidence for proposed merges.
- `raw_vs_stderiv.py` — raw-`.fil` vs stderiv discrimination test (separate question).

Inputs expected on disk: `<session>.res.<group>`, `<session>.spkD.<group>`,
`<session>.fil`, and `<session>.yaml` (or `<session>/<session>.yaml`). The CLIs
read **channels, sampling rate, nChannels, and nSamples straight from the YAML** —
you only pass `<session> <group>`. Any `--channels/--ntotal/--sr/...` flag still
works as an override, and if no YAML is found the tools fall back to requiring them.

```bash
SESSION=sirotaA-jg-000005-20120312 ; G=5     # group is 1-based (spikeDetection.channelGroups)
COMMON="--chunk-min 12 --overlap-min 4 --min-group 200 --fine-method rkk --inclusion-k 3"
```

## 1. Baseline + curation candidates (recommended path)
Consolidate normally (sliding), then emit profile candidates **on the clean fibers
without merging** — review-only. Writes `.clu`, `.fibers.*`, and the candidate tsv.
```bash
fiber-session $SESSION $G $COMMON \
    --merge-method sliding --merge-corr 0.90 \
    --emit-merge-candidates
# -> <session>.merge_candidates.5.tsv   (gid columns VALID in emit mode)
```
The tsv: `chunk  gid_a  gid_b  local_a  local_b  profile_dist  threshold`,
sorted by distance (smaller = higher-confidence same-neuron). Threshold is the
auto same-neuron floor (90th pct of within-fiber-half distances); override with
`--profile-thr 0.13` or change `--profile-floor-pct` / `--profile-min-n`.

In-sandbox reference (10-min chunk): g5 → 7 candidates @ thr 0.13; g7 → 19 @ 0.13.

## 2. Validate candidates against full-session evidence
```bash
fiber-validate-merges $SESSION $G
```
Per pair it prints the cross-correlogram by band and the 30 s rate correlation:
- **`[2,5] ms` low vs baseline** → relative refractory survives → same-neuron evidence
  (the `[0,2] ms` bin is confounded: cross-neuron coincidences were removed as
  collisions, so it reads ~0 for distinct pairs too — judge on `[2,5]`).
- **`rate_r < 0`** → drift handoff (amplitude wanders between the two fibers) → same neuron.
- **`rate_r > 0` with filled `[2,5]`** → co-active distinct neurons → do NOT merge.

Flags are heuristics; eyeball the CCG for borderline pairs.

## 3. Apply the merge (after you trust the threshold)
Auto-apply profile-merge as the consolidation step (no sliding):
```bash
fiber-session $SESSION $G $COMMON --merge-method profile        # auto threshold
fiber-session $SESSION $G $COMMON --merge-method profile --profile-thr 0.12
```
Or keep sliding for fragments and hand-merge only the validated gids from step 2.
In-sandbox reference: g5 27→14, g7 58→18 (≥120-spike fibers, floor threshold).

## 4. (Separate) raw-`.fil` vs stderiv discrimination
Tests whether the un-reduced raw waveform separates the confusable fibers better
than stderiv (the one feature route the whitening-invariance theorem doesn't forbid):
```bash
fiber-raw-vs-stderiv $SESSION $G \
    --chunk-min-start 183 --chunk-min 10 --min-spikes 60
```
Read the final line: `mean raw-minus-stderiv on confusable pairs`. Positive ⇒ stderiv
is discarding separating power; flat ⇒ the ceiling is intrinsic (use temporal context).

## Per-fiber statistics in `.fibers.<method>.<elec>` (npz)
Each row is one (chunk, fiber); rows sharing `gid` are the same global fiber over
time, so these become **time series** across the session.

Firing / cell-type: `rate` (Hz), `presence` (frac of 20 chunk-bins with a spike),
`burst` (frac ISI<6 ms), `isi_cv`, `refrac` (% ISI<2 ms), `hill_fp` (refractory
false-positive fraction; **NaN when the unit is too sparse to estimate**).

Isolation / compactness: `resid_med`/`resid_mad` (whitened residual to own
trajectory), `nn_dist` + `nn_gid` (closest other fiber in direction-profile space
and which one — small `nn_dist` on a clean fiber = over-split / merge candidate),
and `lratio`/`iso_dist` (Schmitzer-Torbert; populated only with `--quality-metrics`).

Within-chunk drift: `radius_slope` (whitened-radius/min), `depth_slope` (channels/
min), `dir_drift` (first- vs second-half direction distance — high = morphing or a
split/merge mid-chunk; unreliable for n<~120).

Waveform / position: `depth`, `width_ms`, `radius`, plus `template`, `grid`, `dir`.
Adaptation: `adapt_corr`, `adapt_tau`, `adapt_snr`, `adapt_meanabsz`, `adapt_fracz3`.

Quick reads of the time series (Python):
```python
import numpy as np
f = np.load("sirotaA-jg-000005-20120312.fibers.stderiv.5")   # numbers only: no allow_pickle
for g in np.unique(f['gid'][f['gid'] >= 0]):
    m = f['gid'] == g; o = np.argsort(f['tmin'][m])
    depth_t  = f['depth'][m][o]      # drift trajectory
    rate_t   = f['rate'][m][o]       # rate stability / presence drops
    iso_t    = f['nn_dist'][m][o]    # isolation over time
# curation flags: low nn_dist (merge), high hill_fp / refrac (contamination),
# high |radius_slope|/dir_drift (chunk too long), low presence (drift in/out).
```

## Notes / decisions baked in
- Direction profile only; **curvature/tangent deliberately unused** (noise-dominated, AUC ~0.65).
- `--profile-min-n 120`: small fibers have unstable trajectories → never a merge anchor.
- Profile step runs **after** template/sliding, so it reviews/merges already-clean fibers.
- Within one shank the refractory test is partially confounded by collision removal;
  the trustworthy validators are the `[2,5] ms` CCG band and full-session rate handoff.

## Post-hoc re-linking by evolving geometry (`fiber-relink`)

`link_chunks` links fibers across chunks only by shared overlap-window spikes. On
long sessions that strands almost every fiber as its own unit (group 5 of
`sirotaA-jg-000005-20120312`: 2400 / 2465 gids were single-chunk) because a unit
firing < ~8 spikes in the 4-min overlap never anchors. Yet the fiber geometry
itself is an almost-perfect cross-chunk signal — for genuine same-unit
consecutive chunks the direction-profile distance is ~0.045, template
correlation ~0.99, |Δdepth| ~0.04 ch (AUC 0.993 vs different units), and it
drifts smoothly. `fiber-relink` exploits that, post-hoc, on a finished
`.fibers` run (no re-run needed):

```
fiber-relink <base>.fibers.<method>.<elec>.npz --clu <base>.clu.<elec> \
             --out <base>.clu.<elec>.relinked --report relink_report.tsv
```

It is **strictly additive** (only merges, never splits): it seeds the union-find
with the existing gids (so every original link is preserved — 100% recall), then

1. **bundles within a chunk** the over-split fragments of one neuron, by
   *mutual-best* pairing on tight template + direction-profile agreement
   (iterated, never single-linkage, so it cannot chain distinct neurons), and
2. **chains across chunks by evolving geometry** with a *noise-aware* distance
   `wp·profile + (1-wp)·tmpl_dist`, `wp = q/(q+300)`, `q = min(nspk)` — so the
   sharp direction profile dominates only when both fibers are well sampled and
   the robust template carries the sparse ones. Matching is **one-to-one forward
   chaining** (≤1 successor / ≤1 predecessor) under a **chunk-disjoint** union
   (two tracks sharing a chunk are different neurons), with reciprocal-best +
   uniqueness margin, a per-step template/depth gate, and a one-chunk gap bridge.

Matchability scales with spike count (the geometry-estimate quality): nspk ≥ 1k
chains at ~0.03, but the ~87 % of fibers with nspk < 300 are too noisy to link
on geometry alone and are left as singletons — those need the in-pipeline
overlap anchors and CCG validation, not geometry. On the group-5 run this took
2465 → ~1868 units while preserving the longest tracks (the persistent
interneuron spans 28 chunks) and keeping every geometry-created step below the
template gate.

The TSV report has one row per re-linked unit (`n_chunks`, `spikes`, end-to-end
template/depth drift, worst consecutive step) with a `suspect` flag for any unit
whose worst consecutive step or end-to-end drift is large — which also surfaces
**inherited** bad links from the original `.clu` for review.

## Spike-time correction to the fiber template (`fiber-realign`)

After re-linking (or refinement), correct each spike's time so it is aligned to
the template of the unit it now belongs to, and save the per-spike offsets.
Geometry (group channels / nchan / nsamp) is read from `<session>.yaml`:

```
fiber-realign <session> <group> --clu <base>.clu.<group>.refine
# or, with explicit geometry (no YAML):  --nsamp 32 --nchan 8
# -> <base>.res.<group>.realigned   (int64 LE, = res + round(offset))
# -> <base>.offsets.<group>.npy     (float32 sub-sample offset per spike)
```

Pass the refined/relinked labels via `--clu` (e.g. `<base>.clu.refine.<group>`)
so spikes align to their *final* fibers. `--nsamp`/`--nchan` override the YAML;
the old `--nch` is still accepted as an alias.

Each spike's waveform (`.spkD`/`.spk`) is aligned to its unit's multichannel
template by cross-correlation (integer lag within `--max-shift`), refined to
sub-sample resolution by a parabola through the correlation peak; the template is
recomputed from the aligned spikes and the alignment repeated (`--iters`). Units
with `< --min-n` spikes are left at zero offset. `res_corrected = res +
round(offset)`; the full sub-sample offset is saved separately (the integer `.res`
grid cannot hold it).

Two uses: it removes residual detection jitter, and — run with the **re-linked**
`.clu` — it forces every spike of a merged unit onto one canonical template, so a
unit assembled from fibers detected against different per-chunk references gets a
single consistent spike-time convention. Where the extractor already peak-aligned
(`process_extractspikes_stderiv`), the integer offsets are correctly small (on the
group-5 min-183..193 excerpt: 8.9 % nonzero, max ±5 samples, +0.06 % template
sharpening) while ~88 % of spikes still carry a non-zero **sub-sample** offset —
so the saved offsets are the substantive output and the corrected `.res` differs
only for the minority needing an integer shift.

Recommended chain: `fiber-session` → `fiber-relink` (merge) → `fiber-realign`
(align times to the merged-unit templates).
## Physical localization from waveform spread (`fiber-localize`)

Recover each unit's position relative to the probe by fitting a point-source field
to its RAW per-channel peak-to-peak amplitudes:

```
fiber-localize <base> <elec> --nsamp 32 --nchan 8 \
               --probe <session>_probe_0.probe [more .probe ...] \
               --channels 32,33,34,35,36,37,38,39 --clu <base>.clu.<elec>.relinked
# -> <base>.localize.<elec>.tsv
```

Model: `a_c = A/d_c + B·((y_c−y0)/d_c)/d_c²`, `d_c = √((x0−x_c)²+(y0−y_c)²+z0²)`.
The **monopole** term reads distance from the spatial SPREAD of the footprint
(FWHM ≈ 3.46·z0 — steep falloff = near, broad = far), independent of source
strength. The **dipole** term absorbs an ASYMMETRIC footprint and recovers
distance a symmetric monopole would miss. Distances come with a bootstrap CI over
spikes; an energy-stratified depth (`depth_shift`) reports axial extent — ~0 for a
compact source, non-zero for a soma–dendrite axis (the d(r) curvature as a length).

**Localize on RAW amplitudes** (`.spk` / `.fil`), never `.spkD`/whitened — the
stderiv transform breaks the amplitude–distance law. Pass the **re-linked** `.clu`
so a unit's full spike set is used.

Each row is flagged `reliable` only if none of: `one_flank` (peak on a terminal
channel — perpendicular distance unidentifiable on a linear probe), `at_bound`
(distance pinned to the fit limit), `low_n`, or `high_resid`. Validated on the
Buzsaki64L octrode (group 5): interior well-sampled units localize tightly
(z ≈ 24 µm, CI ±1 µm), the dipole term rescues asymmetric units a monopole pins
to the bound, and edge units are correctly flagged degenerate. On a single linear
shank depth is solid but perpendicular distance is identifiable only for interior
both-flanks units; a 2-D-site probe removes that limit.

Full chain: `fiber-session` → `fiber-relink` → `fiber-realign` → `fiber-localize`.
## Probe drift tracking (`fiber-drift`)

Track the probe's drift over the session from the fiber files of its groups — no
raw data, just the per-(chunk,fiber) depths:

```
fiber-drift <base>.fibers.stderiv.0 <base>.fibers.stderiv.1 ...   # a probe's groups
# -> fiber_drift.tsv   (chunk, t_min, n_units, drift_um[, per-group])
```

Each unit tracked across chunks is a drift fiducial. The tool solves a
decentralized registration `depth_u(c) = base_u + D(c)` (robust median
alternation) for the shared drift curve `D(c)`, separating it from each unit's own
depth. Several groups on one probe feed a joint `D(c)` (rigid probe) while each
group also gets its own `D_g(c)`, so cross-shank spread exposes tilt/bending.
After removing `D(c)`, the slope of the residual vs a unit's base depth is the
**depth-gradient of drift** — the signature that triggers position-dependent
(non-rigid) correction.

Re-linked units are used by default (more fiducials); `--no-relink` falls back to
raw `.fibers` gid. Depth is in channel units, converted to µm via `--pitch` (20).
Because cross-chunk tracking gates on small per-step depth change, this resolves
SLOW drift well; drift faster than the link gate breaks tracks and is better
estimated by raster registration. Validated on group 5 of
sirotaA-jg-000005-20120312 (118 fiducial units, 30 chunks over 348 min): a gradual
~3 µm drift rising to +2 µm by 336 min, with a −0.19 µm/ch depth-gradient flagging
mild non-rigid motion.

## Normalized position along the fiber (`fiber-position`)

A drift-independent per-spike feature: where each spike sits along its unit's
fiber manifold, `s ∈ [0,1]` (0 = low-energy / most-adapted end, 1 = high-energy
end), for studying input and adaptation dynamics.

```
fiber-position <base> <elec> --fibers <base>.fibers.stderiv.<elec> \
    --nsamp 32 --nchan 8 --ntotal 96 --clu <base>.clu.<elec> [--session <s>.yaml]
# -> <base>.position.<elec>      (binary float32, parallel to .res)
# -> <base>.position.<elec>.npz  (res, unit, s, conf, energy, chunk)
```

The manifold is the one already **estimated in the `.fibers` file**: each
re-linked unit's stored per-chunk `d(r)` curves are consolidated (arc-length-
normalized, nspk-weighted) into ONE manifold `d̂(u)`, direction as a function of
normalized arc length. It is not re-estimated per chunk.

Position is read from the spike's **direction** (footprint shape), not its
energy: `s` is the arc length `u` whose manifold direction best matches the
spike. This is what makes it drift-independent — drift slowly rescales a unit's
amplitude (so energy *walks with the drift*), but the shape-position along the
manifold is a physiological coordinate that adaptation/input drive, invariant to
that rescaling. Energy `‖X‖` is reported alongside as a drift-DEPENDENT
reference. Per-spike direction is noisy over a curve that spans only a modest
rotation, so `s` is most informative aggregated (per ISI bin / time window) —
in line with this pipeline treating geometry as a per-population quantity.

`--no-relink` uses raw `.fibers` gid units; `--n-u` sets the manifold arc-length
resolution; `--min-nspk` the minimum chunk-curve spike count to enter a manifold.
Synthetic validation (energy drift injected across chunks): manifold recovery
cos ≈ 1.0, position recovery corr(s, true)=0.96, and for a fixed true position
the mean `s` is flat across chunks (range 0.03) while energy falls with the
injected drift — i.e. `s` is drift-independent where energy is not.

Full chain: `fiber-session` → `fiber-relink` → `fiber-realign` →
`fiber-localize` / `fiber-drift` / `fiber-position`.

## Tightening fiber membership by per-channel residual variance

When a fiber sorts well but still hides waveform sub-groups (subtle shape
differences that an rkk split in Klusters resolves into cleaner templates, fewer
ISI violations, and channels with much less variance), the measure to target is
the per-channel variance of the RESIDUAL TO THE ENERGY-LOCAL TEMPLATE r·d(r),
read in raw (un-whitened) channel space — `fiber_tracer.channel_residual_profile`.

Crucially this is NOT raw per-channel waveform variance: that is dominated by the
fiber's legitimate energy/adaptation spread (the fiber is a curve), so minimizing
it would just carve the fiber into energy bands. The residual to d(r) removes the
energy axis, leaving genuine shape contamination — its per-channel profile peaks
exactly on the discriminating channels, and a real shape sub-split lowers its
mean sharply while an energy split does not.

Exposed three ways:
- `.fibers` now carries `chan_resid_var_mean` / `chan_resid_var_max` per
  (chunk,fiber): rank fibers by these to find the ones hiding sub-units.
- `fiber-session --cone-channel-k K` tightens the inclusion cone PER CHANNEL:
  after the global `--inclusion-k` radius, spikes that are residual outliers
  (>K MAD) on the discriminative channels are dropped — peeling channel-localized
  contaminants the global residual norm averages away. (Start K≈2.5–3.)
- `fiber-session --split-var-margin M` makes the minimal-mean-per-channel-
  residual-variance the split ACCEPTANCE criterion: a within-fiber split is kept
  only if it lowers that mean by ≥ M (e.g. 0.1), so real shape sub-units are
  split and energy-only splits are rejected.

Both controls default off (validated behavior unchanged); opt in to tighten.

### Automatic variance-driven splitting (`--var-split`)

Rather than ranking fibers by `chan_resid_var_max` and splitting them by hand,
`fiber-session --var-split R` auto-splits any fiber whose per-channel residual
profile is peaked (`max/median channel residual variance >= R`, try R≈2). It
recursively bisects on the trajectory residual WEIGHTED toward the high-variance
channels, and — crucially — the per-channel residual variance is the STOP
criterion: a bisection is taken only while it lowers the mean by the margin
(`--split-var-margin`, default 0.05 when `--var-split` is on). So it finds the
right number of shape sub-units, stops at unimodal, and never splits on energy.

Synthetic validation: 2 / 3 true shape sub-units recovered at RandIndex 1.00;
a single unit with large energy spread and a pair differing in amplitude only
are both correctly left unsplit. `--var-split-depth` caps recursion (≤ 2^depth
sub-units/fiber). Recommended: `--var-split 2 --split-var-margin 0.1`, then
`--cone-channel-k 2.5` to clean residual edges.

### Circular-xcorr alignment makes the residual variance meaningful

The per-channel residual variance is only meaningful AFTER per-spike timing
jitter is removed — otherwise jitter inflates it and mislocates the
discriminating channels. `fiber_lib.align_xcorr` aligns each spike to the
cluster MEDIAN by full (channel-summed) cross-correlation, refined to sub-sample
lags (parabolic peak + Fourier phase shift), ITERATING until the residual
variance stops dropping. Circular shifts are exact and harmless because the
waveforms are high-pass filtered (window edges ~0). `channel_residual_profile`
(and hence `--var-split` / `--split-var-margin`) uses it by default
(align="xcorr"). Validated: injected sub-sample jitter recovered at corr 0.9999,
residual variance driven to the noise floor, and on a jittered 2-sub-unit fiber
the discriminating channels are correctly recovered (dom-channel realign
mislocated them).

### Shape-distinctness gate + re-seed (fiber-refine, v0.15.0)

Validation on a partially-curated `.clu` (g5) showed `fiber-refine` would shatter
high-rate units into energy-level pieces sharing one waveform shape (curated 343
-> 35 sub-units, median-template corr 0.94-0.99), which mechanically lowered the
within-cluster band-ISI count (a small-N artifact, not real isolation gain). Two
fixes:

- `--split-min-corr C` (default 0.93): a split piece or knn-peel energy bucket
  whose NORMALIZED median waveform correlates >= C with its parent is not carved
  off (kept with the parent). Genuinely distinct sub-units (corr ~0.70 on g5)
  still split; same-shape energy clones (corr ~0.95) do not. Use 0.95 for more
  aggressive consolidation of high-rate units.
- `merge_back` is now ON by default (`--merge-back`, min_sim 0.92, normalized),
  so a single `refine()` call returns a consolidated sort rather than an
  over-split one.

With both, g5: 202 -> ~35 clusters, curated 343/258 consolidated, the distinct
clu-33 sub-units preserved, and the band-ISI total honest (29 vs 30 curated) --
i.e. beyond dedup, this chunk has little real band contamination to remove.

`--reseed N` re-runs the whole loop using the refined labels as the next seed
(stops early on convergence). On g5 it did NOT help -- split and merge_back
partially undo each other, drifting to slightly more clusters without settling --
so it defaults off (single pass). It is wired for data where the cleaned fibers
genuinely seed a better pass.

### Fit/reassign re-seed loop + fiber-geometry tracking (v0.16.0)

`--reseed N` now runs the loop the way it should: each pass is
`split -> merge_back -> refit fibers -> reassign` and the reassigned labels seed
the next pass (`_refit_reassign` uses `fiber_tracer.run_from_seeds`: per-cluster
trajectory fit, then every labeled spike re-assigned by whiteness residual;
noise preserved). Unlike the old label-refeed, this *converges* -- on g5 two
passes settle at 23 clusters instead of drifting up.

`fiber_tracer.fiber_shape_stats(waves,W,nmean,mask)` returns the shape of one
cluster's spike cloud AROUND its fiber: radius mean/CV/skew/bimodality, cone
angle (median + p95 of per-spike angle to d(r)), whiteness residual med/MAD, and
trajectory bend (total turning of d(r), deg) + per-step smoothness.

`--track-geometry` records every cluster's shape stats at every iteration and,
because the spikes are fixed and only labels move, links each FINAL fiber back
through the snapshots by spike overlap, writing `<base>.geom.<group>.npz`
(`fiber, iter, host, purity, <stats>`). API: `geometry_tracks(snaps, waves, W,
nmean, mask)` + `write_geometry_tracks`; `refine(..., snaps_out=[])` collects the
per-step labellings.

What it exposed on g5: **trajectory bend + smoothness are an intrinsic per-fiber
fingerprint, near-invariant across all 14 iterations, while radius-bimodality and
cone respond to cleaning.** Clean single units (curated 343, 258) have flat
tracks -- bend ~33-41 deg, smooth ~0.8-1.1, r_cv 0.13, r_bimod steady ~0.47. The
multi-cell footprint (curated 33, which elsewhere splits into 8 units at template
corr ~0.70) is immediately distinct: bend ~95-100 deg (~3x), smooth ~2.5, r_cv
0.21-0.30, and r_bimod rising past the 0.555 bimodality threshold (0.49 -> 0.66)
as reassignment resolves its energy levels. A high *stable* bend is the tell that
a footprint is more than one cell; absolute cone degrees are inflated in whitened
space, so read fibers relative to each other, not the raw angle.

**Reading the residual along the track.** The geom TSV carries `resid_med` (median
per-spike whiteness residual to the energy-local template `r*d(r)`) and
`resid_mad` (its robust spread = along-fiber residual variance). Comparing each
final fiber to its `fine`-iteration ancestor on g5:

  - Clean single units do NOT drop -- nothing to remove. 343->fiber21 resid_mad
    2.35->2.36, 258->fiber22 2.21->2.20; level flat at ~12. A small dip appears
    at the `*.reasgn` rows and merge_back puts it back.
  - Contaminated / multi-cell fibers DO drop. Curated 33->fiber15 resid_mad
    3.15->2.77 (-12%), level 14.7->13.6 (-7%); the small contaminated clusters
    (19,16,2,3) fall 22-41% in mad. Median over all 23 fibers: resid_mad -3.9%,
    resid_med -1.4% -- a modest tightening concentrated entirely where there was
    excess variance to lose.

Two caveats when interpreting it: (1) the reduction is driven by the
refit/reassign step, not the split -- it shows up as a step-change in the
`*.reasgn` rows (fiber15 mad 3.33 through `1.merge`, then 2.76 at `1.reasgn`),
which is the evidence that fitting a fresh per-fiber trajectory and reassigning by
whiteness residual tightens the cloud. (2) It is reduction-by-purification, not a
better fit of the same spikes: the dropping fibers also shed spikes (fiber15
1858->997) as contaminants reassign away, so part of the median/MAD drop is just
losing high-residual outliers. A few small clusters get WORSE (fiber9, 109
spikes, mad +105%) where merge_back over-absorbs or reassignment pulls in poor
matches -- the honest cost on low-count fibers. Watch `resid_mad` rising together
with `purity` falling as the signal that a track is being contaminated rather
than cleaned.

### Drift-aware chunked mode (v0.17.0)

Whole-session `refine` pools every spike of a cluster into ONE trajectory and ONE
whitener, which smears a drifting unit. `--chunk-minutes M` (with
`--chunk-overlap-minutes`, default 1.0) instead windows the session the way
`fiber_session` does -- disjoint CORE windows `[lo,hi)` that tile the session,
plus EXTended windows `[lo-ov, hi+ov)` that overlap their neighbors -- fits a
SEPARATE whitener and runs the full refine loop inside each (quasi-stationary)
window, then links per-window fibers by overlap-anchor (`fs.link_chunks`: the same
physical spikes in adjacent windows' overlap prove identity, mutual-majority,
drift-free). Each spike's final label comes from its CORE window. The iteration
knobs (`--iters`, `--reseed`, `--no-converge`) apply per window, so a high-count
full-session run is meaningful rather than drift-smeared.

`--track-geometry` in chunked mode writes `<base>.geomchunk.<group>.npz`
(`fiber, chunk, t_min, <stats>`) -- each global fiber's shape stats measured in
EACH window's own frame, i.e. the drift signature over time (radius/cone/bend per
window). API: `refine_chunked(...) -> (global_labels, n_global, tracks)`,
`write_chunk_geometry`.

Validated (g5 10-min chunk split into 3x4-min windows, overlap 1 min, per-window
local ids deliberately scrambled): core windows tile all 21710 spikes; stitching
gives 100% core-spike agreement with the curated labels; 343/258/33 each link to
a single global id across all windows. Two honest caveats:
  - Overlap-anchor only links units with >= min_anchor (8) spikes in the overlap,
    so low-rate units fragment across windows (here 423 globals vs 202 curated,
    85/202 single-id). Lengthen the overlap or lower min_anchor for sparse units.
  - traj_bend is spike-count sensitive (a short tail window inflates it); compare
    the n-robust stats (r_cv, cone_med, resid_mad) across windows for drift, and
    read bend only against windows of comparable n.

### Geometry output format (v0.18.0)

Both geometry artifacts are lossless **npz**, not TSV (the `%.4g` text was lossy
-- it even rendered spike counts like 12345 as `1.234e+04`), and npz matches the
rest of the pipeline (`.fibers`, chunk dumps) so the forthcoming fiber viewer
loads them directly. Long format, no object arrays:

  - `<base>.geom.<group>.npz`      (iteration tracks): `fiber[N]` int, `iter[N]`
    str, `host[N]` int, `purity[N]` f8, `stats[N,11]` f8, `keys[11]` str.
  - `<base>.geomchunk.<group>.npz` (drift tracks):     `fiber[N]` int, `chunk[N]`
    int, `t_min[N]` f8, `stats[N,11]` f8, `keys[11]` str.

`keys` is the column order of `stats` (= the eleven `_GEOM_KEYS`). Group rows by
`fiber`; order by `iter` (fine->final) or `t_min` (drift). `load_geometry(path)`
returns the index columns plus each stat as its own named column
(`g['cone_med']`), so a viewer needs no knowledge of the matrix layout.

### fiber-view: figures + rotatable bundle GUI (v0.19.0)

![templates](../../docs/fiber-view/templates.png)
![bundle + drift sheet](../../docs/fiber-view/bundle_drift_sheet.png)

Two front-ends over the fiber math, both optional-dep (`pip install 'fiber-kit[viz]'`).

`fiber-view <session> <group>` (matplotlib, static) renders, per selected fiber:
  - `templates`  per-channel interpolated waveform-template montage (x=time,
    y=position along fiber, colour=amplitude; each row a template r*d(r));
  - `manifold`   local fibers as 3-D curves through a PCA(3) projection;
  - `stats`      ISI/refractory + fiber_shape_stats (or a .geom track via --geom).

`fiber-view-gui <session>.bundles.<group>.npz` (PySide6 + pyqtgraph, rotatable)
is the **selectable bundle table**: one row per global fiber (id, n, nchunks,
t0/t1, drift score, mean bend/r_cv), sorted most-drift-first; selecting a row
draws that bundle in a rotatable GL view -- the per-chunk trajectories colored
by time plus the transparent drift manifold lofted between consecutive chunks.

Data contract (producer/consumer):
  - `fiber-refine ... --chunk-minutes M --bundles` writes
    `<base>.bundles.<group>.npz`: long-format `fiber[N] chunk[N] t_min[N]
    count[N] curves[N,NPOS,nfeat]`, where curves are UN-whitened template curves
    r*d(r) (raw feature space) so they are comparable across chunks despite each
    chunk's own whitener -- the per-chunk spread is then real footprint drift.
  - `fiber_view.load_bundles_npz` / `bundle_table` / `bundle_drift_score` /
    `bundle_figure` consume it; `fiber_refine._chunk_bundles` / `write_bundles`
    produce it.

Drift score = mean pairwise per-chunk tip distance / mean curve length in the
bundle's common PCA(3) frame (~0 = stable rope, larger = fanning sheet). NOTE it
needs enough spikes per chunk for a stable per-chunk trajectory: validation on a
single clean 10-min chunk showed per-window fits scatter ~0.5*length from
sampling noise alone, swamping modest drift -- so the bundle/drift readout is for
real multi-chunk drifting sessions with adequate per-chunk counts, and sparse
fibers should be flagged (low count) rather than read as drift. The synthetic
known-drift validation cleanly separates stable (0.01) from drifting (0.51).

### Projection-mix sliders (v0.20.0)

PCA(3) discards most of the variance, so the default view can hide structure.
The bundle GUI now exposes the projection as an editable **ncomp x 3 mixing
matrix** (top-K PC scores -> the 3 display axes): a grid of sliders (K rows x
X/Y/Z), identity = the default PC1/PC2/PC3, each PC row labeled with its
variance %. Dialing a higher PC into an axis rotates that contribution into view;
"reset to PC1/2/3" restores the default. The PCA is fit once per selected bundle;
slider moves only re-multiply the cached scores, so it is live.

API (in fiber_view, tested headless): `projection_basis(curves, ncomp)` ->
(pca, ev%); `default_mix(ncomp)` -> identity K x 3; `apply_mix(pca, curves, M)`
-> per-curve 3-D coords (columns unit-normalised so axis scale stays comparable).
`bundle_figure(..., ncomp, mix)` re-views a bundle along any mix. Verified:
identity mix == PCA(3) exactly; a non-identity mix changes the projection. The
drift score in the table stays on the canonical PCA(3) frame -- the sliders
affect only the view, not the metric.

### Interesting-projection tour video (v0.21.0)

![interesting tour](../../docs/fiber-view/tour.gif)

Rather than hunt through the mix sliders by hand, the tour finds the projections
that best EXPOSE the selected bundles' structure and animates a smooth path
through them.  The selected bundles are pooled into one shared PCA(ncomp) space;
a 3-D projection is scored by how much between-bundle separation + between-chunk
(drift) scatter it reveals (tr(P'CP), C = the centroid scatter).  Keyframes =
the default top-3 PCs, the structure-optimal projection (top-3 eigvecs of C),
then diverse high-scoring random frames; they are interpolated (blend +
re-orthonormalise) into a smooth tour, the camera also slowly spinning.

  - `fiber-view-tour <base>.bundles.<group>.npz --fibers 1,2,3 -o tour.gif`
    (or top:N / all; .mp4 if ffmpeg is present, else .gif via Pillow).
  - GUI: select rows in the bundle table, "tour video (selected)…".
  - API (tested headless, real GIF rendered): interesting_tour(bundles, ...) ->
    (pca, scores, blab, clab, keyframes, C); render_tour(bundles, out, ...);
    _select_bundles. Verified the structure-optimal keyframe scores >= the
    default top-3 frame.

It is honest projection pursuit, not magic: "interesting" means high
between-bundle + drift scatter in the shared PC space, so it surfaces views the
default top-3 hide -- but the same per-chunk-count caveat applies (sparse fibers'
drift is noise, not structure), and the tour shows what the data has, not more.

### Continuity linking fallback for sparse fibers (v0.22.0)

Overlap-anchor linking (`link_chunks`) is the trusted backbone: the same physical
spikes in adjacent windows' overlap prove identity, which is drift-proof. Its one
failure mode is a fiber too sparse to put `min_anchor` spikes in the overlap — it
fragments across windows. `--link-continuity` recovers those without trusting
trajectory shape (which is untrustworthy under drift):

  1. estimate coherent drift Δz(t) from the well-linked multi-chunk globals
     (per-chunk median depth step);
  2. for a global track that ENDS and one that BEGINS within `--continuity-max-gap`
     chunks, bridge them iff the earlier track's drift-predicted depth matches the
     later's start (within `--continuity-depth-gate` per chunk of gap) AND the
     template signatures agree (cosine ≥ `--continuity-sig-thr`);
  3. otherwise refuse — genuine discontinuities (cell death, abrupt settle, a
     different unit appearing on the same drift path) are preserved.

The depth coordinate is an energy-weighted channel centroid (`_chunk_fiber_features`;
geometry-free, uses channel positions when available); the signature is the masked
mean template. The **signature gate** is the load-bearing part: it blocks identity
swaps when a different unit appears where a vanished one drifted to. Synthetic
coherent-drift validation (`docs/linking/hybrid_linker_prototype.py`): overlap-only
→ 16 globals (sparse unit in 8 pieces); signature-gated hybrid → 9 = ground truth,
0 id-mixing, sparse recovered, X/Y kept apart; the ablation without the gate → 8
globals with an X↔Y identity swap. Calibrate `--continuity-sig-thr` / depth gate on
real data; this is a validated mechanism, not a tuned default.

![hybrid linker](../../docs/linking/hybrid_linker.png)

---

# Pipeline audit & reconciliation (v0.23.0) — position/A linking vs the fiber spine

This section audits the whole toolchain end to end, states the one authoritative
workflow, and folds the recent position/`A` work in as a **complementary signal**
rather than a parallel path. The driving principle is unchanged: **the fiber is the
energy-direction curve `d(r)`; the trajectory and its per-energy sub-shapes are the
product**, not a flat label set. Any step that collapses a unit to one id is a
*reporting* convenience layered on top of the fibers, never a replacement for them.

## The spine (authoritative — keeps `d(r)`)

```
fiber-session / fiber-refine --chunk-minutes M --bundles
        -> <base>.clu  <base>.fibers.<method>.<elec>(.npz)  <base>.bundles.<elec>.npz
fiber-relink  <base>.fibers... --clu <base>.clu --out <base>.clu.relinked
        stage 1: intra-chunk over-split merge (mutual-best on template + d(r) profile)
        stage 2: cross-chunk chaining by EVOLVING GEOMETRY (profile+template+depth gates)
fiber-realign <session> <group> --clu <base>.clu.relinked      # times -> the merged templates
fiber-localize / fiber-drift / fiber-position                   # position / drift D(c) / manifold s
fiber-view / fiber-view-gui / fiber-view-tour                  # inspect bundle trajectories + sub-shapes
```

Both of the recurring asks are already answered **here**:
- **"over-clustered, parts of a whole unit"** — `fiber-relink` stage 1, `laplacian_link`
  (links arcs fragmented BETWEEN energy levels), and `fiber-session --merge-method
  profile` all collapse over-splits **using the `d(r)` trajectory**, not point estimates.
- **"fiber/bundle info, special sub-shapes, a separable/continuous physiological
  process"** — `.fibers`/`.bundles` store the per-chunk `r·d(r)` curves; `fiber-position`
  gives the drift-independent arc-length `s`; `fiber-view` renders the template montage
  (x=time, y=position-along-fiber) where those sub-shapes are read. Use `--var-split` /
  `--cone-channel-k` (residual-to-`d(r)` variance) to expose shape sub-units WITHOUT
  carving the fiber into energy bands.

## Where the position/`A` linker fits (`fiber-cpos`, `fiber-link`, constellation)

These were validated this session on the real 350-min g5 session and are **kept as a
complementary PHYSICAL-POSITION signal** — orthogonal to the spine's `d(r)`-SHAPE signal:

- `fiber-cpos` — per-fragment monopole localization `(x0,y0,z0,A)` + realigned raw
  median template + waveform SNR + time, written to `<base>.cpos.<method>.<elec>.<stage>.clusters.npz`.
- `fiber-link` — cross-chunk linker on the **full position fingerprint** `(x0, y0-D, z0,
  logA)` with `A` as the **drift-invariant anchor**, co-gated by template cosine.

Validated facts (do not re-litigate):
- The full `(x0,y0,z0,A)` fingerprint **halves** cross-chunk link ambiguity vs depth-only
  (|Δlog A| of linked pairs 0.107 -> 0.054); `z0` helps most, `x0` is degenerate-but-
  reproducible (a fingerprint, not a position).
- For shape-confirmed links `A` is invariant to **~3%** (|Δlog A| 0.026) across the whole
  session — `A` is the identity anchor; drift acts on `y0` only.
- The **template co-gate, not an SNR pre-filter, sets link cleanliness** (|Δlog A| is flat
  ~0.02-0.026 for min-SNR 0..8; above ~9 it WORSENS as the registration loses density).
  So `fiber-link --min-snr` defaults to 0 (off); raise it only to trade coverage for purity.

## Audit findings (the gaps to close — none yet wired)

1. **`fiber-link` collapses to a flat `.clu` and discards the fibers.** It must instead
   **relabel `.fibers` gids** (the way `fiber-relink` does) so `.bundles` / `fiber-position`
   / `fiber-view` still see each tracked unit's per-chunk `d(r)` curves. *Until then,
   `fiber-link` output is a label set only — not a substitute for a relinked `.fibers` run.*
2. **`fiber-link` is inter-chunk only.** Intra-chunk energy-band over-splits are merged by
   `fiber-relink` stage 1 / `laplacian_link` / profile-merge — run those first; `fiber-link`
   alone leaves within-chunk redundancy.
3. **`fiber-cpos` duplicates `fiber-localize`.** Treat `fiber-cpos` as the per-fragment
   FEEDER (positions+templates+SNR+time for linking) and `fiber-localize` as the per-FINAL-
   unit report; they should share one monopole+dipole core, not two.
4. **The position fingerprint + `A` anchor are not inside `fiber-relink`'s gate.** The end
   state is ONE linker that uses BOTH shape (`d(r)` profile + template, already there) AND
   physical position (`x0,y0,z0` + the `A` drift-invariant anchor, new) as complementary
   cross-chunk evidence — add `(x0,y0,z0,A)` as an optional term in `link_across_chunks`,
   not as a separate executable.
5. **Drift is estimated twice** (`fiber-drift` from `.fibers` depths; the constellation
   `A,y0` density registration in `fiber-link`). Keep `fiber-drift` as the spine's drift
   (it feeds `fiber-position`); use the `A`-anchored constellation only as a cross-check.

## Recommended end-to-end workflow (until the above are wired)

```bash
SESSION=sirotaA-jg-000005-20120312 ; G=5
# 1. fibers with per-chunk d(r) curves + bundles (drift-aware)
fiber-refine  $SESSION $G --chunk-minutes 12 --chunk-overlap-minutes 1 \
              --var-split 2 --split-var-margin 0.1 --cone-channel-k 2.5 --bundles
# 2. collapse over-splits + chain across chunks BY GEOMETRY (keeps gids -> bundles)
fiber-relink  $SESSION.fibers.stderiv.$G.npz --clu $SESSION.clu.$G \
              --out $SESSION.clu.$G.relinked --report relink_report.tsv
# 3. (cross-check) physical-position view: feeder + position-fingerprint linker
fiber-cpos    $SESSION $G                                   # x0,y0,z0,A + template + SNR + time
fiber-link    $SESSION $G --cpos-method stderiv --cpos-stage refine   # A-anchored, co-gated
#    -> compare fiber-link's bundles against fiber-relink's; agreement = high confidence,
#       position-only links fiber-relink missed = sparse-fiber candidates to review.
# 4. align times to merged templates, then physiology on the RETAINED fibers
fiber-realign $SESSION $G --clu $SESSION.clu.$G.relinked
fiber-drift   $SESSION.fibers.stderiv.$G            # D(c) for fiber-position
fiber-position $SESSION $G --fibers $SESSION.fibers.stderiv.$G --clu $SESSION.clu.$G.relinked
fiber-localize $SESSION $G --clu $SESSION.clu.$G.relinked
# 5. inspect the trajectories + per-energy sub-shapes (the physiology)
fiber-view-gui $SESSION.bundles.$G.npz             # rotatable bundles, drift sheet, sub-shapes
```

The collapsed global `.clu` (`fiber-link`'s output, or `fiber-relink`'s remap) is the
hand-off to Klusters; the `.fibers`/`.bundles`/`.position` artifacts are what carry the
trajectory and the separable/continuous sub-shape structure for analysis. Never ship only
the `.clu`.
