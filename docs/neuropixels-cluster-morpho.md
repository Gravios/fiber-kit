# The cluster-morpho profile on Neuropixels

2026-12-19. Written against fiber-kit 0.140.0 (the `cluster-morpho` profile, fk-0194) and
neurosuite-3 `da283ec`. **A design, not a description**: nothing here is built or run on
Neuropixels data. It applies [neuropixels-plan.md](neuropixels-plan.md) (tiles, a spike sorted in
one tile, the drift field, the linker) to the stages of `cluster-morpho`, which did not exist when
that plan was written, and it changes the plan in three places (section 1).

## 1. In brief

`cluster-morpho` on an octrode is:

    fiber-cluster -> localize + drift -> autoclean -> sparse -> lowmix
                  -> autosort (with drift) -> localize + pack

On a Neuropixels shank the same stages run, in the same order, inside one frame:

    convert -> filter -> detect once per shank -> drift field D0 (loose groups)
      -> tiles in tissue coordinates
      -> per tile, in parallel:  fiber-cluster -> autoclean -> sparse -> lowmix
      -> per tile:               localize -> unit drift; D1 = D0 refined by the units
      -> per shank:              autosort with D1, within and across tiles
      -> per shank:              reconcile (one home tile per unit, each spike once)
      -> per region:             localize + pack

Three changes to neuropixels-plan.md:

1. **Autosort replaces most of the linker.** A cell split by a tile border is two fragments with
   the same median waveform on the channels both tiles hold. That is exactly the case autosort
   already solves inside one group (it rebuilt the t-SNE-split cells of g7 0316). Across tiles it
   compares a pair on the channels the two tiles share, so nothing is re-extracted. The anchors of
   the border band (plan 5.1) become one more piece of evidence in autosort's pair table, not a
   separate linker. The (tile, chunk) linker of plan 5.2 is needed only if chunks are used, and
   `cluster-morpho` sorts the whole group at once (`FK_CHUNKS` empty).
2. **Drift has three estimates on one table.** D0 from the events before sorting (the decided
   spike-based field, plan 5.4). D1 from the sorted units by `fiber-morpho drift`, per window along
   the shank. Both are written in the format `fiber-autosort --drift` reads now, extended by a depth
   axis. D1 does not replace D0. It is fitted with D0 as the starting point, and the field is still
   one for all rounds (plan 10.4).
3. **The full `.fil` stays for the first runs.** A tile is a channel group of one shared `.dat`
   and `.fil`, so the sparse filtered file (plan 6a) is not needed to start. It is a disk saving
   for later. The user's sorting server has the room for a 2 h, 384-channel `.fil` (166 GB).

## 2. The probes (checked 2026-12-19)

| | NP 1.0 | NP 2.0 |
|---|---|---|
| sites / channels | 960 / 384 | 1280 per shank (5120 on 4 shanks) / 384 |
| layout | 4 columns in a checkerboard, 2 sites per row, rows 20 um apart | 2 columns 32 um apart, rows 15 um apart |
| shanks | 1 | 1 or 4, 250 um apart |
| streams | AP 30 kHz (high-pass 300-500 Hz) + LFP 2.5 kHz | one full-band stream, 30 kHz, 0.5 Hz - 10 kHz |
| ADC | 10 bit; 32 ADCs, each sampling 12 channels in turn | 12 bit |
| per-channel sample offset | yes: 13 slots per sample period at 390 kHz, about 2.6 us apart, ~0.85 sample across one ADC's channels | to read from the probe metadata, not assumed |

The NP 2.0 pitches match what `morpho_probes.py` already has (`NP2_ROW_PITCH = 15`,
`NP2_COL_PITCH = 32`, `NP2_SHANK_PITCH = 250`). The sample offsets are taken per channel from the
`.meta` / IMRO table (as probeinterface does, its `adc_group` / `adc_sample_order` annotations),
never from a hard-coded order.

## 3. Each stage on a tile

A tile here is the plan's: a sorting set inside a detection set, an assignment zone inside the
sorting set, all sized in um from the row pitch and the measured footprint F (plan 3.1).

**One sizing choice made here.** Pick the detection set so that its span matches the octrode
(Buzsaki64, 8 sites over 140 um). Then the knobs measured on g5-g8 carry over with the least
change: the footprint fills the window as it does on the octrode, and the hybrid features (24 of
them) are drawn from about the same amount of signal. On NP 2.0 that is 9-10 rows (18-20
channels); on NP 1.0, 7 rows (14 channels). The sorting set is then the central 60 um, about 8
channels on both probes, which is the octrode's sorting dimension. This is plan 3.1 with F = 60 um
and a halo of 40 um; phase 0 decides it.

| stage | on a tile | what has to change |
|---|---|---|
| fiber-cluster | runs as is on the sorting set | sample knobs (`SHIFT` 6, `REALIGN_MAXLAG` 3) are at 32552 Hz; at 30 kHz they are 8 % shorter in time, kept in samples at first; the energy bands per tile, not per shank |
| autoclean | as is | none |
| sparse | as is | `channel_noise` per channel from the tile's own rows |
| lowmix | as is | the noise snippets are drawn from the tile's rows in the windows no event of the **shank** touches (not only the tile's events), or a neighbour's spike leaks into the noise model; covariance on 8 sorting channels x window is the octrode's size |
| morpho localize | per tile, on the detection set | the geometry from the session `.probe` (already supported by `morpho_probes.geometry`); a NP 1.0 builtin is missing; the x offset in the plane is now resolved by 2 (NP 2.0) or 4 (NP 1.0) columns, so `--x-offset` gains, not loses |
| morpho drift | per window along the shank | today one rigid value per shank; see section 4 |
| autosort | per shank, across tiles | see section 5 |
| morpho pack | per region | packages per region (CA1 pyramidal + basket now; a cortical set for the stretch above), the region from depth |
| collide | per tile | none |

## 4. Drift: one field, three estimates

**D0, before sorting** (plan 5.4, as decided 2026-12-10). Events detected once across the shank,
each with depth (centroid), amplitude and vertical spread. Per time bin, the depth x amplitude map;
the maps registered against each other, rigid first, then a depth-dependent term in windows along
the shank where it exceeds the shuffled-bins noise. It sets the tile of each spike in tissue
coordinates. Without it, a cell that drifts by half a stride (20-30 um) changes tile back and
forth, and every later stage sees two half-cells.

**D1, after the per-tile sort.** `fiber-morpho drift` fits each unit's per-spike position with the
forward model and combines time scales (its `SCALES`). On a probe it runs per window along the
shank, each window about one tile tall, with units from the tile and its neighbours. Two changes to
`morpho_drift`:

- the table gains a depth axis: one column per window centre, the existing `SITES_HEAD` line plus a
  `WINDOWS_HEAD` line with the centres; a one-window table is today's table, so the octrode files
  stay valid;
- the fit starts from D0 at each window, and a window with fewer than `FK_MORPHO_DRIFT_MIN_UNIT_SPIKES`
  in its units takes D0 (the shank is rigid; a sparse stretch moves with the rest).

**D2, later: the packed model as the tracker** (Justin's idea of 2026-12-18). Once `pack` has a
model of the cells around a tile, a window's displacement is the shift that best explains the
recorded templates by the packed model. It sees motion where the units alone are too few. It
belongs after the first full run, as a check on D1 and then as a third input to the combine.

**Use in autosort.** `fiber-autosort --drift` reads the field at each spike's time and, now, its
depth: `d(t, z)` by linear interpolation in both. `drift_correct` interpolates along y only; on a
probe with two columns at the same y that picks the wrong neighbour. It becomes column-aware:

- NP 2.0: interpolate within each column (15 um pitch, as fine as the octrode's 20 um);
- NP 1.0: within a column the pitch is 40 um (the checkerboard). Two candidates, to be compared on
  the data: per column, or the shifted template from the forward model (the model gives a unit's
  profile at any position). Plan 5.4's whole-row shifts stay the rule for the tile's channel set.

## 4a. A drift-corrected signal file (added 2026-12-19, Justin)

At NP 2.0 density the field D0 can be applied to the signal itself: a `.dat` / `.fil` in tissue
coordinates, per shank, in which the tiles stay on the same cells and the per-tile stages run as on
a fixed probe. The two columns of NP 2.0 are aligned row by row, so each column is shifted along its
own sites.

**What interpolation does to the noise.** The recorded noise has two parts:

- **site noise** (amplifier, electrode), fixed to a site and independent between sites;
- **tissue background** (the hash of distant cells), fixed to the tissue and smooth across rows.

In the raw file the background moves over the sites as the probe drifts, so the noise is not
stationary there either. Correction holds the background still and moves the site noise instead:
interpolating a fraction f of a row between rows with noise correlation rho scales the noise
variance by `(1 - f)^2 + f^2 + 2 f (1 - f) rho`, which at a half row is `0.5 (1 + rho)`. With
rho near 0 the variance halves at half-row shifts; with rho = 0.8 it changes by 10 %.

**Two arms, chosen by the measured rho.**

1. **Whole rows** (always): the integer part of the shift is a relabelling of channels per time
   block. Nothing is blended; noise, waveforms and stderiv are exact. The rest, at most half a row
   (7.5 um on NP 2.0), is corrected where it is modelled: `fiber-autosort --drift` and the forward
   model.
2. **Full interpolation** (kriging along each column), kept if rho is high enough that the variance
   change at a half row stays within the run-to-run spread of the noise estimate.

**In both arms:**

- the offset changes only between events on the rows concerned, with hysteresis, so a drift near
  half a row does not flip back and forth and no spike is cut at a block edge;
- per shank: the common curve plus that shank's term (5a);
- rows shifted out at the ends of a shank are masked; the end tiles do not use them;
- the noise is estimated **per channel and time block** and written beside the file; detection
  thresholds, lowmix's noise snippets and `channel_noise` read it;
- the block's row offset is recorded, so morpho places a cell against the sites it was recorded on;
- the file is a new signal base with a lineage code, made once from D0 on the first base (plan 10.4).

**Measurement first** (on the raw recording, before any sort): spike-free windows per shank, rho
between neighbouring rows of a column, along the shank and over time. Control: rho between rows of
different shanks (250 um apart) must be near the value for rows far apart on one shank.

**Check on the result:** per-channel noise over time in both arms against the raw file. The
whole-row arm must keep the site noise flat; the interpolated arm shows the variance tracking the
fractional shift by the formula above, which is the check that rho was measured right.

## 5. Autosort across tiles

What autosort does now: medians on the top 3 channels, a greedy merge while the relative difference
is under `thr` and the trough ratio is at least 0.75, a veto from any other channel. All clusters
share the same channels. On a shank they do not. The extension:

1. **Candidates by position.** A pair is compared only if the units localise within `R` of each
   other (default F / 2, after drift). The positions come from `localize` (section 3). With
   hundreds of units per shank this keeps the pair table linear in units, not quadratic.
2. **Compared on the shared channels.** The two tiles' detection sets overlap (by design, the halo);
   the pair is compared on that overlap, on each unit's existing `.spk` rows, so nothing is
   re-extracted. A pair whose top channels do not both lie in the overlap is not a candidate: such
   units are further apart than one footprint.
3. **The veto on the shared channels too**, with the same `veto_k` and `veto_frac`.
4. **Anchors as evidence.** Border-band spikes are written to both tiles (plan 3.2). If two
   fragments share more than `FK_AUTOSORT_ANCHOR_MIN` (default 0.5) of the smaller one's border
   spikes, they are the same cell: the pair is merged at a looser `thr`, the veto still applies. The
   control: tile h's event ids permuted, no anchor survives (plan phase 0).
5. **Within a tile** nothing changes: autosort runs as on the octrode first, then across tiles.

The `.clc` written beside the result keeps each merged unit's origins, as now, so the cross-tile
merges can be undone in Klusters.

## 5a. Detection: collisions across depth (added 2026-12-19, Justin)

The recordings to start with are NP 2.0 **four-shank**. Two consequences:

- **Shanks are independent for sorting.** 250 um apart, no cell is seen on two shanks, so tiles,
  autosort and reconcile run per shank, never across.
- **Drift is joint.** The four shanks sit on one rigid base: D0 and D1 are fitted as one common
  curve plus a per-shank term (what `fiber_drift.py` already does with groups: a joint `D(t)` and a
  `D_g(t)` per group). The per-shank term shows tilt; a shank with few cells takes the common curve.

**Two spikes at once, at different depths, are two events.** The octrode detector takes one event
per window over the whole group (a dead time across all channels), so a second spike inside the
window is lost or merged into the first. That is one source of the 0.3-0.6 ms coincidence
suppression seen for every pair on g7. On a shank the spatial profile tells the two apart at
detection:

1. **Peaks in space and time.** An event is a trough that is the most negative within +-0.4 ms
   **and** within +-F/2 in depth (and on its own shank). There is no shank-wide or tile-wide dead
   time. Two cells more than about F/2 apart give two events with their own centroids.
2. **Partial overlap, F/2 to F apart.** The two profiles add on the rows between them, which pulls
   each centroid towards the other and inflates both amplitudes. The pair is fitted at once: each
   event's depth profile as a footprint (the monopole width from F, later the forward model) with
   its own amplitude and centre, by least squares on the rows of both. Each event gets the corrected
   centroid and amplitude, which set its tile, and the id of its partner.
3. **The waveform is extracted raw.** Nothing is subtracted at detection; the partner's id and the
   predicted leak go with the event (an `.evt`-side table), so `fiber-collide` and the templates
   after sorting can remove the leak where it is measured, not where a model guessed it.
4. **Closer than F/2** the profile has one peak: a collision for `fiber-collide` after sorting, as
   on the octrode.

Check on the data: cross-correlograms of unit pairs against their depth distance. Pairs more than
F apart must show no dip at 0.3-0.6 ms with this detector; with a group-wide dead time they will.
Control: the same detector with the depth radius set to the whole shank must bring the dip back.

## 5b. Morpho on the probe (added 2026-12-19, Justin)

The forward model of `fiber-morpho` fits this probe better than the octrode:

- **Both flanks are sampled.** At 15 um rows a pyramidal footprint covers 6-8 rows of a column,
  against 2-3 sites on the octrode, so the depth fit is limited by the model, not the sampling.
- **The offset across the shank is measured.** Two columns 32 um apart (four on NP 1.0) give the
  in-plane offset `--x-offset` had to infer on the octrode from one line of sites.
- **The layer is continuous.** Twelve tiles per shank over one strip let `pack` fit the whole cell
  layer of a shank, not one group's slice.

**What stays ambiguous.** All sites lie in one plane, four shanks included. A cell at distance r in
front of the plane and its mirror image behind it give the same profile. `localize` reports r and
not the side; `pack` takes the side from its packing constraint (two cells cannot overlap) or reports
both, never one by default.

**Four uses, replacing the simpler stand-ins above:**

| use | stand-in until then | with morpho |
|---|---|---|
| M1 collision fit at detection (5a) | a footprint of width F | each event's profile as the forward model's profile at a fitted position; the table is position-dependent only, so the fit is a table search per event pair |
| M2 autosort candidates (section 5) | event centroids | the units' fitted positions (`localize`, after drift); pairs within R in 3 coordinates, not depth only |
| M3 drift D2 (section 4) | units' per-spike positions (D1) | the shift that best explains the window's recorded templates by the packed model; with many units per window it reaches shorter time scales than D1 |
| M4 hybrid ground truth (phase 2) | none | g7's GT cells placed on the four-shank geometry at chosen positions, both sides of the plane included |

M4 is also the test of the ambiguity: a cell placed behind the plane must come back at the same r,
and `pack` must not put it in front with confidence.

## 6. Order, and why

Each reason below is the octrode result that carries over, or the probe property that forces it.

- **Detect once per shank, before tiling.** The tile of a spike depends on where it is, so its
  position must be known before it is sorted (plan 3.2). One detection per event also gives D0 and
  the event ids that make anchors possible.
- **D0 before tiling.** The tile is taken in tissue coordinates; otherwise drift moves cells across
  borders (section 4).
- **cluster, autoclean, sparse, lowmix per tile and before autosort.** As on g7 0316: lowmix brings
  back small units and sparse the rare large ones; autosort then joins fragments. All four are local
  to a tile, so the tiles run in parallel.
- **localize and unit drift before autosort.** On the octrode, autosort with the unit drift made 226
  merges against 212 without (ARI 0.855 against 0.847), and the sign-flipped drift dropped to 0.758.
  On a probe it matters more: a drift of one row moves a unit's top channels, which are what
  autosort compares.
- **autosort before reconcile.** Reconcile gives each unit one home tile and moves its strays
  there; that needs the units joined first.
- **localize + pack last**, on the final units, per region.

## 7. Work list

In the order that unblocks the rest. Each item is one patch with tests; negative controls in the
tests, as in the repos now.

| # | repo | item | test and control |
|---|---|---|---|
| 1 | ns | `ndm_spikeglx2dat`: `.bin` + `.meta` to `.dat`, the IMRO selection to a `.probe` and a `probes:` entry, the sync channel to an event file, gains to uV; NP 1.0 AP and LFP streams, NP 2.0 full band | synthetic `.bin`/`.meta` for 1.0, 2.0 1-shank, 2.0 4-shank; site positions equal to the IMRO table; a channel-order swap in the `.meta` changes the `.probe`, not the `.dat` |
| 2 | fk | `morpho_probes`: NP 1.0 builtin (checkerboard), NP 2.0 single shank; geometry from the converter's `.probe` | positions against the IMRO; `shanks_from_x` on 4 shanks |
| 3 | fk | `fiber_probe.py`: the tiling rule (plan 3.1) in um, written as `channelGroups` with `tile:` keys; ns's tile generator calls it | every site in two tiles, zones abut, no tile over a gap; half-stride offset gives the same zones shifted |
| 4 | ns | detection once per shank: peaks in space and time (5a), centroid, spread, event id, a two-event profile fit for pairs F/2-F apart with the partner's id; per-tile `.res` / `.spk` by zone, border band to both | a spike detected in two tiles has one event id; two synthetic spikes 60 um apart at 0.2 ms give two events with their own centroids (one event with a group-wide dead time); the zone counts sum to the events plus the border band |
| 5 | fk | `fiber-drift-field` (D0): loose groups, rigid then windows; writes the drift table with a depth axis | shuffled bins: no displacement beyond noise; an imposed 20 um step in a synthetic raster is recovered |
| 5a | fk | the noise split: rho between neighbouring rows in spike-free windows, per shank, along depth and over time | rows on different shanks give the far-row value |
| 5b | ns | `ndm_driftremap`: the drift-corrected base (4a), whole rows by relabelling (hysteresis, switch between events), optional kriging arm; noise per channel and block; row offsets per block; lineage code | an imposed whole-row drift in a synthetic recording is removed exactly (byte-identical to the undrifted file); zero drift gives the input back; the whole-row arm keeps the noise flat |
| 6 | fk | `morpho_drift` per window from D0; `drift_correct` column-aware; `--drift` reads `d(t, z)` | the one-window table equals today's; on NP 2.0 synthetic, the column-aware correction restores the template, the y-only one does not |
| 7 | fk | autosort across tiles (section 5) | tiles 1 mm apart: no merge; a synthetic cell split by a border is rejoined; place fields of merged pairs agree (on data with positions) |
| 8 | fk | `fiber-tile-reconcile`: home tile, each spike once, shank-level `.res` / `.clu` | each physical spike once; a second run with half-stride tiles gives the same cells |
| 9 | fk | `fiber-pipeline --tiles` job pool; profile `cluster-morpho-np` (tile part + shank part) | the profile test: order, stage outputs, `--tiles 1` equals today's run on an octrode |
| 10 | ns | NP 1.0 sample-offset correction, optional, with a lineage code | measured, not assumed (section 8) |
| 11 | fk | M1: the collision fit of 5a on the forward model's table (`morpho_localize` per event pair) | against the footprint fit on hybrid pairs F/2-F apart: smaller centroid error; a pair of one cell's two spikes at one place is not split |
| 12 | fk | M2: autosort candidates from fitted positions | pairs within R in depth but on opposite columns are compared, pairs R apart in x are not |
| 13 | fk | M3: D2 from the packed model, a third input to the combine | on hybrid data with imposed drift, D2 recovers it at the shortest scale D1 cannot; shuffled bins read zero |
| later | both | sparse `.fil` (plan 6a), cleaning rounds on tiles (plan 10) | as in the plan |

Items 1 and 2 alone let one hand-made tile of a real NP 2.0 recording through today's
`cluster-morpho`: the first look at the data, before any of the tiling exists.

## 8. Phases

| # | what | passes when | control |
|---|---|---|---|
| 0 | g7 0316 split into two overlapping half-tiles (detect on channels 0-5 and 2-7, sort on 0-3 and 4-7), `cluster-morpho` per tile, autosort across | the joined sort matches the whole-group sort on the GT units within the run-to-run spread | anchors with event ids permuted: no anchor merge |
| 1 | items 1-2; one 18-channel tile over the CA1 pyramidal layer of an NP 2.0 recording through today's `cluster-morpho` | it opens in Klusters; units with place fields; refractory periods clean | the same tile with channels shuffled within rows: positions change, unit count does not |
| 2 | **hybrid ground truth**: g7's GT units, with their own spike trains (place fields included), injected into an NP 2.0 recording through the forward model at chosen positions, with an imposed drift | per injected unit: recall, precision, position error, the drift recovered | units injected where no cell is recorded are found there and nowhere else; with the drift switched off, D0 and D1 read zero; a unit placed behind the plane comes back at the same distance, and `pack` does not put it in front with confidence |
| 3 | items 3-9 on one shank | each physical spike once; units per depth; hybrid units recovered across borders | half-stride tiles give the same cells |
| 4 | NP 1.0 data (when found): the sample offset | with and without the correction, the same units and stderiv features within the run-to-run spread, or the correction is kept | the offsets in the wrong order must make it worse; if it does not, the offset does not matter here (Justin's expectation) |

Phase 2 is the step that is new here. The forward model of `morpho` gives a cell's template at any
position on any geometry, so GT cells from the octrode can be placed on the probe with known
positions, known drift and real place fields. It is the only ground truth on Neuropixels in the
project.

## 9. Compute and disk

- Tiles: the four-shank 96x4 read-out (the recordings to start with): 48 rows per shank, 12 tiles
  per shank at a 4-row stride, 48 in all. NP 2.0 single shank, 384 channels: 192 rows, 48 tiles.
- Per tile the work is one octrode group's (8 sorting channels), so 48 tiles on 64 cores run in
  about the time of one group, given memory. The tiles over the cell layer hold most of the spikes
  and set the wall time.
- autosort across tiles and lowmix whitening on the GPU (backend.xp, as now).
- Disk for 2 h: `.dat` 166 GB, `.fil` 166 GB, `.spk` per tile about the octrode's per group times
  the tile count. The sparse `.fil` comes later, when the disk asks for it.

## 10. Open questions

1. The NP 2.0 recordings are four-shank (2026-12-19). Open: which read-out (IMRO), which region, how long,
   and is there position tracking? Phase 1 and the hybrid GT depend on it.
2. Curation: is a tile curated in Klusters as a group, and the shank-level `.clu` derived (plan
   open question 1)? The `.clc` of autosort makes cross-tile merges visible there.
3. Common reference along the shank: stderiv removes what is common within a tile; whether a
   shank-wide median reference is needed is measured in phase 1, not added by default.
4. Interneurons with footprints larger than F are sorted with a clipped flank (plan 3.1). If the
   hybrid shows them split, autosort across tiles is where they are joined.

## Sources

- Neuropixels 2.0 probe datasheet (neuropixels.org): pitches 15 / 32 um, 250 um shank pitch, 12-bit, 30 kHz, 0.5 Hz - 10 kHz, gain 100, 384 full-band channels
- Allen Institute, Neuropixels probes: https://allenswdb.github.io/background/neuropixels-description.html
- Steinmetz et al. 2021, Neuropixels 2.0, Science 372: eabf4588
- Mora Lopez et al. 2017 (the NP 1.0 base chip): 12 channels per 10-bit SAR ADC at 390 kHz
- Power Pixels (bioRxiv 2025.06.27.661890): the inter-sample shift across 12 channel banks
- probeinterface 0.3.0 release notes: per-channel ADC index for the inter-sample shift
- [neuropixels-plan.md](neuropixels-plan.md), fiber-kit 0.140.0
