# Research journal, December 2026

Entries of 2026-12-26 to 2026-12-30, oldest first.  The form of an entry, the data and what "the
guide" is: [README.md](README.md).  The formulas and pseudocode of the stages and measures:
[appendix-algorithms.md](appendix-algorithms.md) (A.n below).  The papers, with what each was used
for and whether it was read in full: [references.md](references.md).

Unless an entry says otherwise the data is `sirotaA-jg-000005-20120312-e`, group 6, and every limit
was set on that one shank.

| date | entry | outcome |
|---|---|---|
| 12-26 | [1. The strip on the full session](#1-the-strip-on-the-full-session) | ns-0503 to 0508 confirmed; low part left |
| 12-26 | [2. The low-frequency part of the spikes](#2-the-low-frequency-part-of-the-spikes) | ns-0509 (neurosuite-3) |
| 12-27 | [3. Which functions describe the spike shapes](#3-which-functions-describe-the-spike-shapes) | no change |
| 12-27 | [4. Shape terms, a unit's line of shapes, second spikes](#4-shape-terms-a-units-line-of-shapes-second-spikes) | fk-0264, 0265 |
| 12-27 | [5. Two cells in one cluster and the band distance](#5-two-cells-in-one-cluster-and-the-band-distance) | fk-0267, 0268 |
| 12-27 | [6. Sorting noisy spikes one by one](#6-sorting-noisy-spikes-one-by-one) | fk-0269, 0270 |
| 12-28 | [7. The full `r2` run against the run before](#7-the-full-r2-run-against-the-run-before) | gate proposed, not built |
| 12-28 | [8. Children reviewed across parents along the drift](#8-children-reviewed-across-parents-along-the-drift) | into fk-0274 |
| 12-28 | [9. Cells built from the pure children](#9-cells-built-from-the-pure-children) | fk-0274 to 0278 |
| 12-28 | [10. Pyramidal cells only: drift and spread](#10-pyramidal-cells-only-drift-and-spread) | corrected by 11 |
| 12-28 | [11. Does the spread of the amplitude scale with the amplitude?](#11-does-the-spread-of-the-amplitude-scale-with-the-amplitude) | fk-0279 to 0282 |
| 12-28 | [12. A curated cluster of three cells](#12-a-curated-cluster-of-three-cells) | no change |
| 12-28 | [13. A curated cluster of two units, and a test for it](#13-a-curated-cluster-of-two-units-and-a-test-for-it) | fk-0283 to 0285 |
| 12-28 | [14. Can electrode impedance explain the misfit of the models?](#14-can-electrode-impedance-explain-the-misfit-of-the-models) | no change |
| 12-28 | [15. A cluster that is two interneurons firing together](#15-a-cluster-that-is-two-interneurons-firing-together) | fk-0286 |
| 12-28 | [16. Two cells that share one hour of six](#16-two-cells-that-share-one-hour-of-six) | fk-0287 |
| 12-29 | [17. Is a cluster with three or four groups one cell?](#17-is-a-cluster-with-three-or-four-groups-one-cell) | no change |
| 12-29 | [18. What is in the reserved cluster](#18-what-is-in-the-reserved-cluster) | fk-0288 |
| 12-29 | [19. A better template for subtracting a partner?](#19-a-better-template-for-subtracting-a-partner) | no change |
| 12-29 | [20. Pyramidal spikes the guide does not have](#20-pyramidal-spikes-the-guide-does-not-have) | no change |
| 12-30 | [21. Which channels, and which space, to realign in](#21-which-channels-and-which-space-to-realign-in) | open |

---

## 2026-12-26

### 1. The strip on the full session

**Question.** neurosuite-3's `ndm_stripdat` takes the sorted spikes out of the recording before the
next detection round.  After its faults were fixed (ns-0503 to ns-0508: the subtraction one sample
early, collisions held out of the subtracted waveform, the 100 nearest clean spikes as its source),
how much of the spikes is still detected again?

**Data.** The whole session, sort `fc_cluster_final` (439 clusters; 1,238,474 spikes in units,
115,945 noise or reserved, left in).  Only group 6's `.fil` was at hand, not the `.dat`.

**Method.** The old program (`model` mode) and the new one with the preset's settings, each on 15
stretches of 23.5 min with the spikes of 3 min more on each side for the templates.  The second
filter pass was computed as fil − filter(S), S being what was subtracted, which is exact for a
linear filter.  Then the detector with the run's settings (420–12,000 Hz, 48-sample records).
Control: the detector on the unstripped first 2 min gives 8,306 spikes for the original 8,308.

**Result.**

| | old | new |
|---|---|---|
| detected again | 978,341 | 387,936 |
| own spikes with a new detection on them | 62.9 % | 3.0 % |
| collided spikes with a new detection on them | 69.8 % | 38.2 % |
| left of a unit's median waveform, % of its peak (161 units, median) | 35.3 | 14.5 |

Of the collided spikes with a recorded partner 8–20 samples away, a new detection lies at the
partner's place in 34 % and at the mirrored place in 2 %.  A second group of new detections lies
25–34 samples after isolated spikes, about 26 per 1,000; independent firing gives about 24 per 1,000
at the lags the first detection's dead time hides.

**Problems with the test.**
- The 14.5 % left is mostly not a template error: the stored waveforms are filtered and are taken
  out of the unfiltered recording, so what a spike has below the filter's edge stays (entry 2).
- The detections 25–34 samples away fit hidden spikes, but an effect of the window's edge is not
  excluded.
- Round 2's sort, the merge of the rounds and the last pass were not run: they need the whole
  stripped `.fil`, for which there was no room.  Other groups were not run.

**Outcome.** The fixes stand.  Code: workspace only.

### 2. The low-frequency part of the spikes

**Question.** What a spike has below about 420 Hz stays in the cleaned `.dat` and so in the LFP.
How can it be taken out?

**Data.** Simulated wide-band data only: 4 channels, 200–300 s, 6 pyramidal cells and 2
interneurons per set (line-source waveforms of the project's CA1 cells), 55–98 spikes/s, an LFP of
1/f + theta + gamma + ripples with the spikes phase-locked; three sets.  No raw wide-band recording
was at hand.

**Method.** Seven ways of estimating the waveform to subtract were compared by the spike power left
in six frequency bands.  The proposed one: the window −1 to +2.5 ms around the unit's 100 clean
spikes nearest in time, averaged, less the LFP interpolated under it from 10 ms on each side with
the recording's own spectrum (the local, linear form of Zanos et al. 2011; A.12.5).

**Result** (set 11, dB of spike power left, 0 = nothing removed):

| method | 1–30 Hz | 80–140 | 140–200 | 420–6000 |
|---|---|---|---|---|
| filtered waveforms (as before) | −0.5 | −0.6 | −0.9 | −6.5 |
| wide-band mean, ends levelled | −5.3 | −5.9 | −7.1 | −11.2 |
| filter inverted | −8.5 | −8.7 | −9.3 | −13.4 |
| proposed | −9.5 | −10.6 | −12.0 | −13.3 |
| ±25 ms spike-triggered average | +25.4 | +8.1 | +4.9 | +0.4 |

Over the three sets the proposed method removes 62–95 % of the spike power below 200 Hz (before:
7–19 %).  Inverting the filter added power below 200 Hz in one set.  100 neighbours are enough.

**Problems with the test.**
- Simulation only.  The sizes depend on the simulated amplitudes; the ratios are the result.
- The simulated spikes are slower than the real ones (a second filter pass leaves about 15 % of
  their peak, 8.5 % for the real units), so the real low part is probably smaller.
- One simulated interneuron has a flat step 2.2 ms before its trough, most likely the model's
  current pulse; 29 % of its peak stays in every window tried.  A cell whose waveform does not fit
  in the window is not fully removed.
- A field that is always the same around a spike cannot be told from the spike within the window.
- Two of the papers were read through an automatic summary of their text.

**Outcome.** Built in neurosuite-3 as the strip's `lowPart` (ns-0509).  Not tested on real
wide-band data.

Papers: [Zanos 2011](https://doi.org/10.1152/jn.00642.2010),
[Davis 2022](https://doi.org/10.1523/jneurosci.1899-21.2022),
[Banaie Boroujeni 2020](https://doi.org/10.1016/j.jneumeth.2019.108485),
[Schomburg 2012](https://doi.org/10.1523/JNEUROSCI.0656-12.2012),
[Belluscio 2012](https://doi.org/10.1523/JNEUROSCI.4122-11.2012),
[Molden 2013](https://doi.org/10.1371/journal.pone.0082141); also read for this entry, with less
bearing on it: [references](references.md) 9, 24 and 25.

---

## 2026-12-27

### 3. Which functions describe the spike shapes

**Question.** (Curator) Which two functions best describe the traces of pyramidal cells and of
interneurons, and how many terms does each need?

**Data.** 233 clean children in 58 parents of `fc_cluster_final_kids`: spread at most 0.8, peak 5
noise SD or more, collided rows out, 100 or more spikes with no other detection from −110 to +60
samples; at most 20 children per parent.  Also the whole units of the guide.

**Method.** Each candidate function is passed through the recording's filter (420–12,000 Hz, order
3, both directions) and fitted to a median on one half of the spikes; the energy it does not
explain is measured on the other half, half the difference between the halves taken off (A.12.4).

**Result** (energy not explained, %):

| function (parameters) | 178 pyramidal children | 55 interneuron children |
|---|---|---|
| one Gaussian (3) | 16.07 | 3.71 |
| one skewed Gaussian (4) | 2.06 | 2.10 |
| split Gaussian + Gaussian (7) | 0.63 | 0.62 |
| two skewed Gaussians (8) | 0.29 | 0.26 |

Pyramidal: one skewed Gaussian, s 0.047 ms, tau 0.287 ms.  Interneuron: a split Gaussian trough
plus a Gaussian.  A skewed Gaussian through a filter with another corner fits far worse (21.7 % at
100 Hz, 1.85 % at 420 Hz, 29.2 % at 800 Hz): the positive waves of the filtered pyramidal trace
come mostly from the filter.

**Problems with the test.**
- tau separates the two types completely, but the type was set by trough-to-peak, so that is not an
  independent test.
- What a spike has below 420 Hz is not in the data; the shape before the filter is implied.
- The first version cut the skewed Gaussian to zero far from the peak; corrected the same day.

**Outcome.** No change to a stage.  Code: workspace only.

### 4. Shape terms, a unit's line of shapes, second spikes

**Question.** (Curator) The fitted terms seem to lie on a curve: can a per-channel fit, its
residuals and the channels' time offsets detect collisions and sort them?  And: a unit without
drift may have two to five fits that lie on a line, which could help with mislabeled spikes.

**Data.** 234 clean children (170 pyramidal, 64 interneuron) in 35 parents of the run of
2026-12-24, lone spikes only.  For the planted test: 21,800 collisions with pyramidal hosts and
8,560 with interneuron hosts, made by adding the median of another unit's child, times a real
spike's size, to held-out real spikes at lags 0 to 12 samples either way.

**Method.** (a) The rank correlation of the fitted width s and tail tau.  (b) For each unit and
20-min window, the share of its children's shape differences that lies on one line, found in one
half of the spikes and measured in the other.  (c) Six scores for "this spike holds a second
spike", each at the limit that 1 % of spikes with nothing added exceed; combined scores by gradient
boosting trained on other parents.

**Result.**
- Interneurons: s falls as tau rises (rank −0.76).  Pyramidal cells: no curve (−0.13).
- A unit's children lie mostly on one line (0.94 / 0.84 / 0.81 of their differences for 3 / 4 / 5
  children; random directions 0.65 / 0.53 / 0.47), but the differences are 1–2 % of the unit's
  energy and about half of them are size.
- Collisions found at 1 % false:

| score | all |
|---|---|
| per-channel fit residual + offsets + width + sizes | 26.7 % |
| residual about the child's own median | 51.2 % |
| second spike of any cell | 77.1 % |
| second spike of a known cell | 85.7 % |
| known + any + the three terms | 87.9 % |

- Modelling a unit by its children instead of one median: spikes given to a wrong unit 3.60 → 2.61 %.
  The points between the children add nothing.

**Problems with the test.**
- The planted partner is a median, without its own variation from spike to spike, and the same
  medians are then searched: the detection rates are upper values.
- "Wrong unit" is disagreement with the sort itself.
- Clean spikes may hold collisions that were not detected.
- A partner the sort does not have was tested in the first version only (on whole clusters).

**Outcome.** `fiber-collide` fits each spike with its unit's children near in time and a second
spike of a known or of any cell (fk-0264, 0265; A.11).  The shape terms were not used.

### 5. Two cells in one cluster and the band distance

**Question.** (Curator) Each cell has a stable, tight band; the clustering should respect it so
that distinct units are not merged.  Cluster 435 holds two cells: where were they joined, and what
measure would have kept them apart?

**Data.** The 5,201 first small clusters of `fiber-cluster` with 30 or more spikes, without the
spikes set aside as collided; standard windows; everything compared within 15–20 minutes.

**Method.** The band of a set of spikes (interquartile range / 1.349 per channel) and the band
distance of two sets (A.1): the difference of their medians at the real size over the mean band,
on the worst channel.  Pairs of pieces whose cell is known from the curated 435, and look-alike
units of the guide.

**Result.** The band is 1.08–1.21 noise SD for each cell in every window.  The merged cluster is
wider only where the second cell is a large share, so the width of a merged cluster does not show a
small second cell.  Pairs at or under a limit:

| pairs | n | ≤ 1.2 | ≤ 1.5 |
|---|---|---|---|
| main with main | 210 | 93 % | 98 % |
| main with its burst spikes | 98 | 54 % | 74 % |
| main with second | 61 | 5 % | 11 % |
| look-alike units of the guide (cosine > 0.9) | 2,381 | 0 % | 1 % |

The two were joined in `fiber-cluster` (locked-unit joins at cosine 0.971–0.987) and chained over
the recording by one mixed cluster in `fiber-overlap-merge`.  As a limit inside each finished
cluster, 1.2 brings the spikes with another guide unit from 6.3 % to 3.6 % and the pieces per unit
from 1.76 to 2.17; with the burst pieces joined again by timing, 4.7 % and 1.96.  Alone, without
the cosine, it is worse.

**Problems with the test.**
- The guide has the two cells of 435 as one unit, so it counts the correct split as an error.
- A cell's burst spikes are out of its band (54 % within 1.2): the limit needs the timing to give
  them back.
- One session, one seed.

**Outcome.** `--join-band` on every join of `fiber-cluster` and `fiber-overlap-merge`, and
`--bursts` (fk-0267, 0268).

### 6. Sorting noisy spikes one by one

**Question.** (Curator) For the noisy children under a parent: try the kNN split and clustering by
reference; does the firing history of the two units help with the ambiguous spikes; can the noise
correlated over 0.5–5 s give a local noise model that cleans a spike without artifacts?

**Data.** The clean children of the two cells of 435 as references; 687 clean spikes held out.
"Disturbed" = the median of another unit added at 2–14 samples, 0.6–1.2 of its size.

**Result.**

| method | clean | disturbed |
|---|---|---|
| kNN split as in Klusters (whole session), standard | 92.9 % | 79.4 % |
| the same, stderiv | 54.9 % | 53.4 % |
| nearest clean spikes of each cell, same minutes | 96.6 % | 82.6 % |
| second spike fitted and taken off first, then that | 96.4 % | 94.9 % |
| Recluster Against References, by 20 minutes | 85.5 % | 54.3 % |

Firing history alone: AUC 0.835 with a quarter of the spikes known, 0.920 with all.  On spikes the
shape leaves unclear it adds about 5 points; it never overturned a spike the shape was sure of.
The noise: what is correlated over 0.5–5 s is its level, not its waveform; a local covariance
predicts no better than the session's.  The samples next to a spike predict 31 % of the noise under
it, and taking that off lowers what is left about the median by 28–31 %, but does not separate the
two cells better (wrong 0.4 → 0.4 %).

**Problems with the test.**
- The disturbed spikes use the units' own medians, which are then searched: 94.9 % is an upper
  value, and a partner the sort does not have stays in.
- Two cells of one cluster on one shank.
- With the other cell's template the noise removal bends the median by about 1 SD towards that
  cell: the identity must be known first.

**Outcome.** `fiber-sift` (fk-0269, 0270; A.10): the second spike off, the nearest clean spikes of
the same minutes, the history.  No noise model before sorting.

---

## 2026-12-28

### 7. The full `r2` run against the run before

**Question.** With the band limit, `fiber-sift` and `fiber-collide`, is the full run better than
the last one?

**Data.** `r2_fc_cluster_final` against the last `fc_cluster_final`; the same 1,354,419 spikes.

**Result.**

| | last | r2 |
|---|---|---|
| clusters of 300+ spikes | 131 | 149 |
| band on the worst channel (noise SD) | 1.47 | 1.33 |
| spikes in windows with a band over 1.5 | 29 % | 12 % |
| clusters holding two distinct shapes | 12 | 1 |
| guide: foreign spikes | 18.3 % | 16.8 % |
| guide: pieces per unit | 2.34 | 2.81 |

One bursting pyramidal cell (guide unit 25) is cut in four: no pair of spikes under 2.5 ms between
any two of the pieces where 26 to 82 are expected.

**Problems with the test.**
- The guide is no truth.
- Part of the last sort's "two shapes" is a cell's own burst spikes.
- The gate proposed from it (join what the band refuses when the timing says one cell) fires for 9
  pairs, 6 right and none wrong by the guide, with limits chosen on this same sort.

**Outcome.** The gate was not built as such; `fiber-cells` (entry 9) joins by shape and timing.

### 8. Children reviewed across parents along the drift

**Question.** (Curator) A cross-parent, drift-aware review of the children's links.

**Data.** `r2_cells`.  803 of 2,465 children have 25 clean spikes in a 20-min piece; they hold
1,066,724 of 1,238,507 spikes.

**Method.** For a child and any parent, the parent's spike at the child's drift position and time
is predicted from the parent's other children, the child itself left out; the cost is the band
distance to that prediction.  Children hidden from their parent test it.

**Result** (hidden children given to a wrong parent):

| parent's spike taken from | wrong |
|---|---|
| all its children | 10.8 % |
| children within 20 min | 6.6 % |
| children within 4 µm of drift | 4.4 % |

Planted: of 120 children put under a look-alike parent, 97 come back.  On the sort: 34 children
moved; the guide judges 1 of them (put right).  Merging whole parents does not gain from the drift.

**Problems with the test.**
- The drift table was measured on the same cells.
- The guide judges 300 of the 803 children; the effect on its score is nil.
- 1,662 children (14 % of the spikes) have too few clean spikes to be reviewed.
- 18 of the 28 children still under a wrong parent belong to a unit that leads no parent: they
  cannot be moved, the parent has to be divided (entry 13).

**Outcome.** The prediction at the same drift position is `fiber-cells`' placement and review
(fk-0274; A.8).

### 9. Cells built from the pure children

**Question.** (Curator) The children are clean but sometimes under the wrong parent, and the sort
is under-clustered; the end should be 40–60 clusters.  Build the cells from the pure core children
first.

**Data.** The full `r2` run from `r2_fc_cluster_placed`.

**Result.**

| sort | clusters of 300+ | spikes with another guide unit | F1 |
|---|---|---|---|
| placed (input) | 150 | 16.9 % | 0.631 |
| `fiber-cells` | 59 | 21.0 % | 0.646 |
| + `fiber-sift` + `fiber-collide` | 60 | 20.9 % | 0.647 |

Building from the children alone, forgetting the run's clusters, was worse (F1 0.616, 73 cells):
the clusters carry the evidence of the chunk overlaps.

**Problems with the test.**
- All three columns lean on the guide.
- This first version judged the timing of a join by the compared children only; its sort
  (`r2_auto_cells`) was over-joined (contamination 0.45 by timing).  Fixed in fk-0279 (entry 11).
- The morphology restricted to clean children was tested on synthetic shapes only.

**Outcome.** `fiber-cells` (fk-0274 to 0278; A.8).

### 10. Pyramidal cells only: drift and spread

**Question.** (Curator) How are the numbers for pyramidal cells only; do the cells follow the drift
as their amplitude says, with a reasonable variance about the fits?

**Result.** The 32 guide units of the usual scores are the pyramidal ones (the three fast units
were already left out).  Of 34 cells seen over 10 µm or more, 23 follow the predicted change of
their footprint (correlation ≥ 0.8, slope 0.6–1.6); 79 % of the change is explained.

**Problems with the test.**
- The drift was measured from these same cells.
- **Corrected by entry 11:** "36 of 46 cells have the spread expected for their size" used an
  expectation fitted on those same cells and a spread averaged over the waveform.  It could not
  show that all of them are too narrow, which they are.

**Outcome.** None.

### 11. Does the spread of the amplitude scale with the amplitude?

**Question.** (Curator) The variance of the amplitude should scale with the amplitude.

**Data.** `r2_auto_cells`, 44–46 pyramidal cells; 15,489 pairs of clean children close in time and
alike in shape (5,651 of one guide unit).

**Method.** The size of each spike is its projection on the cell's median of the same 20 min, the
noise of the projection taken off, the SD from the interquartile range.  Then a band that grows
with the amplitude, width² = band² + (g·A)², in the band distance of a join (A.1.3).

**Result.** Within a cell the SD rises with the amplitude (log-log slope 0.43; proportional would
be 1).  Across cells the relative SD falls with size: large cells 3–5 %, small ones 10–17 %, and
every matched cell is narrower than its guide unit (6.8 % against 9.5 %).  The fixed limits cut
large cells too narrow.  Right joins at 5 % wrong: fixed band 87 %, g = 0.15 91 % (large cells 80 →
86 %).  Without labels, by timing: the 990 pairs only the growth lets through have 0.02 ± 0.02 of
the close pairs of separate cells, the 990 only the fixed limit lets through 0.53 ± 0.15.

**Problems with the test.**
- The join comparison uses guide labels; the timing comparison does not.
- 5 % and 10 % gave less; more than 15 % was not tried.
- The growth in the first cut (`--band-grow`) was tested on 50 min only and is off, to keep the
  first clusters tight.
- The measure moved from the guide to the timing here: of the guide's units, 18, 21, 22, 31 and 35
  are over-merged by their own refractory period.

**Outcome.** `--join-grow` 0.15 on every join in `cluster-gates`, and the timing fault of
`fiber-cells` fixed (fk-0279 to 0282).  Full session: contamination 0.45 → 0.22, F1 on the 12 clean
guide units 0.831 → 0.865.

### 12. A curated cluster of three cells

**Question.** (Curator) "Number 12 had 3 different neurons in it."

**Data.** His saved curation of `r2_auto_cells`: cluster 12, 31,355 spikes, 198 children.

**Method.** Pairs 0.8–2.5 ms apart between groups of clean children against the number independent
cells would give, and the rate of firing together at 3–20 ms against chance.  Control on large
clean children of known cells: the same cell 0 close pairs of 99 expected and 3.8 times chance at
3–20 ms; different cells 565 of 379 and 1.35 times.

**Result.** At least three groups: cell 1 (20,316 spikes; 18 close pairs of 101 with itself), a
flat cell (8 of 8.5 with cell 1) and a group on the bottom channels (16 of 12.6).

**Problems with the test.**
- **Corrected the same evening:** the first version said the two shapes of cell 1 are one cell (5
  close pairs of 19.7 by whole children).  With only the surest spikes the firing together falls
  from 2.8 to 1.1–1.5 times chance, which leans towards two cells.  Not settled: few pairs are
  left.
- The bottom-channel group may be two cells; too few pairs.

**Outcome.** None directly; the lesson is in entry 13.

### 13. A curated cluster of two units, and a test for it

**Question.** (Curator) Cluster 20 is two units; how can that be found automatically?  The parents
are meant to isolate the space so that similar units can be separated in it.

**Data.** `r2_auto_cells2`.  Cluster 20: 5,286 spikes.  For the test: 64 clusters of 600+ spikes;
13 that are single by timing; 24 pairs of timing-clean clusters joined on purpose.

**Method.** Two shapes fitted to one half of a cluster's spikes in moving windows, the other half
judged with them; two numbers decide (A.9): the **dip** of the count between the two shapes, and
the share of successive spikes 3–20 ms apart that lie on different sides (**flips**; a coin gives
about half).

**Result.** Cluster 20: a deep dip; the shape changes inside bursts in 6 % of successive spikes.
The whole cluster passes as clean by its refractory period (2 close pairs of 22.6 expected).  Of
the 13 single clusters none is flagged; of the 24 joined pairs 19 are, 18 of them divided with 85 %
or more of the spikes right.

**Problems with the test.**
- Both limits were chosen on this shank after seeing the numbers.
- It misses clusters with several small foreign cells (36, 37, 472, 486, 657: mixed by timing, no
  dip), two units that never fire in the same period, and cells that do not burst.
- A few misplaced spikes make two bursting cells look like one, because most 3–20 ms pairs come
  from the same cell: timing has to be asked of the surest spikes.
- In 1 of the 24 pairs the two were found but divided wrongly (52 % right).

**Outcome.** `fiber-divide` (fk-0283 to 0285; A.9).  Full session: 9 parents divided, pyramidal
clusters of 300+ 55 → 67, F1 on the 12 clean guide units 0.855 → 0.865.  Also measured there:
planted collisions given to the wrong unit, raw 16.5 %, partner taken off 2.5 %, partner fitted
with the unit 1.7 %, clean spikes 0.8 %.

### 14. Can electrode impedance explain the misfit of the models?

**Question.** (Curator) How much can impedance differences between channels (250–450 kΩ) change
the agreement with the forward models, through their frequency response and phase?

**Method.** Forward: an electrode (series resistance + constant-phase element) against the
amplifier input and a shunt capacitance, put on 12 recorded units.  Reverse: a 5-sample filter per
channel fitted on half of 65 pyramidal clusters and scored on the other half, 100 splits.

**Result.** At 250–450 kΩ and 12 pF: mean loss 2.6 %, gain spread over channels 1.2 %, delay spread
1.5 µs, waveform cosine with itself 1.0000.  A fitted filter per channel lowers the misfit from
0.151 to 0.142; about 94 % of it stays whatever filter is used.

**Problems with the test.**
- The shunt capacitance, the acquisition's analogue filter and the impedance per site are not
  known; the constant-phase exponent is a typical value.
- The 100 splits overlap, so their counts are not independent tests.
- 52 of 65 units chose the farthest distance in the model library: the edge of the grid was
  reached, and those distances should not be read as real.

**Outcome.** No impedance term in the models.  Papers:
[Nelson 2008](https://doi.org/10.1016/j.jneumeth.2007.12.010),
[Neto 2018](https://doi.org/10.3389/fnins.2018.00715) ([references](references.md) 26, 27; the
cell models: 13).

### 15. A cluster that is two interneurons firing together

**Question.** (Curator) What happened to the group where two interneurons collide?

**Data.** `r2_auto_cells3`.  Cluster 768, 4,503 spikes; the interneurons are clusters 2 and 8.

**Result.** It was not resolved.  The cluster's median is 2 + 8 at 0.91 and 0.93 of their size, 3
samples apart, but other spikes blur it (7.7 % left) and fill its refractory period, so the rule
for such clusters (fk-0266: the median and the timing of the whole cluster) passed over it.  Asked
per child and per spike instead, with the timing first: a larger unit is silent around the
cluster's clean spikes, and most children are that unit plus one other (A.11.4).

| cluster | spikes | moved | left over |
|---|---|---|---|
| 768 | 4,503 | 3,033 | 1,470 |
| 29 | 6,628 | 4,699 | 1,929 |
| 1050 | 1,278 | 845 | 433 |

Around the moved pairs the interneurons 2 and 8 have 73 spikes 1–2 ms away for 611 expected.

**Problems with the test.**
- Shape alone does not decide: real cells are imitated by two other units to 2–3 %.  Timing alone
  does not either: three pairs of clusters are silent around each other but one unit explains them.
- The names of the small partners rest on the shape; they fire too seldom for the timing test.
- Weakest part: the 412 spikes given to unit 8 alone (11 close pairs of 29 expected).
- Clusters 29 and 1050 were not known before, so nothing checks them but the timing.

**Outcome.** fk-0286.  It also fixed three faults of fk-0266 found on the way.

### 16. Two cells that share one hour of six

**Question.** (Curator) Cluster 4 of the curated `r2_auto_cells3` holds 2–3 units.

**Result.** Two cells, no third found: on channel 4 over channel 2 the one is at 1.0 and the other
at 0.4 in the same minutes; bursts keep to one side (changes 0.04 of a coin, 51 pairs).
`fiber-divide` passed over it (dip 0.00) because the two share only an hour of six and the larger
cell's 14,000 spikes lead the search.  Asked in 90-min stretches the same test finds it (dip 0.34
and 0.74).

**Problems with the test.**
- Asked of many stretches, the test needs stricter limits; the looser ones cut a single curated
  cell falsely.  The limits for stretches (20 burst pairs, flips ≤ 0.30, 60 changes of side) were
  set on the faults met on this group.
- A cell drifting fast also shows two shapes that its bursts keep to; hence "take turns within the
  minute".
- One random half tipped parents at the limit either way; hence two of three halves.

**Outcome.** `--stretch-min` and `--carry-on` (fk-0287).  Full session: pyramidal clusters of 300+
65 → 72, F1 0.865 → 0.867; with another seed 98 of 100 spikes under the same parent.  The curated
cluster 6 turned out to be one cell (0 close pairs of 9.5, one heap), a third of it collided
spikes that can look like more groups.

---

## 2026-12-29

### 17. Is a cluster with three or four groups one cell?

**Question.** (Curator) Unit 2 of `r2_auto_cells5` has 3–4 units, maybe.

**Data.** Unit 2: 335,313 spikes, 107 children; 228,244 clean.

**Result.** One interneuron that drifts.  Its clean spikes have 78 pairs 0.8–2.5 ms apart for 12,342
expected (0.6 %), and the large children keep that refractory period with each other where they
meet in time.  The groups are the shank moving: channel 1 falls from 12 to 4 noise SD and channel 5
rises from 4 to 14 over the session.  Foreign spikes: roughly 1 %.

**Problems with the test.**
- The children that look like separate groups mostly do not overlap in time; the refractory test
  between them rests on the minutes where they meet (8 to 856 expected pairs).
- At 280–300 min one channel grows while the neighbouring units stay as they are: not drift of the
  shank.  The refractory period holds, so it is taken as the same cell; the cause is not known.

**Outcome.** None.

### 18. What is in the reserved cluster

**Question.** (Curator) How many true collisions are in the reserved cluster (the collided spikes
without a unit)?

**Data.** `r2_auto_cells5`: 23,875 spikes, 20,244 that `fiber-place-collided` could not place and
3,631 left over by `fiber-collide`.

**Method.** Each spike fitted with one unit and with two (sizes 0.6–1.5, up to 12 samples apart)
against the units' shapes of the same 5 min.  Shape alone does not decide (two units fit 16.7 %;
with the second one's channels reversed, 11.7 %), so each named cell is tested by timing: a spike
that holds a cell has no other spike of that cell 1.1–2.5 ms away.

**Result.**

| | spikes | larger named cell is there | smaller too |
|---|---|---|---|
| one unit fits | 3,763 | 0.76 | – |
| two units fit | 4,029 | 0.87 | 0.84 |
| neither | 10,165 | 0.62 | 0.36 |

Both cells named and borne out: about 6,200–7,600.  Not collisions as far as the shape says: 3,763.

**Problems with the test.**
- The timing test weighs the fast cells most; the shares are assumed for the rest.
- The range for "both" comes from two shares that cannot be tested together on one spike.
- A cell's own distorted spike counts as "a known cell plus something".

**Outcome.** `fiber-collide --give-back` (fk-0288; A.11.5).  The rules were chosen by the close
pairs around the spikes each rule takes: taken, 0.03 (larger) and 0.09 (smaller) of chance; the
looser gain of 0.2–0.3, 0.11 and 0.48.  On the session 3,137 two-unit and 2,368 one-unit spikes go
back and 18,370 stay; around them their unit has 12 spikes 1–2 ms away for 211 expected.  Agreement
with the guide of the pairs is 0.27 for the larger unit: the guide often gave such a spike to the
smaller cell.

### 19. A better template for subtracting a partner?

**Question.** Should Klusters' template for subtracting a partner (the mean of the unit's 300 clean
spikes nearest in time) become `fiber-collide`'s (a median, and the medians of the children firing
there, the best taken)?

**Data.** `r2_auto_cells6`, 62 units with 500+ clean spikes; 14,252 planted collisions (a real
clean spike of another unit added to a real clean spike, lags −8 to +8); control: the same rows
with nothing added.

**Result.**

| template | found | partner left, median | subtracted with no partner there |
|---|---|---|---|
| mean (as it is) | 98.2 % | 0.144 | 6.2 % |
| median | 98.3 % | 0.145 | 6.3 % |
| median + children | 99.0 % | 0.144 | 8.0 % |

**Problems with the test.**
- The clean spikes are clean already, since `fiber-collide` marked the collisions; on a sort
  without that the median might matter.
- The floor of "partner left" (about 0.14) is the noise the planted spike brings.
- What does move the numbers is the acceptance limit, not the template; it was left as it is.

**Outcome.** No change.  The suggestion was wrong.

### 20. Pyramidal spikes the guide does not have

**Question.** (Curator) How many new pyramidal-cell spikes has the new round found, by cell?

**Data.** `r2_auto_cells6` (1,354,419 spikes) against the guide (1,651,729).

**Method.** Pyramidal cells: clusters of 300+ spikes whose mean waveform has a trough-to-peak of
0.45 ms or more (72 cells, 302,457 spikes).  Each new spike is paired with the nearest guide spike
within 4 samples, one to one (A.12.1).  "New" = paired with the guide's cluster 0 or 1, or with
nothing.

**Result.** 135,394 of 302,457 (45 %) are in no guide unit: 63,251 from its cluster 1, 19,829 from
cluster 0, 52,314 with no guide spike.  14 cells are over 80 % new and hold 79,992 of them; the
other 58 are 21 % new in the median.  12,038 pyramidal-cluster spikes are in the guide's fast units.

**Problems with the test.**
- The record is 32 samples, so the trough-to-peak ends at about 0.55 ms: the type is a wide or
  narrow call.
- The three largest "new" cells (5, 54, 632) come mostly from the guide's cluster 1 and were not
  checked for being single units.
- The count is of the `r2` sort, not of the `r3` round the question meant.

**Outcome.** None.  Background: [references](references.md) 1 (how far a hand sort can be
trusted) and 10 (cell type by the width of the waveform).

---

## 2026-12-30

### 21. Which channels, and which space, to realign in

**Question.** (Curator) Klusters' realign on the two largest channels works for spikes with their
power on two or three channels and hurts those with their energy spread over the channels; the
effect is subtle but changes how a cluster splits.  Later: aligning in stderiv and then splitting
in standard separates better.

**Data.** `r2_auto_cells6`.  Test 1: 65 cells of 1,000+ spikes.  Test 2: 656 pairs of them with a
template cosine of 0.80 or more, 1,000 spikes each.  Test 3: the rows that exist in both spaces
(an older spike list of the same recording, 1,354,421 rows, the cells given by spike time), 300
pairs.

**Method.** A simplified copy of the realign: two passes, shifts −3..+3 samples, score = spike ×
template on the channels that count.  Test 1: a template moved by a known shift plus a real
residual of another cell; the share of spikes not put back.  Tests 2 and 3: two cells merged,
realigned to the merged mean, featured (three components per channel), and the share of spikes
whose 10 nearest neighbours are mostly the other cell (A.12.2).

**Result.**
- Test 1: with a template and fixed channels the channel count hardly matters (broad cells 19.0 %
  wrong with the top 2, 20.8 % with all 8).  A spike-by-spike peak on each spike's own two channels
  is far worse (59.3 % for broad cells).
- Test 2: the channel rule makes no difference (all 8 against top 2: better in 103 pairs, worse in
  119).
- Test 3, with the session's own PCA as features:

| align in | split in | wrong-neighbour share, mean |
|---|---|---|
| not realigned | standard | 4.05 % |
| standard | standard | 3.99 % |
| stderiv | standard | 4.08 % |
| stderiv | stderiv | 7.73 % |

Splitting in standard beats stderiv in 285 of 300 pairs.  Aligning in stderiv is not better than
aligning in standard (better in 46, worse in 88).

**Problems with the test.**
- The curator's observation was **not reproduced**; that does not show it wrong.  The realign here
  has whole-sample shifts and no score threshold, no correlation window and no PCA refinement, and
  the records are shifted by cropping 32 samples.
- A pair is two clean cells of 1,000 spikes each, not a real mixed cluster with drift and
  collisions.
- In test 2 "not realigned" means each cell as its own stage left it, already aligned cell by cell;
  realigning the mix then costs a little (worse in 258 pairs, better in 83), which says nothing
  about realigning a raw cluster.
- No example cluster of the effect was at hand.

**Outcome.** Open.  A realign to several shapes instead of one mean was proposed and not tested.

### 22. How many of the named second spikes are there

**Question.** (Curator) In Klusters 368,710 rows of the group show as collision rows, and some
partners look like nothing is there.  How many are false?

**Data.** `r2_c9_final` (the stage of `r2_auto_cells6`): 1,354,419 rows, 378,922 of them naming a
partner (28.0 %).  Not the curator's own stage; the counts are close.

**Method.** Where the partners come from (the `.collide` table against the `.eap`).  Then three
checks on 120,000 of the partners kept from earlier stages and on all of `fiber-collide`'s own:
(1) the row less its unit's median at the best size; the deepest trough within one sample of the
partner's place, in noise SD, against rows that name no partner at the same offsets; (2) that
depth over the named unit's own trough; (3) how often each unit is named against what its detected
firing gives by chance inside the range of offsets (42 samples).

**Result.**
- 366,432 partners are **kept from the input stage's `.eap`** and never fitted again
  (`fiber-place-collided` wrote them); `fiber-collide` adds about 21,000 rows of its own.
- Offsets of the kept ones run from −15 to +26 samples, with 18,310 at +24.  The record's trough is
  at sample 13 of 32, so for 33.9 % the partner's trough lies outside the record.
- Check 1: 82.1 % of the testable kept partners (65 % are testable) lie above the control's 95 %
  level, so at least 81 % hold a real deflection; `fiber-collide`'s own: 82.7 %.  Median depth 4.4
  noise SD, control 1.3.
- Check 2: 78.6 % lie within 0.6 to 1.5 of the named unit's size (control rows: 5.7 %).
- Check 3: named 366,432 times, 80,334 by chance: 4.6 times.  27 units are named more often than
  they have rows; they hold 57 % of all partners (unit 41: 60,141 rows, named 81,429 times; unit
  2388: 6,803 rows, 30,455 times).
- No partner is a detected row: 0.4 % have a row within 2 samples, 0.1 % at the mirrored time.  Only
  0.6 % of the gaps between rows are below 32 samples (independent firing at this rate: 6.1 %), a
  dead time of one record; that alone costs about 90,000 spikes.

**Problems with the test.**
- Check 1 is partly circular: the rows were set aside for having a second deflection.
- A third of the partners cannot be tested from the record at all.
- Chance from detected rows is a lower bound for small units, which may have many undetected spikes.
  A factor of 17 to 54 for single units is still not plausible.
- "The named unit is wrong" is inferred from counts and size, not shown spike by spike.

**Outcome.** `fiber-partner-rows` and `stage_rows` (0.200.0): the partners that stand apart
become rows, tested with check 1 against the unit's own clean spikes, and a partner that is not
there is no longer named; `fiber-pursue` is back in `cluster-gates`, and `fiber-cells`,
`fiber-divide`, `fiber-sift` and `fiber-collide` run once more on the rows.  Not run on a session
yet.  Open: `fiber-collide` still keeps the names it is given for partners nearer than 8 samples.

