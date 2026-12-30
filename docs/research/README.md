# Research journal

What was tested while fiber-kit's sorting stages were built, how it was tested, and what may be
wrong with each test.  The stage reference ([../stages.md](../stages.md)) and the changelog say what
a stage does and what changed; this journal keeps the questions and the measurements behind those
changes, including the ones that led to nothing.

## Contents

- **[journal-2026-12.md](journal-2026-12.md)** — the entries of 2026-12-26 to 2026-12-30: the strip
  on a full session and the spikes' low-frequency part, the shapes of the spikes, the band limit on
  joins, `fiber-sift`, `fiber-cells`, the amplitude-scaled limits, `fiber-divide`, the clusters that
  are two units firing together, the reserved spikes, and the realignment tests.
- **[appendix-algorithms.md](appendix-algorithms.md)** — the measures the stages share and the
  stages of the `cluster-gates` plan from `fiber-cluster` to `fiber-collide`, each as formulas and
  pseudocode, and the measures the journal's tests use.
- **[references.md](references.md)** — the papers behind the journal's entries and the appendix's
  measures, each with a checked DOI, what it was used for and whether it was read in full.

Earlier work (before 2026-12-26) is not in the journal yet.  It is described where it ended up:
[../methods.md](../methods.md) (the numerical primitives with their validation),
[../morphology.md](../morphology.md) (the forward model), the comments of the profiles
(`src/fiber_kit/fiber-kit-*.yaml`) and the changelog.

## The form of an entry

Every entry has the same six parts, so that a reader can judge a number without the conversation
it came from:

| part | what it holds |
|---|---|
| **Question** | what was asked, in one or two sentences, and by whom when it was the curator's |
| **Data** | the session, group, sort (stage name) and the spikes used; what was left out |
| **Method** | what was computed, with the limits and counts needed to repeat it |
| **Result** | the numbers, in a table when there are several conditions |
| **Problems with the test** | what the test cannot show, what was chosen after seeing the numbers, what is circular, what was not run |
| **Outcome** | the patch it led to (`fk-NNNN`, `ns-NNNN`), "proposed, not built", or "no change" |

Rules for the entries:

- **The guide is not a truth.**  "The guide" is the curator's older sort of the same recording
  (made with neurosuite-2 and the tools of that time).  It is over-merged in places and misses
  spikes; a score against it says how far a sort is from it, not how right the sort is.  An entry
  says which of its numbers lean on the guide.
- **Timing is the independent check.**  Where an entry can, it tests a claim about cells with the
  spike times (pairs inside the refractory period against the number chance gives; appendix A.2),
  which no shape measure has seen.
- **A limit chosen on the data it is judged on is said to be so.**  Nearly all limits below were set
  on one shank of one session (`sirotaA-jg-000005-20120312`, group 6, lineage `-e`).
- **A negative result is an entry.**  So is a correction of an earlier entry: the earlier text
  stays, and the correction names it.
- **Numbers are quoted as measured.**  A number that was not measured is not given.

## The data of the entries

| name | what it is |
|---|---|
| session | `sirotaA-jg-000005-20120312`, rat CA1, 351.8 min, 32,552 Hz; lineage `-e` (EMG removed) |
| group 6 | one shank, 8 channels, 1,354,419 detections |
| waveforms | `standard` (the filtered samples) and `stderiv` (each channel less the mean of two neighbours, then the difference between successive samples); records of 32 samples, the peak at index 14 |
| the guide | `jg05-20120312.clu.6` / `.res.6`: 1,651,729 spikes; cluster 0 231,079, cluster 1 126,941, 35 units 1,293,709 (units 8, 10, 15 are fast cells) |
| sorts | `fc_cluster_final` (run of 2026-12-24), `r2_fc_cluster_final` (the `r2_` run), `r2_cells`, `r2_auto_cells` to `r2_auto_cells6` (the later stages run again on `r2_fc_cluster_placed`) |

Cluster numbers in an entry are those of the sort it names.  Klusters renumbers a sort when it
saves it, so the same cluster can carry two numbers; an entry says so where it matters.

## Adding an entry

1. Add it to the journal file of its month (`journal-YYYY-MM.md`), under its date, in the six parts
   above.  Start a new file for a new month and list it under *Contents*.
2. Name the code that made the numbers (a script in the repository, a test, or "workspace only"
   when it was not kept).
3. If the entry changes a formula or a default, change the appendix in the same commit.
