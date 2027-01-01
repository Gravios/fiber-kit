# Changelog

All notable changes to **fiber-kit**. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); this project uses semantic-ish
`0.MINOR.PATCH` versions (each minor adds a tool or a self-contained capability).

## [0.200.3] — fiber-morpho-drift: too few placed units is no drift, not a stop

### Fixed
- `fiber-morpho-drift` ended a run when fewer than 4 units were placed well enough (`fewer than 4 units to fit`; seen on
  g3 of 0312 -e, 2 of 15 fitted units, step 7 of `cluster-gates`).  With `FK_MORPHO_MISSING: skip`, which the profiles
  set so that a group without a morphology package goes on, this now counts the same way: no table is written, the stage
  ends well and says why, and `fiber-autosort`, `fiber-cells` and `fiber-divide` go on by time alone, as they do without
  a table.  With `error` it stops as before.  A table of an earlier run under the same name is left, and the message
  says that it will be read.

## [0.200.2] — fiber-divide: a parting that leaves no spike to ask is answered

### Fixed
- `fiber-divide` stopped with `ValueError: zero-size array to reduction operation minimum` (seen on g5 of 0312 -e,
  step 12 of `cluster-gates`): asked by stretches, a parting can leave no spike that is both outside a known collision
  and in a window where both shapes are there, and the count of turns took the first time of none.  Such a parting
  now counts as one the units do not meet in, so it does not pass, as before for partings with too few spikes.
- `fiber-divide`: a parent, or a stretch of one, with fewer spikes outside a collision than two units need is not
  asked, before the percentile of none is taken (an `IndexError` on a stretch whose spikes are all in collisions).

## [0.200.1] — fiber-partner-rows asks every unit before a spike goes to none

### Changed
- `fiber-partner-rows`: a second spike that does not look like the unit the `.eap` names is tested against every other
  unit except its row's own (`--any-unit`, on; `FK_PARTNER_ROWS_ANY_UNIT`).  The unit whose median fits best, within
  `--min-corr`, `--min-scale` and `--max-scale` and `--any-margin` (0.05) ahead of the next, gets it, as a second new
  child of that unit: the spikes named for a unit and those found for it are two children.  What fits no unit still goes
  to the one new cluster.  The report has a column `rows_other_unit`.
- Why: in the first run on g6 0312 -e (`r4_`), 94,000 of about 360,000 added rows went to that cluster, and its two
  largest groups by shape look like small spikes of an existing unit.  docs/stages.md has the run's numbers.

### Tests
- `test/test_partner_rows.py`: wrongly named spikes go to the unit whose shape they have, as one new child of it
  (NEGATIVE CONTROL: `--any-unit 0` sends them to the new cluster); planted spikes of no unit's shape go to the new
  cluster.

## [0.200.0] — the spikes no row holds become rows, and the cells are judged once more

### Added
- `fiber-partner-rows` (`fk partner-rows`, plan step, `FK_PARTNER_ROWS_*`): the second spikes of the collision rows that stand
  `--gap` (8) samples or more from their row's peak become rows.  Unit by unit: the recording is cut at the partner's time, the
  row's unit is taken off, and the deepest trough left there must beat what the unit's clean spikes leave at the same offsets
  (`--null-q` 0.99, `--min-depth` 3 noise SD).  A spike that looks like the unit the `.eap` names goes to it as one new child;
  any other goes to one new cluster of second spikes no unit explains.  The record follows the test: a partner that is not there
  is no longer named (`--drop-empty`), one that became a row is named by that row's cluster and offset.  Writes an added-rows
  stage with its `.eap`, `.spkc` and a report per unit.
- `stage_rows`: a stage that holds more rows than the group's files can be read.  `fiber-cells`, `fiber-divide`, `fiber-sift`,
  `fiber-collide` and the `.spkc` they write take the stage's times and waveforms through it, and pass the added rows on to
  the stage they write.  The added-rows format's code moved here from `fiber-pursue`.
- `docs/research/journal-2026-12.md`, entry 22: how many of the named second spikes are there (g6 0312 -e).

### Changed
- The `cluster-gates` profile: `fiber-pursue` is back, followed by `fiber-partner-rows`, and `fiber-cells`, `fiber-divide`,
  `fiber-sift` and `fiber-collide` run once more on the rows (`cells_2` … `collide_2`), into `fc_cluster_grown_final`: the
  profile's sort and the stage to curate.  `fc_cluster_final` is as before, the sort on the group's own rows: the morphology
  steps read it, and so do neurosuite-3's `ndm_stripdat` and `fiber-rounds`, which do not read a stage with added rows; in a
  cleaning round it stays the stage to curate.  23 steps.
- `fiber-pursue` writes its stage's `.eap`: the input stage's, with each new spike naming its cluster.  It is no longer a plan's
  last step.
- `fiber-divide`: when `FK_DIVIDE_SPKC` names a stage of other rows (the second pass), it reads its input stage's own `.spkc`.

### Not changed, to know
- `fiber-collide` still keeps the partners its input `.eap` names without fitting them again; `fiber-partner-rows` only tests
  those at `--gap` samples or more.
- The lineage record (`fiber-pcatree`) notes nothing for a step whose input and output hold different rows.
- The new stage was run on a synthetic recording only; its limits are not tuned on a session.

### Tests
- `test/test_partner_rows.py`: planted second spikes become rows on their sample, in their unit, as one new child; wrongly named
  ones go to one new cluster; NEGATIVE CONTROL: a name with nothing there makes no row and is dropped from the record
  (`--drop-empty 0` keeps it); a partner nearer than `--gap` stays a name (`--gap 4` makes it a row); `stage_rows` by index,
  mask, slice and number; `fiber-cells`, `fiber-divide`, `fiber-sift` and `fiber-collide` run on the stage and keep its rows;
  after `fiber-pursue` the pursued rows are in the output; no `.fil` stops the stage or passes the input on.
- `test/test_profiles.py`: the plan's new steps, their names and stages.

## [0.199.2] — references for the research section (docs)

### Added
- `docs/research/references.md`: 27 papers behind the journal's entries and the appendix's measures, by subject (sorting and how far a
  sort can be trusted; timing; cell types and the extracellular spike; collisions and template fits; the spike in the field potential;
  electrodes).  Each has a DOI resolved against its Crossref record (title, first author, year), the entry or appendix section it is used
  in and what for, and the mark "(not read in full)" where the paper was not read for this section.  Two papers the documentation names
  have no record that could be checked (Omlor & Giese 2011; "SLAy") and are listed without a link.
- The appendix points at the list by number (A.2, A.11, A.12, A.12.5), the journal at its head and in entries 2, 14 and 20.

### Changed
- `docs/research/README.md`, `docs/index.md` and the README list it.  No code changed.

## [0.199.1] — a research journal and the algorithms as formulas (docs)

### Added
- `docs/research/`: a **research journal** (`journal-2026-12.md`, 21 entries of 2026-12-26 to 12-30): for each test the question, the
  data, the method, the result, the problems with the test and what it led to; `README.md` has the form of an entry and the rules (the
  guide is no truth, timing is the independent check, a limit chosen on the data it is judged on is said to be so).
- `docs/research/appendix-algorithms.md`: the band distance, the timing measures and the windowed cosine as formulas, and
  `fiber-cluster`, `fiber-overlap-merge`, `fiber-autosort`, `fiber-place-collided`, `fiber-cells`, `fiber-divide`, `fiber-sift` and
  `fiber-collide` as pseudocode; the measures the journal's tests use.  Formulas marked *(code)* were read from the function named.
- `docs/pipeline.md`: a section on the `cluster-gates` plan, its steps in order and how to run it.

### Changed
- `docs/index.md` and the README list the research section.  No code changed.
- README: `fiber-sparse` was said to be in no profile; it is a step of the `cluster-gates` plan.

## [0.199.0] — ndm_fiber-kit takes a stage prefix

### Added
- `ndm_fiber-kit` parameter `prefix` (empty by default): put before every stage name the profile's plan writes, as `fk run --prefix`
  (`$FK_PREFIX`).  A pipeline node can so make a new sort of the same spikes beside the ones on disk (`r3_fc_cluster_final`), and the
  check for a group already sorted asks for the prefixed stages.  Letters, digits, `_` and `-`.

## [0.198.2] — the tests run side by side and leave a report

### Added
- `test/run_all.py` runs the checks side by side (`-j N`, default: the cores; the longest first, by the last report) and writes
  `test-report/report.txt`, `report.json` and `logs/<check>.log`: the machine and versions, and for each failure its kind (`check failed`,
  `exception: <Type>`, `missing package: <name>`, `timeout`, `crash (signal N)`, `generated file out of date`, `lint`, `exit code N`), the
  lines that name what failed and the end of its output.  `-k TEXT` runs the checks with TEXT in their name, `--failed` those that
  did not pass in the last report, `--timeout S` bounds one check.
- `test/test_run_all.py`: the kinds and the report.

### Changed
- `--fast` also leaves out the eight checks of over 100 s (the runner's knobs, the CNN, the profiles, the rounds); they run without it and in CI.

`--fast` on two cores: 181 of 182 checks pass side by side in 32 min (58 min of checks); `test_session_commit_peak.py` fails as before.

## [0.198.1] — fk copy takes the stage's collision record along

### Fixed
- `fk copy OLD NEW` left the stage's `.eap` behind, and with `--method` its `.spkc` too (the `.eap` has no method, the `.spkc` is in the waveform
  space, not the sort's).  Klusters reads the group's base `.eap` for a stage without one: another sort's collisions.  The `.eap`, `.spkc`, `.spkr`
  and `.fetr` of the stage are now copied; `--method` chooses the sort, and the files that go with it are copied whatever their method.

## [0.198.0] — fiber-collide gives collided spikes without a unit back

### Added
- `fiber-collide --give-back` (`FK_COLLIDE_GIVE_BACK`, 1): the reserved cluster of the collided spikes (16777215) is asked once more against the
  finished units.  A spike that two units explain, much better than one and better than two of which the second has its channels reversed, goes to the larger with the
  smaller as its partner; one that a single unit explains, and no other as well, goes back to it.  They go back only to a unit that is silent around them.
  The log and the table's notes say how many.

g6 0312 -e, the full session: 5,505 of 23,875 spikes go back (3,137 of two units, 2,368 of one); their units have 12 spikes 1-2 ms from them for 211 expected.
Agreement with the twelve clean units of the curated sort 0.867 -> 0.868.

## [0.197.0] — fiber-divide asks by stretches, and joins a parent to the one it carries on

### Added
- `fiber-divide --stretch-min` (`FK_DIVIDE_STRETCH_MIN`, 90 min, 0 = off): a parent that stays whole is asked again by overlapping stretches.  Two units may share only a part
  of the recording, and the one that fires alone the rest of the time then leads the search.  A stretch must show more than the whole: 20 burst pairs, two thirds
  of `--flips`, 60 changes of side while both are there, and near the limit two of three random halves of its spikes.  From there both shapes are carried along the drift.
- `fiber-divide --carry-on` (`FK_DIVIDE_CARRY_ON`, 0.65 bands, 0 = off): two parents that are one cell where they meet are put together, by the children that link
  them: near each other in the same minutes, and one refractory period.
- The stage's table names the stretch that told two units apart (`minutes`) and the parents put together.

g6 0312 -e, the full session: 7 more pyramidal clusters of 300 spikes or more (65 -> 72), close pairs of the clean spikes 0.082 -> 0.081 of chance, agreement with the twelve
clean units of the curated sort 0.865 -> 0.867; a cluster the curator called two units comes apart, 99 and 87 of 100 spikes right, and its first cell is
joined to the parent that held its later hours.
## [0.196.0] — fiber-collide finds a cluster of two units by its children

### Added
- `fiber-collide` names a cluster that is only two other units firing together also where other spikes blur its median: a larger unit is silent around
  its clean spikes, and most of their children are that unit plus one other.  The other unit may differ from child to child, and each spike takes the pair that
  leaves least of it.  g6 0312 -e: clusters 768, 29 and 1050 (12,409 spikes) are found, and none of the other 73 units; 8,577 spikes go to a unit.
  The two interneurons have 73 spikes 1-2 ms from the pairs for 611 expected; no record names the three clusters any more (20,808 did).
- The timing has the last word: moved spikes with the same unit and partner go back when one of the two is not silent around them.

### Changed
- What is left of such a cluster goes to the reserved cluster of the collided spikes without a unit (16777215) and names nothing in the `.eap`; it stayed in
  the cluster before.

### Fixed
- The size of the larger unit in a moved spike had no lower limit, only the partner's had: a spike that held a third of it was given to it.  Both are
  now within `--b-min` and `--b-max`.
- The pair was tried only next to the shift the larger unit has alone, which a strong partner pulls away: with a lag of 3 samples whole pairs were missed.
- A moved spike may leave no more than 99 in 100 of the unit's own spikes do (was 999 in 1,000).

## [0.195.1] — cluster-gates divides the parents

### Changed
- The `cluster-gates` profile runs `fiber-divide` between `fiber-cells` and `fiber-sift` (`fc_cluster_cells` -> `fc_cluster_divided`), with the drift table
  and the cleaned collided spikes it already makes, and sets `FK_CELLS_COBURST: 0.5`.  g6 0312 -e: 9 parents hold more than one unit; pyramidal clusters of 300
  spikes or more 55 -> 67, close pairs inside them over those of separate cells 0.222 -> 0.219, agreement with the twelve clean units of the curated sort 0.854 -> 0.864.

## [0.195.0] — fiber-divide, the look-alike units inside a parent

### Added
- `fiber-divide` (`FK_DIVIDE_*`, plan stage, after `fiber-cells`): a parent isolates a small part of the space, and features made from it alone part two
  units that the whole session's cannot.  Two shapes are fitted along the drift, made from one half of the spikes and tried on the other.  The parent is divided where
  the spikes lie in two heaps (`--dip`), the spikes of a burst keep to one of them (`--flips`), and the two take turns within the minute; then each
  part is asked again.  g6 0312 -e: none of 13 single cells divided; of 24 pairs of alike cells put together 19 found; a cluster the curator called two units, which
  the refractory period had passed (2 close pairs of 22.6), divided as he had, 94 of 100 spikes.
- Spikes with a second spike shape nothing.  With `--spkc-from` (`FK_DIVIDE_SPKC`) they are judged all the same, the second spike fitted together with the
  two units: planted on known spikes, 1.7 % go to the wrong unit, 2.5 % when it is only taken off and 16.5 % raw.
  Records of the `.spkc` that no longer lie on their raw spikes are not used.
- The migration (`--migrate`): all children linked to all others along the drift; one goes to the parent whose nearest children it is linked to.  Of children
  put under the most similar wrong parent 93 of 100 come back; compared with each parent's average, 76.
- `<base>.divide.<method>.<g>.<out>.tsv`: a row per parent asked.

## [0.194.0] — fiber-cells can ask for proportions and for bursts

### Added
- `fiber_bands.size_gap`: how far the channels of two shapes are from one proportion, the size of the whole free.  A cell's spikes grow and shrink on
  all channels together; a look-alike cell differs by a quarter to a half on several.  On g6 of 0312 -e the two units of eight clusters lay 1.1-1.6
  bands apart, all under the limit of a join (1.8), and 87 of 100 pairs of them over 4 here.
- `fiber-cells --sizes` (`FK_CELLS_SIZES`, 0 = off): such channels count as distance in the joins, and are a veto on a move to another cell.
- `fiber-cells --coburst` (`FK_CELLS_COBURST`, 0 = off): children that burst alone but surely not with each other are never put together.

## [0.193.2] — cluster-gates: limits that grow with the amplitude

### Changed
- The `cluster-gates` profile sets `FK_CLUSTER_JOIN_GROW`, `FK_OVERLAP_JOIN_GROW`, `FK_CELLS_GROW`, `FK_SIFT_JOIN_GROW: 0.15`, and
  the limits counted in that band about a tenth lower, so that as many pairs pass: `JOIN_BAND` 1.2 -> 1.1, `FK_CELLS_AGREE` 1.8 -> 1.6, `FK_CELLS_PLACE`
  1.3 -> 1.2, `FK_CELLS_JOIN` 2.0 -> 1.8, `FK_SIFT_JOIN_CHILDREN` 1.0 -> 0.9.
- g6 0312 -e, full session, `fiber-cells` on the sort of `fiber-place-collided`: 150 -> 72 clusters of 300 spikes or more, no pair left that is one cell by its timing.
- The first cut stays at its fixed limit (`FK_CLUSTER_BAND_GROW: 0`): the first clusters are to be tight.  The joins alone, 50 minutes in two chunks: pyramidal
  clusters 71 -> 67, pairs of them that are one cell by their timing 4 -> 3, the median of their widest band 1.35 noise SD as before; with 0.08 for the cut
  64, 2 and 1.38.  Not run on a full session.

## [0.193.1] — fiber-cells eases a join only on sure timing

### Changed
- Two groups that keep one refractory period join at 0.6 of their distance (a burst's later spikes are smaller and out of the band).  That took 20 close pairs
  expected and at most 5 % of them there; 1 of 22 was enough.  It takes so few now that a true share of 20 % would hardly give them (0 of 24, 1 of 34).
  g6 0312 -e: the second cell of cluster 435, separated by hand, stays apart from the first (3 close pairs of 15 expected); the four pieces of
  ns2 unit 25 (0 of 82, 80, 40 and 26) are one cell.

## [0.193.0] — limits that grow with the amplitude

A cell's spikes differ in size by a share of their size.  A limit in noise alone cuts a large cell into levels, and finds its pieces further apart than
those of a small one.

### Added
- `fiber-cluster --band-grow` (`FK_CLUSTER_BAND_GROW`): the limit of `--band-width` rises with a component's size on each channel.
- `fiber-cluster --join-grow`, `fiber-overlap-merge --join-grow`, `fiber-cells --grow`, `fiber-sift --join-grow` (`FK_CLUSTER_JOIN_GROW`,
  `FK_OVERLAP_JOIN_GROW`, `FK_CELLS_GROW`, `FK_SIFT_JOIN_GROW`): the band that a distance at the real size is counted in grows with the amplitude, by this
  share of it (`fiber_bands.grown`).  With the size free nothing grows.  All are 0 = off.

### Measured
- No sort as a guide, the timing alone (g6 0312 -e, 1,688 children of pyramidal cells, close pairs over those of independent cells): of as many pairs of
  children under a limit of 1.8 without and 1.62 with a growth of 0.15, those that only the growth lets through 0.02 +- 0.02, those that only
  the fixed limit does 0.53 +- 0.15.
- 50 minutes in two chunks, fiber-cluster and fiber-overlap-merge as `cluster-gates` runs them, `--band-grow 0.08`, both `--join-grow 0.15`, `--join-band 1.1`
  for 1.2: components of the top band 221 -> 179 and 215 -> 166; pyramidal clusters 70 -> 64; pairs of them that are one cell by their timing 5 -> 2; close
  pairs inside clusters 0.10 -> 0.07; 2,030 more spikes in the noise cluster (1.1 % of those sorted).  0.12 was no better than 0.08.

### Tests
- test_bands.py, test_tight.py, test_cells.py: a large and a small cell that vary by the same share.  NEGATIVE CONTROLS: another cell stays further away than
  a cell's own smaller spikes and is still cut out; 0 is the band as it was.

## [0.192.4] — fiber-cells: the spikes that follow a child count in the refusal

### Fixed
- `fiber-cells` joined clusters that fire into each other's refractory period.  Children too small to compare follow their old cluster, but only the compared
  children's spikes were counted when the timing was asked: a cluster of 91 children was judged by 34.  They now count with the child they follow, from
  the start.  g6 0312 -e: close pairs inside the pyramidal clusters 0.45 -> 0.23 of those of independent cells (0.20 in the input), F1 against the 12
  cleanly timed units of ns2's sort 0.831 -> 0.866, 59 -> 76 clusters of 300 spikes or more.  Run the stage again on sorts made with 0.192.0 to 0.192.3.

### Changed
- Two groups are never joined from 20 % of the close pairs of independent cells on (35 % before).

### Tests
- test_cells.py: two cells of one shape whose compared children say nothing.  NEGATIVE CONTROL: those children alone are joined.

## [0.192.3] — cluster-gates builds the cells from the pure children

### Changed
- The `cluster-gates` profile runs `fiber-cells` between `fiber-place-collided` and `fiber-sift`: `fc_cluster_placed` -> `fc_cluster_cells` ->
  `fc_cluster_sifted` -> `fc_cluster_final`; it reads the drift measured on the joined sort.  The final sort keeps its name.
- It measures the places and the drift by the clean children of each cluster (`FK_MORPHO_CLEAN: 1`), and the drift a second time, on the
  finished cells (`drift_final`).
- `fiber-sift` takes the children that hold two shapes as well (`FK_SIFT_CHILD_SPLIT: 1.2`).
- A plan file written before this version keeps its own steps: write it anew, or add them.

## [0.192.2] — the morphology and the drift from the clean children

### Added
- `fiber-morpho-localize --clean 1` and `fiber-morpho-drift --clean 1` (`FK_MORPHO_CLEAN`, 0 = off; `fiber-morpho localize|drift --clean`): a cluster is
  measured by the spikes that stand for it (`fiber_sift.clean_spikes`): those in a child of one shape inside the cluster's band, and in no
  collision the `.eap` knows.  A child of another cell, or of collisions, no longer pulls the place or the shift.  A cluster with under 100 such
  spikes is taken whole.  The children are still placed by all of their spikes.

### Tests
- test_morpho_stages.py: a cluster with another cell's child is placed as without it (NEGATIVE CONTROL: `--clean 0`).

## [0.192.1] — fiber-sift takes the children that hold two shapes

### Added
- `fiber-sift --child-split` (`FK_SIFT_CHILD_SPLIT`, 0 = off): a child is noisy, and its spikes are sifted one by one, when its two halves lie further
  apart than this many times what one cell's do (`fiber_bands.split_of`).  Its median and the width of its band do not show a fifth of another
  cell's spikes.
- `fiber_sift.clean_spikes`: the spikes that stand for their cluster, those in a clean child and no known collision.

### Measured
- g6 0312 -e, full session after `fiber-cells`, `--child-split 1.2`: 5,523 more spikes sifted (405,056), 64 more to another unit; against ns2's sort no
  difference (F1 0.647 both).  Few children of that sort hold two shapes; the test is there for sorts that have them.

### Tests
- test_sift.py: such a child; NEGATIVE CONTROLS: without the test it passes as clean, and the children of one cell hold no two shapes.

## [0.192.0] — fiber-cells: the cells built from the children, the pure ones first

### Added
- `fiber-cells`, a stage for a finished sort whose children are clean and whose clusters are not all right: a cell in several clusters, a
  second cell's children in a large one.  The children of one shape are put together first, inside each cluster; what does not agree with
  the rest leaves it.  The other children follow, each to a cell that fits clearly better than the next, then the cells are joined across the
  clusters, and every child is asked once more.  Whole children only.  A child is compared with what a cell looks like at the same drift
  position and time (`FK_CELLS_DRIFT`, the table of `fiber-morpho-drift`).
- The spike timing decides beside the shape: two groups with more than 35 % of the close pairs (0.8-2.5 ms) that independent cells would have are
  never joined; two that fire in each other's bursts and keep one refractory period are joined more easily.
- `fiber_bands.split_of` and `split_limit`: does a set of spikes hold two shapes?  Cut in two along what the spikes differ in most, how far apart in
  bands do the halves lie, and what do 95 of 100 sets of one cell stay under.
- The stage's `.eap` in the new numbers, and a table with a row per child: its cell, its split, how it fits, what to look at.  Settings `FK_CELLS_*`;
  the runner, the plan editor and the completion know the stage; a run prefix reaches `FK_CELLS_DRIFT`.

### Measured
- g6 0312 -e, full session after `fiber-place-collided` (1.35 M spikes, 8,460 children): 150 clusters of 300 spikes or more -> 58 cells; ns2's sort as a
  guide: F1 0.631 -> 0.646, spikes with another unit 16.9 -> 21.0 %, units with a cluster of their own 29 -> 26 of 32.  213 s and 2.7 GB on two cores.
- Blends of two children 1.5-2.2 bands apart, 10 % of the one: the split tells 94 of 100 from pure children, the width of the band 63.

### Tests
- test_cells.py (new), with NEGATIVE CONTROLS: two cells of one shape that fire into each other's refractory period, no drift table, no joins across
  clusters, children of one shape, a value out of range, a sort without children.

## [0.191.1] — fiber-morpho-pack and fiber-morpho-drift: the cells in batches

### Changed
- `fiber-morpho-pack` computed what each packed cell puts on the sites one after another on one core, with a filter and a spline designed for
  every cell.  32 cells go through one call now and the batches are shared out over the cores (`FK_MORPHO_JOBS`).  `fiber-morpho pack
  --jobs` defaults to every core.
- `fiber-morpho-drift` uses the same batches for its units' models, and its grid lists the places once instead of once per cell and angle:
  that list was built in Python, where threads wait for one another.
- Two cores, one hour of g6 0312 -e, made-up cells: pack 16.5 -> 8.2 s, drift 21.9 -> 15.1 s; the output is the same to the last bit.

### Tests
- test_morpho_pack.py: batches and threads against one cell at a time, bit for bit, for sources of different lengths and time steps.
  Control: the cells in another order.

## [0.191.0] — fiber-morpho-localize keeps the cores busy

### Changed
- `fiber-morpho-localize` takes all clusters and children together instead of one after another: the averages, the fits, the audit and the
  realign of the joined places are each cut into small pieces and shared out over the cores.  Between its short bursts of threads the
  stage used to run on one core.  The fits compare a block of the position table that stays in a core's cache with all the units by one
  matrix product, and settle the few blocks that matter by the exact formula.  The output is the same to the last bit
  ([morphology.md](docs/morphology.md)).
- `fiber-realign --align-method klusters` works on all units side by side; `--jobs` (0 = every CPU) sets the threads.  Same offsets.
- `FK_MORPHO_JOBS` holds for the averages, the fits and the realign too, not only for simulating the cells; `fiber-morpho localize --jobs`
  defaults to every core.

### Fixed
- The workers that simulate the cells (position table, `fiber-morpho-pack`) each started a BLAS of as many threads as the machine has
  cores: `OMP_NUM_THREADS=1` was set too late to reach them.  They have one thread each now (`cores.worker_init`).

### Measured
- Two cores, one hour of g6 0312 -e, 505 clusters and children, 3,913,520 positions of 71 made-up cells: averages, fits and audit 23 s,
  before 1.6 s a unit, about 14 min; the realign 17 s, before 55 s; both output files byte-identical.  Eight cells for the table with a
  32-thread BLAS: 6.6 s, before 16.9 s.  Not measured on more than two cores.

### Tests
- test_morpho_fit_batch.py (new, 20 checks): fits, runner-ups, means, halves and offsets against a scan per unit, bit for bit.  Controls: an
  entry changed by 1e-12, float32 alone, the environment variables alone.

## [0.190.2] — --prefix moves the settings that name a stage

### Fixed
- `fk run --prefix P` renamed the stages and left two settings on the old names.  `FK_OVERLAP_FROM` stopped `cluster-gates` and
  `cluster-morpho` at `fiber-overlap-merge` ("no band-overlap record") when the sort without the prefix had used up its record; with that
  record still there, the wrong one was read.  `FK_AUTOSORT_DRIFT` made `fiber-autosort` read the drift table of the sort without the
  prefix, with no message.  Both now follow the prefix where they name a stage the plan writes, and so does `--overlap-from` in a plan
  step; the run says which it moved.  A path or a stage from outside the plan stays.

### Tests
- test_plan_steps.py, test_profiles.py: the two settings under `--prefix`; every setting of a shipped profile that names a stage of its own
  plan is one that is moved.  Controls: a path, an outside stage, no prefix.

## [0.190.1] — cluster-gates sifts the noisy children

### Changed
- The `cluster-gates` profile runs `fiber-sift` between `fiber-place-collided` and `fiber-collide`: `fc_cluster_placed` ->
  `fc_cluster_sifted` -> `fc_cluster_final`.  The final sort keeps its name.  A plan file written before this version keeps its own steps:
  write it anew, or add the step.

## [0.190.0] — fiber-sift: the noisy children sorted spike by spike, the children tidied

### Added
- `fiber-sift`, a stage for the finished units, between `fiber-place-collided` and `fiber-collide`.  A unit's noisy spikes -- those its
  `.eap` says are collisions, small children, children wider than the unit or off its shape -- are asked one by one which cell they are,
  the unit's own or one of its three nearest look-alikes: each fitted with the cells' shapes, a second spike of another unit taken off,
  then the nearest clean spikes of each cell from the same minutes and the cells' firing history (last and next spike, counts), weighed
  by a rule learnt on clean spikes.  At 95 % a spike changes its unit; under it, it stays, as unclear.  No clean spike moves and nothing
  leaves the units.
- The children tidied: the sifted spikes by time stretch (90 min) and kind (alone, with a second spike, unclear, misfit); the clean
  children of a unit within one band of each other joined, a cell's bursts and drift staying children of their own.
- `fiber-collide` fits the spikes that the table calls unclear or misfit and makes no shape of them: a child of collisions would explain
  its own spikes and hide them.
- The stage's `.eap` and `.spkc` are made anew; a collision that was named and not found again stays named.  A table with a row per
  sifted spike.  Settings `FK_SIFT_*`; the runner, the plan editor and the completion know the stage.

### Measured
- g6 0312 -e, one hour (245,169 spikes): 70,848 noisy spikes, 763 to another unit, 28,461 unclear; children 2,150 -> 576; 97 s.
- Clean spikes with another unit's spike added, half of them handed to the nearest look-alike: at 1.5 bands or more between the two,
  49 % put right, 41 % unclear, 99.8 % of the others kept, sure ones right 97 %; with the second spike left in 33 % put right, without
  the history 43 %.

### Tests
- test_sift.py (new, 22 checks), with NEGATIVE CONTROLS: the second spike left in, no history, no look-alikes, clean spikes unmoved,
  children not joined, a value out of range.  test_collide.py: unclear spikes make no template (control: with their child as a shape).

## [0.189.1] — cluster-gates joins within a cell's band

### Changed
- The `cluster-gates` profile sets `FK_CLUSTER_JOIN_BAND` and `FK_OVERLAP_JOIN_BAND` to 1.2 and `FK_OVERLAP_BURSTS` to 0.35.  Its sorts
  change: fewer joins of look-alike cells, more clusters.  0 for the three is the profile as before.

### Measured
- g6 0312 -e, minutes 65-115 (two time chunks, 173,811 spikes; fiber-cluster without the CNN's reassignment, fiber-overlap-merge,
  fiber-autosort).  A cell of about 480 spikes there beside a larger one of cosine 0.96-0.98, told apart by hand, by band and by timing:

  | limit | its spikes with the larger cell | clusters per ns2 unit | clusters of 40 or more | residual about the cluster median |
  |---|---|---|---|---|
  | 0 | 379 | 2.00 | 67 | 1.17 |
  | 1.5 | 269 | 2.42 | 79 | 1.10 |
  | 1.2 | 49 | 2.48 | 80 | 1.07 |

  The residual (noise variances, spikes not in the medians, without the three large interneurons) falls on every channel; the sort
  without the limit cut at random into as many clusters stays at 1.17.  Against the ns2 sort the spikes with another unit stay at
  10.2-10.5 %: that sort has the two cells as one, and most such spikes are mixed inside the first components.
- `--bursts` acted once in that piece.  Time: 209 s for 186 s.  One session, one seed; the whole session was not run.

## [0.189.0] — joins ask whether two groups lie in one band

### Added
- `fiber-cluster --join-band` (`FK_CLUSTER_JOIN_BAND`) and `fiber-overlap-merge --join-band` (`FK_OVERLAP_JOIN_BAND`), both 0 = off by
  default: two groups are joined only when their medians, at the real size and best shift, lie within that many widths of their
  spikes' band about the median, on the worst channel of the raw windows.  Between groups the distance is the mean over the pairs
  of their components, so a chain of small steps does not pass.  In fiber-cluster it holds for the joins, the attachments and the
  locked merges; in fiber-overlap-merge for the joins inside a chunk and the links between chunks, there at their border.  A set
  under 25 spikes is not judged.  The last band's assignment is not asked.
- `fiber-overlap-merge --bursts` (`FK_OVERLAP_BURSTS`, 0 = off): a cell's burst spikes are smaller and leave its band.  A smaller
  piece goes to the piece it follows: at least this share of it 3-30 ms after a spike of the other, less what chance gives, twice
  as many after as before, hardly any inside the refractory period, in its band with the size free.  Links between chunks are
  asked of the piece without them.
- `fiber_bands`: the distance and the timing test.  The logs count the joins the band refused; the overlap report has the
  result `band` and the step `burst`.

### Why
- Cosines are blind to size, and the width of two sets together (`--spread`) hardly shows a small cell beside a large one.  On g6
  0312 -e a cell of 1,365 spikes went into another of 18,546 at cosines of 0.97-0.99 in seven time chunks; one mixed piece then
  chained the rest (cosine 0.93).  Each has its own band, 1.1-1.2 noise SD wide in every 20 minutes.

### Tests
- test_bands.py (new, 26 checks): the distance, the timing, the joins of both stages.  NEGATIVE CONTROLS: the cosine and the width
  together pass the two cells; without the limit each join takes the other cell; another cell of the same rate, a 50 Hz neighbour
  and spikes inside the refractory period are no bursts.

## [0.188.0] — fiber-collide gives a cluster of two units to the larger one

### Added
- The spikes of a cluster whose median is two other units' medians added go to the larger of the two units, with the smaller one as
  their partner at the lag each spike's own fit gives (`--move-two-cells 1`, `FK_COLLIDE_MOVE_TWO_CELLS`; 0 = the cluster is only
  named, as before).  A spike goes when the two units leave at most 1.1 times what the cluster's own shapes leave of it, and no more
  than all but 1 in 1,000 of the larger unit's own spikes leave.  Where the larger unit alone does as well and no second spike has
  its size, it goes without a partner.  The other spikes stay in the cluster.
- The cluster's collisions from the input stage's `.eap` go the same way, and a third unit they name stays named.  A row of another
  unit that named the cluster as its partner names the two units instead.
- `.clc`/`.clp`: a child that goes whole keeps its id under the new unit; the moved spikes of a split child are a new child.
- The `.collide` table has a column `from`, the spike's cluster in the input sort.

### Changed
- With `cluster-gates`, `fc_cluster_final`'s `.clu` differs from `fc_cluster_placed`'s in the spikes of such clusters.
- A two-cell cluster has no part in the group's limit.

### Measured
- g6 0312 -e, one hour as recorded: 3,469 of the 3,874 spikes of clusters 8, 14, 792 and 927 went to clusters 2 and 6, 2,742 with a
  partner.  Controls: with the smaller unit's channels reversed 1,218 (419 with a partner), with cluster 4 as the larger unit 391.
- What is left about the new unit with the partner taken off: 1.0 (2) and 0.9 (6) noise variances, 1.7 and 1.6 before; the units'
  own spikes 0.6.  1-2 ms from the new unit's other spikes: 19 pairs, 288 expected.
- 35 is named as 6's partner 2,402 times where independent firing gives 118: most of it from the three clusters that are 6 + 35.
  Whether 35 fires with 6 or its shape stands for other small spikes there is open.

### Tests
- test_collide.py (33 checks, 24 before): the move, its record and its children.  NEGATIVE CONTROLS: a spike in the cluster that is
  neither unit stays; `--move-two-cells 0` moves nothing; no spike of another cluster moves.

## [0.187.1] — cluster-gates marks the second spikes inside the units

### Changed
- The `cluster-gates` profile runs `fiber-collide` right after `fiber-place-collided`.  `fiber-place-collided` now writes
  `fc_cluster_placed`; `fc_cluster_final` is `fiber-collide`'s stage and still the sort to curate.  No spike changes its cluster:
  the two `.clu` are the same.  What is new is in `fc_cluster_final`'s `.eap` and `.spkc` and in the tables
  `.collide.<method>.<g>.fc_cluster_final.tsv` and `.mislabeled.<method>.<g>.fc_cluster_final.tsv`.  The table
  `.place_collided.…` is now `….fc_cluster_placed.tsv`.
- `cluster-morpho` and the other profiles are as they were.

### Tests
- test_profiles.py: the step, its place and its settings.  NEGATIVE CONTROL: `cluster-morpho` has none.

## [0.187.0] — fiber-collide: second spikes down to a lag of 0, fitted with the units' children

### Changed
- `fiber-collide` has a new fit.  A unit is the median of its 300 spikes nearest in time and the medians of its children that
  fire within 10 minutes (up to 5; `--max-children`, `--min-child`, `--child-n`, `--within-min`), in noise SD, with one shift in
  steps of half a sample and one size near 1.  A collision is that plus the local median of another unit that fires then, its size near 1 too, at a
  lag of up to 10 samples.  The score is ln(left by one spike / left by two) x the second spike's size.
- One limit for the group instead of one per unit: the `--null-q` quantile of the scores of residuals played backwards, the median
  over the units, and at least `--min-score` 0.4.  A cluster that holds many collisions had a limit that hid them.
- `--own-pcs`, `--min-gain` and `--min-inside` are gone.  The table's columns `gain` and `threshold` are now `score` and `limit`, with
  what is left by one spike and by both (`rest`, `rest_both`).
- The collisions the input stage's `.eap` names (`fiber-place-collided`) are kept cell for cell, are not fitted again and are in no
  template.  Before, the new `.eap` dropped them.

### Added
- `--any-cell 1`: a second spike of a cell the sort does not have, with the one-channel shapes the units' medians show and any size
  per channel.  Partner -1 in the table; the `.eap` cannot hold it.
- Clusters that are two other units firing together are named in the log and the table and are nobody's partner.  Their spikes stay.
- `<base>.mislabeled.<method>.<g>.<out>.tsv`: the spikes another unit fits much better than their own (`--mislabeled`, 0 = off).
  Nothing is moved.
- `fiber-collide` is a pipeline stage (`stages.py`, the runner, the plan editor) with `FK_COLLIDE_*` settings.

### Measured
- g6 0312 -e, one hour of the `cluster-gates` sort, 245,169 spikes, 2,076 collisions made by adding another unit's median to real
  spikes at lags of 0 to 8 samples, pyramidal units: found 79 % (0.186: 40 %; 45 % with its limit loosened), at lags up to 4 75 %
  (28 %), the right partner 76 % (55 %), clean spikes flagged 1.3 % in the median unit (0.4 %).
- Labels swapped with one of the 4 most alike units: 75 % listed, clean spikes 0.7 %.
- The hour as recorded, after `fiber-place-collided`: 3,317 of 163,629 spikes with a second spike of a known unit, 2,454 unnamed,
  291 listed for another unit; the 60,496 earlier pairs unchanged; clusters 8 (2 + 6), 14, 792 and 927 (6 + 35) named as two
  cells, as found by hand on 2026-12-25, and no other.  63 s.
- The partner's name is the best-fitting unit: 29 pairs are above 3 x independent firing, mostly units alike in one place
  (424 + 32, 5 + 32) and small ones.  A partner that is not in the sort mostly gets a look-alike's name.
- One hour of one session.

### Tests
- test_collide.py (24 checks, 12 before): lag 0; a partner that is no unit is unnamed; a second shape of a unit is fitted by its
  child; a cluster of two units; swapped labels; a second run keeps the pairs of the first.  NEGATIVE CONTROLS: clean spikes; a
  small cluster of a shape of its own; `--any-cell 0`, `--mislabeled 0`.

## [0.186.3] — docs: the last round's strip takes the unsorted spikes out

### Docs
- `docs/stages.md` (`fiber-rounds`): a spike that round 2 leaves in a reserved cluster, in 0 or in 1 is taken out of
  the recording by the last round's strip with its stored window (neurosuite-3 `ndm_stripdat`, `stripRest: windows`,
  set in the two-round pipeline files).  The text said it stays in the recording, which holds only without that
  setting.

## [0.186.2] — fiber-rounds merge: a spike round 1 left unsorted and round 2 detected again is there once

### Changed
- `fiber-rounds --do merge`: a spike of a reserved cluster of round 1 that round 2 detected again was in the merged
  sort twice, round 1's row in the reserved cluster and round 2's row in the cluster round 2 gave it (neurosuite-3's
  `ndm_stripdat` leaves such spikes in the recording, so the next round finds them).  Now round 1's row takes round 2's
  cluster and round 2's row is left out.  Round 1's rows stay the group's rows: the time and the waveform are round 1's.
- The same spike: a round-2 spike within 3 samples of round 1's row, with no round-1 row of another cluster nearer;
  `found_again` is one to one.  A row stays in its reserved cluster when round 2 left the spike in a reserved cluster
  or in the residue cluster; round 2's row is left out there too.
- The merge's log gives the spikes detected again, the rows that took a cluster and the rows that stay reserved.
  `fiber_rounds.merge` takes `same_spike` (samples; `None` keeps both rows, the rule of 0.186.1) and `stats`.
- Round 2's own files are not changed (checked byte for byte), so the round-2 strip, which reads them, still has the
  row and subtracts the spike with the cluster round 2 gave it.

### Measured
- The synthetic session of test_rounds, with 724 spikes of the three units also rows of round 1's reserved cluster:
  the merged sort had 18,952 rows with 724 in cluster 16777215; it has 18,228 and no such cluster, the units' counts
  are the same (5,068, 5,067, 5,088; 3,005 new).
- Round 2's strip on that session (`process_subtractspikes` of neurosuite-3 ns-0484, model mode, the default set):
  the 686 of them given to their unit go from an RMS of 79.6 to 18.4 in their windows (16.6 away from spikes), as
  the units' other round-2 spikes do (80.6 -> 18.4).  NEGATIVE CONTROL: left in round 2's reserved cluster they are
  not touched (80.1 -> 80.1).  A unit's template there is built from its round-2 rows alone; a unit with 4 rows has
  its stored windows subtracted.

### Tests
- test_rounds.py, `reserved_checks` (27 checks, 18 before): the row takes round 2's cluster and round 2's row is left
  out, in `merge` and in `--do merge` on files (each of the 724 spikes once, in round 1's row; round 1's rows as they
  were).  NEGATIVE CONTROLS: `same_spike=None` keeps both rows; a round-2 spike 4 samples away, or nearer to a round-1
  row of another cluster, is another spike; a spike in the residue cluster does not move the row; the same rows under
  an ordinary id keep both rows.

## [0.186.1] — fiber-rounds: round 1's reserved clusters are not units

### Fixed
- `fiber-rounds` took a reserved cluster of round 1 (16777116-16777215: the spikes a sort did not sort, e.g. the collided
  spikes `fiber-place-collided` leaves in 16777215) for a unit and for round 1's highest id.  `--do assign` then wrote the
  residues in cluster 16777216 and the new spikes from 16777217 on, two ids a float32 does not tell apart (Klusters
  passes ids through one in places), and `--do merge` numbered round 2's new clusters from there.  The reserved cluster
  could also be given round-2 spikes: with half of a cell's spikes in it, it took 50 % of the cell's round-2 spikes (its
  cap), which the merged sort then showed as not sorted.
- Now a reserved cluster is not a unit (`fiber_rounds.units_of`): it gives no examples and gets no spike, and the log
  names it.  The ids are counted from round 1's highest unit (`top_id`): on the same session the residues are in 5 and
  the new spikes in 6.  A reserved cluster of round 2 keeps its id in the assign stage and in the merge, as 0 and 1 do.
  A new id that would reach the block stops the stage, which says to renumber.
- `--do merge` says how many spikes of round 1's reserved clusters round 2 detected again (a round-2 spike within
  3 samples, `found_again`) and how many of those are in a unit.  neurosuite-3's `ndm_stripdat` leaves those spikes in
  the recording, so the next round finds them.  Their round-1 rows stay in the reserved cluster, beside round 2's.
- A round 1 without reserved clusters gives the same files as before.

### Tests
- test_rounds.py (`reserved_checks`, 18 checks): `units_of`, `top_id`, `relabel`, `merge` and `found_again` with a
  reserved cluster; `--do assign` and `--do merge` on files (the manifest's units and residue cluster, no id above the
  units but the reserved one, 94.8 % of the spikes round 1 held unsorted go to their unit, the merge's line).  NEGATIVE
  CONTROLS: the same spikes under an ordinary id are a unit, are renumbered and count for the ids; ids counted from the
  reserved one stop the stage; the reserved cluster passed as a unit is given 50 % of the cell's round-2 spikes.

## [0.186.0] — fiber-place-collided writes the collision record (.eap, .spkc)

### Added
- `fiber-place-collided` writes its pairs as the stage's collision record, in the two files Klusters and `fiber-spkc` read.
  `<base>.eap.<g>.<out>`, made anew: a spike of a unit names that unit's class at 0; a placed spike names its unit's class
  at the shift it was fitted with and, when the fit has a partner, the partner's class at its lag; a spike left in the
  reserved cluster names none (the group's `.tcl` is shared).  `<base>.spkc.<space>.<g>.<out>`: the placed spikes with the
  partner taken off by `fiber-spkc`'s fit, as `fiber-collide` writes it; the `.spk` is not changed.  `--eap 0` writes
  neither, `--spkc 0` the `.eap` alone (knobs `FK_PLACE_COLLIDED_EAP`, `FK_PLACE_COLLIDED_SPKC`, both 1).  A sort without
  collided spikes gets no record, and one an earlier run left under the tag is made anew.
- `fiber_place_collided.fit_two` and `place` return the shift of the unit at the peak (`own_shift`); `place` also the units
  (`units`).  The placing itself is unchanged.

### Measured
- g6 0312 -e, the whole group (352 min, 1,354,419 spikes of 48 samples, 149 units; two cores).  The placing is the one of
  0.185.2: the run's own table is reproduced row for row (374,682 collided spikes, 355,294 placed, 347,078 with a partner).
  `.eap` 256 classes, 347 MB; `.spkc` 332,470 of the 347,078 (95.8 %: 98.3 % with the partner inside the window, 81.2 % at
  either end of it), 258 MB.  189 s for 47 s (46 s with `--spkc 0`); 3.9 GB at the peak for 2.3 GB.
- The corrected spikes there, over 139 units (up to 40,000 spikes of each): rest about the unit's median over the window
  19.1 -> 11.8 noise variances (the unit's own spikes 8.2); 2 samples or more off the unit's alignment after Klusters'
  realign 15.9 % -> 7.8 % (own spikes 6.3 %).
- The partners' names are not calibrated: all units together are named 5.6 times as often as independent firing gives;
  the two fast interneurons 1.0 and 0.7 times, the 101 units of under 1,000 spikes a median 61 times (42 % of the names).

### Tests
- test_place_collided.py: the `.eap` holds exactly the fit's cells and a class per unit; the corrected records are the
  unit's own spike to within the noise; the `.spk` is not changed; the fitted shift of the unit at the peak.  NEGATIVE
  CONTROLS: `--eap 0` writes no `.eap`, `.tcl` or `.spkc`; `--spkc 0` no `.spkc`; the raw records of the same rows are far
  from the unit's spike; a spike of no unit names no class; a sort without collided spikes gets no record, and the record
  an earlier run left under the tag names no partner afterwards; a spike as cut is fitted at no shift.
- test_place_collided.py's session file named the peak one sample late (15 for 14), so the command fitted another window
  than the test's own call: corrected.

## [0.185.3] — the .eap writer finds a unit's class once

### Changed
- `fiber_decollide.write_eap_membership` scans the `.tcl` registry once per unit of a call, not once per cell.  The table
  it writes is byte for byte the same; 60,000 collision rows over 400 units take 0.3 s where they took 2.9 s.  Its callers
  (`fiber-collide`, `fiber-unmix`, `fiber-decollide`, `fiber-envelope`) are unchanged.

### Tests
- test_decollide.py: 589 cells of five units are written with five scans, and the table is the one a lookup per cell gives;
  NEGATIVE CONTROLS: no two units share a class, and one unit at two offsets keeps both.

## [0.185.2] — cluster-gates without fiber-pursue for now

### Changed
- The `cluster-gates` profile no longer runs `fiber-pursue`: its plan ends with fiber-morpho-pack on fc_cluster_final, which
  is the profile's sort and the stage to curate.  The step waits as a comment at the end of the file's `pipeline:` and the
  `FK_PURSUE_*` knobs are kept, so one line puts it back.  `cluster-morpho` is unchanged and still ends with fiber-pursue.

### Tests
- test_profiles.py: the plan of `cluster-gates` is `cluster-morpho`'s without its last step, and its dry run names no
  fiber-pursue; NEGATIVE CONTROL: `cluster-morpho` ends with fiber-pursue and its dry run names it.

## [0.185.1] — cluster-gates aligns without the baseline

### Changed
- The `cluster-gates` profile: `FK_CLUSTER_BASELINE`, `FK_AUTOSORT_BASELINE` and `FK_OVERLAP_BASELINE` 0 (3), so no baseline
  before spikes are compared; `FK_CLUSTER_BAND_WIDTH` 1.1 (2.0) and `FK_AUTOSORT_RESIDUAL` 0.3 (0.4): the band and the
  residual limit in the noise as it is.  `cluster-morpho` and every other profile are unchanged.

### Measured
- g6 0312 -e, two 30-min chunks, without the baseline.  The residual about the cluster median is measured without the
  baseline too (that of 0.184.0 went through it, which is why it was near 2: the background alone is 0.78), on the
  11,874 test spikes that are in a cluster in every sort compared.
- Band width 0.9 / 1.1 / 1.3, after fiber-autosort: spikes with another ns2 unit 7.8 / 7.6 / 8.1 %; the pyramidal units'
  spikes in the noise cluster 5.2 / 2.5 / 2.4 %; the residual 1.012 / 1.015 / 1.027.  At 2.0 the tight cut is too loose:
  the residual is 1.033, as with the baseline (1.032), and 3 clusters have a filled centre of their own at the end.  The
  residual limit: 0.3 to 0.6 give one sort at a threshold of 0.04.
- `cluster-gates` against 0.184.0, after fiber-autosort and at the end: spikes with another ns2 unit 7.6 % for 8.6 % and
  9.4 % for 10.0 %; the residual 1.015 for 1.032 and 1.021 for 1.036 (`cluster-morpho` 1.018 and 1.022), with each spike
  free in size 0.864 for 0.882 and 0.867 for 0.884 (0.876 and 0.878); no cluster with a filled centre of its own (one
  before); no join of two ns2 units in either.  The price: clusters per ns2 unit 1.96 for 1.81 and 2.12 for 1.88; mean
  F1 0.665 for 0.673 and 0.693 for 0.699; clusters of two ns2 units 4 for 2 and 7 for 6.  One session, one seed.

### Tests
- test_profiles.py: `cluster-gates` differs from `cluster-morpho` in exactly ten knobs; `cluster-morpho` sets no baseline.

## [0.185.0] — the alignment's baseline is a setting

### Added
- `--baseline` in `fiber-cluster`, `fiber-autosort` and `fiber-overlap-merge` (`FK_CLUSTER_BASELINE`, `FK_AUTOSORT_BASELINE`,
  `FK_OVERLAP_BASELINE`; 3 as before): the samples at a window's start whose mean is subtracted before spikes are compared
  (`fiber_autosort.shifted(baseline=)`), in the tight cut's band, in fiber-autosort's realignment, spread and residual limit,
  and in fiber-overlap-merge's aligned spread.  0 = none, for windows cut from the filtered signal.  No profile sets it:
  every sort is as before.

### Measured
- g6 0312 -e, two 30-min chunks.  The background next to spikes (spike-free windows 3.4-11 ms from a spike) has 0.65-0.87 of
  the edge noise's variance per channel.  It is not slow against a 1-ms window (autocorrelation 0.84, 0.49, 0.21 at lags of
  1, 2, 3 samples), so the mean of 3 samples is noise put on every sample: the same windows have 1.6 after it.
- The band of spike-free windows: 1.45 with the baseline, 0.68 without; of whole ns2 units 2.75 and 1.60 (a unit's spikes
  of one chunk wider than 2.0: 97 % and 38 %).  One median for both, the two halves by size of one unit: 0.79 and 0.23 in
  the median (the part of the spike in the first 3 samples moves the window with the spike's size); two look-alike units,
  10th percentile: 1.22 and 0.79.

### Tests
- test_baseline.py. NEGATIVE CONTROLS: the default still subtracts the mean of the first 3 samples; with it the band of
  one clean cell is wider and a limit it passes without the baseline cuts it; one cell at two sizes costs one median more,
  and fiber-overlap-merge refuses it at a limit it passes without; the default gives other aligned spikes than 0 in
  fiber-autosort's spawned workers.

## [0.184.0] — the cluster-gates profile

### Added
- The `cluster-gates` profile (`fiber-kit-cluster-gates.yaml`; `fk run <group> --profile cluster-gates`): the stages of
  `cluster-morpho` in its order, with five gates changed so that what cuts a cluster does not veto a join.
  `FK_CLUSTER_LEVELS 0` and `FK_AUTOSORT_LEVELS 0` (0.1): no cut at a valley between two sizes;
  `FK_OVERLAP_SPREAD 0` and `FK_OVERLAP_SPREAD_RAW 0` (1.25, 1.4): no interquartile limit on fiber-overlap-merge's
  joins inside a chunk; `FK_AUTOSORT_THR 0.04` (0.12).  `cluster-morpho` is unchanged and stays the reference.

### Measured
- An audit of `cluster-morpho` on g6 0312 -e, two 30-min chunks sharing 10 (224,912 spikes), the ns2 sort as a guide:
  every gate on pairs of clusters whose truth is known (one unit split at random, in time, by size; a unit and its
  burst tail; two look-alike units), every stage on one scorecard.
- The cut at a valley between two sizes inside a chunk left the spikes with another ns2 unit as they were (9.6 %)
  and the units in more pieces (3.0 clusters per ns2 unit for 2.8).  Of the 6 clusters it would cut after the joins,
  three have the correlogram of one cell between the two sizes (a clean centre), none that of two cells.
- fiber-overlap-merge's interquartile limits refused 25 joins inside the chunks; without them 7 more joins, none of two
  ns2 units: the cosine of 0.97 before them passes none of 50 pairs of look-alike units (cosine of the medians >= 0.9).
- fiber-autosort's comparison passes 7 of those 50 pairs at 0.12 and none at 0.05.  With the residual limit of 0.4,
  0.12 and 0.04 make the same 14 joins of pieces of one ns2 unit; 0.04 makes 36 joins the ns2 sort cannot judge for 56,
  none of them with a filled correlogram centre (one at 0.12).
- The whole profile against `cluster-morpho`, clusters of 40 spikes or more: 79 for 86; an ns2 unit in 1.9 clusters
  for 2.4; the spikes with another ns2 unit 10.0 % for 10.1 %; pairs of clusters that look like one cell (cosine >= 0.9,
  a clean correlogram centre) 6 for 13; mean F1 per ns2 unit 0.70 for 0.67.  The residual about the cluster median is
  2.00 noise variances for 1.98, and 1.66 for both with each spike free in size.  One session, one seed.

## [0.183.0] — tight first clusters

### Added
- `fiber-cluster --band-width` (`FK_CLUSTER_BAND_WIDTH`): every component of the over-split is cut until its spikes' band
  about the median waveform is within this many noise variances on every channel (`fiber_tight`).

### Changed
- The `cluster-morpho` profile: BAND_WIDTH 2.0, and K_MAX 60 again (0.182.1 had 120): cutting only the wide components
  gives purer ones than a larger mixture, and faster.

### Measured
- g6 0312 -e, distance of a spike to its cluster's local median over the noise variance, 42,213 spikes. After
  fiber-cluster 1.844 (660 clusters), 1.868 with K_MAX 120 (660), 1.850 at a limit of 2.5 (642). After fiber-autosort
  1.868 (110 clusters), 1.896 (92), 1.875 (108); the ns2 sort 2.066 (35). F1 against the ns2 sort 0.605 (0.614).
  0.6 % fewer spikes are in a cluster than with K_MAX 120.
- After the joins 293 of 863 clusters (8.2 % of the spikes) are again wider than 2.5 on a channel.

### Tests
- test_tight.py. NEGATIVE CONTROLS: a tight component is left whole, a cut at random leaves the band wide.

## [0.182.1] — the over-split of a full band

### Changed
- The `cluster-morpho` profile: FK_CLUSTER_K_MAX 120 (was 60). A 30-minute chunk's top band reached the cap, at 400 spikes
  per component where FK_CLUSTER_K_PER asks for 250.

### Measured
- g6 0312 -e. 77 % of the spikes that fiber-cluster puts with another unit of the ns2 sort are together in one component of
  the first over-split already. Distance of a spike to its cluster's local median over the noise variance, after
  fiber-autosort: 1.925 at 92 clusters (1.937 at 89 with 60); with the interquartile limits 1.932 at 77 (1.957 at 75).
  F1 against the ns2 sort 0.614 (0.597). fiber-cluster takes longer: the mixture's time grows with its components.

## [0.182.0] — one median waveform for both

### Added
- `fiber-autosort --residual` (`FK_AUTOSORT_RESIDUAL`): a merge is refused when a shared median waveform would fit the two
  groups' spikes worse than each group's own median, on any channel of the raw windows, by more than this many noise
  variances (`fiber_spread.stretch_residual`; medians and residuals on different spikes).

### Changed
- The `cluster-morpho` profile uses it, 0.4, in place of the interquartile limits (SPREAD, SPREAD_RAW 0).

### Measured
- g6 0312 -e, the mean squared distance of a spike to its cluster's local median over the noise variance, 8 channels:
  1.937 at 89 clusters (0.4), 1.957 at 75 (interquartile limits). No reference sort in it. F1 against the ns2 sort 0.596
  and 0.613: the ns2 sort, 2.087 at 35 clusters, keeps together what this keeps apart.

### Tests
- test_levels.py. NEGATIVE CONTROLS: two halves of one cell, no limit.

## [0.181.1] — a chunk with nothing to split

### Fixed
- `fiber-cluster --levels` stopped with an IndexError in a chunk where no unit holds two cells (0.181.0).

### Tests
- test_levels.py: such a chunk is left as it is; it fails on 0.181.0.

## [0.181.0] — two energy levels taken apart inside a chunk

### Added
- `fiber-cluster --levels` (`FK_CLUSTER_LEVELS`): last in each chunk, a unit that holds two cells, mostly two energy levels
  of one shape, is split (`fiber_levels`), where a unit spans one chunk's minutes and the drift is small.
- `fiber-overlap-merge --spread-raw`, `--spread-aligned` (`FK_OVERLAP_SPREAD_RAW`, `_ALIGNED`): the interquartile limit in
  the raw windows as well as the method's, on spikes realigned first.

### Changed
- The `cluster-morpho` profile uses them: FK_CLUSTER_LEVELS 0.1, FK_OVERLAP_SPREAD_RAW 1.4, FK_OVERLAP_SPREAD_ALIGNED 1.

### Measured
- g6 0312 -e against the ns2 sort. Spikes under another unit's cluster: 23,914 after fiber-cluster (26,574 before; the same
  cuts at random 26,498), 27,316 after the join (31,096). After fiber-autosort (3 seeds) F1 0.613 to 0.615, 0.608 to 0.610
  before: small. The limit alone does not help: 0.596 (2 seeds); the join made no wrong join between clean clusters.

### Tests
- test_levels.py. NEGATIVE CONTROLS: without the raw limit the pair is joined, inside a chunk and across two.

## [0.180.0] — two energy levels taken apart, the spread in both spaces

### Added
- `fiber-autosort --levels` (`FK_AUTOSORT_LEVELS`, `_LEVELS_MIN`): before the merges, a cluster that holds two cells of one
  shape at two energy levels is split (`fiber_levels`). Needs the spikes brought back to one place (`--drift-by places`).
- `fiber-autosort --spread-raw` (`FK_AUTOSORT_SPREAD_RAW`): the interquartile limit in the raw windows as well as the
  method's; `--spread-aligned` (`FK_AUTOSORT_SPREAD_ALIGNED`): on spikes realigned first.

### Changed
- The `cluster-morpho` profile uses them: LEVELS 0.1, SPREAD 1.4 (was 1.2), SPREAD_RAW 1.5, SPREAD_ALIGNED 1.

### Measured
- g6 0312 -e against the ns2 sort, autosort on the joined sort, 3 seeds: F1 0.608 to 0.610 (0.597 before). Spikes under
  another unit's cluster 32,350 to 34,983 (33,733 before), 57 to 58 clusters (55). A small gain, on one session.

### Tests
- test_levels.py. NEGATIVE CONTROLS: one level, a drifting cell not brought back, the old children, no raw limit.

## [0.179.0] — the drift from cells at fixed places

### Added
- `fiber-morpho-drift --refit` (`FK_MORPHO_DRIFT_REFIT`, 12 rounds; 0 = off): each unit's one place -- depth, distance from
  the shank, offset across it -- is fitted to its amplitudes at all times, not to the session's mean profile alone, and the
  drift to those places, in turn (`morpho_places`). Writes `.morpho-moves.<method>.<g>.<tag>.npz` beside the drift table:
  for every cluster, each site's amplitude at every shift over the one at the mean place.
- `fiber-autosort --drift-by places|sites` (`FK_AUTOSORT_DRIFT_BY`).

### Changed
- `fiber-autosort --drift` scales each site by its cell's place (`places`) instead of interpolating between the sites
  (`sites`), which mixes channels that see the cell from different distances. A drift table written before has no
  `.morpho-moves` file: run `fiber-morpho-drift` again; until then the `cluster-morpho` profile sorts without the drift.

### Measured
- g6 0312 -e against the ns2 sort, autosort on the joined sort, 3 seeds: F1 0.597 (places), 0.577 (sites), 0.584 (no
  drift); drift reversed 0.585. The adjusted Rand index does not tell them apart (0.726 to 0.731). (`sites` and the
  reversed control with the trace of 8 rounds; `places` gives 0.597 with 8 and with 12.)

### Tests
- test_morpho_places.py, test_autosort.py. NEGATIVE CONTROLS: shifts shuffled, the drift reversed, a moves file of another
  sort, none at all.

## [0.178.1] — the sorts by place keep the reserved clusters

### Fixed
- `fiber-morpho-localize`: in the sorts `.morpho` and `.morpho-<stage>` a reserved cluster (collided spikes that fit no
  unit, chunks not run) became an ordinary cluster. It keeps its id now, as clusters 0 and 1 do.

### Tests
- test_morpho_clu.py. NEGATIVE CONTROL: the same spikes under an ordinary id become an unplaced cluster.

## [0.178.0] — fiber-cluster sets collided spikes aside

### Added
- `fiber-cluster --collided 1` (`FK_CLUSTER_COLLIDED`, on by default; `--collided-thr` 9.4, `--collided-min` 20): before the
  sort, the spikes with a second spike in their window go to the reserved cluster 16777215 (R99 in Klusters). They are in no
  template, spread or merge of the sort or of any later stage. 0 = as before.

### Changed
- The `cluster-morpho` and `cluster` profiles end their sort with `fiber-place-collided`: in `cluster-morpho`
  `fiber-xcorr-merge` writes `fc_cluster_merged` and the placed sort is `fc_cluster_final`; in `cluster` the last stage is
  `fc_cluster_lowmix_autosort_placed`. A config written before keeps its own plan, and with this version its collided spikes
  stay in the reserved cluster: write it again (`fk set config --profile cluster-morpho`), or set `FK_CLUSTER_COLLIDED: 0`.

### Measured
- g6 0312 -e, whole group, against the ns2 sort (one run each; the profile without lowmix, drift and morphology): 233,267
  spikes (17.2 %) set aside, 225,345 placed at the end. Smaller units: collided spikes in the right unit 60.4 % -> 65.3 %;
  misplaced spikes 38,600 -> 37,170; mean best F1 0.608 -> 0.623 (a seed changes it by about 0.01); ARI over all units
  0.899 -> 0.893, without the three interneurons 0.773 -> 0.775. Clusters 245 -> 128, clusters of two units or more 19 -> 21.

### Tests
- test_cluster.py (NEGATIVE CONTROL: `--collided 0` sets none aside), test_cluster_chunks.py, test_profiles.py.

## [0.177.0] — fiber-place-collided: collided spikes given to their units

### Added
- `fiber_collided`: which spikes have a second spike in their window, told without a sort. Each spike is compared with the
  40 most like it in the 7 samples about the peak; a trough beyond theirs, 5 samples or more from the peak, is a second spike.
- `fiber-place-collided` (`.<in>_placed`): the spikes of the reserved cluster 16777215 fitted as a unit at the peak plus a
  partner at a lag, against local templates, and given to the unit when they fit it about the peak as its own spikes do.
  The others stay. A unit's placed spikes are one child of it. Knobs `FK_PLACE_COLLIDED_*`.

### Measured
- g6 0312 -e, planted collisions, 5 % of clean spikes marked: found at a lag of 4-6 samples 82 %, 7-13 samples 92 %; a second
  trough alone finds 21 % and 57 %, and marks 82 % of the spikes of a cell with a late trough of its own.

### Tests
- test_place_collided.py. NEGATIVE CONTROLS: a second trough alone marks the cell with a late trough; without the partner the
  fit is worse; spikes of a cell that is no unit stay; a sort without collided spikes is copied.

## [0.176.0] — the reserved clusters are no units anywhere

### Changed
- `fiber-autosort`, `fiber-lowmix`, `fiber-collide`, `fiber-morpho localize` and `pack` leave the reserved clusters
  (16777116-16777215) alone, as the other stages did. They took one for a unit and would have merged, split or placed it.
- `fiber-autosort` gives a reserved cluster's child a small id when it makes a hierarchy; the `.clp` has an entry per id.
- The last reserved id, 16777215 (R99 in Klusters), is no chunk's any more: it is for collided spikes. `FK_CHUNKS` runs can
  leave out chunks 0-98.

### Tests
- test_reserved_clusters.py. NEGATIVE CONTROLS: under an ordinary id the same rows are merged and are a unit.

## [0.175.0] — the samples the spread limit compares are a setting

### Added
- `--spread-before` / `--spread-after` of `fiber-overlap-merge` and `fiber-autosort` (`FK_OVERLAP_SPREAD_BEFORE`, `_AFTER`,
  `FK_AUTOSORT_SPREAD_BEFORE`, `_AFTER`): the samples about the peak that `--spread` compares, 6 and 8 as before.

### Measured
- g6 0312 -e, fiber-autosort at `--spread` 1.2, against the ns2 sort: mean best F1 0.613 with 6 / 8, 0.612 with 8 / 13, 0.613
  with 4 / 13; spikes in another unit's cluster 34,698, 35,075 and 34,694. A window that reaches the late peak of the wide
  cells gives nothing there, so the default stays.

### Tests
- test_spread.py: two cells that differ only 12 samples after the peak are parted with the long window (NEGATIVE CONTROL:
  joined with the default one), in union_spread, autosort and join_chunk.

## [0.174.0] — cluster-morpho runs fiber-autosort again

### Changed
- The `cluster-morpho` profile runs `fiber-autosort` again, with the localize and drift steps before it, as before 0.173.0,
  and with the spread limit (`FK_AUTOSORT_SPREAD` 1.2) of 0.172.0. A config written with 0.173.0 keeps its own plan: write
  it again (`fk set config --profile cluster-morpho`).

## [0.173.0] — cluster-morpho runs without fiber-autosort

### Changed
- The `cluster-morpho` profile no longer runs `fiber-autosort`, nor the localize and drift steps before it, which only
  measured the drift for it: `fiber-xcorr-merge` takes the joined chunks (fc_cluster_lowmix_overlap) into fc_cluster_final.
  The three steps stand in the plan as comments, with what turns them on again; their knobs stay. A config written before
  keeps its own plan: write it again (`fk set config --profile cluster-morpho`).

### Measured
- g6 0312 -e, 6 bands, against the ns2 sort (without lowmix and drift): mean best F1 0.587 without autosort, 0.592 with it
  as in 0.171.0; spikes in another unit's cluster 31,694 and 36,462; clusters 749 and 240, of 100 spikes and more 200
  and about 100. Cleaner pieces, more of them to join by hand.

### Tests
- test_profiles.py: the plan without autosort, chained; the plan with it turned on as the comment says, chained too.

## [0.172.0] — merges stop where the spikes together are wider than either side: --spread

### Added
- `--spread` of `fiber-overlap-merge` and `fiber-autosort` (`FK_OVERLAP_SPREAD`, `FK_AUTOSORT_SPREAD`): two clusters whose
  medians agree are not merged when the interquartile range of their spikes together is more than this many times the
  larger of their own (per sample and channel, the mean of the five largest ratios, equal numbers of both sides, the
  method's windows). It is asked within a stretch of time -- the chunk, the minutes two chunks share, `--spread-min` (20)
  minutes in autosort -- since drift widens a cell over hours; groups that never fire in one stretch pass. 0 = no limit,
  the default; the `cluster-morpho` profile sets 1.25 (overlap-merge) and 1.2 (autosort). New module `fiber_spread`.

### Measured
- g6 0312 -e, 6 bands, against the ns2 sort, fiber-cluster to fiber-autosort without lowmix and drift: spikes in another
  unit's cluster (without the three large interneurons) 40,275 -> 35,197 at 1.25, 34,698 at 1.2; mean best F1 0.586 ->
  0.594, 0.613 (runs vary by about 0.01). At the joining of the chunks it changes next to nothing (37 pairs refused, the
  scores the same). Pooled over the whole session instead of within stretches, the same test helped nothing.

### Tests
- test_spread.py: two cells of one shape kept apart in join_chunk, link_chunks and autosort; a drifting cell is not taken
  for two; NEGATIVE CONTROLS: without the limit each case merges, and the drifting cell pooled over time looks like two.

## [0.171.0] — clusters of unrelated energy no longer merge: --amp-span

### Fixed
- Clusters of very different size were merged, as a cosine is blind to size. On g6 0312, 6 bands, the children of lower
  energy bands attached to a locked unit 1.6 to 2.6 times as large: that attachment had no size test at all, nor had
  the locked merges, the last band's assignment, the joins of the time chunks and fiber-xcorr-merge. Where a pairwise
  ratio was tested (`--amp-ratio`, autosort's `--min-ratio`) several steps could chain past it.

### Added
- `--amp-span` of `fiber-cluster`, `fiber-overlap-merge`, `fiber-autosort` and `fiber-xcorr-merge` (`FK_CLUSTER_AMP_SPAN`,
  `FK_OVERLAP_AMP_SPAN`, `FK_AUTOSORT_AMP_SPAN`, `FK_XCM_AMP_SPAN`): the largest over the smallest peak-to-peak (autosort:
  trough) among ALL the pieces of a merged cluster; links across time chunks test the two pieces, as a cell may drift.
  0 = no limit, the default: other profiles sort as before, bit for bit in fiber-cluster. The `cluster-morpho` profile
  sets 1.75, and 2 for fiber-overlap-merge.

### Measured
- g6 0312 -e (351.8 min, 1,354,421 spikes), 6 bands, fiber-cluster to fiber-xcorr-merge (without lowmix and drift) against
  the ns2 sort: children more than 1.6 x their cluster's largest and another cell's 19 -> 8 (2,425 -> 1,076 spikes); mean
  best F1 0.569 -> 0.592; ARI without the three large interneurons 0.735 -> 0.771, with them 0.906 -> 0.899; units with
  recall and precision >= 0.8 7 -> 8.  The template norm was tried as the size and rejected: the slow baseline of the
  raw windows is in it, and at 1.5 it split a large interneuron.

### Tests
- test_cluster.py, test_overlap_merge.py, test_autosort.py, test_xcorr_merge_vetoes.py: one waveform at several sizes joins
  within the factor and not beyond it, chains included; NEGATIVE CONTROLS: without the limit each case merges.

## [0.170.1] — ndm_fiber-kit names every profile; --channels takes ranges

### Fixed
- The help of `ndm_fiber-kit` (the Programs tab's too) listed four profiles; it now names all, `cluster-morpho` first.
- `--channels 40-47`, the example in the help of fiber-lowmix, fiber-consensus and fiber-manifold, was refused
  (ValueError); ranges and lists are read.

## [0.170.0] — fiber-pipeline: stages without a command, and sorts older than their config

### Fixed
- A stage whose command is not on PATH ended the plan with "command not found", after the stages before it had run: an
  editable install gets a new stage's module by `git pull`, its command only by a reinstall. The runner starts it as its
  module and says so.
- A group already sorted is skipped although its config was rewritten since (another profile, a fiber-kit update). It is
  still skipped, as the .clu may hold a curation, but the runner now warns and says how to sort again.

### Tests
- test_ndm_overwrite.py: both; NEGATIVE CONTROL: no warning while the config is older than the sort.

## [0.169.0] — fiber-lowmix: a copy's home is a unit that fires while it does

### Fixed
- In a sort made in time chunks every chunk has a cluster of the same cell, and `fiber-lowmix` compared a group with
  all of them: its best match was mostly another chunk's, where the refractory test has nothing to judge, so the group
  was never returned and became a unit of its own. A copy's home is now looked for among the units whose first and last
  spike enclose at least half of the group's. Whether a group is novel is still judged against every unit.
- On g6 0312 -e (18 chunks, the noise from 12 min of its .fil): 43 groups returned instead of 4, 27 of the 40 that can be
  told to a cluster of their own unit; the final sort is level (ARI without the three large interneurons 0.744 vs
  0.751, mean F1 0.567 vs 0.568).

### Tests
- test_lowmix.py: the home of a copy, NEGATIVE CONTROL: the session's best match is another chunk's.

## [0.168.0] — time chunks without spikes

### Fixed
- `fiber-cluster --chunk-min` stopped with an IndexError when a chunk held no spikes (a pause, a stretch taken out),
  and the group with it. Such a chunk is passed over.
- `fiber-overlap-merge` linked a cell across one empty chunk only; a silence of two or more chunks split every cell in
  two there. It now looks at the first chunk that has clusters again (`--gap-cos`).

### Tests
- test_cluster_chunks.py: a chunk without spikes; test_overlap_merge.py: a silence of two chunks, NEGATIVE CONTROL
  with `--gap-cos 0`.

## [0.167.0] — cluster-morpho sorts in 6 energy bands

### Changed
- `FK_CLUSTER_BANDS` is 6 in the `cluster-morpho` profile (4 before; the stage's default and the other profiles stay
  at 4). On g6 0312 -e, six of its 18 chunks, two seeds each, against the curator's original sort: mean F1 per unit
  0.663 vs 0.628, better in all six; units at recall and purity >= 0.8 per chunk 9.3 vs 8.1; 1.8 x the time. After
  the chunks are joined and the finish has run (one run each) the two are level: ARI without the three large
  interneurons 0.735 vs 0.749, mean F1 0.569 vs 0.581, ARI over all units 0.906 vs 0.892.
- A config made from the profile before this keeps its own value.

### Tests
- test_profiles.py: 6 bands in cluster-morpho, 4 in cluster.

## [0.166.0] — cluster-morpho fits no positions before the chunks are joined

### Changed
- The `cluster-morpho` profile has no fiber-morpho-localize on fc_cluster_lowmix any more: only the place gate of
  fiber-overlap-merge read those positions, and the join of the time chunks does not (0.165.0). On g6 0312 the
  chunked sort has 900 clusters to fit; with a finished position table that had not ended after 10 min.
  The profile carries the `FK_OVERLAP_*` knobs of the join. A recording of one chunk (up to 30 min) is merged by the
  bands' votes as before, now without the place gate. A config made from the profile before this keeps its own plan.

### Tests
- test_profiles.py: no localize before the overlap merge, the join mode set.

## [0.165.0] — fiber-overlap-merge joins the time chunks one to one

### Changed
- `fiber-overlap-merge` on a record of several time chunks no longer merges every voted pair. It joins the
  clusters of one cell inside each chunk (windowed cosine >= `--join-cos` 0.97, the refractory gate), then gives
  each piece at most one partner in the next chunk: mutual best by shared spikes (`--link-shared` 20,
  `--link-cos` 0.85), by cosine alone (`--alone-cos` 0.97), and across one empty chunk (`--gap-cos` 0.97). The gate
  is not asked of a pair sharing `--link-sure` (0.1) or more of the smaller piece's overlap spikes. The medians
  are the method's windows (`--wave method`), and positions are not read. `--chunks votes` is the stage as it was;
  a record without chunks is merged as before. Knobs `FK_OVERLAP_CHUNKS`, `_WAVE`, `_JOIN_COS`, `_LINK_COS`,
  `_LINK_SHARED`, `_LINK_SURE`, `_ALONE_COS`, `_GAP_COS`.
- The report of such a run has a row per pair judged with its step, shared spikes, cosine and verdict.
- On g6 0312 -e (5.9 h, 18 chunks) against the curator's original sort: ARI without the three large interneurons
  0.661 -> 0.762, mean F1 per unit 0.505 -> 0.573, units at recall and purity >= 0.8 6 -> 7; ARI over all units
  0.900 -> 0.888. One session.

### Tests
- test_overlap_merge.py: five steps on three synthetic chunks (joined inside, linked, two cells mixed in one
  chunk kept apart, a silent chunk bridged, two cells of one waveform kept apart). NEGATIVE CONTROLS: the votes
  join the mixed cells, `--gap-cos 0`, the refractory gate abstaining.

## [0.164.0] — fiber-autosort: the refractory period can veto a merge

### Fixed
- `fiber-autosort` compared waveforms only and joined cells that look alike. Two groups whose spikes fall
  within `--refrac-ms` (2) of each other more than `--refrac-thr` (0.3) times as often as chance no longer
  merge, judged on the whole groups at the moment they would, from `--refrac-min-exp` (5) expected pairs on
  (`fiber_ccg.refractory_gate`, as fiber-overlap-merge and fiber-xcorr-merge have it). `--refrac-ms 0` is
  the stage as it was. Knobs `FK_AUTOSORT_REFRAC_MS` / `_THR` / `_MIN_EXP`; the Klusters plugin has
  `refrac-ms`. The stage needs the `.res` and the sampling rate now (the plugin warns and goes on without).
- The report has a `refused` row per vetoed merge, and a `refrac_ratio` column.
- On g6 0312 -e (1.35 M spikes, 5.9 h, drifting) against the curator's original sort: the stage joined pairs
  fiber-overlap-merge had just refused, and took the ARI without the three large interneurons from 0.634 to
  0.465; with the veto 0.638 (18 merges refused, 59 made).

### Tests
- test_autosort.py: two cells of one waveform in three fragments each stay two; NEGATIVE CONTROLS: without
  the times, and with too few expected pairs to judge, they are one.

## [0.163.0] — cluster-morpho ends with fiber-pursue

### Changed
- The `cluster-morpho` profile's last step is fiber-pursue on fc_cluster_final, in the sort's 30-min chunks
  sharing 10 -> `fc_cluster_final_pursue`, the stage to curate in Klusters. fc_cluster_final stays as it was,
  and localize and pack still read it. A config made from the profile before this keeps its own plan.

### Tests
- test_profiles.py: fiber-pursue last, on fc_cluster_final, its output read by no other step, the chunk
  knobs those of the sort; NEGATIVE CONTROL: the cluster profile has no such step.

## [0.162.0] — fiber-pursue: the spikes the detector missed

### Added
- `fiber-pursue` (`fk pursue`, plan step, `FK_PURSUE_*`): Klusters' Template Pursuit for a finished sort.
  In every time chunk (30 min sharing 10) each cluster's median waveform is the template of a search of the
  chunk's core in the `.fil`; the spikes found that no row holds become rows of that cluster.
  - Each cluster gets a cut-off of its own: from correlation 0.95 down to 0.6, until templates reversed in
    time find more than 5 % of what the template finds, or pairs 1.3-2.5 ms apart (new with own, new with
    new) exceed a quarter of the expected. Where there are too few pairs to judge it stops at 0.8. A
    cluster that passes nowhere gets nothing.
  - An event with another row of the group within the window's longer side (a collision) is left out.
  - The output is an ADDED-ROWS stage (neurosuite-3 `formats/addedrows.md`; Klusters opens it): `.clu`, `.clc`
    (each cluster's new spikes one child), `.clp`, `.addrows.<g>.<out>`, and `.resadd` / `.spkadd` / `.fetadd`
    beside the group's files, which stay as they are. No other fiber-kit stage reads such a stage.
  - Report `.pursue.<method>.<g>.<out>.tsv`: per cluster its cut-off, the spikes added, the counts of each test.
- On g7 0316 -e (`fc_cluster`, 248,734 rows, 80 min; 43 s on 2 cores) against the curator's original sort:
  34,520 spikes added to 34 of 47 clusters; spikes of the original units that are detected 0.817 -> 0.907; of
  the added ones 55 % are their cluster's own unit, 7 % another unit, 16 % the original's noise, 22 % no row
  there. Without the cut-offs (every match from 0.55) 333,000 were added, 9 % the own unit.

### Tests
- test_pursue.py: the index byte for byte neurosuite-3's; the missed spikes of three cells found on their
  sample; collisions, a noise cluster and a time-symmetric wave get nothing; the deltas against the .fil and
  the bases; the group's files unchanged; --jobs 2 the same bytes; NEGATIVE CONTROLS: --collision 0, the tests
  switched off, a refractory ratio of 9.

## [0.161.0] — cluster-morpho sorts in 30-min time chunks, a process per chunk

### Changed
- The `cluster-morpho` profile: fiber-cluster sorts the group in time chunks of 30 min sharing 10
  (`FK_CLUSTER_CHUNK_MIN 30`, `FK_CLUSTER_CHUNK_OVERLAP_MIN 10`; a 6 h session is 18 chunks), all at once
  (`FK_CLUSTER_JOBS 0`: a process per chunk, up to one per core, each with cores / workers BLAS threads).
  Its record holds the chunk overlaps with the band overlaps, and fiber-overlap-merge joins the chunks.
- The drift is now measured on the joined sort: fiber-morpho-localize + fiber-morpho-drift run on
  fc_cluster_lowmix_overlap, after the overlap merge (they ran on fc_cluster, first, before), and
  `FK_AUTOSORT_DRIFT` is fc_cluster_lowmix_overlap. A chunk's units span 30 min; the drift fit anchors
  each unit on its own whole-session profile, so on chunk-local units each chunk would be anchored apart.
  The drift no longer survives a run that stops at fiber-lowmix (no `.fil`).
- Order: cluster -> autoclean -> sparse -> lowmix -> localize (lowmix) -> overlap merge -> localize +
  drift (joined) -> autosort -> xcorr merge -> fc_cluster_final -> localize, pack. The `cluster` profile
  is unchanged (whole group, no record).

### Tests
- test_profiles.py: the new order, the drift after the join and on the joined sort, the chunk knobs;
  NEGATIVE CONTROL: the cluster profile sorts the whole group, records nothing, has no overlap merge.

## [0.160.0] — fiber-cluster in time chunks; fiber-overlap-merge joins them

### Added
- `fiber-cluster --chunk-min L --chunk-overlap-min O` (`FK_CLUSTER_CHUNK_MIN`, 0 = the whole group as
  before; `FK_CLUSTER_CHUNK_OVERLAP_MIN`, 10): the group is cut into chunks of L minutes, neighbours
  sharing O, and each is sorted alone (its own bands, locks, dump and CNN). The clusters stay each chunk's
  own, numbered past the chunks before; a spike two chunks sort takes the label of the chunk whose half of
  the overlap holds it; the tree table has a `chunk` column. With `--overlap-record 1` each chunk's cluster
  holding spikes of an overlap goes into the record (record version 2: `group_kind`, `chunk`, the chunks
  and every chunk's bands in the meta; `fiber_cluster.read_overlap_kinds`).
- `--jobs` (`FK_CLUSTER_JOBS`, 1; 0 = one per core): chunks sorted at once, each in a process of its own
  (spawned) holding its chunk's waveforms, with cores / workers BLAS threads. Each chunk has its own random
  generator, so the `.clu` is the same whatever `--jobs`.
- fiber-overlap-merge joins the chunks from the record: a chunk's cluster has its overlap spikes in its own
  cluster on its half and in the neighbour's on the other, so the same votes link a cell's pieces chunk to
  chunk. The report has a `chunk_votes` column.

### Changed
- fiber-overlap-merge's place and shape gates compare the candidate's two clusters, not the groups the
  earlier merges made (a cell joined over many chunks drifts); the refractory gate still takes the groups,
  so cells that fire together are not chained into one. The first merges are unchanged (a group of one).

### Measured
- g7 0316 `-e` (79 min, the cluster-morpho knobs, 4 chunks of 30 min sharing 10): 155 clusters; joined by
  fiber-overlap-merge (no positions), 60 at ARI 0.981, purity 0.914, completeness 0.933 against the
  curator's sort; the whole group, joined the same way: 37 at 0.983 / 0.912 / 0.939. Time on 2 cores:
  319 s one chunk after the other, 200 s with `--jobs 0` (the same `.clu`), 122 s for the whole group --
  each chunk fits its four mixtures on as many spikes as a whole group, so the gain is from many cores.
  The whole-group `.clu` is byte-identical to 0.159.0's.

### Tests
- test_cluster_chunks.py (new): chunk_spans (cover, shared overlaps, cores partition, refusals); the
  stage in 3 chunks: own ids per chunk, the tree's chunk column, the record's chunk entries inside the
  overlaps; NEGATIVE CONTROL: before the join every unit is split over a cluster per chunk; after
  fiber-overlap-merge one cluster per unit holds >= 90 % of its spikes outside the noise at >= 95 %
  purity; a chunk longer than the recording gives the whole group's `.clu`.

## [0.159.0] — cluster-morpho keeps its band overlaps to the end and finishes with three merges

### Changed
- The `cluster-morpho` profile (`fk set config --profile cluster-morpho`):
  - fiber-cluster records its band overlaps (`FK_CLUSTER_OVERLAP_RECORD 1`): a temporary
    `<base>.cluster_overlap.<method>.<g>.fc_cluster.npz` that rides through fiber-autoclean,
    fiber-sparse and fiber-lowmix (they relabel spikes and keep the rows);
  - fiber-morpho-localize places fc_cluster_lowmix (step `morpho_lowmix`) for the place gate;
  - THE FINISH, each merge on the one before: fiber-overlap-merge (`overlap`, fc_cluster_lowmix ->
    fc_cluster_lowmix_overlap, the record deleted after: `FK_OVERLAP_REMOVE 1`), fiber-autosort with the
    drift (-> fc_cluster_lowmix_overlap_autosort), fiber-xcorr-merge (`xcorr`, `FK_XCM_COS_THR 0.99`, the
    near-identical clusters left) -> **fc_cluster_final**, the profile's output (was
    fc_cluster_lowmix_autosort);
  - the final localize and pack run on fc_cluster_final.
- Without a morphology package the overlap merge runs without the place gate
  (`FK_OVERLAP_POSITIONS_MISSING skip`). The overlaps are the energy bands', not time chunks': the
  profile still sorts the whole group at once. The `cluster` profile is unchanged.

### Tests
- test_profiles.py: the cluster-morpho order (the finish between lowmix and pack, three localizes), the
  three merges chained into fc_cluster_final, the record written by fiber-cluster, read on
  fc_cluster_lowmix after its places and deleted; NEGATIVE CONTROL: the cluster profile records nothing
  and has no overlap merge.

## [0.158.0] — fiber-overlap-merge: the clusters fiber-cluster's lower bands kept together

### Added
- `fiber-overlap-merge` (stage, `fk overlap-merge`, plan step; `FK_OVERLAP_*`). It reads fiber-cluster's
  band-overlap record (`--overlap-from`, default `fc_cluster`; 0.157.0) and a sort that kept the rows
  (fiber-autoclean, fiber-sparse, fiber-lowmix relabel spikes). VOTES: each recorded cluster of a band
  below gives a pair of the sort's clusters it holds (>= `--min-pair` spikes each, the smaller >=
  `--min-share` of the two) min(count) votes; noise 0/1 and the reserved chunk clusters never vote; a
  pair with >= `--min-votes` votes and >= `--min-frac` of the smaller cluster is a candidate. GATES,
  best supported first, each into the group the earlier merges made: PLACE (every placed member within
  `--max-um` of fiber-morpho-localize's positions of the sort; `--unplaced allow|veto`; no positions
  file = gate off), SHAPE (windowed cosine of the medians >= `--cos`), REFRACTORY (no powered
  cross-correlogram without a dip). Each group takes its smallest id, the `.clc` is kept and the `.clp`
  rebuilt; `<base>.overlap_merge.<method>.<g>.<out>.tsv` has a row per candidate and the gate that
  stopped it. `--remove-overlap 1` deletes the record once the output is written; without a record the
  stage stops, or copies its input (`--overlap-missing skip`). Not chunk-aware.
- On g7 0316 `-e` (fiber-cluster with the cluster-morpho knobs, 39 clusters): 150 voted pairs, 21
  candidates; with fiber-morpho-localize's positions 1 merge (2 + 25, 106,571 + 13,567 spikes, 5 um
  apart, cosine 0.972; the curator's sort has both in one unit), 10 stopped by the place gate (among them
  8 + 38 at 43 um, two units in the curator's sort) and 10 by the shape gate. Without the positions 8 + 38
  merged too (cosine 0.958). One session; 2 s.

### Tests
- test_overlap_merge.py (new): votes (min of the counts, summed; noise and reserved clusters out;
  --min-pair, --min-share), candidates best first, and each gate on cells built for it -- a split cell
  merged; one shape at two places stopped by the place gate, two shapes by the shape gate, two dense
  cells by the refractory gate, each with its NEGATIVE CONTROL (no positions, --cos -1, a gate that
  abstains: merged); the stage: only the split cell merged, the .clc kept and the .clp under the new
  ids, the report, --remove-overlap 1, and without a record a stop (default) or a copy.

## [0.157.0] — fiber-cluster keeps what its band overlaps say (--overlap-record)

### Added
- `fiber-cluster --overlap-record 1` (`FK_CLUSTER_OVERLAP_RECORD`, default 0). Where two energy bands
  overlap, a spike the band above labeled (and did not lock) is sorted again with the band below, and
  its label from above stands: when the band below's cluster also holds spikes the band above put in
  other units, the evidence that those units are one cell was thrown away. Now every such cluster of a
  band below is written, with its rows of the `.res` and which of them the band above had labeled, to
  `<base>.cluster_overlap.<method>.<g>.<out>.npz` (no pickles; `fiber_cluster.write_overlap` /
  `read_overlap`), for a stage that merges the final clusters after the stages that relabel spikes.
  `--overlap-record 0` removes an earlier run's record at the tag. The sort itself is unchanged.
- On g7 0316 `-e` (248,734 spikes, the cluster-morpho profile's knobs): 62 clusters of bands 2 and 3,
  holding 51,900 spikes the band above had labeled; a few seconds of the run.

### Tests
- test_cluster_overlap.py (new, 9 checks): the record's clusters are of the bands below the first, each
  holds a spike labeled above, its rows lie in its band and the marked ones in the band above too;
  read_overlap refuses another spike count and a file that is not a record; NEGATIVE CONTROL:
  `--overlap-record 0` writes none and removes the earlier one.

## [0.156.0] — No pickles in a .npz; fk upgrade

### Security
- What fiber-kit writes loads with `allow_pickle=False`. An object array in a `.npz` is a pickle, and
  `np.load(..., allow_pickle=True)` ran whatever code a file carried: a `.npz` from a shared folder
  could run code when a stage opened it (security review 2026-12-21). The objects fiber-kit stored are
  now (npz_safe.py, docs/files.md *No pickles in a .npz*):
  - a `meta` dict (position tables `.morpho-table`, `fiber-morpho envelope`'s Envelope, the Recovery
    model): one string, its JSON;
  - the lists of arrays of unequal length of a `.units.npz` (`members`, `times`, `feat`; fiber-intrachunk
    `--emit-units`, fiber-refit): `KEY__flat` + `KEY__offsets`;
  - strings and paths: `<U`.
- Every stage reads with `npz_safe.load` (allow_pickle=False). A file holding objects is refused with
  a message that names `fk upgrade`; nothing in it runs. The `.fibers` readers (anchor link, drift,
  position, relink) and `fiber-morpho gate --templates` no longer pass allow_pickle=True: those files
  never held objects.

### Added
- `fk upgrade [FILE...] [-n]` (the lexicon's `upgrade` verb): rewrites a `.npz` fiber-kit wrote before
  0.156.0 without its objects and keeps the original as `FILE.pickled` (with its permissions). Without
  FILE: every such file in the session's folder and its `units/` tree. It reads the pickles: run it on
  files you trust. A `.morpho-table` from before is otherwise rebuilt by fiber-morpho-localize, as an
  unreadable cache is.

### Tests
- test_npz_safe.py: the encodings round-trip; savez refuses an object array; a hostile `.npz` is
  refused and its code does not run (control: with allow_pickle=True it runs); Envelope, Recovery,
  PositionTable and `.units.npz` write no objects and read back equal; `fk upgrade` converts an old
  `.units.npz` and an old table, keeps the originals and their mode, finds them in a session, writes
  nothing with -n; no module but npz_safe passes allow_pickle=True.

## [0.155.3] — A downloaded morphology is not trusted

### Security
- `fiber-morpho-fetch` (morpho_fetch.download): a `neuron_name` from NeuroMorpho with a path in it
  (`../x`, `/x`, `a\b`, `.x`) is refused (SKIP); it was joined to `--dest` and could put the file
  anywhere you can write.
- morpho_geom, a NEURON geometry file: an index expression with `**` is left as written (`9**9**9**9`
  never finished); a `for` loop or a `create NAME[N]` of more than 200,000 sections, or loops that unroll
  to more than 64 MB of text, are a ValueError ("not a cell") instead of exhausting the memory.
- Tests: test_morpho_untrusted.py, with controls (a plain name is written in dest, `dend[2*3]` is
  `dend[6]`, a short loop unrolls, a small create loads). On 0.155.2 the bad names were written outside
  dest and `9**9**9**9` was still running after 10 s.

## [0.155.2] — README: the cli-lexicon submodule in a new clone and in one you have

### Docs
- README, Install, *cli-lexicon, a submodule*: a new clone with its address (`git clone
  --recurse-submodules` alone only prints git's usage); a clone you already have: `git pull`, `git
  submodule update --init external/cli-lexicon`, and once `git config submodule.recurse true`.

## [0.155.1] — the cli-lexicon submodule and pin at 95b3b07

### Fixed
- 0.155.0 pointed the submodule `external/cli-lexicon` and the pip pin at 35e7053, a cli-lexicon commit that
  is not on GitHub (the same 0.7.0, made on other hashes of 0.5.1–0.6.1): `git submodule update --init`
  and `pip install` failed. Both now name 95b3b07, cli-lexicon 0.7.0 on its main.

## [0.155.0] — cli-lexicon is a submodule, pinned to the same commit

### Added
- `external/cli-lexicon`: cli-lexicon (the shared command-line lexicon: the tab-completion engine and
  `fk doctor`'s report) as a git submodule. pyproject.toml pins the pip dependency to its commit
  (cli-lexicon 0.7.0, 35e7053); it was unpinned.
- test_cli_lexicon: `cli-lexicon pin --check`, the pin is the submodule's commit (control: a stale pin
  fails). It skips outside a git checkout, or with no cli-lexicon 0.7.0 at hand.
- README, Install: how to get the submodule (`git clone --recurse-submodules`, `git submodule update
  --init`) and how to update it (`git submodule update --remote`, `cli-lexicon pin`, install, commit).

### Changed
- ruff leaves `external/` alone (linted in its own repository).

## [0.154.4] — test_unmix removes its temporary folder

### Fixed
- test_unmix wrote a ~300 MB `fk-unmix-*` folder to the temporary directory (the memmap pickling check)
  and never removed it, so every test/run_all.py left one behind; a few runs filled a small disk. It
  is now removed when the test exits.

## [0.154.3] — CI runs on Python 3.9 to 3.13

### Changed
- `.github/workflows/ci.yml`: the run_all job is a matrix over Python 3.9, 3.10, 3.11, 3.12 and 3.13
  (fail-fast off), instead of one job on 3.12. The floor in pyproject.toml (`>=3.9`) is now tested.
  Every dependency has binary wheels for each of them on Linux, macOS and Windows (uv pip compile
  --only-binary); on 3.9 pip gets NumPy 2.0.2, SciPy 1.13.1, scikit-learn 1.6.1.
- README and docs/python-upgrade-plan.md say so.

## [0.154.2] — the tests run on Python 3.9 and 3.10 too

### Fixed
- test_cli_lexicon and test_morpho (§ 25, console scripts) imported `tomllib`, which Python has only since
  3.11: on 3.9/3.10 test_cli_lexicon said "cli-lexicon is not installed" and test_morpho stopped with an
  ImportError. Both fall back to the `tomli` backport (a cli-lexicon dependency there), and skip with
  the reason without either. Checked with `tomllib` hidden and with both hidden.

Nothing else needs more than 3.9 (vermin over every Python file), no module or API removed in 3.12 or
3.13 is used, and no NumPy name removed in 2.0 or added after 2.0. test/run_all.py --fast: 164/164 on
Python 3.11 with NumPy 2.0.2 / SciPy 1.13.1 (the newest that install on 3.9), on 3.12 and on 3.13
(NumPy 2.5, SciPy 1.18).

## [0.154.1] — test/run_all.py --fast passes again (164/164)

### Fixed
- test_merge_rules expected the 30 spikes of a chunk too small to sort to be ONE unsorted fiber. Since
  0.108.0 they take the clusters of the sorted neighbor chunk where close enough, and only the rest form
  the unsorted fiber; the test now checks that (none in cluster 0, at most one fiber of their own). It
  had failed on main since 0.108.0.
- test_completion: `FK_AUTOSORT_T<tab>` offers FK_AUTOSORT_TOP_CH too since the FK_AUTOSORT_* knobs are
  listed (0.148.0); the test completes `FK_AUTOSORT_TH` for the one answer, and checks that every knob
  with the shorter prefix is offered.

## [0.154.0] — a ruff finding fails test/run_all.py

### Changed
- run_all ran ruff as advisory (it had ~90 findings) and only over src, test and tools. The tree is clean
  since 0.152.0, so a finding now fails the suite, and ruff checks the whole repository (docs/ holds
  Python too). `--advisory-lint` reports without failing; `--strict-lint` is still accepted.

## [0.153.0] — one spelling: American English in the prose

### Changed
- The prose mixed British and American spelling (localised 27 / localized 251, normalised 96 /
  normalized 38, colour 31 / color 72, behaviour 70 / behavior 3). Docs (outside code), comments,
  docstrings, help texts and messages now use the American forms (-ize, -yze, color, behavior, center,
  gray, labeled, modeling, artifact, neighbor, ...), as the command names already did
  (`fiber-morpho localize`, `fiber-flag-artifacts`). Identifiers, options, file names, knob names and
  this changelog's history are unchanged. Links to the renamed headings follow them; docs/stages.md,
  docs/config.md and the generated profiles are regenerated.

## [0.152.0] — ruff finds nothing: the whole repository passes fiber-kit's own rules

### Changed
- `ruff check .` (F, E, W, B, C4, SIM, RET, PIE; pyproject.toml) passed with 255 findings; now none.
  morpho_study.py was not linted at all: `a, b = ...; match = (...)` on one line stopped ruff's parser.
  - 78 `open(p).read()` / `.write()` / `.readlines()` one-liners are pathlib calls; the other open()s
    without a `with` read through pathlib too, or say why not (neuro_io's `with f:`).
  - closures called in the iteration that made them bind what they read (`def at(dist, cum=cum, ...)`,
    `root(x, par=par)`, `lambda w, wraw=wraw:`), so a later change cannot make them read the next one.
  - unused loop variables are `_name`; `raise ... from` inside `except`; nested ifs and if/else blocks
    folded; `contextlib.suppress`; imports at the top of fiber_lib and fiber_refine; the remaining
    E402 (after a sys.path or matplotlib set-up, in tests and a docs prototype), B006 and B008 (Qt's
    signatures, a deliberate memo) say why on the line.

### Fixed
- fiber-stochastic's `_write_cluster_triplet` returned the fiber count only in partial mode.
- fiber-adlp without a session yaml stopped with a TypeError; it now names the missing values.

## [0.151.0] — a wrong command line exits 2; every stopping message starts with its command's name

### Changed
- Exit status 2 for a wrong command line, as the lexicon (and argparse) says: 11 checks after
  parse_args now call `ap.error` (e.g. fiber-adlp `--out-variant` equal to `--in-variant`, fiber-autosort
  `--out-tag` equal to `--clu-stage`, fiber-xcorr-merge / fiber-residual-merge `--merge-align`), and 23
  that are not beside the parser raise `fiber_kit.usage.UsageError` (message on stderr, exit 2; e.g.
  fiber-realign `--recut` with `--check`, fiber-morpho pack `--match`, fiber-polish-pca `--pca-finder`).
  A failure while running (a missing file, too few clusters) still exits 1.
- The messages that stop a command start with `name: `: 98 `[tag] ...` (fiber-morpho's become
  `fiber-morpho pack: ...`), 43 `▸ fiber-x · ...`, 18 `fiber-x ...` and 48 with no name at all; 86
  already did.
- docs/pipeline.md: exit status and messages.
- test_usage_errors: UsageError; fiber-realign `--recut --check` and fiber-adlp exit 2 with the named
  message; a missing session still exits 1 (the control); no message in the source keeps an old form.
  test_tune reads the `--truth-method` error from stderr (exit 2).

## [0.150.0] — help texts that named options no parser has, and other small corrections

### Fixed
- fiber-realign `--variant`: "OVERRIDING the --clu-name inference" -- there is no --clu-name; it is the
  variant inferred from the .clu name.
- fiber-session / fiber-stochastic `--out-variant`: "the --method-named copies" -> "the copies named by
  --method" (no such option).
- fiber-template `--n-chunks`: the default is 6 chunks, or 12-minute chunks with `--eap`.
- README: docs/stages.md covers every fiber-* command, about 2000 options (it said ~36 stages, ~700).
- fiber-kit.yaml / fiber-kit-exp.yaml: the header says that in the FIBER-INTRACHUNK section the first
  column is the `recommended` value (IntrachunkConfig's own default can differ); fiber-kit.yaml's
  FK_INTRA_GATE says "cfiber (recommended, ...)", not "(default, ...)" -- the code's default is band.
- test_shared_contract: the neurosuite-3 checkout is `ns3`, not `fk`.

## [0.149.0] — 0/1 switches read as the runner reads them, and from $FK_CONFIG on a run by hand

### Fixed
- **`off` turned two fiber-link switches ON.** fiber-link read `FK_LINK_DR_CANDIDATES` and
  `FK_LINK_COMPLETE_EDGE` with `not in ("", "0")`; the config is read with YAML 1.2 booleans, so
  `off` / `no` / `false` reach the stages as words, and the runner (`_on`) took them as off and passed no
  flag while fiber-link turned the switch on.
- `FK_SESSION_SKIP_EXTANT: off` stopped fiber-session with a ValueError (`int("off")`).
- Read from the environment only, `FK_LINK_DR_CANDIDATES`, `FK_LINK_COMPLETE_EDGE`, `FK_LINK_DRIFT_METHOD`,
  `FK_SESSION_SKIP_EXTANT`, `FK_SESSION_FEAT_LAG`, `FK_CHUNKS` and `FK_MORPHO_APICAL` (fiber-morpho drift)
  ignored `$FK_CONFIG` on a stage run by hand, against what fiber-kit.yaml's header promises.

### Changed
- `config.knob_switch(name, fallback)`: a 0/1 knob from the environment, then `$FK_CONFIG`, read as
  `_on` reads it (anything else stops with the knob's name). The seven knobs above go through
  knob_switch / knob_value.
- test_knob_switches: every spelling of on and off, from either level; the stages' defaults from a
  `$FK_CONFIG` alone (fiber-session, fiber-link's knobs, fiber-morpho drift, FK_CHUNKS); and, as the control
  on new code, no FK_* switch read with `not in ("", "0")` or `== "1"`.

## [0.148.0] — every knob the code reads is in the shipped yaml again

### Fixed
- `tools/gen_config_doc.py --check` (part of `test/run_all.py`) failed since 0.139.0: the
  `FK_AUTOSORT_*` (17) and `FK_MORPHO_DRIFT_*` (5) knobs were read but listed in no shipped yaml, so
  docs/config.md lacked them. They are in fiber-kit-exp.yaml now, with the stages' own defaults (no run
  changes), and so in fiber-kit-best.yaml, fiber-kit-klusters.yaml and docs/config.md.
- plan_steps' tuple of fk's commands is `_FK_COMMANDS`: as `FK_COMMANDS` the check took it for a knob.
- test_config_file expected the `cluster` profile's plan to have 4 steps; it has 7 since 0.139.0 (lowmix,
  autosort, morpho), so `fk run 7 cluster` was counted wrong. The test reads the length from the output.

## [0.147.0] — fk install completion

### Changed
- **Tab completion is installed by `fk install completion`** [`--shell bash|zsh|powershell`] [`-n`], beside
  `fk install klusters-plugin` and `fk install gpu` (cli-lexicon 0.4.0). `fk completion bash|zsh|powershell`
  prints the script. `fk completion install` still works, with a note on stderr, until the release after
  next; a startup-file line it wrote counts (no second one). `fk doctor` and the scripts name the new form.
- test_completion: `fk install completion -n` writes nothing; the old form with its note; `fk install <tab>`.
- Needs cli-lexicon 0.4.0.

## [0.146.0] — tab completion for PowerShell (Windows) and macOS

### Added
- `fk completion powershell`, and `fk completion install` sets PowerShell up (Windows PowerShell 5.1 and 7;
  pwsh on macOS and Linux): `%LOCALAPPDATA%\cli-lexicon\completions\fk.ps1` and a line loading it in the
  profile PowerShell names. The script runs cli-lexicon 0.3.0's lookup in Python; the groups, sessions,
  methods, tags, plan steps and profiles come from `src/fiber_kit/completion_values.py`, the bash helpers'
  rules in Python, loaded by its path without the fiber_kit package (whose import takes a second).
- test_completion: PowerShell's lookup gives bash's answers for 17 lines (the empty-folder controls
  included); completion_values.py imports no fiber_kit; the bash script has nothing macOS's bash 3.2 lacks.

### Changed
- Needs cli-lexicon 0.3.0.

## [0.145.0] — fk keeps the shared command-line lexicon (cli-lexicon 1)

fk follows [cli-lexicon](https://github.com/Gravios/cli-lexicon)'s LEXICON.md, the vocabulary fk, ndm, fdlc
and mufasa share, and depends on it (no dependencies of its own) for the completion engine and the doctor
report.

### Added
- `fk version [--json]`: fiber-kit's version, the runner's, the contract number with neurosuite-3, the
  lexicon kept and the cli-lexicon package.
- `--json` on `fk list`, `fk ls`, `fk status`, `fk doctor`.
- `fk list steps|profiles|stages|knobs|groups` (`fk list` alone = steps; `stages` = `fk ls`; `knobs` =
  `fk knob --names`).
- `-s` for `--session` on every fk subcommand.
- `cli-lexicon.toml` (tool fk, context session, lexicon 1) and test/test_cli_lexicon.py: `cli-lexicon check`
  on fk's parser has no error; -p for --profile is one (the control).

### Changed
- **`fk set config`: `-p` is gone** (the lexicon reserves it for `--project`): write `--profile NAME`.
  `-o/--output` is `-o/--out` (`--output` still works).
- `fk completion` is made by cli-lexicon's engine (`cli_lexicon.completion`): the same completions; the zsh
  entry function is `_fk_main`; the scripts' header is `… completion for fiber-kit <version> (fk)`.
- `fk doctor` reports through `cli_lexicon.report` (the same lines; `--json`).

## [0.144.0] — fk <stage>, fk help

### Added
- `fk <stage> ...` runs `fiber-<stage> ...` (`fk autosort rat01 7 --in fc_cluster_lowmix`); the full name
  works too (`fk fiber-autosort ...`).  fk's own subcommands win: `fk clean` is fk's, the stage is
  `fk fiber-clean`.
- `fk help` prints fk's subcommands, the plan stages by group and the other commands; `fk help <topic>` the
  help of a subcommand or a stage.
- Completion: `fk <tab>` offers the stages too, and `fk <stage> ...` completes as the stage does (bash
  rewrites the line to fiber-<stage>, zsh calls the stage's function); `fk help <tab>`.
- test/test_fk_dispatch.py (an unknown help topic exits 2: the control).

## [0.143.0] — fk status, fk knob, fk doctor

### Added
- `fk status G [profile] [--plan P] [--prefix P]`: each plan step of group G with its in -> out stages:
  done, stale (its input stage was written after its output), missing, and the step to run from
  (`fk run G --from <step>`).  Steps without an output stage show what they wrote under their input.
- `fk knob NAME...`: an FK_* knob's comment, its value in every shipped profile, an exported value, its
  value in the config a run here reads, and the code that reads it (by its name, else -- for stages that
  build knob names from a table, as fiber-cluster -- by its prefix).  Names, prefixes, substrings and
  globs (`fk knob '*_JOBS' --names`).
- `fk doctor`: the Python, the runner script's version against the package's (a mismatch fails), the
  dependencies (core ones fail when missing, GUI ones warn), KlustaKwik, the GPU and cupy, the Klusters
  plugin against this version's descriptors, the tab completion's version stamp, this folder's config
  and plan.
- The completion scripts carry the fiber-kit version that made them (for `fk doctor`).
- `fiber_kit/fk_state.py`, test/test_fk_state.py (an input newer than its output turns done into stale;
  a runner of another version fails the doctor: the controls; every knob of the shipped profiles has a
  reader).

## [0.142.0] — fk ls, fk copy, fk diff, fk clean: the stages of a session

### Added
- `fk ls [-g G]`: the stages of each group (a stage = the tag after the group in the file names): spikes,
  clusters, kept clusters (not 0/1), whether a .clc/.clp is beside it, the number of reports, the time it
  was written, and the curated sort recorded in the `.lineage` marked `*`.
- `fk copy OLD NEW [-g G] [--triplet | --all] [-n] [--force]`: the .clu/.clc/.clp of stage OLD under the
  name NEW, with the stage's .cli, .cur and its own per-row files (.res/.rsf/.spk/.fet/.spkx/.spkc), in each
  group's folder (databank `units/` included).  Refuses a name with '.', an existing destination without
  --force, and an unknown stage (naming the stages there).
- `fk diff A B -g G [--method M] [--all]`: how the clusters of A became those of B on the same spikes:
  ARI, spikes that change id, each cluster kept / merged / split / to noise / changed with where its
  spikes went, the merges in B.
- `fk clean TAG... [-g G] [-n] [-y] [--force]`: delete every file of the stage(s), reports included; asks
  first (or --yes); the curated sort of the `.lineage` is refused without --force.
- `fiber_kit/fk_files.py`, test/test_fk_files.py (a stage against its own copy is all kept, ARI 1: the control).

## [0.141.0] — tab completion for fk and every fiber-* command, generated from their parsers

### Added
- `fiber_kit/completion.py`: `fk completion bash|zsh` prints a script made from the commands' own argparse
  parsers (captured without running a stage, as fiber-plan-edit does): fk with its subcommands
  (`fk subsession` with its own parser) and every fiber-* command whose parser can be captured (77 of 81;
  the GUIs without Qt and the bash scripts complete file names).  A tab runs no Python: groups, session
  bases, methods, stage tags, the plan's steps, the profiles and the folder's configs come from the session
  folder by globs and awk, `fk run --FK_<knob>` from the knobs of the shipped profiles.  zsh gets a native
  script (`#compdef`, descriptions); bash one function for all commands.
- `fk completion install [--shell bash|zsh] [-n]`: puts the script where the shell finds it (bash:
  bash-completion's per-user folder and a link per command, a sourcing line only without bash-completion 2
  or on macOS; zsh: `~/.zfunc/_fk` and the fpath line before compinit), a backup of a startup file before
  its first change.  Modelled on FreeDLC's `fdlc completion`.
- test/test_completion.py: the scripts parse (bash, zsh), the awk step list equals plan_steps' for every
  shipped profile and a block-style plan, completions in a session folder and an empty one (control), install.

### Changed
- `fk completion` no longer calls `fk list` at every tab (the old script started Python per key press).

## [0.140.0] — the drift in fiber-autosort, fiber-morpho-drift as a stage, the `cluster-morpho` profile

### Added
- `fiber-autosort --drift <tag|path>` (`FK_AUTOSORT_DRIFT`, `FK_AUTOSORT_DRIFT_MISSING`): every spike is
  brought back to the cells' average place by the fiber-morpho drift at its time (`drift_correct`: each
  site takes the value the spike had d um further along the shank, interpolated between the sites)
  before it is realigned, so fragments of one cell from different times compare as one.  g7 0316, 421
  clusters, the drift of the 12:42 sort (−2.8 … +4.4 um): 226 merges instead of 212, ARI against the
  old curation 0.855 vs 0.847; the drift with its sign flipped 0.758.
- `fiber-morpho-drift`: the plan stage of `fiber-morpho drift` (knobs `FK_MORPHO_DRIFT_*`; skipped with
  `FK_MORPHO_MISSING: skip` when the package or the fk-cpos file is missing).
- The `cluster-morpho` profile (`fiber-kit-cluster-morpho.yaml`): fiber-cluster; fiber-morpho-localize and
  fiber-morpho-drift on fc_cluster (the first sort's large units carry the drift, and lowmix needing the
  .fil cannot cost it); fiber-autoclean, fiber-sparse, fiber-lowmix; fiber-autosort with that drift ->
  fc_cluster_lowmix_autosort; fiber-morpho-localize and fiber-morpho-pack on the final sort.  Without a
  morphology package it is the `cluster` profile.

### Changed
- `fiber-morpho drift`: the table's header gives the sites' coordinates along the shank
  (`morpho_drift.read_sites`); the noise clusters 0 and 1 are no longer used as units.
- Tests: test_autosort.py 32 checks (+ one cell moving 8 um each way is one group only with the drift;
  the sign flipped as a negative control; --drift <tag>, a missing table); test_morpho_drift.py (+ the
  sites line, the stage's skip / error); test_profiles.py (the cluster-morpho order).

## [0.139.0] — fiber-autosort as a plan step, after fiber-lowmix in the `cluster` profile

### Added
- `fiber-autosort` is a plannable post stage (stages.py, `scripts/fiber-pipeline`, the pipeline editor):
  `{stage: fiber-autosort, in: <stage>, out: <stage>_autosort}`; default input `fc_cluster_lowmix`.
- The `cluster` profile ends with it: `fc_cluster_lowmix -> fc_cluster_lowmix_autosort` (the profile's
  output).  Without a `.fil` the run stops at fiber-lowmix as before.
- `FK_AUTOSORT_*` knobs (CLI > env > `$FK_CONFIG` > default) for its flags: THR, MIN_RATIO, VETO_K,
  VETO_FRAC, MAX_DEPTH, TOP_CH, CHANNELS, MIN_N, HALF_WIN, MAX_SHIFT, PRUNE_K, MAX_SPIKES, SKIP, JOBS, SEED.
  The cluster profile sets THR 0.12, MIN_RATIO 0.75, VETO_K 4, MAX_DEPTH 0, JOBS 0.
- `--in` / `--out` / `--method` as on every stage (the `--out` alias of `--out-tag` is now that one).
- Tests: test_autosort.py 25 checks (+ an FK_AUTOSORT_THR knob sets --thr; the plan runner runs the step);
  test_profiles.py checks the chain ends in fc_cluster_lowmix_autosort.

## [0.138.0] — fiber-autosort: 4.5× faster, --jobs, --gpu

### Changed
- `fiber-autosort`: moving spikes by the sub-sample shifts is one matrix product (the Fourier shift of
  the mirror-padded window applied to unit impulses once and cached) instead of 2 × 17 FFTs per call;
  the realignment residual by expansion and matrix products; the pair comparison vectorised (one group
  against all others); the pair table an array.  g7 0316 `-e` (421 clusters, 212 merges): 14 s instead
  of 65 s on one core, the same groups.

### Added
- `--jobs N`: the first realignment of every cluster in N spawned processes (0 = one per core); the
  merges that follow stay sequential.  `--gpu`: the realignment on CuPy (`backend.xp()`,
  `FIBER_KIT_GPU`), the CPU without a device.  Neither changes the groups.
- Klusters descriptor: `jobs`.
- `test_autosort.py` 22 checks (+ --jobs 2 and --gpu give the same groups; the shift matrix equals the
  Fourier shift).

## [0.137.0] — fiber-autosort: small fragments grouped by their medians (also a Klusters plugin)

### Added
- `fiber-autosort`: the curator's loop on low-amplitude fragments.  Each cluster of `--min-n` spikes
  or more is realigned to its own median (shifts ±2 in 0.25 steps, amplitude scale 0.8–1.25) and
  pruned for its median (median + 3 MAD of the residual; no spike is dropped); then the pair whose
  medians agree best on the deepest `--top-ch` channels (or `--channels`) is merged, realigned and
  pruned again, while the relative difference (residual of one median fitted by the other over its
  energy, the larger of the two ways) stays under `--thr` (0.12) and the trough ratio over
  `--min-ratio`.  A channel outside the comparison where the medians differ by more than `--veto-k`
  standard errors of a median difference and `--veto-frac` of the larger trough vetoes the merge.
  Writes `<clu-stage>_autosort` (each group under its smallest id, the `.clc` kept or a child per
  original cluster, the `.clp`, `<base>.autosort.<method>.<g>.<out>.tsv`).
- Klusters plugin `klusters/fiber-autosort.yaml` (`fk install klusters-plugin`): a recluster on the
  sub-session of the selected clusters; `%final` holds the groups and a `.clc` beside it the selected
  clusters as their children.
- On g7 0316 `-e` (168 low-amplitude clusters, 20 of which the curator built 4 units from): the
  curator's pairs at precision 1.00 / recall 0.49 (`--thr` 0.12), 0.66 (0.16), 0.79 (0.20); without
  the veto 0.62 / 0.34 at 0.12.
- `test_autosort.py` (19 checks; negative controls: no veto lets two cells alike on channels 1-3
  merge, `--thr` 0.005 merges nothing, `--max-depth` below the troughs, noise-only fragments, an
  output tag equal to the input).

## [0.136.0] — fiber-collide: the collisions inside kept clusters

### Added
- `fiber-collide`: every spike of every unit fitted as its unit (the local median template of its
  time block -- nearest in drift when `fiber-morpho drift`'s table is there -- and the unit's own 3
  modes of variation from its typical spikes) plus the best other unit at a lag of up to ±10 samples
  whose spike lies mostly in the window.  Accepted against a null: the same search on each spike's
  residual played backwards (quantile 0.995 per unit).  Writes a stage `<clu-stage>_coll`: the `.clu`
  copied, the `.eap` made anew (partner class at its lag), the `.spkc` (fiber-spkc), and
  `<base>.collide.<method>.<g>.<out>.tsv` with found vs independent-firing counts per pair; `--cap`.
- On g7 0316 `-e` lowmix: the user's collision groups of 74 found at 84–100 % (74 + 75) and 55–69 %
  (mixed); 74's large children at 1 %; 74 + 75 314 found vs 344 expected for independent firing.
  Small partners are over-counted 4–25× (said in the log).
- `test_collide.py` (14 checks; negative controls: nothing planted, a partner below `--b-min`,
  lags beyond `--lag`, an output tag equal to the input).

## [0.135.0] — fiber-morpho drift: the shank's movement from the units' fitted cells

### Added
- `fiber-morpho drift` (`morpho_drift`): one shared shift along the shank per time window, fitted to
  the change of each localised unit's profile from its session profile by the change its model cell
  predicts; several timescales (30 … 900 s) combined by least squares on 30 s bins with a random-walk
  prior (step variance by marginal likelihood); each scale's noise measured from two disjoint halves
  of the units.  Writes `<base>.morpho-drift.<method>.<g>.<tag>.tsv` (shift and posterior sd per bin);
  `read_table`, `shift_at`.  docs/morphology.md "Drift along the shank".
- g7 0316 reference sort: −5.5 … +5.7 um over 80 min, sd 0.8 um; reproduces the analysis of
  2026-12-18 exactly.
- `test_morpho_drift.py` (9 checks; negative controls: no drift, spikes shuffled in time, no window
  with enough spikes).

## [0.134.0] — fiber-rounds merge: extended records (.spkx) for round-2 spikes on a round-1 spike

### Added
- `fiber-rounds --do merge` writes the merged stage's `.spkx` (neurosuite-3 `formats/spkx.md`) per
  `.spk` method it merges.  Klusters re-cuts a moved row from round 1's `.fil`, which still holds
  round 1's spikes: a round-2 spike with a round-1 spike within its window ± half a window would come
  out as the collision the strip took it out of, and the realign's raw-source check would stop.
  Those rows get their record over the window ± half a window, cut from round 2's `.fil` (round 1
  subtracted; the merge runs before the round-2 strip retires it), and Klusters cuts them from
  there.  Records the rounds' own stages had (Klusters' residual rows) are carried over, rows and
  sources renumbered.  A method the `.fil` does not reproduce (`window_index`) gets none; the log says
  so, and how many round-2 spikes needed a record.
- `neuro_io.read_spkx` / `write_spkx` (byte for byte `neurofileio`'s; the golden file round-trips);
  `fiber_rounds.extended_records`, `merged_spkx`.
- `test_spkx_io.py` (7 checks, against the golden file) and `test_rounds.py`: 8 checks (negative controls: round 1's `.fil` at those rows is the collision; a
  row with no round-1 spike near needs no record).

## [0.133.0] — fiber-rounds merge makes round 1's retired .fil again

### Added
- `fiber-rounds --do merge` ends by making round 1's `.fil` again when the strip retired it
  (neurosuite-3 `ndm_lineage refil`, ns-0449: round 1's `.dat` replayed, filtered with the settings
  in its `.fil.params`, removed again), so Klusters can realign, re-featurize and show traces under
  the merged sort.  Knob `FK_ROUNDS_REFIL`: `auto` (default: when `ndm_lineage` is found, else the
  log says what to run), `on` (it must work), `off`.
- `fiber_rounds.refil_signal`.

### Changed
- The merge stays on round 1's base.  The roadmap had it move to the newest base, whose `.fil` has
  round 1's spikes subtracted: Klusters would realign and re-featurize them on what the subtraction
  left.
- `test_rounds.py`: 6 checks (negative controls: `off` runs nothing; `on` without `ndm_lineage`
  stops).

## [0.132.0] — fiber-rounds reads the curated sort recorded in the lineage

### Added
- `fiber-rounds` (`--do assign` and `--do merge`) takes a stage left to choose (`--r1-stage auto`,
  `--in` empty) from the session's `<root>.lineage` first: neurosuite-3's `ndm_gate` records there,
  when a round's gate is released, which `.clu` of each group is the curated sort of its base
  (`kind: curated`; neurosuite-3 ns-0448).  Used when it is a `.clu` of the method and group beside
  the base that labels its `.res`; otherwise the log says why and the old rules hold (round 1: the
  newest stage that fits; round 2: the assign stage, else the newest).  A stage named wins.
- `fiber_rounds.lineage_file`, `lineage_curated`, `curated_stage`.
- `test_rounds.py`: 7 checks (negative controls: without a `.lineage` the newest stage is taken; a
  recorded `.clu` of another method or row count is not used).

## [0.131.2] — fiber-cluster's realign after an edit has no size limit

### Changed
- `FK_CLUSTER_REALIGN_MAX_N` defaults to 0, no limit (it was 64000): with `--realign postop` every
  cluster an operation made or changed is realigned, whatever its size.  Klusters' 64,000-spike limit
  on its automatic realign keeps the GUI responsive; a stage run has no reason for it.  A positive
  value still leaves larger clusters as they are.  Sorts with clusters above 64,000 spikes (0316 g7:
  cluster 2, about 113,000) change: those clusters are now realigned after each operation.

## [0.131.1] — the morpho realign: no size limit, 5 passes

### Changed
- The realign of the joined `.morpho` clusters makes 5 passes (`fiber-realign --iters 5`; it was 2):
  each pass re-forms the template from the aligned spikes, and a merged cluster whose parts start a
  sample or more apart settles over more passes.
- `FK_MORPHO_CLU_REALIGN` realigns every `.morpho` cluster that joined clusters of the sort, whatever
  its size.  Klusters' 64,000-spike limit on its automatic realign keeps the GUI responsive; a stage
  run has no reason for it.  `morpho_clu.merged_places` takes `max_n=None` (no limit) by default.

## [0.131.0] — the morpho step realigns the clusters of `.morpho` that joined clusters of the sort

### Added
- **`FK_MORPHO_CLU_REALIGN`** (1): after writing `.morpho`, `fiber-morpho-localize` realigns its
  clusters that joined two or more clusters of the sort -- their parts were aligned apart -- as
  Klusters does after a merge: the klusters algorithm with a hann window of +-12 samples and a largest
  shift of +-8, on the sort's waveform space (stderiv), only clusters of at most 64,000 spikes
  (Klusters' limit; larger ones are named and left).  `fiber-realign --shift-spk --out-tag morpho`
  writes `.res`, `.spk` and `.fet` under the tag beside the shared files, which are not touched;
  Klusters opens `.clu.<method>.<g>.morpho` on them.  The intersection `.morpho-<stage>` only
  splits clusters and is not realigned.  The labels, `.clc` and `.clp` are unchanged.
  - Cost: full tagged copies of the `.spk` per waveform space and the `.fet` (on 0316 group 7 about
    450 MB); `FK_MORPHO_CLU_REALIGN: 0` writes none.
  - On the reference sort of 0316 group 7 one place joined clusters 29 and 28: their means sat one
    sample apart (lag -1, cosine 0.952); after the realign lag 0, cosine 0.968.  4,169 of 289,991
    spikes moved.
- **`fiber-realign --only-clusters 2,5,9 | @file`**: realign only these clusters; every other spike
  keeps its time and window (offset 0).
- `morpho_clu.merged_places(res, max_n)`.

### Tests
- `test_realign_only_clusters.py`: only the named cluster moves, the other's windows are written
  unchanged, the shared files are untouched, `@file` lists; negative control: without the option
  both move.
- `test_morpho_clu`: merged_places (and its size limit); `test_morpho_stages`: the stage reports
  its realign; `--clu-realign 0` none.

## [0.130.0] — the `cluster` profile runs the morphology steps after the sort; `FK_MORPHO_MISSING`

### Changed
- **The `cluster` profile** (the one `ndm_fiber-kit` runs in the 0316 pipeline) now runs
  `fiber-morpho-localize` and `fiber-morpho-pack` on `.fc_cluster` right after `fiber-cluster`,
  before autoclean, sparse and lowmix (so a missing `.fil`, which stops lowmix, does not stop
  them).  Each round therefore leaves, beside the sort: the positions
  (`<base>.fk-cpos.<method>.<g>.fc_cluster`), the sort by place and its intersection
  (`.clu.<method>.<g>.morpho`, `.morpho-fc_cluster`, each with `.clc/.clp`, for the Klusters
  gate), and the census of missing cells (`.morpho-pack ... .tsv`).  The table and the simulated
  cells are cached per session (the root base), so only the first round simulates.
- An `ndm_fiber-kit` node with `profileUpdate: auto` rewrites its managed config from the new
  profile on its next run (an edited config is kept, and the step says so).

### Added
- **`FK_MORPHO_MISSING`** (`error` | `skip`, both morpho stages): with `skip` a morphology package
  that is not there (or, for pack, no positions from localize) makes the stage write nothing and
  succeed.  The `cluster` profile sets `skip`, so a session without `morph_pyr_est` sorts as
  before; the `morpho` profile keeps `error`.

### Tests
- `test_profiles`: the morphology steps sit right after the sort on `fc_cluster` and write no
  `.clu` stage; the sorting chain is unchanged; `skip` in cluster, `error` in morpho.
- `test_morpho_stages`: `skip` without a package or positions writes nothing and succeeds;
  with `error` the stage is not skipped.

## [0.129.0] — the sort by place: `<base>.clu.<method>.<g>.morpho` and its intersection `.morpho-<stage>`

### Added
- **`fiber_kit.morpho_clu`, `fiber-morpho clu`**: from a fiber-morpho localize sidecar, two
  Klusters triplets beside the sort.  `.morpho` has one cluster per PLACE: atoms fitted within
  `--tol` (15 um) and a factor `--place-amp-tol` (1.5) in size are one place, across the sort's
  clusters.  `.morpho-<stage>` is its intersection with the sort: one cluster per (place,
  cluster) pair, so it splits a cluster whose atoms sit apart and merges nothing.  Atoms whose
  fit is worse than `--place-max-rmse` (0.06), or that have no fit, stay together per cluster of
  the sort as clusters after the places; 0 and 1 stay 0 and 1.  The `.clc` is the sort's, the
  `.clp` maps it to the new clusters; `<base>.morpho-clu.<method>.<g>.<stage>.tsv` lists places,
  unplaced clusters and cells, and the run names the places several clusters share and the
  clusters that span several places.
- **The `fiber-morpho-localize` stage writes them** after the positions: `FK_MORPHO_CLU` (1),
  `FK_MORPHO_CLU_TOL`, `FK_MORPHO_CLU_AMP_TOL`, `FK_MORPHO_CLU_MAX_RMSE` (in the `morpho` profile).

### Tests
- `test/test_morpho_clu.py` (20 checks, negative controls: a tolerance of 1 um, a size factor of 5,
  no rmse limit; malformed sidecar, `.clc` length, an atom over two clusters).
- `test/test_morpho_stages.py`: the stage writes both sorts, and none with `--clu 0`.

## [0.128.0] — configs named for the recording and the profile: `<session>[-<lineage>].fk.<profile>.yaml`, `fk run <group> <profile>`

A config was `./fiber-kit.yaml`: one per folder, so one plan per session, and nothing in its name said
which recording (raw, or a cleaned `-e`, `-es1`, ...) it was written for.

### Added
- **The name.**  A config lives beside the session's parameter file as
  `<session>[-<lineage>].fk.<profile>.yaml` -- `rat01.fk.cluster.yaml`, `rat01-e.fk.morpho.yaml` -- so a
  session holds as many as it needs.  `fiber_kit.config_file.resolve` is the one rule, used by `fk`, by
  `fiber-pipeline` and by every stage (`config.load_global_config`): `$FK_CONFIG`; a named profile ->
  the signal base's file, else the session's, else the one cleaned recording that has it; no profile ->
  the recording's one config (several: an error that names them), else `./fiber-kit.yaml` as before.
- **`fk run <group> <profile> [steps]`** runs that config; the word is a profile only when the recording
  has a config of that name, otherwise it is a plan step as before.  A config named for a cleaned
  recording runs on that recording without `--lineage` (`fk run 7 morpho` with `rat01-e.fk.morpho.yaml`
  runs on `rat01-e`).  `fk run <group>` needs no name while there is one config.  `--profile NAME` takes
  the session's config of that name and, when there is none, the shipped profile as before.
  `fk list <profile>`, and `fiber-pipeline <group> --profile <name> [--lineage <codes>]`, follow the
  same rule; `fk run --lineage <codes>` names the cleaned recording.
- **`fk set config --profile P [--session S] [--lineage L] [--name N]`** writes
  `<session>[-<L>].fk.<N or P>.yaml` in a session folder (a folder holding `<dir>/<dir>.yaml`, or
  `--session`); elsewhere `./fiber-kit.yaml`, as before.  `fk list profiles` names the session's configs.

### Unchanged
- A folder with `./fiber-kit.yaml` alone runs exactly as before, and `$FK_CONFIG` still wins.
- `ndm_fiber-kit` (neurosuite-3) still installs and reads `fiber-kit.yaml` through its `profileFile`
  parameter and `$FK_CONFIG`; changing its default name is a neurosuite-3 change.

### Tests
- `test/test_config_file.py` (46 checks): the rule with its negative controls (a named profile never
  falls back to `./fiber-kit.yaml`; no lineage is implied for a stage called by hand; ambiguity is an
  error), `fk set config` / `fk run` / `fk list` / `fiber-pipeline` end to end on dry runs, stage knob
  loading per recording, and the legacy folder.

## [0.127.0] — the morpho stages on a cleaned recording: `--lineage`, and one table per session

- **`--lineage CODES`** / **`FK_MORPHO_LINEAGE`** on `fiber-morpho-localize`, `fiber-morpho-pack` and on `fiber-morpho localize|pack`: the cleaning codes of the recording the sort was made on, as the ndm pipeline writes them (`e`, `es1`, `es1s2`; neurosuite-3's lineage). The stage then runs on the signal base `<session>-<codes>`. A session that already is that signal base is taken as it is; another lineage on it, or codes that are none, are refused (`neuro_io.with_lineage`).
- **What takes which base.** The fits take the signal base, like every product of it (`<session>-e.fk-cpos.<method>.<g>.<tag>`, `…morpho-audit…`, `…morpho-pack…`, `…morpho-cells…`). The position table and the simulated cells do not come from the signal and are now the **root session's** (`<session>.morpho-table.<g>.npz`, `<session>.morpho-src.<g>.*.npz`): one table for the raw session and every cleaned version. (0.126.0 wrote them under the base given; such a file of a signal base is no longer read and can be deleted.)
- The `morpho` profile lists the knob and says both ways of running on a cleaned recording (the knob, or `--session <session>-e`).
- Test: `test_morpho_stages.py` (32 checks; negative controls: another lineage on a signal base, a code that is none, a lineage without a sort); `test_morpho_session_args.py` (21)

## [0.126.0] — `fiber-morpho-localize` and `fiber-morpho-pack` as pipeline stages; the `morpho` profile

- **Two stages** (group `post`; `fiber-pipeline`, the plan editor, `fk`): `fiber-morpho-localize <session> <group> --in <tag>` and `fiber-morpho-pack <session> <group> --in <tag>`, with `--in` / `--out` / `--method` as on every stage. They run `fiber-morpho localize` / `pack` (which stay as the explicit tools) and write nothing but files named by the session convention: `<base>.fk-cpos.<method>.<g>.<tag>`, `<base>.morpho-audit.<method>.<g>.<tag>.tsv`, `<base>.morpho-pack.<method>.<g>.<tag>.tsv` / `.npz`, `<base>.morpho-cells.<method>.<g>.<tag>.tsv`, and — without method or tag, since they do not depend on the sort — `<base>.morpho-table.<g>.npz` and `<base>.morpho-src.<g>.pyr.npz` / `.inter.npz`. No `.clu`; the runner records no PCA tree for them and they are not the run's final clu.
- **The table is kept and rebuilt by itself**: when the grid, the sites or the package changed (or the table has no amplitudes for an amplitude fit) it is built again and the run says why.
- **31 knobs `FK_MORPHO_*`** (`fiber-kit-exp.yaml` section L; `docs/config.md`): the packages and their contracts (`FK_MORPHO_PYR`, `FK_MORPHO_INTER`, `…_CONTRACT`, `FK_MORPHO_CONTRACT_MODE: strict`), `FK_MORPHO_APICAL: tip`, the grid, the amplitude fit, the packing. The stages hold the packages to their contracts by default.
- **Profile `morpho`** (`fiber-kit-morpho.yaml`): `fiber-morpho-localize` then `fiber-morpho-pack` on one `in:` tag, every knob listed. `fk run <group> --profile morpho`.
- `fiber-morpho pack`: `--out-table`, `--out-cells`, `--out-npz` (explicit paths, what the stage uses).
- Not run here: the two stages under `fiber-pipeline` on a real session (run directly on group 7's reference sort: same positions as the explicit command; a dry run of the profile).
- Test: `test_morpho_stages.py` (20 checks; negative controls: an unchanged grid does not rebuild the table, the wrong package runs only with the contract off); `test_profiles.py` lists the profile

## [0.125.1] — the pipeline's parameters override the session file's plugin parameters

- `fiber-morpho pack` read the recording's filter from the `ndm_hipass` entry of the session file's `programs:` list. That entry is the plugin's parameter set, not what the step ran with: a pipeline node with its own `highPassHz` was not seen (a session filtered at 1200 Hz by its pipeline was modelled at the entry's 800 Hz).
- New in `session_yaml`: `effective_parameters(session, program)` — the session file's entry, then the pipeline file's enabled nodes of that type (`pipeline_parameters`; a value counts when all nodes that set it agree, an empty one does not), then `$NDM_UPSTREAM_PARAMS` (`upstream_parameters`: the step before, under `ndm_start`), then the step's own node; with the source of each value. `find_pipeline_file` follows `ndm_start`'s order and takes the root session's file for a derived base.
- The `session:` line names the source of the filter; nodes that disagree are said and the session file's value is used. The command line still wins.
- Other readers of `programs:` (`program_parameters`) are unchanged: they read their OWN step's parameters, where the node already wins.
- Test: `test_morpho_session_args.py` (20 checks; new negative control: a disabled node does not count)

## [0.125.0] — morphology packages are held to a contract

- New module `morpho_package`: a package is a directory of reconstructions with its `morphologies.tsv`; a contract (`ca1-pyramidal`, `ca1-interneurons`) says which cell class it holds, which diameters are accepted (traced or estimated) and how many usable cells it needs. `check()` reports, `require()` refuses, warns or stays silent.
- `fiber-morpho localize` and `pack`: **`--contract NAME`** (`--contract-mode strict|warn|off`, `--min-cells`), and for `pack` **`--inter-contract`** (`--inter-min-cells`). The run then uses the manifest's cells with the manifest's presets. Refused: no manifest, cells of another class among the listed ones (a mixed package), a listed file missing, too few usable cells. Left out and counted: placeholder diameters, no dendrite, a type without a preset, files the manifest does not list.
- Default unchanged: without `--contract`, any files on `--kind`.
- **Found with it:** the reference interneuron set has 41 usable cells of 84 listed (40 placeholder diameters, 3 without a dendrite); `pack --inter` before this simulated all 84. The interneuron directory given as the pyramidal package is refused.
- Test: `test_morpho_package.py` (19 checks; negative controls: the same wrong directory runs without `--contract`, a package that holds with 5 cells is broken at 6)

## [0.124.0] — `--apical tip|surface`: the orientation of the cells, said anatomically

- `fiber-morpho localize` and `pack`: **`--apical tip`** (apical dendrites towards the probe tip: dorsal CA1 entered from above) or **`--apical surface`** (towards the top site: neocortex), for probe files with y as the height above the tip. It does what `--flip-y 0` did by naming a mirrored probe; the two together are refused; `FIBER_PROBE_FLIP_Y` applies when neither is given and `--apical` overrides it.
- Every run prints an **`orientation:`** line read from the geometry as it stands — which end the apical dendrites point to, by channel, and from where the soma depth is counted. It replaces "site y … rising with the channel order", in which y was the distance along the apical axis and not a height, and which read as the opposite orientation. The audit header records `apical=`.
- No fit changes: `--apical tip` gives the sidecar of `--flip-y 0` byte for byte.
- Test: `test_morpho_apical.py` (12 checks; negative controls: the two orientations give different fits, cells made towards the tip are fitted worse the other way round); two checks of `test_morpho_audit.py` follow the new line

## [0.123.0] — `fiber-morpho localize` / `pack` read the session's parameter file

- With `--base` and `--group`, what the command line leaves out comes from `<base>.yaml`: the group's channels (`--channels`, `--nchan`), `--nsamp`, `--sr`, the probe file(s) (`--probe`) and, for `pack`, the recording's filter (`--lo`, `--hi` from `programs: ndm_hipass` `highPassHz` / `lowPassHz`). A derived session without a file of its own (`<root>-e`) uses the root's. `--probe` and `--channels` are no longer required flags.
- A flag on the command line always wins; one line says which file was read and what was taken. Without a file the flags and the old fallbacks apply, and a run with neither is refused with what to give.
- Not in the file, still to give: `--flip-y` (which way the apical dendrites point), the clu (`--variant`, `--tag`), the morphologies, the grid.
- Test: `test_morpho_session_args.py` (13 checks: the sidecar from the file is the one of the explicit flags; negative controls: no file and no flags, a group the file does not have, a wrong flag wins and shows)

## [0.122.0] — `fiber-morpho localize --amp-fit`: the size of a unit, not only its shape

- **Why.** The fit used the normalised profile only, which constrains the distance from the probe weakly. On group 7 of sirotaA-jg-000005-20120316 (40 units) real / model amplitude at the fitted places varied by a factor 1.7 between units and followed the fitted distance (r = 0.59): units placed beside the probe too small for it, units placed 40–55 µm away two to four times too large.
- **`--amp-fit`** (`--amp-tol` 1.5, `--amp-rmse-tol` 0.03, `--amp-min-cluster` 2): the clusters are fitted together with one scale between the model's microvolts and the file's units, found by iteration from the shape-only fits; cost = (RMSE / tol)² + (log ratio / log tol)². Atoms and split halves use the same scale. Sidecar: `amp_ratio` as the last column and the scale in the header; the audit has the column and describes the chosen entry. **Default off**, the sidecar is then unchanged.
- The position table records an amplitude per entry (`PositionTable.amp`, saved and loaded); **a table from before has none and `--amp-fit` refuses it**. New: `amplitude()`, `PositionTable.fit_amp_many`, `fit_with_amplitude`, `split_half_floor(amp_fit=)`, `fit_detail(index=)`.
- **Measured** on those 40 units: ratio between units 1.72 → 1.33 (1.17 at `--amp-tol 1.25`), its correlation with the fitted distance 0.59 → 0.43 (0.20), median profile RMSE 0.044 → 0.046 (0.051), 8 units moved by more than 10 µm, fits on a grid edge 18 → 14.
- **Limits.** Real amplitudes are filtered, the table's are not; cells differ in size by themselves; a non-pyramidal unit is still fitted as pyramidal.
- Test: `test_morpho_amp_fit.py` (21 checks; negative controls: sizes shuffled between units leave the spread, a unit five times too large keeps its place and reports its ratio, an old table is refused)

## [0.121.1] — reading an SWC file is linear in its points

- `morpho_geom.load_swc` searched all points for the next one at every step along a section, so reading was quadratic: interneurons with their axons (10,000–30,000 points) took longer to read than to simulate, and that was most of `fiber-morpho pack --inter` and of a `localize` table over interneurons. The first child of every point is now found once. The sections are the same: 33 real reconstructions compared entry for entry (75 s → 0.8 s for reading them).
- Test: `test_morpho_swc_load.py` (4 checks against the old search kept as reference, records out of order included; negative control: a tree with one branch moved does not compare equal)

## [0.121.0] — the `cluster` profile runs `fiber-sparse` and `fiber-lowmix` after the clean-up

- `fiber-kit-cluster.yaml`: the pipeline is now `fiber-cluster` → `fiber-autoclean` → **`fiber-sparse`** (`fc_cluster_autoclean` → `fc_cluster_sparse`) → **`fiber-lowmix`** (`fc_cluster_sparse` → `fc_cluster_lowmix`). Each stage reads the one before and carries the `.clc/.clp` children, so the result opens in Klusters with its hierarchy. **The profile's output tag changes from `fc_cluster_autoclean` to `fc_cluster_lowmix`**; the Klusters plugin and `ndm_fiber-kit` read the last `out:` of the profile and follow.
- Order: the sparse high-amplitude units are taken out first, so that the low-amplitude mixtures are examined without them.
- **`fiber-lowmix` needs the continuous `.fil`** (`FK_LOWMIX_SIGNAL`, default `<session>.fil`). Without it the run stops at that stage with the three before it done; `fc_cluster_sparse` is then the last sort.
- No stage code is changed. Checked: the plan (`fk run --profile cluster --dry-run`) and the chaining of the tags. **Not run end to end here**: the two stages were each run on group 7 of sirotaA-jg-000005-20120316 before (0.114.0 and earlier), not one after the other on this profile's output.
- Test: `test_profiles.py` (two checks added: the order and the tags, with no other post stage; every stage's `in:` is the `out:` before it)

## [0.120.0] — `fiber-morpho pack --seed-from`: the volume, given what is already sorted

- **`--seed-from SIDECAR`** (with `--base`, `--group`, `--variant`, `--tag`): the sorted units are placed where `localize` fitted them, with their real waveforms, and the rest of the volume is packed around them. The scale between model and recording comes from the placed units (median of real / model amplitude; its unit-to-unit factor is printed, a warning above 2), the noise is measured (`--cov` or a robust sd of the spike windows' first sample), and `--match` is not needed.
- **What is missing.** With every cell at or above `--k-ref` (10) sds taken as sorted, the share of cells that fire is sorted / (sorted + packed) at that level; below it, expected = share × (sorted + packed) and missing = expected − sorted. `--seed-max-rmse`, `--seed-min-spikes`. Output `.seeded.tsv`, `.cells.tsv`, `.npz` (packed waveforms in recording units).
- `place(..., avoid=, n=)`: room already taken, and a count instead of the density's.
- **Measured** on sirotaA-jg-000005-20120316 group 7 (800 Hz, 39-unit reference): scale 80 units per model µV (factor 1.9 between units); missing 18 ± 5 cells at 6–10 sds, 26 ± 6 at 4–6, 32 ± 6 at 3–4, 65 ± 6 at 2–3; with interneurons 16, 23, 29, 59. Firing share 83 % (64 %).
- **Limits.** The counts rest on the fitted places, on the assumption at `--k-ref` and on the density; the ± are the spread over packings only.
- Test: `test_morpho_pack.py` (70 checks; new negative controls: wrong fitted places show as a spread of the scale, no cell at the reference level gives no share, a unit of another morphology set is left out)

## [0.119.0] — `fiber-morpho pack`: interneurons, cells on and off, cells that never fire

- **`--inter DIR`** (`--inter-manifest`, `--inter-kind`, `--inter-density`, `--inter-thickness`, `--inter-rate-median`, `--inter-rate-sigma`): a second population, layer `ca1-interneurons` (10,000 somata/mm³ over 150 µm, median 8 Hz — assumed). Summary: `inter_ge_K`, `bg_inter_share`.
- **`--active`** (layer default 0.15): share of the cells firing at any moment, at rate / active. For independent cells the average background and the counts do not change; the summary's new `bg_swing_cv` is the background's swing from moment to moment. **`--ever-active`**: share of the cells that fire at all; this moves the counts.
- **`--cache PREFIX`** keeps the simulated cells. The background of any set of cells is now a weighted sum of per-cell covariances computed once (`cell_cov`), which makes the matching of the noise several times faster.
- **Measured** on sirotaA-jg-000005-20120316 group 7, matched at 14 cells ≥ 10 sds: with interneurons 112 cells ≥ 4 sds (23 interneurons), 2 ≥ 20 sds (both interneurons; reference 4), largest trough 40 sds; interneurons are 61 % of the cells' background and the cells 42 % of the whole. With 40 % of the pyramidal cells ever firing: 67 ≥ 4 sds (26 interneurons); reference 33. `bg_swing_cv` 0.03 against 0.18 measured.
- **Not modelled, and looked at:** adaptation. Under a current step the `pyramidal` preset fires one full spike, then abortive ones (extracellular 20 µV → 1 µV), so a burst with a graded decrement cannot come from it as it is.
- Test: `test_morpho_pack.py` (56 checks; new negative controls: cells always on do not swing, a cache of another set or preset is not used)

## [0.118.0] — `fiber-morpho pack`: the whole layer around the shank

- New module `morpho_pack` and sub-command `fiber-morpho pack`: cells placed at the anatomical density in a band around the shank (random sequential placement, a minimum distance, none inside the shank), each a morphology of the set at a random angle, simulated as `localize` does and filtered like the recording.
- **Background** by Campbell's theorem (independent Poisson trains), solved together with which cells are detectable (trough ≥ `--k-detect` background sds). Independent cells alone leave almost no background, so the remaining noise comes from the recording: `--match N@K` sets it so that N cells reach K sds; `--extra-sd` gives it directly.
- **Census**: cells per level of sds, look-alikes (d′ < `--d-min` in white noise), distances. **`--cov`**: a measured background covariance against the model's (pattern correlation; share of the variance with the cells' pattern).
- Layer preset `ca1-pyramidale` (272,400 somata/mm³, 60 µm band, median 0.5 Hz); `--layer-from` takes the layer's centre from a `localize` sidecar.
- **Measured** on sirotaA-jg-000005-20120316 group 7, matched at 14 units ≥ 10 sds: the model has 53 cells ≥ 6 sds and 108 ≥ 4 sds where the 39-unit reference has 25 and 33; none ≥ 20 sds where the reference has 4; no look-alikes; independent pyramidal spikes are about a fifth of the background variance; covariance pattern correlation 0.85, cell share 38 %.
- **Limits.** The shank is not a body, no interneurons, no synchrony, no silent cells, white noise in the census; amplitudes are the model's and only ratios are to be read.
- Test: `test_morpho_pack.py` (41 checks; Campbell's formula against simulated Poisson trains; negative controls: placement without a minimum distance, an unpackable density, an unrelated covariance, uniform noise alone, large noise in the census, a high floor)

## [0.117.0] — `fiber-morpho localize`: the cell can sit anywhere across the shank

- **What was missing.** The position table moved a cell along the shank (`depth`) and away from the probe face (`lateral`), never across the shank within the probe plane: every cell sat in the column of the group's first site. On staggered sites (Buzsaki64L, ±8.6 … ±20.7 µm) a cell elsewhere across the shank gives a profile that alternates between neighbouring sites; recorded profiles do, and no entry could.
- New options `--x-min`, `--x-max`, `--x-step` (µm, measured from the first site like `depth`); `build_table(..., xs=)`; the grid gets a fourth column `x`. **Default unchanged** (`x = 0` only): the same entries in the same order as before, and cached three-column tables load as `x = 0`. With staggered sites and the default the run warns and names the shank's centre.
- The sidecar gets a column `x`, **last**. `separation()`, the split-half floor and the split scan count the offset. Audit: `x_edge`, the x range in the table's record, and a message when a cached table's grid is not the one asked for.
- The entries of one depth are computed in one transfer matrix (same arithmetic; 9 offsets cost about 6× one).
- **Measured** on sirotaA-jg-000005-20120316 group 7 (800 Hz, 32 units, x = −20 … 60 µm): median RMSE 0.121 → 0.047 (8 traced cells), 0.104 → 0.040 (71 estimated-diameter cells), 0.056 → 0.029 (71 placeholder cells). Control with the channels of each profile permuted: 0.159 → 0.106, 0.148 → 0.099, 0.107 → 0.067 — a larger table also fits nonsense better by 0.04–0.05, so for the placeholder cells the gain is not above the control.
- **Limits.** 6–9 of 32 fits on the x edge of that range; offset and rotation are partly exchangeable on eight sites; no unit of known position to check against.
- Test: `test_morpho_xoffset.py` (30 checks; negative controls: a profile from x = 0 stays at x = 0, an interior offset is not an edge, sites in a line and a grid with offsets are not warned, a table without a record says nothing)

## [0.116.0] — reconstructions without diameters: a gate in `fiber-morpho-fetch`, and an estimate

- New module `morpho_diam`. `status()` reads the diameters as stored: `placeholder` (at most two distinct dendrite diameters, or a median ≤ 0.3 µm), `traced`, `estimated`
- **Gate.** `fiber-morpho-fetch fetch|adopt --diam gate|estimate|off`, **default `gate`: a placeholder file is now refused** (it was adopted before). `off` adopts it and records `placeholder` in the manifest's new `diam` column; `verify` fails a placeholder the manifest does not own up to. `adopt()` and `validate()` called from code keep their old behaviour unless given `diam=`. A manifest without the column still reads
- **Estimate.** `log d = a + b·log(tips below) + c·(path distance / 100 µm)` per neurite type, soma at the calibration's median, fitted on reconstructions of the same class whose diameters were traced and follow the branching. `fiber-morpho-fetch diameters status|fit|estimate`; `--diam estimate --diam-cal C` adopts a copy `<name>.diam-est.CNG.swc` with the source's metadata. The copy says in its header that its diameters are not measurements; a source is never overwritten
- Shipped calibration `ca1-pyramidal`: 82 rat CA1 pyramidal cells from NeuroMorpho.Org (4 archives); apical b = 0.36, basal 0.25 (Rall's law would be 0.67), tip 0.59 µm, soma 13.7 µm. No interneuron calibration
- **Measured.** Leave-one-cell-out: diameters within a factor 1.43 (the placeholder: 2.7), membrane area 0.98 of the truth (10–90 %: 0.64–1.22); a whole archive held out: factor 1.28–1.54. On 12 held-out cells, starting from a 0.25 µm copy: somatic peak +53 mV (true +55, placeholder +76), field at 30 µm 46 µV (true 50, placeholder 11), 8-site profile RMSE against the true cell 0.070 (placeholder 0.212), better in 12 of 12
- The reference pyramidal set (71 files): membrane 3,904 → 12,739 µm², somatic peak +213 → +58 mV
- **Limits.** One rule per class: the cell-to-cell spread of calibre is gone, and 0.070 is the size of a localisation's fit error. And on sirotaA-jg-000005-20120316 group 7 (800 Hz, 30 units, shank mirrored) the estimated cells fit *worse* than the placeholder ones: median RMSE 0.112 against 0.048, level with 8 traced cells (0.117). The placeholder cells fit because a tiny cell is nearly a point source; the pyramidal forward model with a realistic calibre does not reproduce these footprints. Not resolved here
- Test: `test_morpho_diam.py` (43 checks; negative controls: diameters unrelated to the branching, another class's rule, a traced file under the gate, `status` without a placeholder)

## [0.115.0] — `fiber-morpho localize`: an audit of the run (geometry, cells, table, fit)

- New module `morpho_audit` and four options of `fiber-morpho localize`: `--audit FILE`, `--audit-cells FILE`, `--flip-y`, `--force-table`. The sidecar is unchanged, and the same file with and without an audit
- **Geometry, printed on every run.** The model's apical axis is +y and the soma lies `depth` beyond the group's first site. A `.probe` whose y is the height above the tip, top site first (the neurosuite-3 NeuroNexus files), runs to −y, so no depth ≥ 0 puts the soma between two sites and the fits pile up at depth 0. The run now says so; `--flip-y` passes the mirror that `FIBER_PROBE_FLIP_Y` gives. Measured on sirotaA-jg-000005-20120316 group 7 (800 Hz, 30 curated units, 71 pyramidal reconstructions): median RMSE 0.070 with 11 fits on the depth edge as the file stands, 0.048 with 1 after `--flip-y 0`. Every run also counts the fits on the edges of the grid
- **The cells, `--audit-cells`.** One simulation per morphology with the voltage recorded: sizes as stored in the SWC, somatic spike, the extracellular peak-to-peak beside the soma and the share of it that outlives the trigger pulse; flags `diam-placeholder`, `soma-small`, `area-small`, `no-axon`, `above-ENa`, `amplitude`, `width`, `no-spike`, `pulse-dominated`. **Found:** all 71 pyramidal reconstructions of the reference set (Mellor archive) carry a placeholder dendrite diameter (0.25 µm; somata 3.5 µm in the median). The model cell has 3,150–3,937 µm² of membrane and 1.6–2.3 GΩ, the 8 nA trigger drives it to +109…+213 mV (E_Na is +55 mV), and 99 % of its extracellular signal ends with the pulse: the table rows of these cells are the footprint of the pulse, not of a spike. Traced cells (n420, n422): 119–125 mV, 1.0 ms, 47–74 MΩ
- **The stimulus, measured and left as it is.** The 1 ms, 8 nA somatic trigger is booked as a membrane sink at the soma. On a traced pyramidal cell the normalised 8-site profile differs by RMSE 0.080 (up to 0.126) between that protocol and the spike alone
- **The table's record.** A cached table records the site geometry (hash), the grid, the presets and the version; a table built on another geometry is refused unless `--force-table`, one from before the record is used with a warning. `build_table(meta=...)`
- **The fit, `--audit`.** Per row of the sidecar: grid-edge flags, the best other morphology and the margin to it, the RMSE of `fiber_localize`'s point source on the same profile, both profiles
- `docs/morphology.md`: section "Auditing a localisation", with a table of the `pyramidal` preset against the published operating point
- Not changed: the trigger protocol, the fetch gate (axon length only), any fit
- Test: `test_morpho_audit.py` (41 checks; negative controls: the mirrored shank, an interior fit, a traced reconstruction, a spike after the pulse, a one-morphology table)

## [0.114.0] — `fiber-sparse`: sparse high-amplitude units a sort swallowed

- New stage `fiber-sparse` (`fiber_sparse.py`). A cell that fires rarely and large ends as the outliers of a large cluster, about 1 % of it. The stage takes the spikes of amplitude ≥ `--amp-min` (18 × noise) that are unlike their cluster (≥ 1.5 × its median amplitude, or cosine < 0.8 to its template) and those in the noise, groups them by shape alone (`--seed-dist` 0.2), gives each group a line in amplitude on its 3 strongest channels (`--order` 1), and lets the spikes join that fit the line within the seeds' own spread and better than their present cluster
- Gates, each leaving the spikes where they were: `--host-fit` 1.6 (the host at another amplitude), `--host-share` 0.05 (a part of a cluster, not swallowed by it), `--max-rate` 0.2 Hz (not sparse), `--isi-max`, `--min-n`; a seed that grows beyond `--grow-max` × its seeds keeps its seeds only
- Each unit kept is a new cluster with one new child; report `<base>.sparse.<method>.<g>.<out>.tsv`
- Why a line and not a template: on the one unit with many spikes and a variable amplitude (153 spikes, cv 0.17) growth along the line reached recall 0.85 at purity 0.88; a fixed template 0.86 at 0.68; a template with a free amplitude 0.86 at 0.58. For tight units of few spikes the fixed template was purer (`--order 0`). Extending the HOST's template or amplitude curve to the outliers does not work: residual 2.3–4.3 noise sd against 1.25–1.5 on their own line
- **Measured, and limited**: sirotaA-jg-000005-20120316-e group 7 at 1200 Hz. The old curated file has six sparse units (15–73 spikes, 20–30 × noise), each almost whole inside one large cluster. On a 0.109 `fc_cluster` the stage makes 12 new clusters: two are such units (44 of 47 spikes at 67 %; 33 of 65 at 94 %), ten are groups of 18–108 odd spikes, mostly from the 24.7 Hz unit's cluster or absent from the reference. Four of the six are not found. On the 0.113.0 sort: 10 new clusters, one a sparse unit. One group; the reference was curated on 800 Hz data
- Not in any profile. Runner, plan editor, stage registry and console script know the stage
- Test: `test_sparse.py` (19 checks; negative controls: a cluster's own large end, a cluster that would be split, cluster 0 and the reserved cluster, `--amp-min` above every amplitude)

## [0.113.0] — `fiber-cluster`: Klusters' post-operation realign, inside the sort

- **`--realign postop`** (`FK_CLUSTER_REALIGN`, now the default): Klusters realigns the clusters an edit made or changed; `fiber-cluster` now does the same after each of its operations. The components after the over-split and the clean's cuts, the joined clusters after the joins, and the units that changed after the attach (in the last band, after the assignment) are realigned whole on their `--realign-topch` largest channels, in the stderiv windows. Raw and stderiv window get the shift and the features are projected again; the isolation gate of the lock sees the new features
- `--realign-max-n` (`FK_CLUSTER_REALIGN_MAX_N`, 64000): a cluster above it is left as it is, as Klusters' auto-realign size limit does
- **Defaults changed**: `--realign postop` (was `low`) and `--hybrid-space standard` (was `both`): align in stderiv, sort in standard. `low` and `all` remain: they realign the components of a provisional over-split before a band is sorted
- Measured on sirotaA-jg-000005-20120316-e group 7, seed 0, artifacts + clean + CNN, scored WITHOUT the 24.7 Hz unit that holds 60 % of the reference's unit spikes. 800 Hz: standard features without realign ARI 0.926, completeness 0.651; the new default 0.930, 0.617. 1200 Hz: 0.864, 0.599 → 0.903, 0.539. The fast unit stays whole (0.975, 0.972). So: the same or a higher ARI, fewer or as many clusters, and **less complete units** (3 to 6 points). One group, one seed; the reference was curated on 800 Hz data. The table is in `docs/stages.md`
- 526 knobs
- Test: `test_cluster_hybrid.py` (29 checks; negative controls: a cluster above `--realign-max-n`, the other realign modes); `test_profiles.py` checks the profile's knobs

## [0.112.1] — `fiber-cluster --hybrid-space standard`: align in stderiv, sort in standard

- `--hybrid-space both | standard` (`FK_CLUSTER_HYBRID_SPACE`, default `both`): with `standard` the mixture runs on the 24 standard features alone. They are still projected from the windows, so a realign changes them; before, the realign was only available together with the stderivex features
- Why: on sirotaA-jg-000005-20120316-e group 7 the stderiv realign lowered the scores only when stderivex features were in the mixture
- **The ARI of 0.112.0's table is dominated by one unit.** The reference has one unit at 24.7 Hz with 60 % of its unit spikes, and the spike-weighted ARI mostly follows whether that unit stays whole. Without it, at 800 Hz: standard features 0.926, hybrid 0.910 (0.924 and 0.975 with it). The hybrid's gain reported in 0.112.0 was that unit. At 1200 Hz without it: standard 0.864, hybrid 0.902. The default stays `both`; one group and one seed do not decide it
- Test: `test_cluster_hybrid.py` (23 checks; NEGATIVE CONTROL: the default space has features of both)

## [0.112.0] — `fiber-cluster`: hybrid features (standard + stderivex) and a per-band realign

- **Hybrid features** (`--hybrid 1`, default): the mixture runs on the standard features of the raw windows and the stderivex features of the stderiv windows, projected on the session's two `.pca` (they reproduce the `.fet` exactly), cut to the `--hybrid-n` (24) with the highest median residual variance over a provisional over-split of the group, each in units of its own floor. Needs the method (stderiv) `.spk` and the `.pca` of the standard and the stderivex space; without them the stage logs `hybrid OFF` and sorts on `--fet` as before
- **Realign per band** (`--realign low | all | off`): the components of a provisional over-split of a band are realigned on their `--realign-topch` (2) largest channels within ± `--realign-maxlag` (3) samples; the shift is applied to the raw and the stderiv window, the features are projected again and the band is over-split anew. `low` (default): the last, lowest band, in the raw windows. `all`: the bands above it too, in the stderiv windows. Spikes labelled in a higher band keep its alignment. The shifts stay in memory; the dump, the CNN and the templates see the realigned windows; no `.res` or `.spk` is rewritten
- **`low` is the default because `all` scored lower.** On sirotaA-jg-000005-20120316-e group 7 (seed 0, artifacts + clean + CNN, against the old curated file, a reference and not the truth): standard features ARI 0.924, purity 0.934; hybrid 0.975, 0.939; hybrid + raw realign of the lowest band 0.975, 0.940 (completeness 0.638 → 0.646, noise spikes 34,571 → 32,315); hybrid + `all` 0.957, 0.926 (completeness 0.580). The stderiv realign alone gives the same loss, and so does ± 1 sample. The cause is not established. One group, one seed; the table is in `docs/stages.md`
- Purity inside round 1's 23 mixed clusters does not gain from the hybrid (0.563 → 0.560)
- Knobs `FK_CLUSTER_HYBRID`, `FK_CLUSTER_HYBRID_N`, `FK_CLUSTER_REALIGN`, `FK_CLUSTER_REALIGN_TOPCH`, `FK_CLUSTER_REALIGN_MAXLAG` (524 knobs)
- Test: `test_cluster_hybrid.py` (21 checks: the projections, the selection, a known jitter recovered in each space, the stage's log per band; negative controls: no `.pca`, `--hybrid 0`, `--realign off`, spikes already labelled, no jitter)

## [0.111.0] — `fiber-cluster`: artifacts out before the sort, messy components cleaned before the joins, CNN on in the profile

- **Artifacts before the sort**: a spike with a channel at or near zero for `--zero-run` (8) samples in a row (`--zero-eps` 0.05 × the channel noise; `fiber_autoclean.artifact_rows`) is in no band, no template and no CNN training set, and ends in cluster 0 as one child of cluster 0. The band edges and the lock's energy quantile are taken on the spikes that remain. `--zero-run 0` = off
- **Clean before the joins** (`--clean 1`, default): in each band, a mixture component of at least `--clean-min-n` (100) spikes whose quality value on the method `.spk` is at or above `--clean-q` (0.52) gets one core cut and one residual-outlier strip on the raw windows (`fiber_autoclean.clean_unit`). The spikes taken out are components of their own, leaves `clean-spurious` / `clean-outlier` in the tree, joined and attached like the others. Without a method `.spk` the value is taken on the raw windows, where it reads lower (on the test group it found 10 of 46 messy children at 0.2); the log says so
- **The cluster profile turns the CNN reassignment on** (`FK_CLUSTER_REASSIGN: cnn`); it needs `fiber-kit[cnn]`. The stage's own default stays `none`
- Knobs `FK_CLUSTER_ZERO_RUN`, `FK_CLUSTER_ZERO_EPS`, `FK_CLUSTER_CLEAN`, `FK_CLUSTER_CLEAN_Q`, `FK_CLUSTER_CLEAN_MIN_N` (519 knobs)
- Measured on sirotaA-jg-000005-20120316-e group 7, seed 0, against the old curated file (a reference, not the truth), before → after with the CNN on in both: purity 0.936 → 0.934, completeness 0.626 → 0.658, purity inside round 1's 23 mixed clusters 0.518 → 0.563, clusters 47 → 65, ARI 0.947 → 0.924. The 18 added clusters are taken-out spikes that joined nothing. 3,652 artifacts; 37 components cleaned, 13,155 spikes taken out. One session, one group, one seed. The table is in `docs/stages.md`
- Test: `test_cluster_clean.py` (16 checks; negative controls: `--zero-eps 0`, a 6-sample run, a quiet channel, a clean component, a component under `--clean-min-n`, the cut above the quality value, `--zero-run 0`, `--clean 0`); `test_profiles.py` checks the profile's two knobs; `test_cluster.py` passes unchanged

## [0.110.2] — `fiber-autoclean`: a channel near zero is an artifact too

- The artifact rule was a channel at exactly zero for `--zero-run` samples in a row. It now counts a sample as zero when its magnitude is at most `--zero-eps` (0.05) times the channel's noise; `--zero-eps 0` is the old rule. On sirotaA-jg-000005-20120316-e group 7 (noise 185–280 ADC units, so within 9–14 units): 3,652 spikes instead of 3,125; three quarters of the added ones lie in the same 90 seconds as the exact zeros (390 of 520, counted at a fixed 12 units)
- The channel noise of this rule and of `--flat-k` is 1.4826 × the MAD of the windows' first four samples (it was their standard deviation, which spikes at the window edge inflate)
- The Klusters descriptor has the `zero-eps` parameter
- Test: `test_autoclean.py` (a near-zero channel is found; NEGATIVE CONTROL `--zero-eps 0`)

## [0.110.1] — `fiber-autoclean` as a Klusters plugin

- New descriptor `klusters/fiber-autoclean.yaml`, installed by `fk install klusters-plugin`: *Plugins > fiber-autoclean* on the selected clusters or children runs the stage on the selection and replaces each selected unit with its kept part and its pieces (one undo step, in the layer the selection came from). Parameters in the run dialog and in Preferences > Plugins: `q-dirty` (0 = every selected unit), `min-n`, `core-cuts`, `strips`, `strip-k`, `kk-out`, `kk-features`, `zero-run`, `flat-k`. It needs no config file
- `fiber-autoclean --final-clu PATH`: the plugin mode. The input is the sub-session's seed `.clu`, the pieces are clusters, and the result is also written to PATH with the spikes with a zero channel as one cluster of their own instead of cluster 0, as Klusters gives every id it reads back a new cluster
- Not run in Klusters itself: the descriptor is checked against Klusters' argv rules and the stage is run on a synthetic sub-session (`test_klusters_contract.py`)
- Test: `test_klusters_contract.py` (parameters are flags of the stage; the argv runs and delivers `%final`; no id 0 or 1; NEGATIVE CONTROL: a clean selected cluster comes back whole)

## [0.110.0] — `fiber-autoclean`: the curator's clean-up of messy children, as a stage

- New stage `fiber-autoclean` (`fiber_autoclean.py`). A child of a sorted cluster that is one unit with other spikes mixed in is cleaned in Klusters with "Split Off Spurious Spikes" and "Strip Residual Outliers"; the stage does that to every unit whose quality value is red (`--q-dirty` 0.52, at least `--min-n` 100 spikes): `--core-cuts` (1) core cuts on the raw `.spk.standard`, then `--strips` (1) residual-outlier strips (`--strip-k` 3 MAD, `--strip-chunk-min` 12). Units are the stage's children when it has a `.clc/.clp` hierarchy, else its clusters
- **Artifacts first**: a spike with a channel at exactly zero for `--zero-run` (8) samples in a row goes to cluster 0, whatever cluster it was in. `--flat-k K` (off) also sends the spikes with no signal there (largest peak-to-peak under K × the channel's noise)
- `--pieces children` (default): no spike but the artifacts changes cluster; the kept part keeps its child id and the pieces are new children of the same cluster. `--pieces clusters`: the pieces are new clusters, listed as doubtful (`cut`), and no hierarchy is written
- `--kk-out 1` (off): the taken-out spikes are sorted with the classic KlustaKwik on `--kk-features` (5) median-waveform-residual components, as Shift+M does in Klusters
- Report `<base>.autoclean.<method>.<g>.<out>.tsv`: per unit its parent, spikes in, quality value, messy, spikes taken by the cut and the strip, spikes kept, the kept part's quality value, the pieces
- **The cluster profile now ends in `fc_cluster_autoclean`**: `fiber-kit-cluster.yaml` runs fiber-autoclean after fiber-cluster. `fc_cluster` is written as before
- Measured on sirotaA-jg-000005-20120316-e group 7 (low-mix children of fc_cluster): 3,125 spikes with a zero channel to cluster 0; 30 of 187 children messy; 5,467 spikes taken out (37.7 % of those children). On the eight children the curator cleaned by hand the taken-out spikes agree with the curator's at 0.53–0.90. One session, one group; the kept part is not sorted further
- Runner, plan editor, stage registry and console script know the stage; `docs/stages.md`, `docs/pipeline.md`, README
- Test: `test_autoclean.py` (30 checks; negative controls: clean children untouched, `--zero-run 0`, `--flat-k` off, `--core-cuts 0 --strips 0`); `test_profiles.py` checks the profile's two steps

## [0.109.5] — the stage formats' reference files, shared

- neurosuite-3's new reference files for the stage formats — `golden.spkx.standard.1`, `golden.spkr.standard.1`, `golden.fetr.standard.1` and `golden.addrows.1.rs`, made by its C++ writers — are copied to `test/golden/` and recorded in `contract.yaml`, as both contracts must record the same files (neurosuite-3 ns-0441). fiber-kit does not read these formats.
- Test: `test_shared_contract.py` lists the four files.

## [0.109.4] — `neuro_io.parse_signal_base`: the shared signal-base grammar

- A cleaned recording's base, `<session>-<lineage>` (`rat01-es1`: session `rat01` with EMG and round 1's units removed), parsed as neurosuite-3's `ndm_lineage` and `lineage.hpp` (Klusters) parse it: `(root, codes)`, a root only when it has a real parameter file. The grammar is a table both repositories ship, `test/lineage_vectors.tsv`, recorded in `contract.yaml` (neurosuite-3 ns-0437).
- Test: `test_lineage_conformance.py` (new: the 23 rows); `test_shared_contract.py` lists the table.

## [0.109.3] — a sorted group is skipped again: the newest `.clu`, not each, against the `.res`

- 0.109.0 took a group as sorted when each `.clu` of its plan was newer than its `.res`. fiber-session's realign commit rewrites the `.res` just after writing its own `.clu`, so the first step's file is always a fraction of a second older (0.3 s on a real run): no group was ever taken as sorted, and every run sorted every group again. Now the newest `.clu` of the plan is compared (every one must still be there); a group detected again is sorted again as before. Checked on a real session through the ns3 steps and the `klusters` profile: the second run skips the group (11 s instead of 59 s).
- Test: `test_ndm_overwrite.py` (1 more check: a `.res` rewritten during the plan).

## [0.109.2] — ndm_fiber-kit is "partly done" when some groups failed

- With some groups failed and others sorted, `ndm_fiber-kit` exited 0 (0.108.1), so neurosuite-3's `ndm_start` recorded the step as done and a run after the fix skipped it: the failed groups were never retried. Under an `ndm_start` that sets `NDM_PARTLY_DONE` (neurosuite-3 ns-0436: 13), it now exits with that code: the steps after it run on the sorted groups, the step is recorded as partly done, and the next run runs it again -- the sorted groups skipped (0.109.0), the failed ones sorted. Without the variable (an older `ndm_start`, a run by hand) it exits 0 as before.
- Docs: `docs/stages.md` (`ndm_fiber-kit`), the plugin's help.
- Test: `test_ndm_skip_groups.py` (2 more checks, one a negative control).

## [0.109.1] — ndm_fiber-kit sorts a sorted group again when ndm_start reruns the step

- 0.109.0 skipped a sorted group even when neurosuite-3's `ndm_start` ran the step again on purpose -- the node's parameters changed since it ran (a new `profileOverrides`, say), or `NDM_RERUN=1` -- and told it so with `NDM_OVERWRITE=1`: the old sort stayed under the new parameters. `NDM_OVERWRITE=1` now counts as overwrite.
- Test: `test_ndm_overwrite.py` (1 more check).

## [0.109.0] — ndm_fiber-kit skips a spike group already sorted, unless flagged for overwrite

- A group is sorted when every `.clu` its plan writes is there and newer than the group's `.res`; such a group is skipped ("already sorted ... skipped") and its files are not touched. A group detected again, or one whose plan gained a step, is sorted. The new parameter **`overwrite`** (`no` default, `yes`), `--overwrite` on the command line or `FK_OVERWRITE=1` sorts it again; a stage list on the command line always runs. A re-run of a pipeline after a fix now redoes only the groups that failed or are new.
- The runner does the check (`FK_SKIP_DONE=1`, set by `ndm_fiber-kit`); a plan run from `fiber-pipeline` or `fk run` directly is unchanged.
- Docs: `docs/stages.md` (`ndm_fiber-kit`), the plugin's help.
- Test: `test_ndm_overwrite.py` (new, 8 checks, 2 negative controls).

## [0.108.1] — ndm_fiber-kit logs a failed group and skips it

- Over every group, a group that fails is logged and skipped: a warning names it (its error is in the log above), `<session>.fiber-kit.failed.tsv` lists the failed groups (group, exit code, time; removed by a run with none), and the run ends well, so the ndmanager pipeline goes on to the gate with the other groups sorted. Only a run in which every group failed fails. Before, one group's error failed the node and every step after it (the 0316 run: 4 of 12 groups, 3 hours, stopped before its gate).
- Docs: `docs/stages.md` (`ndm_fiber-kit`: the failed groups, the too-few groups, the sparse chunks).
- Test: `test_ndm_skip_groups.py` (new, 3 checks, 1 negative control).

## [0.108.0] — fiber-session: a sparse chunk takes its neighbours' clusters as templates

- A chunk under twice `--min-group` spikes was not sorted, and its spikes went to one "unsorted" cluster per chunk, every unit mixed. Now each of its spikes takes the nearest cluster of the nearest sorted chunk on each side (templates: up to 300 spikes' mean, Euclidean in the working waveforms) when it is no farther than 95 % of that cluster's own spikes; one atom per (chunk, cluster) in the `.clc`/`.clp`, so the curator sees and can undo what was lent. Spikes matching no template stay in the chunk's unsorted cluster.
- When every chunk is that sparse but the group is not (at least twice `--min-group` spikes in all), the group is sorted as one chunk.
- Changes sorts with sparse chunks (short last chunks, low-rate groups); sorts whose chunks are all sorted are unchanged.
- Test: `test_session_sparse.py` (new, 8 checks, 2 negative controls).

## [0.107.5] — a group with no spikes or too few is not sorted: every spike to the noise cluster

- A group with fewer than `FK_GROUP_MIN_SPIKES` spikes (new, default 400: twice fiber-session's `--min-group`, below which it sorts no chunk anyway), an empty one included, is not sorted: no stage runs, and every plan step's `out:` `.clu` is written with all its spikes in cluster 0, so Klusters and the steps after find their files. `0` sorts every group with a spike. This replaces 0.107.4's exit on an empty group alone.
- Test: `test_edge_groups.py` (2 more checks: 10 spikes under a two-step plan, both outs written as noise; NEGATIVE CONTROL: at or above the minimum the plan runs).

## [0.107.4] — a group without spikes ends well

- `fiber-pipeline` on a group whose `.res` is empty (a dead shank, a group detection found nothing on) ran its stages, and the first one stopped (`fiber-flag-artifacts`: an IndexError on the empty spike set); one group's failure fails `ndm_fiber-kit` and every step after it in the ndmanager pipeline. It now says "group N has no spikes: nothing to sort" and exits 0 before any stage. A group without a `.res` at all is still an error.
- Test: `test_edge_groups.py` (2 more checks, one a negative control).

## [0.107.3] — `fiber-flag-artifacts`: saturation is read off the stored samples

- The saturation test (`|peak| >= 32000`) took the peak after removing each channel's mean, so a window sitting at the rail -- a long clip, its mean near 32767 -- read as nearly flat and passed; a group whose every waveform was clipped flagged none of them. The peak is now the largest stored sample (`|x|`, every channel). A spike swinging to the rail from a baseline near zero was caught before and still is.
- Test: `test_edge_groups.py` (new: a window at the rail is saturated; NEGATIVE CONTROL: a large spike below the rail is not).

## [0.107.2] — a merge with nothing to merge passes its input on

- **`fiber-xcorr-merge` and `fiber-residual-merge` no longer stop a group with one clean unit.** With fewer than two clusters to merge (one clean unit, or none, everything else doubtful since 0.78.0) they exited 1 ("too few clusters to merge") and wrote nothing, so the group failed and `ndm_fiber-kit` failed the session: a 3-hour sort of 0316 (12 groups) ended with groups 2, 3, 4 and 11 failed and the pipeline stopped before its gate. They now write the clustering and the doubtful list unchanged ("passes through unchanged") and the plan goes on.
- Test: `test_doubtful.py` (2 more checks, one per merge).

## [0.107.1] — `FK_AUTO_TUNE on` sets `FK_SESSION_JOBS` to 1, as the profiles do

- With `FK_AUTO_TUNE: on`, `FK_SESSION_JOBS` was set to 0 (a worker process per chunk), undoing 0.106.3's 1 in every profile on any machine where auto-tune is on. It now sets 1, the chunks one after another with BLAS threaded inside each. Auto-tune is off in every shipped profile, so a sort with a shipped profile is unchanged.

## [0.107.0] — the `cluster` profile: fiber-cluster alone

- **A new shipped profile, `cluster` (`fiber-kit-cluster.yaml`):** the energy-band sort (`fiber-cluster`, 0.103.0) as a plan of its own, so it can be chosen like the others: `fk run --profile cluster`, `fk set config --profile cluster`, or neurosuite-3's `ndm_fiber-kit` node with `profile: cluster`. It writes `.clu.<method>.<g>.fc_cluster` with the merge history as `.clc/.clp` children. Its knobs are exp's `[J]` section; it keeps `FK_CHUNKS` empty, since the stage sorts the whole group at once and the runner refuses it on chunks.
- **Why:** on the one group measured against a curated ground truth (0316 g8), it was the better first sort -- ARI 0.76-0.79, 13-15 of 37 units with >= 90 % in one cluster, 45-47 clusters, against 0.72, 7 and 200 for the first sort of the klusters profile (from whose output that ground truth was curated). It is weaker in the lowest-energy fifth and on low-rate units. One group, no `.fil`, so the default profiles stay as they were.

- **Docs:** the README's Install section installs from GitHub (`pip install git+https://github.com/Gravios/fiber-kit.git`, or `pip install .` in a checkout): fiber-kit is not on PyPI, and `pip install fiber-kit` / `pipx install fiber-kit` found nothing. It also says that everything installs by default and only the GPU and CNN extras are optional (it said "core: numpy, scipy, scikit-learn" and named 0.2.0 artifacts); `conda run` gets `--no-capture-output`.

## [0.106.3] — fiber-session runs its chunks one after another again (`FK_SESSION_JOBS 1`)

- **`FK_SESSION_JOBS` is 1 in every profile** (base, exp, best, klusters; the profiles that do not set it, `klusters-manifold` and `rounds`, take the code's default, which was 1 already). Since 0.84.3 it was 0, a worker process per chunk with BLAS pinned to one thread each; with 1 the chunks run one after another with BLAS threaded inside each, which uses the lab's machines better. The result is the same either way, up to the last bits of a reduction (the knob is not part of fiber-bench's step hash). `--jobs 0`, `--FK_SESSION_JOBS 0` or `FK_AUTO_TUNE on` still give a worker per chunk.
- A session's `fiber-kit.yaml` written from a profile by neurosuite-3's `ndm_fiber-kit` (`profileUpdate auto`) is written again with the new release, unless it was edited by hand.

## [0.106.2] — the runner reads the method `cmstd` off the session; six tests brought up to date

- **`fiber-pipeline` names a `cmstd` session's files `cmstd`.** With no `--method`, the runner reads the method off the group's stderiv-family `.spk`. It knew `stderiv` and `stderiv_<…>` but not `cmstd`, the alias of `stderiv_S3` that neurosuite-3 writes (since 0.103). On a session whose waveforms are `.spk.cmstd.N` it fell back to the literal `stderiv` without a word, so a plan looked for `.clu.stderiv.N.<stage>` beside files named `.cmstd.`. `cmstd` is now counted like a suffixed token; beside another base-rate method nothing is pinned, as before.
- **Six tests failed on `main` since 2026-12-05 / 12-07** and pass again. None came from a fault in a stage:
  - five wrote all-pairs waveforms under the bare token `stderiv`, which since 0.103 means "the session's `sdiffPairs` pattern" and is refused without one. They use `cmstd` now, as the tests updated in 0.103 do (test_session_commit_peak, test_realign_duplicates, test_session_exclude_units, test_session_realign_e2e, test_subsession);
  - test_runner_timing still expected the step lines of the run log as they were before the compact log of 2026-12-05.
- **Checked:** `test/run_all.py` passes in full. test_pin_method_supersampled: a session with only `.spk.cmstd` is named `cmstd`; `cmstd` beside `stderiv_C5` is not pinned (NEGATIVE CONTROL); both new checks fail without the runner's fix.
- **Docs:** the README's Install section says how fiber-kit and neurosuite-3's Python steps share one conda environment (their requirements do not conflict), and that `ndm_fiber-kit` runs with the Python fiber-kit was installed into.

## [0.106.1] — fiber-rounds: three fixes from the audit; the config-doc check passes again

- **Assign can run again after the merge.** Round 1's curated sort is the newest `.clu` stage *that labels round 1's `.res`*. Before, the newest stage of any kind was taken, and after a merge that was the merge's own `.clu…rounds` on round 1's base: the stage stopped with "7,435 labels for 5,339 spikes".
- **The merge leaves the residue cluster out.** Residues are what the subtraction left of spikes round 1 already holds. Before, the ones the curator had not deleted were merged as an ordinary cluster, so the merged sort held those spikes twice. `--keep-residues on` (`FK_ROUNDS_KEEP_RESIDUES`) merges them as before.
- **The merge reads round 2 from the assign stage** (`r1`) when `--in` names none, and only then from the newest stage. neurosuite-3's `ndm_stripdat` subtracts round 2 from the same stage in the two-round template, so the units subtracted and the units merged are the same.
- **The refractory guard is n log n.** 60,000 spikes given to one unit take 0.2 s; the pairwise loop took 35 s for 20,000.
- **`tools/gen_config_doc.py --check` passes again** (it is part of `run_all.py`, so CI failed since 0.105.0):
  - the `FK_ROUNDS_*` knobs are in `fiber-kit-exp.yaml` (section K), and so in `fiber-kit-best.yaml`, `fiber-kit-klusters.yaml` and `docs/config.md` (513 knobs);
  - the example names in the help of `profileOverrides` (`FK_A`, `FK_B`, `FK_NAME`), which the check read as knobs, are real knob names now.
- From neurosuite-3's audit `claude/rounds-audit-3-neuropixels-roadmap-2026-12-10`: E1, E2, E3, E5, I1 and I7.
- **Docs, reviewed for outdated material:** the README's command table lacked `fiber-session-multishank` (test_readme failed since 0.88.0); `docs/pipeline.md`'s table of optional stages lacked `fiber-cnn` and `fiber-rounds`; `docs/index.md` now points to `fiber-rounds` and to neurosuite-3's walkthrough of the cleaning rounds.
- **Docs:** `docs/neuropixels-plan.md` was reviewed against the cleaning rounds: a new section 10 with four open decisions (subtraction per event, the filtered data of a base, candidates from neighbouring tiles, one drift field for all rounds) and a phase 0b on the reference octrode. `docs/roadmap.md` lists the first real run of `fiber-rounds` and what is left open in the rounds.
- **Checked:** test_rounds (34 checks):
  - the guard gives the same answer as testing every pair on 400 crowded spikes, and handles 60,000 in under 20 s;
  - assign after the merge skips the merge's `.clu` and writes the same answer;
  - the merge leaves the 371 residue spikes out and reads stage `r1`; `--keep-residues on` merges them (NEGATIVE CONTROL);
  - with round 1's `.pca` and `.fet` on disk, the merged `.fet` is written (this path had no test).

## [0.106.0] — fiber-rounds: round 2's spikes given to round 1's curated units, and the rounds merged

- **`fiber-rounds`** (a post stage; the new `rounds` profile runs it alone) takes neurosuite-3's two-round cleaning from detection to one sort. Run it on round 2's signal base (`rat01-es1`). Round 1's base is the same name less its last code (`rat01-e`), its curated `.clu` the newest of the method and group.
  - `--do assign`, before round 2 is curated: each round-2 spike is judged against round 1's units. fiber-cnn's net is trained per block on round 1's clean spikes, cut from its raw `.spk` because round 1's `.fil` is gone after its round. The noise windows come from round 2's `.fil`. An answer counts only when subtracting the named unit leaves a residual within the `--resid-q` quantile of a held-out round-1 spike's own. `--assign template` (the nearest template under the same bound) needs no JAX.
  - Guards, from neurosuite-3's process_shadowcluster:
    - within `--refractory-ms` of one of the unit's round-1 spikes, or of a better-fitting round-2 spike, is a residue;
    - at most max(`--cap-min`, `--cap-ratio` × the unit's round-1 spikes) per unit.
  - The `.clu` (stage `r1`) puts a given spike in its unit's cluster, with the same id as in round 1. Residues go in one cluster above round 1's ids; the rest keep their round-2 cluster. A manifest `.rounds.<method>.<g>.r1.tsv` has a row per spike.
  - `--do merge`, after round 2 is curated: both rounds as one sort on round 1's base, stage `rounds` (`.res`, `.clu`, `.rnd` for the round of each spike, and the `.spk`).
    - The `.fet` keeps round 1's rows and projects round 2's through round 1's PCA basis. It is written only when round 1's own waveforms, projected the same way, give round 1's `.fet`.
    - Round 1's rows keep their order and round 2's go among them by time, so neurosuite-3's `process_compactstage` can make an added-rows stage of it.
    - A round-2 cluster keeps its id only when it is a round-1 unit the assign stage could give spikes to; any other gets a new id above round 1's.
    - Duplicates on the same sample are dropped; cross-round ISIs below the refractory period are reported per unit.
- **fiber-cnn** (no change in what it does): `classes_from`, `infer_windows`, `residual_bound` and `explain_windows` split out of `block_data` / `explain_block`, so the net can be trained on examples and judge windows from another signal. test_cnn passes unchanged (23 checks).
- **Checked:** test_rounds (27 checks; about 4 min on a CPU), on a synthetic group with round 2's signal = round 1's less its curated spikes:
  - missed spikes of round-1 units went to their unit 96 % (template) and 99 % (cnn) of the time, never to another unit;
  - a cell round 1 never had, residues of the subtraction (25 % and 70 % of a spike) and noise detections (NEGATIVE CONTROL) were given to a unit in 0 % of the cases;
  - the guards, the ids and the merge rules (NEGATIVE CONTROL: a round-2 cluster numbered like a round-1 unit it was never given gets a new id); round 1's rows keep their order when one is out of time order;
  - the merged `.fet` against a synthetic PCA basis (NEGATIVE CONTROL: a round-1 `.fet` the basis does not reproduce gives none);
  - both commands on files.
- From neurosuite-3: its `templates/pipelines/two-round-cleaning.pipeline` runs `assign` before round 2's gate and `merge` after it.

## [0.105.1] — ndm_fiber-kit: misspelled overrides warned; `fk list config` tells overrides from edits

- **A `profileOverrides` knob that no shipped profile sets is warned about** (`… is set by no shipped profile (misspelled?)`). It is still appended, since a knob can be newer than the profiles. Before, a misspelled `FK_*` was appended without a word and did nothing.
- **`fk list config`** marks a managed file with overrides `+` and names them: "the best profile with ndm_fiber-kit's overrides (FK_A=1)". Before, it called such a file an "edited copy", the same as one edited by hand. `fk set config` names it the same way.
- **New:** `init_config.known_knobs()`, the `FK_*` names of the shipped profiles. `current_profile` returns `managed` for a managed file whose text is what its profile and overrides give.
- From neurosuite-3's code audit `claude/rounds-pipeline-audit-2026-12-09`: I7 and I8.
- **Checked:** test_plugin_profile:
  - a managed file with overrides is `managed`, not `edited`;
  - `FK_SESION_RKK_DIMS` is warned about; `FK_SESSION_RKK_DIMS` is not (negative control).

## [0.105.0] — ndm_fiber-kit writes the session's fiber-kit.yaml from a profile; plugin protocol 2

- **Profile parameters:** `profile` (`base`, `exp`, `best`, `klusters` or a path), `profileOverrides` (`FK_A=1; FK_B=x`), `profileFile` (default `fiber-kit.yaml` beside the session file) and `profileUpdate` (`auto`, `force`, `never`).
  - With a profile set, `ndm_fiber-kit` writes the file and runs with `FK_CONFIG` pointing at it. An override is set in place for a knob the profile has (its comment kept, as fiber-config-edit does) and appended for one it has not.
  - The file starts with `# managed-by: ndm_fiber-kit` and records the profile, the overrides and a digest of the rest. `auto` uses that record to rewrite the file when the profile, the overrides or the fiber-kit release changed, and to keep a hand-edited or unmanaged file (with a warning).
  - `fk list config` names a managed file's profile. An empty profile writes nothing, as before.
- **Plugin protocol 2** (contract 7, with neurosuite-3's of the same day). A pipeline node's own parameters (`$NDM_NODE_PARAMS`, "program: <name>" then name<TAB>value) take precedence over the `programs:` entry: `session_yaml.program_parameters` reads them for every stage knob too. The session may be a signal base (`rat01-es1`), so `FK_SESS` is that base. `--ndm-version` prints protocol 2.
- **New:** `init_config.materialize`, `parse_overrides`, `apply_overrides`, `read_managed`; `session_yaml.node_parameters`; `config.Plugin.options` (plugin-level parameters, listed first by `--ndm-describe` / `--ndm-programs`).
- **Checked:** test_plugin_profile (18 checks):
  - written, current, updated on new overrides and on a new release's text, kept when edited or unmanaged, force, never;
  - overrides in place and appended, the file loads with them;
  - the plugin's file and `FK_CONFIG`; a node's own profile and file on the signal base `rat01-es1`;
  - NEGATIVE CONTROLS: a node file of another program is ignored, a bad override stops before the runner, no profile writes nothing.

  test_contract (27; protocol 2, contract 7), test_shared_contract with NS3_ROOT, test_profiles, test_config_editor and test_version pass.

## [0.104.0] — fiber-cluster: FK_CLUSTER_* knobs; the CNN option imports JAX as fiber-cnn does

- **Knobs:** every fiber-cluster option is also the knob `FK_CLUSTER_<NAME>` (`FK_CLUSTER_X_LOCKED` = `--x-locked`), read with the one precedence every stage uses (environment, then `$FK_CONFIG`, then the built-in default; a value outside the choices stops the stage with the knob's name). The 27 knobs are section **[J] FIBER-CLUSTER** of fiber-kit-exp.yaml, with their ranges and what g8 showed; fiber-kit-best.yaml, fiber-kit-klusters.yaml and docs/config.md are regenerated. fiber-bench reaches them (`STAGE_PREFIXES`), so profiles, plans and the tuner can set the stage. The help names each knob. The built-in defaults are unchanged: on 0316 group 8 the stage under fiber-kit-exp.yaml writes the same `.clu` as without a config.
- **The CNN option:** `--reassign cnn` imports JAX through `fiber_cnn._jax` (now `_jax(who)`): one install hint for both stages, and the guard that keeps JAX from reserving 75 % of the GPU at first use. The window CNN itself stays fiber-cluster's own -- fiber-cnn's net is a per-sample detector on 128-sample `.fil` windows and does not fit the task; the option stays opt-in, its effect on g8 inside the seed spread.
- **Checked:** test_cluster (47 checks; new: `FK_CLUSTER_DUMP_COH=0` in the environment runs as `--dump-coh 0`; `FK_CLUSTER_*` in `$FK_CONFIG` sets the defaults; NEGATIVE CONTROL: `FK_CLUSTER_LAST_BAND=sideways` stops the stage naming the knob). test_cnn (23), test_knobs, test_profiles, test_bench, test_tune, test_config_editor, test_stage_table, test_version pass; gen_config_doc, gen_best_profile and gen_stages_doc --check are clean.

## [0.103.5] — fiber-cluster: the isolation cut scales with the feature count; the numbers live here

- **`--lock-iso` is per 24 features:** the cut is `lock_iso × d / 24` for `d` features (the squared Mahalanobis distance grows with `d`); 70 was set on 0316 group 8's 24 standard features, so that session is unchanged (byte-identical `.clu/.clc/.clp`). The start-up line prints the cut and the feature count.
- **Measured numbers only in this file and the project doc:** the module docstring and docs/stages.md point here instead of repeating them (they went stale once); both now say the seed moves the ARI by ~0.02, that scikit-learn's mixture and BLAS can give other clusters on another machine, and that the stage is not chunk-aware (FK_CHUNKS refuses it). The docstring's step 4 is split into the dump and the CNN option.
- **test_cluster is in run_all's SLOW set** (~40 s: 13 stage runs and a CNN).
- **Not done, decisions pending** (claude/fiber-cluster-audit-2-2026-12-07): `--reassign cnn` keeps its own JAX model beside fiber-cnn's (drop it, or build it from fiber-cnn); the options stay command-line only, no FK_CLUSTER_* knobs (profiles and fiber-bench cannot set them; plans can through `params:`).
- **Checked:** test_cluster (44), test_version, gen_stages_doc --check. The scaling itself has no test of its own.

## [0.103.4] — fiber-cluster: one class per sort, one table of options, shared helpers (refactor)

- **`BandSorter`:** the sort is a class with one method per step (`split`, `join_open`, `attach`, `merge_locked`, `assign_last`, `run_band`, `run`) over state on the object, instead of one 240-line function with six closures; `sort_bands` keeps its signature and return. Each step can be run and tested alone.
- **One table of options:** `OPTIONS` gives each option's default and help once; `DEFAULTS` and the parser are built from it (`--dump-coh`, `--dump-min-n` and the `--reassign-*` defaults were only in the parser, `x_locked` a tuple in one and a string in the other). Unknown parameters to `BandSorter` are refused. The help strings now read "(default X)" uniformly; `--gmm-fit-cap` is new on the command line (20000, as before).
- **Shared helpers in fiber_lib:** `median_template`, `channel_residual_variance`, `channel_noise` and `looks_like_time_column` moved there from fiber_recluster / fiber_consensus (their old names stay, as aliases) and fiber-cluster's copies are gone.
- **Scans:** `groups_of` sorts once where the hierarchy, the tree, the dump, the attach, the locked-unit join, the last band and the CNN's classes scanned every spike once per unit or leaf; the tree's spike count is iterative.
- **Unchanged output:** on 0316 group 8 (seed 0, default and `--reassign cnn --reassign-core 0.5`) the `.clu`, `.clc`, `.clp` and the tree table are byte-identical to 0.103.3's.
- **Checked:** test_cluster (44 checks; new: `merge_locked` joins one cell's two locked halves and not another cell, the joined unit hangs under its unit -- NEGATIVE CONTROL: no join at a cosine no pair reaches; a lock takes only the spikes no higher band labelled -- NEGATIVE CONTROL: no lock with fewer than `--lock-n` left). test_recluster, test_consensus (the time-column tests), test_wcos, test_stage_table pass; docs/stages.md regenerated.

## [0.103.3] — fiber-cluster: the second audit's correctness fixes (claude/fiber-cluster-audit-2-2026-12-07)

- **`--hierarchy 0` removes the tag's earlier `.clc`/`.clp`** (and says so): an earlier run's pair beside the new `.clu` would load as a mismatched triple in Klusters and in the merge stages' `carry_hierarchy`.
- **Out-of-range options are refused** before anything is written: `--lock-energy-q` outside 0-1, `--dump-coh` at or above 1 (every unlocked leaf), `--reassign-core` or `--reassign-p` at or below 0 or above 1, `--k-min` > `--k-max`, `--k-per` < 1, `--lock-n` < 1, `--dump-min-n` < 0.
- **The lock test judges what the lock takes:** the cluster's spikes no higher band labelled, among the band's pool less the cluster's spikes labelled above (it judged the whole cluster and locked only part of it).
- **The dump's and the core's cosine remove each window's per-channel mean**, and the template is the median of those centred windows, as the energy and the windowed cosine do; an offset no longer reads as coherence.
- **On the data** (0316 group 8, seeds 0 / 1 / 2): ARI 0.757 / 0.786 / 0.773, 15 / 13 / 15 of 37 units >= 90 % in one cluster, 45-47 clusters, purity 0.83-0.84 (0.103.2: 0.761 / 0.775 / 0.773) -- within the seed spread.
- **Checked:** test_cluster (39 checks; new: `--hierarchy 0` over an earlier run's tag leaves no `.clc`/`.clp`; four out-of-range options refused with their name and no `.clu` written; the centred cosine unchanged by a per-channel offset of each window).

## [0.103.2] — fiber-cluster: the audit's fixes (claude/fiber-cluster-audit-2026-12-07)

- **A lock keeps the higher band's labels:** a new locked unit takes only the cluster's spikes no band above labelled (it took every unlocked one: 68 spikes moved from open labels on 0316 group 8), and locks only when at least `--lock-n` of them are left.
- **Within a band:** a unit locked there is an attach target for the band's later clusters (largest first), and the unit's spike list follows each attach, so the refractory veto of the next cluster sees them.
- **The last band's per-spike veto** also keeps assigned spikes apart: of two candidates inside one refractory period, the better fit (`refractory_thin`).
- **Isolation distance of a cluster holding most of its band:** the largest distance of the other spikes, not inf (which passed the gate unexamined); inf only when the band holds nothing else.
- **The `.fet` time column** is recognised as the rising last column (`looks_like_time_column`, as fiber-consensus), not by equality with the shared `.res`, which kept the time as a feature for a `.fet` of another `.res`.
- **Memory:** `log_energy` and `pca_features` read the `.spk` in chunks of 65,536 windows (they converted the whole file to float64).
- **The dump, stated:** `--dump-min-n` (20) names the small-leaf rule (every unlocked leaf under 20 spikes went too, undocumented); the help, docstring and docs say that the last band's assigned sets are leaves the dump judges -- on 0316 group 8 it sends 14 of 20 sets (2,065 of 2,708 spikes) to the noise cluster, and keeping them lowered the ARI (0.752-0.768 vs 0.764-0.780), so the dump stays that band's quality gate.
- **Smaller:** the stage's veto is `refractory_veto` at module level (the test calls it); reassigned leaves carry no band in the tree; docs/stages.md's numbers are this version's.
- **On the data** (0316 group 8, seeds 0 / 1 / 2): ARI 0.761 / 0.775 / 0.773, 15 / 13 / 15 of 37 units >= 90 % in one cluster, 45-47 clusters, purity 0.83-0.84, 15-16 % of the curated spikes in the noise cluster (0.103.1: 0.764 / 0.777 / 0.780, 15 / 12 / 16, 44-48, 0.83-0.84, 15-16 %) -- within the seed spread. `--dump-coh 0`: 0.775 / 0.785 / 0.779.
- **Checked:** test_cluster (33 checks; new: `refractory_veto` on trains dense enough for the gate to have power -- the old gate on all the unit's spikes vetoes a cluster sharing them, refractory_veto does not, NEGATIVE CONTROL another cell's train is vetoed; `refractory_thin`; isolation distance finite and small / large for a dominant cluster, inf only alone; the time column; `--dump-min-n` 20 vs 0; chunked energy and features equal one pass; no cell split over two locked units). test_stage_table, test_version pass; docs/stages.md regenerated. Not covered by a test: the join of two locked units (`merge_locked`) -- with locks now attach targets in their band it did not happen on the synthetic data, nor on 0316 group 8.

## [0.103.1] — fiber-cluster: the leaf dump is on by default (--dump-coh 0.6)

- **What:** `fiber-cluster --dump-coh` defaults to 0.6 (was 0 = off): every unlocked leaf whose spikes' median cosine to the leaf's template is below 0.6 goes to the noise cluster, and its child sits under cluster 1 in the `.clc/.clp`. `--dump-coh 0` restores 0.103.0. The CNN reassign stays opt-in (`--reassign cnn`, needs fiber-kit[cnn]).
- **On the data:** 0316 group 8, seeds 0 / 1 / 2: ARI 0.764 / 0.777 / 0.780 (was 0.773 / 0.777 / 0.797), 15 / 12 / 16 of 37 units >= 90 % in one cluster (15 / 13 / 16), 44-48 clusters (59-60), purity 0.83-0.84 (0.79-0.81), 15-16 % of the curated spikes in the noise cluster (8-11 %). Purer clusters and fewer of them, for about 0.01 ARI; the dumped leaves are the impure ones to look at in the noise cluster's children.
- **Checked:** test_cluster (24 checks; new: the default run's labels are `--dump-coh 0.6`'s; NEGATIVE CONTROL: `--dump-coh 0` marks no leaf dumped and differs from the default only by the dumped spikes). test_stage_table, test_version pass; docs/stages.md regenerated.

## [0.103.0] — fiber-cluster: sort in overlapping energy bands, top band first

- **What:** a new stage, `fiber-cluster` (alt group; no input clu). The spikes are cut into `--bands` (4) equal-count log-energy bands, each sharing `--overlap` (0.5) with the next, and sorted from the top down. Per band: a full-covariance Gaussian mixture over-splits the unlocked spikes (`--k-per` 250 per component) on the `.fet.standard` (`--fet ''`: 3 PCs per channel of the `.spk`); components join best pair first at a windowed cosine >= `--x-open` 0.97 (Hamming ±0.3 ms, shift 6, norm ratio <= 1.3, <= 0.1 % more refractory violations). A joined cluster goes to a locked unit above (cosine >= `--x-locked` 0.98 / 0.98 / 0.97 per band, refractory gate on the unit's spikes OUTSIDE the cluster), becomes a new locked unit (>= 50 spikes, residual variance <= 1.5, ISI <= 0.5 %, median energy >= the 0.35 quantile, isolation distance >= 70), goes to an open label above, or starts one. Locked spikes keep their identity; merged spikes are not locked; in the overlap the higher band wins; locked units of one cell join after each band. The last band is assignment only (Gaussian fit to each label's spikes in the band above, chi-square 0.99, margin 2 nats, refractory gate per label and per spike). Options: `--dump-coh` (incoherent unlocked leaves to the noise cluster) and `--reassign cnn` (a window CNN, fiber-kit[cnn], gives noise-cluster spikes back; `--reassign-core` trains it on each cluster's core).
- **Output:** the flat `.clu` at `--out-tag` (fc_cluster), the merge history as Klusters children (`.clc/.clp`: every mixture component under the cluster it ended in) and `<base>.cluster_tree.<method>.<g>.<out>.tsv` (one row per leaf / merge / unit node: parent, how it got there, cosine, locked, spikes).
- **Registered** in stages.py (alt, `--out` / `--method`), the runner (ALT_STAGES, `fiber_cluster`, both dispatch tables), the plan editor, pyproject, README, docs/stages.md and docs/pipeline.md. Not in any shipped plan.
- **On the data:** 0316 group 8 vs its curated ground truth (claude/fiber-cluster-proto-2026-12-07; no `.fil`): ARI 0.773 / 0.777 / 0.797 over seeds 0-2, 13-16 of 37 units >= 90 % in one cluster, 59-60 clusters, purity 0.79-0.81, 8-11 % of the curated spikes in the noise cluster, 70 s (fc_cnn_3_h: 0.793, 18/37, 160 clusters, 0.84, 1.1 %). `--dump-coh 0.6 --reassign cnn`: 0.786 (core 0.5: 0.789) -- inside the seed spread. The thresholds were set on that session.
- **Version:** `__init__.py` and the runner were still at 0.98.1 (test_version failed) and the README badge at 0.101.0; all now say 0.103.0. test_readme still misses `fiber-session-multishank` in the command table, as before.
- **Checked:** new test_cluster (23 checks: band edges; the .clc/.clp and the tree agree; six synthetic units >= 90 % in one cluster at >= 95 % purity; locked units >= 97 % pure and one cell's locked halves joined; the veto on spikes outside the cluster; NEGATIVE CONTROLS: no attach (`--x-locked 1.01`) splits the units 22 ways instead of 6, a train inside a unit's refractory periods is vetoed, `--dump-coh 0` changes nothing; `--reassign cnn` moves only noise spikes into clusters). test_stage_table, test_stage_startup, test_version, test_bench, test_plan_steps, test_runner_version, test_config_editor pass; docs/stages.md regenerated.

## [0.102.1] — custody table: the aliases in supersampled_res

- **What:** the canonical custody_vectors.tsv (neurosuite-3 ns-0264) gains 4 `supersampled_res` rows with alias tokens (`.res.stderiv` → `stderiv_U4`, `.res.cmstd` → `cmstd_U2`, preferred `stderivex_U4`); the table copy and `contract.yaml`'s MD5 follow it. neuro_io already names them so (it composes with `supersampled_token` since 0.102.0); neurosuite-3's bash mirror did not.
- **Checked:** test_custody_token_conformance passes with the new rows.

## [0.102.0] — method aliases: stderiv is stderiv_C6, stderivex is stderiv_C6_D34, cmstd is stderiv_S3

- **What:** `neuro_io.parse_variant_token` reads the three aliases neurosuite-3 now writes (ns-0251). Bare `stderiv` is `stderiv_C6` (the session's `sdiffPairs` expressions; a written kind still wins), `stderivex` is `stderiv_C6_D34` (no kind or lag may be written on it), `cmstd` is `stderiv_S3`. The family is `stderiv` for all three; `VariantSpec` gains `stem`, `implied_kind` and `implied_lag`, so `waveform_token` / `base_rate_token` and the new `supersampled_token` rebuild the name as written (`stderivex` → waveforms `stderiv`, super-sampled `stderivex_U4`). `supersampled_res` uses `supersampled_token`.
- **Follow-on:** `fiber_stderiv.space_transform` no longer has an all-pairs branch for a bare token (every stderiv token has a kind): `"stderiv"` needs the pattern, all-pairs is `cmstd` / `stderiv_S3` (or the legacy `D`). `fiber-session --emit-fet` names the hybrid space from `waveform_token` (it cut the token at its last `_`, which read `stderivex` as `stderive`). `fiber_pca`'s family siblings use `variant_family`, so `stderivex` and `cmstd` are in the stderiv family. `open_spk_raw` refuses any stderiv variant, not only the two literal names.
- **Changed for users:** a `.spk.stderiv.N` of a session without `sdiffPairs` (an all-pairs one) has no `.fil` noise model any more under its own name: give the pattern, use `--whiten-source spk` / `nst`, or name it `cmstd`.
- **Checked:** test_custody_token_conformance (244 checks; the table is the canonical copy with two new kinds, `method_lag` and `supersampled_token`, and 42 new rows; `contract.yaml` carries its MD5). test_waveform_space (9: the aliases equal `stderiv_C6` / `stderiv_S3` bit for bit; NEGATIVE CONTROLS: `stderiv` / `stderivex` without a pattern, `stderivex_C5`, `cmstd_S2` refused). test_envelope, test_whitener_space, test_consensus, test_session_deconv, test_session_ids (all-pairs fixtures renamed `cmstd`), test_pca_basis_resolution, test_neuro_io_units_layout, test_sdiff_expr and the other tests that name a stderiv variant pass; test_runner_timing fails the same 3 checks without this change.

## [0.101.0] — fiber-cnn: spikes the curator already deleted are not proposed again

- **The problem:** each round fiber-cnn explains the noise again, deleted spikes included. On 0316 group 8 it named the same group each round -- 30 of the 32 spikes it gave unit 68 in round 3 were the spikes it gave the same 45-spike unit in round 2 -- and the curator deleted them to the artefact cluster both times.
- **What:** `--skip-rejected auto` (default) reads the manifest of the run the input stage curates (`<stage>.tsv`, or the stage less `_h`): the spikes it named (one-unit, collision, shadow) that are in a noise cluster now are not explained and keep their label. The list is written to `<out>.rejected.tsv` and carried to the next round; a spike leaves it once it is out of the noise. A manifest whose rows no longer sit at their spike (more than 5 % over 64 samples away: re-detected) is not used, with a note. `--skip-rejected off` restores the old behaviour; `--rejected-from` adds a manifest or list.
- **On the data:** round 3 of 0316 group 8 would have skipped 73 of 447 named spikes. Of those, the curator sent 30 to the artefact cluster again, put 21 in the review parent and 15 in the shadow parent, and left 4 on small parents.
- **Checked:** new test_cnn_rejected (9 checks: the prior run found from `<stage>` / `<stage less _h>`; named-then-deleted rows turned down, moved-to-a-unit and earlier-unexplained ones not, the carried list; NEGATIVE CONTROLS: a row past the `.res`, re-detected rows, a missing file, noise never named). test_cnn_curated (41, 2 new: after the curator deletes half the spikes named for A, the next run lists exactly them in `.rejected.tsv` and the count to explain drops by exactly them; NEGATIVE CONTROL: `--skip-rejected off` explains them again). test_cnn (23), test_cnn_tidy (11) pass. docs/stages.md regenerated.

## [0.100.0] — curation_log: every feature space's matrices, and the log's copy of the probe

- **Why:** Klusters (ns-0244) writes each pair's 17 matrices once per feature space's `.spk` (`mat_spaces`), and copies the probe geometry and the recording's gain into the log, so a log stands alone.
- **What:** `pairs()` adds `spaces` ({space: {name: matrix}}, `shown` = `matrices`) and `space_info`; new `probe(path)` returns the copied geometry (per channel: probe, shank, site, x / y in µm, NaN where unknown; every site of each probe; the `.probe` files) with `recording` (`n_samples`, `peak_index`, `sample_rate`, `uv_per_unit`, ...).
- **Checked:** test_curation_log (10 checks; new: each space's block at `mat_offset + rel_offset`, a block past the end left out; `probe()` and a log without one).

## [0.99.0] — curation_log.pairs(): every pair record is labelled (`role`, `kept`, `together`)

- **Why:** Klusters (ns-0243) now writes the aligned-waveform pair records for splits, strips, reclusters and spike moves as well as merges and pairs left apart, each with a `role`. A model that learns "is this one unit?" needs one label across all of them.
- **What:** each record gets `role` (filled in for older logs: `GROUP` / `HIERARCHY_EDIT` → `merged`, `CONSIDERED` → `considered`), `kept` (the action was not undone) and `together` (new `together(role, kept)`): True for a kept merge or an undone split / recluster, False for a pair left apart, an undone merge or a kept split / recluster, None for a spike move or a piece against a reference.
- **Checked:** test_curation_log (8 checks; new: roles filled in, `together` for each kind, a spike move None).

## [0.98.1] — curation_log.pairs(): one record per pair and action (the final one)

- **The problem:** Klusters' logger writes an entry that leaves its buffer early twice, once provisionally (`final: false`) and again when its status settles (`final: true`). Both copies point at the same `.mat` block. `pairs()` returned both, so 84 of the 0316 group 8 session's 391 pair records were doubles.
- **The fix:** one record per (session, action, cluster pair, layer, role), and the final one when there are two.
- **Checked:** test_curation_log (6 checks; new: a provisional and a final copy are one record, the final). The 0316 group 8 log now reads as 331 pair records, each `.mat` block once.

## [0.98.0] — a more compact run log: a banner per step, heads on their own line, lines wrapped at 80

- **The step's title** is a banner the log's width wide: white on blue on a terminal, and the `── step … ──` rule line otherwise, now 80 wide instead of the terminal's width up to 110.
- **Blocks:** the head `▸ name` is on a line of its own, and its text and details go under it at a fixed indent (`FK_LOG_INDENT`, 4). Before, the text sat beside the head and the details were indented to the name's length. A native `▸ name · text` head of the block already open is not repeated, so fiber-session's many heads become one block. A detail line keeps the indent it had past the block's own.
- **Long lines break** at `FK_LOG_WIDTH` (80) after ` · `, ` | `, `; `, ` -- `, `, ` or `: `, outside brackets when they can, and otherwise at a space. The continuation goes 2 further in, or under a `key   value` line's value. 80 is preferred, not a limit: a path too long for it stays whole, and a `key  path` line is not broken after its key.
- **The runner's own lines** (`started …`, the stage's own header in a plan) sit at the block indent, and `✓ … took` / `✗ … stopped after` at the left margin.
- **New `FK_LOG_WIDTH` and `FK_LOG_INDENT`** (environment, not knobs; docs/pipeline.md). `FK_LOG=plain` is unchanged.
- **Checked:** test_fklog (27 checks):
  - the compact blocks, the native head not repeated, the details' indent;
  - wrap: separators outside brackets, the hang, a long path left whole;
  - the banner 80 wide and coloured with `FK_COLOR=1`, the rule line 80 wide off a terminal, `FK_LOG_WIDTH=100`.
  - NEGATIVE CONTROLS: a list, a `note:` line, a stray indented line and a short line are untouched.

  test_plan_steps; gen_config_doc.

## [0.97.0] — curation_log: reading Klusters' curation log and its aligned merge matrices

- **New `fiber_kit.curation_log`:**
  - `events(path)` reads the JSON lines of a `session.cur.<method>.<g>[.<stage>]` log.
  - `pairs(path)` returns its `pair` records (merges, CONSIDERED pairs, children leaving), each with `matrices`, `{name: (nSamples, nChannels)}`, read from the `<log>.mat` sidecar at its `mat_offset`. Klusters writes that sidecar since neurosuite-3 ns-0242. `merged` marks a GROUP / HIERARCHY_EDIT that stayed good.
  - `merge_shape(A, tA, B, tB, all_t)` is Klusters' `compute/mergeshape.h` in numpy. It aligns both clusters' spikes to their pooled median (integer shift ±4) and returns the 17 matrices, `aligned_cos`, `spread_a` / `spread_b` and the shifts. The matrices are the medians, the residual mean and variance, and the early / late and short / long preceding-interval medians.
- **What it is for:** a merge check calibrated on the curator's own decisions, from the logs alone. It can also compute the same matrices for pairs that were never logged.
- **Checked:** new test_curation_log (5 checks):
  - merge_shape equals the C++ to the bit on a seeded pair (aligned_cos, both spreads, the shifts, every matrix, the empty median);
  - pairs() reads the sidecar at each offset by name.
  - NEGATIVE CONTROLS: an undone merge is not `merged`; a record without matrices has none; too few spikes gives no result.

  On 0316 group 7 (72 vs 343, 68 vs 67, 4 vs 595, 56 vs 11, 55 vs 25) the numpy and the C++ agreed to the last bit.

## [0.96.0] — fiber-cnn --tidy: Klusters' Split Off Spurious Spikes and Strip Residual Outliers in the loop

- **`--tidy core|resid|both`** (default none) and **`--tidy-k`** (3). Before the net is trained, every training unit is cleaned on the `.spk` Klusters shows:
  - *core:* Split Off Spurious Spikes, `fiber_corecut.analyse`, on the whole unit.
  - *resid:* Strip Residual Outliers, the new `fiber_corecut.residual_outliers`, per `--block-min` chunk with Klusters' neighbour pooling, both tails at `--tidy-k`.
- **What they take out** is no class example and does not calibrate the residual bound. It is explained like the noise:
  - named as its own unit, it stays where it was;
  - named as another unit, or as a collision or a shadow, it goes where any explained spike goes;
  - unexplained, it stays in its unit as a `spurious` (core) or `outlier` (residual) child.

  The cuts propose, the net decides. The core cut errs on the side of splitting: on 0316 group 7's fc_xcm it took half of units 4, 25, 55 and 56.
- **New `<out>.tidy.tsv`:** per unit, what was taken out and what became of it.
- **`fiber_corecut.residual_outliers`** is a port of KlustersDoc::detectResidualOutliers, the self-template form. It agrees spike for spike with a harness built from klustersdoc_strip.cpp's own functions on ten 0316 group 7 units (unit 72: 6,555 of 61,938) and on the test's seeded mixture. `fiber_corecut.analyse` agrees with corecut.h spike for spike on six group 7 units.
- **The loop, in docs/stages.md:** Klusters (it realigns on every merge), then `fiber-realign --align-algo klusters --reextract --refeaturize --variants all` on the curated `.clu` (it re-centres the spikes the last round put into the units), then `fiber-cnn --auto-quality --tidy both --accept-p 0.9`, then Klusters.
- **Checked:** new test_cnn_tidy (11 checks):
  - residual_outliers equals the C++ on the seeded mixture;
  - every intruder is flagged;
  - chunk pooling;
  - tidy_units' codes;
  - build_children's spurious / outlier children;
  - the command with `--tidy both`: the `.tidy.tsv` adds up, spikes named as their own unit stay, the hierarchy nests.
  - NEGATIVE CONTROLS: under min_spikes and with both tails off nothing is flagged.

  test_cnn (23), test_cnn_curated (39), test_clean (37); gen_stages_doc. Not yet run on a real session.

## [0.95.0] — fiber-cnn --accept-p: confident answers go straight onto their unit

- **`--accept-p P`** (0 is off, the default) and **`--accept-min-n N`** (500). In the hierarchy, one-unit spikes and collisions the net named with p1 >= P, on a unit of at least N spikes, become a child of that unit, not of the collision cluster. In the children table their kinds are `one accepted` and `collision accepted`, and the parent column is the unit. Everything else is as before; the flat stage is unchanged.
- **Where 0.9 / 500 comes from:** the curator's own decisions on 0316 group 7.

  | round | one-unit spikes picked moved onto the unit | all one-unit spikes moved |
  |---|---|---|
  | 2 | 90% | 60% |
  | 4 | 96% | 86% |

  For collisions at p1 >= 0.9 it was 78% and 93%.
- **Checked:** test_cnn_curated (39 checks; 4 new):
  - `accepted()` picks by p1, kind and unit size;
  - `build_children` puts the accepted under their unit, the rest as before;
  - the children table and nesting.
  - NEGATIVE CONTROLS: `--accept-p 0`, and a small unit, accept nothing.

## [0.94.0] — fiber-cnn: overlapping blocks, each detection judged by the net centred nearest it

- **The problem.** fiber-cnn is drift-aware only piecewise. One net per `--block-min` block (30 min) is trained on that block's own spikes, noise and residual bound, and spike times are not a feature. A spike near a block's edge is judged by a net centred up to 15 minutes away, and the judgement jumps at every edge.
- **`--block-step S`** (minutes, below `--block-min`; 0 is the plain tiling, the default):
  - The detections are split into steps of S minutes, and each step's net is trained on the `--block-min` minutes centred on that step. At the recording's ends the window shifts inward so it stays `--block-min` long.
  - Every detection is explained by the net centred nearest it: within half a step, away from the ends.
  - Noise, templates, classes and the residual bound all come from the step's window.
  - The cost is one net per step: `--block-min 30 --block-step 10` trains three times as many.
  - `--blocks` counts steps, and the manifest's `block` is the step.
- **New `block_windows()`:** the geometry, used by `cnn()` and `block_step=`.
- **Checked:** test_cnn_curated (35 checks; 6 new):
  - the plain tiling unchanged;
  - the cores tile the recording;
  - full-length windows, centred, shifted at the ends;
  - each detection within half a step of its net's centre;
  - the command logs the overlap.
  - NEGATIVE CONTROL: without overlap a detection sits up to half a block from its net's centre.

  test_cnn (23; the default is unchanged); gen_stages_doc. Not yet run on a real session.

## [0.93.5] — the cuML t-SNE takes max_iter (cuML 26.6 removed n_iter)

- **The failure:** `fk run 8` (0316 group 8) stopped in fiber-polish's island pass with `TSNE.__init__() got an unexpected keyword argument 'n_iter'`. cuML renamed TSNE's `n_iter` to `max_iter` (deprecated in 25.x) and 26.6, which `fk install gpu` installs for CUDA 13, removed it.
- **The fix:** `fiber_consensus._tsne_fit_cuml` passes `max_iter`, falling back to `n_iter` only for a cuML that rejects `max_iter`. It is used by fiber-consensus and fiber-polish's islands. The openTSNE path is unchanged.
- **Checked:** new test_tsne_cuml_kw (3 checks) with a stand-in cuML.
  - Only `max_iter` (26.6): the old code fails exactly as in the log.
  - Only `n_iter` (older cuML).
  - NEGATIVE CONTROL: a TypeError about another argument is raised, not retried.

## [0.93.4] — fiber-cnn on a curated hierarchy: its children kept, a stale doubtful list ignored

Seen on the second round of 0316 group 7: fiber-cnn run on the curated `fc_cnn_1_h` (`--in fc_cnn_1_h`).
- **A stale doubtful list.** The doubtful list of `fc_cnn_1_h` was written for the ids fiber-cnn gave it. Curation in Klusters merged, split and renumbered, and saved the `.clu` under the same name, so id 236 in the list (a dirty cluster of 53 spikes) now named a curated neuron of 20,153 spikes (68, 67, 558, 206). That neuron was explained like a dirty cluster and was no class.
  - New `fiber_doubtful.fresh()`: an entry counts only while its cluster holds the `n` spikes the list was written with; the rest are named in the log and not treated as doubtful.
  - Used by fiber-cnn and fiber-unmix, the two stages that explain doubtful clusters.
  - On the curated `fc_cnn_1_h`, all 40 of the list's ids still present are stale.
- **The curated children.** fiber-cnn read only the input `.clu`, so its `_h` output gave every kept spike its parent's self child. The children you had built inside each parent (237: 72, 343, their fiber-cnn children, the cut pieces) were gone.
  - Now, when the input stage has a `.clc` that fits its `.clu`, kept and unexplained spikes keep their child, and the new children are numbered above the input's.
  - A `.clc` that does not fit (another length, a child in two parents) is reported and not carried.
- **Checked:** test_cnn_curated (30 checks; 4 new):
  - fresh(): kept, stale, a child entry, a gone cluster;
  - build_children with an input child layer, and without;
  - NEGATIVE CONTROL: a `.clc` with a child in two parents is refused.

  test_cnn (23); test_unmix (47).

## [0.93.3] — fiber-cnn reads an old Klusters merge's dashes in a .cli as no quality

- Klusters before ns-0241 joined every field of merged units with `--`, empty or not. A unit merged from unlabelled ones had a Quality of `--`, `----` and so on (0316 group 7, fc_cnn_1_h: 25 units, up to 32 dashes). `read_cli` now reads a quality of dashes only as none, so `--train-quality` / `--explain-quality` and the curation table see those units as unmarked. A real mark merged with them (`good--`) is still not `good`; ns-0241 stops Klusters writing them, and its next save of the `.cli` drops them.
- **Checked:** test_cnn_curated (26 checks; read_cli with a row of dashes).

## [0.93.2] — fiber-cnn --auto-quality: no marks needed

- **`--auto-quality [green|yellow|orange]`** (`green` when given bare): `--train-dot green --explain-rest`. The green units train and every other unit is explained; nothing has to be marked in Klusters first. A `.cli`, when there is one, still decides: `good` trains, `messy` is explained (overridable with `--train-quality` / `--explain-quality`). Spikes of a non-green unit that the net cannot explain stay in that unit, so a cell that adapts in bursts keeps the spikes the good units do not account for.
- **No `.cli` with the dot on:** `--train-quality` / `--explain-quality` are ignored with a note. Before, the run stopped (0316 group 7, `--train-dot green --train-quality good --explain-quality messy` on fc_xcm). Without the dot they still need the `.cli`.
- **With a `.cli`, the log counts the marks it holds.**
- **Checked:** test_cnn_curated (26 checks). New:
  - `--auto-quality` on a stage with no `.cli`: the green units train, a cluster holding two cells is explained, and the note is logged.
  - NEGATIVE CONTROL: a quality filter with neither a `.cli` nor the dot is still refused.

  gen_stages_doc.

## [0.93.1] — fk install gpu moves a PyTorch of the other CUDA major with the GPU builds

- **The problem (2026-12-04, the RTX 5070 Ti machine).** torch 2.10.0+cu128 pins `cuda-bindings==12.9.4`; the CUDA 13 cuML/cuDF need `cuda-bindings` 13.x. `fk install gpu` moved it to 13.2, breaking torch's pin. Reinstalling torch then moved it back to 12.9.4, breaking `cuda-python`. pip leaves one side broken whichever goes second.
- **Now.** An installed torch (and torchvision, torchaudio) built for the other CUDA major is reinstalled at the same version as this CUDA's build. The index is PyTorch's: `cu130` for CUDA 13; `cu128` for CUDA 12, or `cu126` under a driver older than 12.8. It goes in the SAME `pip install` as the GPU builds (`--extra-index-url`), so the resolver picks one `cuda-bindings` for both. This is what fixed that machine by hand: `pip check` clean and all three checks passing.
  - The CUDA a torch is built for comes from its local tag (`+cu128`, `+cu130`, `+cpu`, `+rocm…`). A PyPI torch has no tag, so it comes from its requirements (`nvidia-*-cu12`, `cuda-toolkit==13`).
  - A CPU or ROCm torch, one already built for this CUDA, and any torch under `--cuda cpu` are left alone.
  - `--no-torch` leaves every torch alone. `--check` names a torch of the other CUDA major and installs nothing.
- **Checked:** test_gpu_install (34 checks; 9 new):
  - the tag, the requirements, and neither;
  - the index tag for 13, 12 and a 12.4 driver;
  - torch and torchvision in the same pip line as cuML, with the cu130 index;
  - `--check` names the torch;
  - NEGATIVE CONTROLS: `--no-torch`, a torch already built for CUDA 13, a CPU torch and no torch move nothing.

  test_profiles; gen_config_doc.

## [0.93.0] — fiber-cnn on a curated stage: the good units train, the messy units are explained

- **Train on the units you trust.** After a pass in Klusters, run fiber-cnn again on the curated stage. Only the good units are classes and set the residual bound; the messy units' spikes are explained like the noise. The units that train or are explained:

  | flag | units |
  |---|---|
  | `--train-dot green` (`yellow`, `orange`) | train: Klusters' quality dot this colour or better |
  | `--train-quality good` | train: the Quality field set in Klusters (the stage's `.cli`) |
  | `--explain-quality messy` | explained: their Quality field |
  | `--train-ids` / `--explain-ids` | train / explained: ids and ranges, `2,5,10-14` |
  | `--explain-rest` | explained: every unit that does not train |

  - A mark wins over the dot: a green unit marked messy is explained, a yellow one marked good trains (a unit whose waveform adapts in bursts reads high on the dot).
  - Units that neither train nor are explained keep their spikes and are no class. With only `--explain-*`, every other unit trains. Doubtful clusters are explained as before.
  - It refuses a unit that both trains and is explained, an id not in the stage, a Quality filter with no `.cli`, and nothing left to train.
- **The dot, as Klusters computes it** (`residual_variance`, a port of klusters' waveformquality.h): the spikes' variance about their per-point median, less the background, over the median's energy. It is measured on up to `--dot-n` (1000) spikes per unit spread over the session, of the method's `.spk` (`--spk`). Thresholds are `--dot-levels` (Klusters' defaults 0.12, 0.27, 0.52). On 0316 group 7 it gives the C++ value to 1e-10 for odd and even spike counts.
- **Output.** In the hierarchy, the messy units' spikes the net names go under the collision cluster, a child per kind and unit; the rest stay in their messy cluster. New `<base>.cnn.<method>.<g>.<out>.curation.tsv`: each unit's role, spikes, dot, colour and mark. The log lists the largest units that do not train.
- **On 0316 group 7 (fc_xcm):** 28 of the 59 units fiber-clean kept are green, holding 113,436 of their 118,764 spikes. 13 doubtful clusters are green too (8,691 spikes; cut pieces such as 72's).
- **Checked:** new test_cnn_curated (24 checks):
  - the dot (clean, two cells, under 30 spikes, the formula, the colours);
  - read_cli;
  - curation's choices and refusals;
  - `--train-dot` through the command (the table against cluster_dots);
  - a run on marks: two classes, the messy unit's spikes 94 % named as the unit they were cut from, the good and unmarked units keep every spike, the hierarchy.
  - NEGATIVE CONTROL: the unmarked unit is no class; its noise spikes are named 0 % of the time.

  test_cnn unchanged; gen_stages_doc.

## [0.92.1] — the shipped yamls caught up: fiber-cnn step, FK_AUTO_TUNE, the manifold profile's home

- **fiber-cnn in the shipped plans.** A commented step `cnn` (`fiber-cnn`, `fc_xcm` → `fc_cnn`, `one-as: units`) beside `unmix`, as a branch on the same rows. It is commented because it needs fiber-kit[cnn]. It appears in:
  - plans/12-collisions.yaml (and its header);
  - fiber-kit-exp.yaml, so fiber-kit-best.yaml and fiber-kit-klusters.yaml, which copy its plan;
  - fiber-kit.yaml, beside its commented unmix.

  The plans parse as before: `fk list --plan` gives the same steps.
- **`FK_AUTO_TUNE` in fiber-kit-klusters-manifold.yaml**, the one shipped profile without it (here it would set FK_MANIFOLD_JOBS).
- **The manifold profile's header** said `fk install klusters-plugin` copies it next to the descriptor; since 0.88.4 it goes in `plugins/fiber-kit-configs/`.
- **Checked:** gen_best_profile and gen_config_doc checks, test_profiles, test_klusters_contract, `fk list --plan` on the four plans.

## [0.92.0] — FK_AUTO_TUNE: the performance knobs from the machine

- **New knob `FK_AUTO_TUNE: off | on | report`** (default off, so an unedited config is used as written). With `on`, the worker and thread knobs are set from this machine's cores and memory, over fiber-kit.yaml's values:
  - Sources: the record `fk install gpu` wrote for this host, or a probe when there is none.
  - Cores: the usable CPUs, capped by a cgroup quota.
  - Memory: the usable RAM, capped by a cgroup limit.

  | knob | value |
  |---|---|
  | `FK_SESSION_JOBS` | 0: the stage's own cap by cores and MemAvailable |
  | `FK_REFINE_CHUNK_JOBS` | min(cores, RAM / `FK_SESSION_JOB_MEM_GIB`) |
  | `FK_REFINE_AB_JOBS` | cores |
  | `FK_POLISH_JOBS` | min(cores, RAM / 1 GiB) |
  | `FK_STOCH_JOBS` | min(cores, RAM / 1 GiB) |
  | `FK_CONSENSUS_WORKERS` | 0 |
  | `FK_CONSENSUS_JOBS` | 1 |
  | `FK_MANIFOLD_JOBS` | 0 |

  - Every one of these only sets how much runs at once (the stages give the same result for any value), so a sort does not change with the machine, only its speed and memory.
  - An exported FK_* variable or a CLI flag still wins.
  - `report` logs what `on` would set and changes nothing.
  - It applies in the runner's export of the yaml (logged once per run) and in `config.load_global_config`, so a stage called directly sees the same values.
- **Rename:** the record's path override is now `FIBER_KIT_MACHINE_FILE` (was `FK_MACHINE_FILE` in 0.91.0's patch). It is an environment path, not a config knob, and every FK_* the code reads must be a listed knob.
- **Checked.** test_auto_tune (16 checks):
  - the mode words; the values for small and large machines and the job-memory knob;
  - this host's record (quota and cgroup limit applied), another host's record not used;
  - off / on / report; an exported variable kept; NEGATIVE CONTROL: knobs outside the list untouched;
  - `load_global_config` / `knob_value`; the runner's export block with and without the knob.

  test_knobs, test_runner_knobs, test_profiles, test_contract, test_config_editor, gen_config_doc and gen_best_profile checks pass.

## [0.91.0] — fk install gpu records the machine: GPU, RAM limit, cores

- **New: the machine record.** After installing and checking, `fk install gpu` records the machine in `<XDG config>/fiber-kit/machine-<host>.yaml` (one file per host, so a shared home keeps both machines; `$FIBER_KIT_MACHINE_FILE` overrides). It holds:
  - the GPU(s) from `nvidia-smi --query-gpu`: name, memory, compute capability, driver;
  - the driver's CUDA version and the builds chosen;
  - the versions of the GPU packages (and pandas, numpy) and each library's check;
  - system RAM: installed, plus a cgroup memory limit below it (`usable_mib` is the smaller);
  - cores: logical, physical (per socket), this process's affinity (`usable`), and a cgroup CPU quota.
- **New `fk install gpu --check`.** It installs nothing: it checks the libraries, records the machine again, and lists what changed since the last record (a new driver, a package another install moved).
- **For dispatch.** `fiber_kit.gpu_install.read_record()` returns the record. Nothing reads it yet; the next step is the `--jobs` / worker defaults (cores, RAM per worker).
- **Checked.** test_gpu_install (25 checks):
  - the GPU query; RAM with and without a cgroup limit (`max` and a huge value are no limit);
  - physical cores from a 2-socket cpuinfo; a CPU quota (fake `/proc` and `/sys`);
  - the record written and read back; `changes()` lists a new driver but not the date;
  - the per-host default path;
  - `fk install gpu --check` with a fake nvidia-smi records the card and installs nothing, and a second run lists the driver change.

## [0.90.2] — fiber-cnn: no GPU memory reserved up front; the card named

- **No preallocation.** JAX reserves 75% of the GPU's memory at its first use: 12 GB of an RTX 5070 Ti, 72 GB of an RTX PRO 6000. fiber-cnn needs a few hundred MB, so a CuPy stage of another run on the same card was left short. fiber-cnn now sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` before JAX is imported, unless the caller set it.
- **The card named.** The startup line says which card JAX runs on (`JAX on GPU 0: NVIDIA RTX PRO 6000 Blackwell ...`, or `CPU`).
- **Checked.** test_cnn (23 checks):
  - in a fresh interpreter the variable is `false` by default and a caller's `true` is kept;
  - the device line for a GPU and for the CPU.

## [0.90.1] — fk install gpu: hold pandas / numpy / packaging at their installed major

- **Fixed:** `fk install gpu` upgraded pandas 2 → 3.0.6 in an Anaconda base environment (2026-12-04), breaking streamlit and mufasa, which pin pandas < 3. cuML 26.8 and newer pull cuDF 26.8+, which wants pandas ≥ 3.0 (26.6 and older take pandas 2.0–2.3).
- The pip line now holds the installed major version of pandas, numpy and packaging (`pandas<3`, `numpy<3`, ...). pip then picks the newest cuML that fits instead of moving pandas. `--no-hold` lets pip move them.
- Checked:
  - `pip install --dry-run "cuml-cu13>=25.10" "pandas<3" "numpy<3"` resolves to cuml-cu13 26.6.0, cudf-cu13 26.6.0 and pandas 2.3.3; without the hold, cuml-cu13 26.10.0 and pandas 3.0.6.
  - test_gpu_install (15 checks): the holds for what is installed, the hold on the pip line, `--no-hold`.
- Repair of an environment the earlier version changed: `pip install "pandas>=2.2,<3" "packaging<26" "cuml-cu13>=25.10,<26.8"`.

## [0.90.0] — fk install gpu: the GPU builds that match the driver; cuML for CUDA 13

- **New `fk install gpu [--cuda auto|13|12|cpu] [--only cupy,cnn,consensus] [--dry-run]`.** pip extras cannot look at the hardware, so this reads the highest CUDA version the driver supports from `nvidia-smi` and pip-installs the matching builds into the running interpreter's environment:

  | part | used by | CUDA 13 | CUDA 12 |
  |---|---|---|---|
  | `cupy` | the `--gpu` kernels | `cupy-cuda13x>=14.0` | `cupy-cuda12x>=12.0` |
  | `cnn` | fiber-cnn | `jax[cuda13]>=0.7` + optax | `jax[cuda12]` + optax |
  | `consensus` | fiber-consensus t-SNE | `cuml-cu13>=25.10` | `cuml-cu12>=25.10` |

  - A driver newer than CUDA 13 takes the CUDA 13 builds. With no driver, or one older than 12, only the CPU JAX is installed.
  - Installed builds for the other CUDA version are uninstalled first: two CuPy builds break each other, and two JAX CUDA plugins compete.
  - Afterwards each library is imported in a fresh interpreter and must see the GPU.
  - `--dry-run` prints the (shell-quoted) pip commands and installs nothing. fiber-cnn's missing-JAX message points to it.
- **New extras `consensus-gpu` = `cuml-cu13>=25.10` and `consensus-gpu-cuda12` = `cuml-cu12>=25.10`.** cuML has been on PyPI since 25.10, so the `--extra-index-url` note is gone. The `FK_CONSENSUS_TSNE_BACKEND` help (exp, best, klusters; docs/config.md) names them. With 0.89.1's `gpu` and `cnn-gpu`, every GPU extra now has a CUDA 13 default and a `-cuda12` variant.
- **Checked.** test_gpu_install (12 checks):
  - nvidia-smi parsing; the version → build mapping (13, 14 → 13; 12.8 → 12; 11, none → CPU);
  - clash removal, with a negative control: a matching build and an unrelated package are not removed;
  - `fk install gpu -n` with a fake nvidia-smi (13.0, 12.4, none);
  - an unknown part and an unknown CUDA version refused;
  - the install path (uninstall, install, then a check per part) and its stop at a failing pip.

  `pip install --dry-run "cuml-cu13>=25.10"` resolves from PyPI to cuml-cu13 26.10.0 with cupy-cuda13x 14.2.0. The gen_best_profile and gen_config_doc checks pass.

## [0.89.3] — fiber-cnn: a .res out of time order

- **Fixed:** fiber-cnn stopped with "res must be sorted by time" on a `.res` that a realign had left a few rows out of order (g7 of 0316, 2026-12-04). It now works in time order and gives the answer back in the `.res` row order, as fiber-unmix does.
- Checked: test_cnn. 20 swapped neighbour rows give the same kinds, units, offsets, residuals and blocks, row for row.

## [0.89.2] — fiber-cnn: the explained spikes as children of a collision cluster

- **New `--children 1` (the default).** fiber-cnn also writes the stage as a hierarchy under `<out>_h` (`.clu`/`.clc`/`.clp`).
  - Every explained detection (one, collision, shadow) goes under ONE new collision cluster (the highest cluster id + 1).
  - Within it, one child per kind and unit: the one-unit spikes named for unit k, and the collisions whose first unit (the one on the detection) is k. The shadows are one child.
  - Kept and unexplained spikes keep their cluster as their self child.
  - In Klusters each child can be moved onto the unit it names, or left.
  - `<base>.cnn.<method>.<g>.<out>_h.children.tsv` lists the children (id, parent, kind, unit, spikes).
  - Numbering as fiber-unmix-children (self child p + 10000, others 20000 and up). Cluster ids of 9999 and above refuse, as there.
  - The flat `.clu` is written as before; `--children 0` writes only that. The plan editor has the parameter.
- **Checked.** test_cnn (20 checks):
  - in-process, every explained detection and nothing else under the new parent;
  - kept and unexplained rows keep their self child;
  - one child per kind and unit plus the shadows, each holding exactly its rows;
  - nesting and the `.clp`;
  - the command writes the same triple and a children table that matches.

## [0.89.1] — GPU extras for CUDA 13

- **`gpu` now installs `cupy-cuda13x>=14.0`**, for a CUDA 13 driver. `gpu-cuda12` is the old `cupy-cuda12x>=12.0`, for a CUDA 12 driver.
- **fiber-cnn extras:** `cnn` (JAX + optax, CPU), `cnn-gpu` (`jax[cuda13]>=0.7`), and `cnn-gpu-cuda12` (`jax[cuda12]`). fiber-cnn's missing-JAX message, the runner, docs/stages.md and the README name them.
- **Checked:** `pip install --dry-run` resolves `.[cnn-gpu]` to jax 0.12.1 with `jax-cuda13-plugin`, and `.[gpu]` to `cupy-cuda13x` 14.2.0 (Python 3.13, x86_64).

## [0.89.0] — fiber-cnn: the noise cluster explained by a per-block CNN, checked by the residual

- **New stage `fiber-cnn`** (post stage, plannable, not in `all`). It answers fiber-unmix's question: which kept units, at which lags, make up each detection in the noise and doubtful clusters. The answer comes from a small 1-D CNN trained per block (`--block-min`, default 30) on sums of the block's own clean spikes: real noise windows, 0–3 PC-denoised clean spikes at random lags with sub-sample shifts and ×0.8–1.15 amplitude, too-small clusters as unlabelled spikes. The net is conv 7, then 8 dilated residual blocks, then 1×1 conv, with a per-sample, per-class output.
- **Residual check.** An answer counts only when subtracting the named classes' templates (net's sub-sample time, gain 0.6–1.6) leaves a residual within the `--resid-q` quantile of what the same check leaves on kept spikes of the block. Kinds: one, collision, shadow, unexplained. The `.clu` is like fiber-unmix's: `--one-as cluster|units|assign`, `--collision-as unit|cluster`, kept spikes never moved. The manifest `<base>.cnn.<method>.<g>.<out>.tsv` lists up to three units with offsets and probabilities per row, `n_net` (units named before the check), the residual and the block's bound. Units at least `--equiv-cos` (0.97) alike are one class, named as the largest. No `.eap`/`.spkc` yet.
- **Install.** It needs `fiber-kit[cnn]` (JAX + optax, a new optional extra). With `jax[cuda13]` (`jax[cuda12]` on a CUDA 12 driver) it trains on the GPU. Without JAX it stops with the install line.
- **Reference (0312 group 8, minutes 186–196, 16 classes from 18 units; analysis/cnn-collision).** Spikes were added at known times, and fiber-unmix ran on the same rows (its second unit counted for every kind but unexplained). Both the stage and unmix train on or fit the block itself.

  | | added spikes | stage: pairs both found | stage: extra unit named | unmix: pairs both found | unmix: extra unit named |
  |---|---|---|---|---|---|
  | pairs | denoised | 72.0% | 18.5% | 54.2% | 31.6% |
  | pairs | raw (their own noise added) | 49.2% | 18.6% | 43.4% | 42.5% |

  - Single known spikes: 79.9% (unmix 87.0%).
  - A never-seen unit's spike alone named as a known unit: 51–60% (unmix 90%; the net without the check about 70%).
  - Noise detections: 0% (unmix 0.2–0.7%).
  - One block took 13–22 min to train on 2 CPU cores.
  - The open-set rate is why `--one-as cluster` (one new cluster to review) is the default.
- **Wiring.** `fiber-pipeline` (POST_STAGES, `fiber_cnn`, the tag default `<in>_cnn`), `stages.py` (registry and `--in`/`--out`/`--method` aliases), the plan editor's parameters, `docs/stages.md`, the README stage table.
- **Checked.** test_cnn, on test_unmix's synthetic group in one block (width 32, 800 steps):
  - one-unit rows 98.7% the right unit; collisions 84.2% both units, 0% a wrong first unit;
  - D (no class) alone 0% named;
  - the residual check rejects 100% of D's spikes with the closest unit forced on them, and passes 94% of kept spikes with their own;
  - NEGATIVE CONTROL: noise-only detections 0%;
  - kept rows untouched; the command writes `relabel()`'s `.clu` and a full manifest.

  test_stage_table, test_contract, gen_stages_doc and gen_config_doc checks pass.

## [0.88.4] — fk install klusters-plugin: the profiles out of the descriptor folder

- **Fixed:** `fk install klusters-plugin` put `fiber-kit-klusters.yaml` and `fiber-kit-klusters-manifold.yaml` in Klusters' descriptor folder. Since Klusters reads YAML descriptors (neurosuite-3, 2026-11-30) it reads every `*.yaml` there as one, so both were listed as `not loaded: no program name`. The profiles now go in `plugins/fiber-kit-configs/`, next to `plugins/descriptions/`, and the descriptors' `config` default points there.
- **Upgrade:** a profile an older install left in the descriptor folder is moved over, edits kept; when the new folder already holds one, the old copy is removed if it is the same or the shipped text, else renamed `<name>.old`. A descriptor an older install wrote (only its config paths differ) is rewritten without `--force`. The XML descriptors of fiber-kit before 0.80.0 are removed as before.
- Checked: test_profiles (the descriptor folder holds the two descriptors only; an old layout with an edited profile, a shipped one and another plugin's descriptor upgrades, the other descriptor kept), test_klusters_contract.

## [0.88.3] — fiber-unmix: spawned workers (a forked one could hang)

- **Fixed:** with `--jobs` > 1 (the default 0 = one per block) fiber-unmix FORKED its block workers. Under Anaconda's NumPy (MKL with Intel OpenMP, not fork-safe) a worker forked after the parent had run threaded BLAS could hang for good at zero CPU: g6 of 0316, 2026-12-04, three workers stuck in the first block. The workers are now **spawned**: each starts a fresh interpreter, gets the block parameters pickled once and reopens the `.fil` read-only by its file name. `--start-method spawn|forkserver|fork` (a plan's `params: {start_method: fork}`) chooses; the result does not depend on it.
- `fiber_deconv.memmap_reader` returns a `MemmapReader` (the same reads as before) that pickles a file-backed memmap as its file name, dtype, offset and shape, never its data.
- Checked: test_unmix with a file-backed `.fil`, spawned and forked workers, each equal to the serial run; the pickled reader is under 4 KiB.

## [0.88.2] — `fk list profiles`

- **New `fk list profiles`** (also `fk list profile`): the shipped config profiles with their descriptions (the tagline of each file), knob and plan-step counts, and which one `./fiber-kit.yaml` is; `--names` prints the short names. The same listing as `fk list config`, which stays. Shell completion offers `profiles`, and `fk run --profile` completes from it.
- "1 step" instead of "1 steps" in the listing (klusters-manifold).

## [0.88.1] — fiber-session-multishank: audit fixes

- **Fixed (merge):** a run of spikes chained within `--tol-ms` across groups kept ONE spike in all, so two real spikes of one shank close together, or a busy stretch chained over several units, lost spikes. Now a spike is dropped only as a copy of a LARGER spike on ANOTHER group within the tolerance (strongest first); two spikes of one group are never merged.
- **Fixed (YAML):** with the list items at the same indent as `channelGroups:` (`- channels:` under it) the entry went in FIRST, renumbering every group; the check only counted groups. The item indent is now read from the first item, the entry written at it, and the edit kept only when the YAML reads back as the old groups unchanged plus the new one last (the backup is made only then). A flow-style list is refused.
- The `.spk` is written in place (no second copy on disk and in memory); a source `.pca` whose channel count is not its group's is not stacked (a fitted basis instead); the `.tsv` is written in one call.
- Checked on the synthetic two-group session: the merge example (two group-1 spikes 3 samples apart and a group-2 copy between them: both kept, the copy dropped), the same-indent YAML, the `.spk` against the `.fil` windows and each group's transform, the `.fet` time column, fiber-session to the end.

## [0.88.0] — fiber-session-multishank: several shanks sorted as one new spike group

- **New `fiber-session-multishank <session> --groups 6,7 [--method M] [-- <fiber-session args>]`:** builds a super group from the chosen spike groups and runs fiber-session on it. A unit between two shanks reaches the neighbour at up to about a third of its amplitude (0312 probe 0, `claude/inter-shank-derivative-2026-12-03.md`); sorted shank by shank that footprint is unused.
  - **The group:** a new `spikeDetection.channelGroups` entry above the highest (text edit, comments kept, backup `<yaml>.pre-multishank`, re-read and checked; a group with the same channels is reused): the channels in the order given, the shared `nSamples` / `peakSampleIndex` / `nFeatures`, `probeId`, and the groups' `sdiffPairs` side by side (order 5 / 6; an order 4 partner map does not combine, the entry then has none).
  - **`.res.<N>`:** the groups' times merged; one event on two groups within `--tol-ms` 0.3 is one spike (the larger trough kept); `<base>.multishank.<N>.tsv` maps rows to their source.
  - **`.spk.<v>.<N>`** (standard and the method's waveform space by default) cut from the `.fil`, each group's own stderiv transform on its block; **`.pca` / `.fet`** from the groups' bases stacked by channel block, or fitted when a group has none.
- Checked on a synthetic two-group session (merge of planted copies, the YAML entry, fiber-session and its end-of-run re-extraction with the combined pattern); not run on a real session.

## [0.87.8] — fiber-polish: the whole pool goes through the rkk, in batches by peak channel

- **Changed:** fiber-polish's pool (stripped spikes, small clusters, the noise cluster and the previous residue) ran one rkk on a random sample of `FK_POLISH_POOL_CAP` (30,000) spikes and left every other pool spike in the residue cluster. On 0312 g8 that residue held 125,781 spikes (15.4 %). Now (`FK_POLISH_POOL_BATCH channel`, new) a pool larger than the cap goes through whole, in batches of at most the cap, ordered by each spike's peak channel and then time, so a cell's spikes stay in one batch or few; a cell's pieces from two batches are two clusters, for the island / merge rounds to join. `time` batches in time order; `sample` is the former behaviour. One rkk over the whole pool is out of reach: its time grows faster than the pool (15 s at 12,500 spikes, 92 s at 25,000, 50,000 unfinished after 8 minutes).
- On the 0312 g8 slice with the cap at 5,000 against its 25,000-spike pool (the full session's pool is several times its cap), loops only: the residue 22,327 -> 143 spikes; of the 22,327 spikes the sample had left in it, 40 % end in a good cluster (>= 50 spikes, residual variance <= 1.5 x noise on every channel) by channel, 18 % by time, 48 % with one rkk over the pool, 0 % split at random (the negative control); the receiving clusters' ISIs under 2 ms: median 0 %, 90th percentile 0.16 % (by time 0.37 %). The same run, 53 s against 28 s for the sample. With a pool within the cap nothing changes. Not run on the full session.
- Tests: `test_polish.py` (a pool of 115 over a cap of 25 runs whole in 5 batches by channel and by time, with no residue; sample runs one batch of 25 and leaves the rest; an unknown mode is refused).

## [0.87.7] — the remaining shift loops vectorised

- **Faster, the same scores:** every remaining best-over-shift template comparison computes all its shifts at once (`fiber_lib.roll_stack`, one gather instead of a Python loop of `np.roll`): fiber-refine's `_ncorr`, `_match` and `_tmpl_scores`; fiber-consolidate's twin gate, now one matrix over every pair (`fiber_refine._ncorr_matrix`, instead of `_ncorr` per pair: 100 templates 0.8 s -> 4 ms); fiber-residual-merge's `best_lag`; `fiber_geometry.ci_xcorr_score`; fiber-lowmix's `best_match` (250 units 16 -> 4 ms). The shifts stay circular where they were (a separate question); the first best on a tie is kept as the loops kept it.
- `fiber_lib.wcos_cross` (0.87.6) takes one BLAS product each way instead of `einsum`: 250 x 250 templates 118 -> 27 ms, the same scores.
- fiber-xcorr-merge's full-window `roll_cos_matrix` / `roll_cos_row` (`FK_XCM_WINDOW_MS 0`) keep their loop over shifts: each pass is already one product over all templates, and one product over all shifts measured no faster.
- Test: `test_vec_xcorr.py` (each function against a copy of the loop it replaced, within 1e-12; ties).

## [0.87.6] — windowed, non-circular template cosine: ±6 samples under a Hamming window

- **Changed (fiber-recluster):** the windowed waveform xcorr (piece checks, grouping of messy clusters, the nearest good clusters of the collision ranking) shifts up to `--xcorr-shift` **6** samples (4 before) and never wraps: the other template's window is cut at peak + shift from its own samples (`fiber_lib.wcos_bank` / `wcos_cross` / `wcos_matrix` / `wcos_row`) instead of `np.roll`ing the whole record, and the shift is cut so the window stays inside the record (the half-width first). DC is still the record's per-channel mean, so where the window stays inside the record the score is the former one exactly (test: 7.8e-16) and `--xcorr-thr 0.98` / `--group-thr 0.95` stand. The collision ranking's least-squares fit shifts its templates with zeros shifted in (`_shift0`) instead of `np.roll`.
- **Faster:** the xcorr is one batched product over all templates and shifts: on the 0312 g8 slice (one process) 26 s -> under 2 s of the stage's 123 s -> 95 s; the rest is KiloKlustaKwik.
- On the slice at shift 4 the labels are 99.3 % the old ones (ARI 0.999): the collision cluster's fit (2,809 -> 3,353 spikes) and ties. At shift 6: 109 good clusters (107 at 4), 85.7 % of spikes in a good cluster (84.4 %), spikes moved into an existing cluster 1.06 of their own median's misfit (1.06; a random cluster 1.95).
- **Changed (fiber-xcorr-merge):** the template cosine is taken under Klusters' Hamming correlation window, ±`FK_XCM_WINDOW_MS` (new, 0.3 ms) around the peak, over the same non-circular shifts, `FK_XCM_SHIFT` 6 (4) in every profile; `FK_XCM_WINDOW_MS 0` is the former full-window cosine with `np.roll`'s circular shift. On the slice after fiber-recluster, at the profiles' cos 0.94: 37 merges against 30, the absorbed sets' misfit to their host 1.20 against 1.19 (median; a random host 2.3-2.7), the merged clusters' ISIs < 2 ms up by 0.038 against 0.012 percentage points. The 0.94 was tuned on the full-window cosine and has not been re-tuned.
- `tools/gen_config_doc.py` lists FK_PREFIX (0.87.2) and FK_KK_BIN (0.87.0) as the runner's: its `--check` had failed on them since.
- Tests: `test_wcos.py` (the former score inside the record; no wrap where `np.roll` would carry the far end onto the peak; a copy 5 samples later matches at ±6 and not at ±4; xcorr-merge's dispatch; recluster's functions; `_shift0`), `test_recluster.py` (its xcorr settings).

## [0.87.5] — the GPU backend on by default, numpy where it cannot run

- **Changed:** `fiber_kit.backend` uses the GPU by default: with `FIBER_KIT_GPU` unset (or `auto`) the stages that have GPU kernels (fiber-session's realign/whiten, fiber-refine, fiber-tracer's residuals, fiber-polish's pair scores, fiber-manifold's matched filter, ...) run them on CuPy whenever CuPy imports and sees a device, and on numpy otherwise -- no CuPy, no driver, no device: never an error. `FIBER_KIT_GPU=0` (`off`/`false`/`no`) keeps a run on numpy; `1` asks for the GPU as before; `fiber-session --gpu` / `fiber-refine --gpu` still ask for it under `FIBER_KIT_GPU=0`, and both print the backend in their header whenever it is on.
- **Fork:** a worker FORKED from a process that opened CUDA stays on numpy (CUDA does not survive a fork; it would have failed, not fallen back): the stages that fork workers (fiber-clean, fiber-recluster, fiber-unmix, morpho-localize) run them on the CPU. Spawned workers detect for themselves. fiber-manifold, which forks its units only when the backend is off, now runs them serially on the GPU where there is one (`FIBER_KIT_GPU=0` for the processes).
- The GPU path is compared with numpy by `test/verify_optimizations.py --gpu` on a machine with a device; not run here (no CUDA).
- `test/run_all.py` pins `FIBER_KIT_GPU=0` unless it is set: the tests compare against numpy, some bit for bit.
- Test: `test_backend.py` (a stand-in `cupy`: the default, the variable's values, no CuPy / no device / no driver, `use_gpu`, a forked child of a CUDA parent and of one that never opened CUDA).

## [0.87.4] — fiber-kit.yaml: the main line is polish -> recluster -> merge-rc

- **Plan (a trial):** `fiber-kit.yaml`'s main line is flag -> flag-collisions -> session -> polish -> recluster (fc_polish -> fc_rc) -> merge-rc (fc_rc -> fc_rc_xcm); the first merge goes too (0.87.3 had dropped clean and unmix and kept it). The PCA branch, unchanged, now comes last, so `fk run <g> --from polish --to merge-rc` runs the main line alone. clean, merge and unmix stay in the file, commented. The polish residue (123,555 spikes on 0312 g8) is an ordinary cluster: above recluster's `max-size`, a candidate of merge-rc. Not measured against a curation. Step ids: merge-rc is now fiber-xcorr-merge-1, merge-pca fiber-xcorr-merge-2.
- Docs: `docs/pipeline.md`, `docs/stages.md`.
- Tests: `test_plan_steps.py`, `test_profiles.py` (the step order, recluster on fc_polish, the branch last as in exp).

## [0.87.3] — fiber-kit.yaml: no clean and no unmix on the main line; recluster reads the merge

- **Plan (a trial):** the main line of `fiber-kit.yaml` is now flag -> flag-collisions -> session -> polish -> merge (fc_polish -> fc_xcm) -> ... -> recluster (fc_xcm -> fc_rc) -> merge-rc. `clean` and `unmix` are kept in the file, commented, with how to restore them; the PCA branch (polish-pca, clean-pca, merge-pca, unmix-pca) is unchanged. Why: on 0312 g8 (stderiv_C5_D34) clean left 473,219 spikes in doubtful clusters (cut 220,101, dirty 127,545, the polish residue 123,555, small 2,018) and fiber-unmix, `--one-as cluster` by default, put every one-unit detection among them into one new cluster.
- What changes with it: no doubtful list reaches the merge, so every cluster is a merge candidate, the polish residue (cluster 2223, 123,555 spikes on g8) included; the residue is above recluster's `max-size` and is not reclustered. Not measured against a curation.
- Docs: `docs/pipeline.md` (a paragraph after the collision-plan table; the other profiles keep that plan), `docs/stages.md` (fiber-recluster).
- Tests: `test_plan_steps.py` (the step names, merge on fc_polish, recluster on fc_xcm), `test_profiles.py` (the default profile is the collision plan without those two steps, then recluster and merge-rc).

## [0.87.2] — fk run / fiber-pipeline --prefix: keep runs of one plan apart

- **Added:** `--prefix P` on `fk run` and `fiber-pipeline` (exported as `$FK_PREFIX`; plans only): P goes before every stage tag the plan writes -- each step's `out:`, and each `in:` / `units:` / `cpos:` / `drift:` that names one (`plan_steps.apply_prefix`, applied in `runner_rows`, so the runner's preflight and `--final-clu` see the prefixed names). `fk run 8 --prefix test1_` writes test1_fc_session ... test1_fc_rc_xcm. A tag no step writes keeps its name (an outside input); `spk:` names a waveform space and is not a tag. `fk list --prefix P` shows the tags a prefixed run uses. A prefix must fit a file name (letters, digits, `.`, `_`, `-`). Shared between runs still: the artifact mask, and the `.res`/`.spk`/`.fet` fiber-session's end-of-run realign rewrites (separate folders or `FK_SESSION_REALIGN=off` for that).
- Test: `test_plan_steps.py` (prefix rules, the runner rows with and without `$FK_PREFIX`, a bad prefix refused).

## [0.87.1] — fiber-kit.yaml: the plan ends with fiber-recluster and a second xcorr merge

- **Plan:** `fiber-kit.yaml`'s embedded plan ends, after the PCA branch, with `recluster` (fiber-recluster, fc_unmix -> fc_rc; its flags written out in the step, KiloKlustaKwik's classic pass with `kk-max-iter: 80` -- on 0312 g8 the same labels as the binary's 500, 63 s instead of 314 on the slice) and `merge-rc` (a second fiber-xcorr-merge, fc_rc -> fc_rc_xcm). Both write `.clu/.clc/.clp`: fiber-recluster a child per recluster piece, the merge carrying it. fiber-recluster reads the main line's flat fc_unmix rather than fc_unmix_h, whose children put unmix-explained detections (mostly collisions) under the units, which a waveform recluster would cut out again. `fiber-kit-exp.yaml` and `fiber-kit-best.yaml` are unchanged.
- Run through `fiber-pipeline --plan` on the 0312 g8 slice (the unmix output -> recluster -> merge, about 30 s, KiloKlustaKwik_cpu): both triples load, nest and agree with their `.clu`; the merge took 487 parents to 484 over the same 488 children. On stage X, each folded piece is a child of its own under the cluster it went into.
- Tests: `test_plan_steps.py` and `test_profiles.py` expect the two steps (the default profile is the collision plan plus them).

## [0.87.0] — fiber-recluster: Klusters' Recluster Against References as a stage, in rounds

- **Added:** `fiber-recluster`, Klusters' Recluster Against References (`Data::createFeatureFileAgainst` / `integrateReclusteredClusters(.., against)`) as a post stage, on every cluster of 100–5,000 spikes (`--max-size`; larger ones are left to the core and noise strips), or `--clusters`, or `--doubtful`, in rounds. References: 3 drawn at random among the good clusters that overlap the mixed one (>= 5 % of its spikes' nearest-cluster votes, Mahalanobis). **Good:** >= 50 spikes (`--good-min-n`) and a residual variance around the median waveform <= 1.5 × the noise on every channel (`--good-resid`; standard `.spk`, noise from the window's edge samples as Klusters' quality dot, per channel), on the labels at the start of each round -- on 0312 g8 stage X, 85 % of the clusters not on the doubtful list and 23 % of the doubtful ones; `--ref-pick nearest`, `--pairs` by hand. The pool is Klusters' (the mixed cluster whole, each reference up to max(1000, 3 × the mixed cluster) spikes inside its time span); KlustaKwik 2..12 on every feature column, time last, in KiloKlustaKwik's classic pass (below). **The references come out as they went in.** The largest piece keeps the id; pieces under 25 spikes become one doubtful `small` cluster per mixed cluster; every other piece is checked by a **windowed waveform xcorr** (median waveforms on the standard `.spk`, best cosine over ±4 samples under the Hamming correlation window ±0.3 ms, >= 0.98, refractory CCG veto): matching its own cluster's kept part or another new cluster it joins it; matching a good existing cluster (a reference or any other) it is **folded into it** after every check of the round (`--fold`, default; `--no-fold`: it stays, reported, doubtful `cut`); matching none it stays. **Messy clusters (not good) are grouped** before each round: pairs at a windowed xcorr >= 0.95 (`--group-thr`), best first, join while both groups are under ~300 spikes (`--group-size`), and each group is reclustered as one cluster, its kept part folded into a good cluster it matches; each later round (`--rounds 2`) takes what the one before touched that is still messy, and a last pass only groups. At the end every cluster made and every group is doubtful: `cut` when good, `small` under 50 spikes, `dirty` otherwise. **The pool is capped** at 6,000 spikes (`--pool-max`): past it each reference's share is cut evenly below Klusters' cap; uncapped, one KiloKlustaKwik pass on ~16,000 spikes took 158 s, another over 18 minutes. Kept parts are checked too, report only. Writes `.clu` + `.clc` + `.clp` (`<in>_recluster`; a child per (input child, recluster piece), so a folded piece is a child of its own under the cluster it went into; `--no-emit-hierarchy`: the `.clu` only), `.recluster.<method>.<g>.<out>.tsv` and the doubtful list. Plannable (POST_STAGES), with a plan-editor entry.
- **Collisions:** after the rounds, the spikes still in a messy cluster (every round: `--collision-min-rounds`) are fitted to their own cluster's median and its 5 nearest good clusters' and ranked by the residual left at their centre (Hamming ±0.3 ms, in noise units); those at or above the 0.99 quantile of the same score on spikes of good clusters (`--collision-q`) go to one collision cluster, doubtful kind `collision` (new in `fiber_doubtful.KINDS`), which fiber-unmix explains against the good clusters; every candidate ranked in `.collisions.<method>.<g>.<out>.tsv`. Synthetic centred collisions on 0312 g8: recall 31 % at the 1 % threshold (46 % for a partner >= 0.6×), AUC 0.91. On the slice: 3,208 of 16,848 candidates to the collision cluster, no source cluster flagged whole; a second good template explains a median 23 % of their single-fit residual against 14 % below the threshold and 10 % for clean spikes.
- **Sorter:** `--sorter kk` (default, Klusters' KiloKlustaKwik on the space's features) or `--sorter rkk` (fiber-session's fine splitter, `_rkk_realign`: fiber-kit's CEM with a noise cluster on 6 PCs of the masked waveforms, each cluster realigned to its own median, re-clustered twice; its reserve a piece of its own). A mixed cluster's small pieces, together, are judged by the xcorr once they reach 25 spikes. The stage ends with a summary (time per round; pieces and spikes by outcome; spikes that changed cluster; good and messy clusters before and after). The templates and the residual variance are on the standard `.spk` (the thresholds' windows).
- **KiloKlustaKwik mode:** the classic two-phase pass by default (`--kk-chunk-min classic`, `-ChunkMinutes 0`); `one` = one chunk of the chunked pass, `sorter` = no flag (the binary's default, 7-minute chunks in neurosuite-3 main, which is also Klusters' default preference). **Speed:** `-MaxPossibleClusters` is passed as `--max-clusters + 3` (`--kk-max-possible`; KiloKlustaKwik sizes every array by it, 500 by default, and clears them on each split try; splits stop at `-MaxClusters`, so it never binds): the same labels on 16 pools and on the whole slice, 2.0–2.8× faster per pool, the slice 451 → 314 s. Of those, 286 s were one pool whose K=3/K=4 starts cycle (one cluster, split, deleted) to `-MaxIter` 500, which also caps every sub-CEM of a split try; `--kk-max-iter 50` (off by default) takes the slice to 58 s with 4.8 % of the spikes labelled differently and the same quality (83.9 % of spikes in a good cluster against 83.8 %).
- On the 0312 g8 slice (minutes 146–206, stage X, clusters up to 5,000 spikes, 2 cores), kk classic / kk one chunk / rkk: 451 (314 with `--kk-max-possible`) / 18 / 525 s; clusters of >= 50 spikes 231 → 165 / 147 / 193; good 106 → 105 / 86 / 121; spikes in a good cluster 79.6 % → 83.8 / 81.1 / 83.2 %; worst-channel residual-variance ratio, median over clusters, 1.64 → 1.38 / 1.39 / 1.38; spikes that changed cluster 15.3 / 12.0 / 20.3 %. Sets of spikes moved into an existing cluster fit its median (built without them) at a median 1.07 / 1.07 / 1.05 times their own median's misfit (upper quartile 1.15 / 1.22 / 1.11; a random cluster 1.89 / 1.78 / 1.85). Existing clusters that received spikes with ISIs < 2 ms: 3 → 9 / 2 → 8 / 4 → 9 -- the refractory CCG abstained on every match (60 minutes), so some folds join two cells. References neither reclustered nor folded into: none changed.
- Windowed xcorr threshold: random halves of a cluster >= 0.98 in 96.8 % of clusters with the ±0.3 ms window, 91.5 % without; pairs shown to be two cells by a powered CCG reach 0.992 (vetoed by the CCG).
- Test `test_recluster.py` (fiber-kit's KlustaKwik, no binary): the pool's reference rule; a cluster of unit E with 100 spikes of B and 120 of G (no cluster of its own) gets B's clean cluster as a reference, keeps E 100 % pure, B's spikes leave in a new cluster matched to B's cluster and folded into it (kept apart with `--no-fold`), G's match none and go round again; the references and every other cluster come out unchanged; a random 30 % of a clean cluster matches it, B's spikes match nothing without B's cluster; a clean cluster keeps 100 % (negative control); `--max-size`, `--pairs`, `--jobs` equivalence, `--doubtful` on disk.

## [0.86.1] — fiber-realign keeps the sub-sample part of each time

- **Changed:** `fiber-realign --upsample N --reextract` measured sub-sample offsets and then rounded the `.res` to whole samples, cutting every window there. It now writes the whole samples to the `.res` and the rest to the `.rsf` beside it, and cuts every space at the sub-sample time (`neuro_io.cut_fractional`; a stderiv space from the fractionally cut raw samples). A realign measures from the windows on disk, which were cut at `res + offset`, so the offsets accumulate across runs; `--recut` re-cuts at them; `--shift-spk` (a roll of the `.spk`) moves whole samples and keeps the `.rsf`. The commit journal carries the offsets, and the `.rsf` is written with the `.res` (only when an offset is not 0 or the `.res` had one).
- Test `test_realign_rsf.py`: spikes planted between samples; the `.res` + `.rsf` time is within 0.125 sample of the planted one (95th percentile); a unit's windows agree at its peak sample (sd 4 against 29 for the whole-sample realign, the negative control); a second realign moves nothing; `--recut` re-cuts the same bytes.

## [0.86.0] — the .rsf: the sub-sample part of each spike time

- **Added:** the `.rsf` beside a `.res` (its name with `res` replaced by `rsf`): one float32 per row, the spike's offset in samples from its `.res` sample (later positive, at most half a sample either way). The spike's time is `res + offset`; no `.rsf` means every offset is 0. `neuro_io.read_rsf` / `write_rsf` / `rsf_path_for_res` / `rsf_offsets_for`, the same format as neurosuite-3's `neurofileio::readRsf` / `writeRsf` (doc/ndmanager-plugins/formats/rsf.md there).
- **Added:** `neuro_io.cut_fractional`: windows cut at `res + offset` from the recording. An offset of 0 is the recording's samples; another is the natural cubic spline through the raw samples (three of margin on either side) at the fractional times, rounded. It is byte for byte neurosuite-3's `extractSpikeWindows` with `SpikeWindowSpec::offsets` (the shared reference case `rsf_cut_case`).
- **Contract 6:** format `rsf` 1/1; `ndm_fiber-kit --ndm-version` prints it; `golden.rsf.1` and `rsf_cut_case.{fil,res,rsf,spk}` are shared with neurosuite-3 (`contract.yaml`).

## [0.85.0] — collision rows: the raw records decide, every space follows

- **Changed:** whether a collision row's partner is subtracted, and at what shift, was decided separately in each waveform space, so on 0312 g8 minutes 146–206 (stage U) the raw .spkc corrected 11,359 of 12,275 rows and the stderiv_C5 one 8,959. The raw (standard) records now decide: another space fits only the amplitude, at the raw space's shift, and subtracts every partner the raw space accepted whose amplitude there is positive. Same slice: 11,359 and 11,027 (332 partners had no positive amplitude in stderiv_C5). `fiber_spkc.build(decide=)`, `correct_row(decided=)`, `follow_partner`; fiber-spkc and fiber-unmix build the standard .spkc first (fiber-spkc also when it is not among `--variants`). With no standard .spk a space decides its own, as before.
- Klusters makes the same change in neurosuite-3 (the matching patch), so a .spkc written here still holds what Klusters builds.

## [0.84.11] — fiber-clean: optional re-admission after the core cut

- **Added:** `--readmit Q` (plan param `readmit`, default 0 = off). After a cluster's core cut, a cut spike goes back to its source when, scaled to the kept spikes' median by its own gain, its misfit is at or below the kept spikes' Q-th percentile and its gain is within their 1st–99th percentile. The audit of 2026-12-01 found that 55 % of the cut spikes fit their source's median as well as nine in ten kept spikes.
- On 0312 g8 minutes 146–206 (stage P) with Q = 90: 19,834 of 48,855 cut spikes re-admitted (41 %); no cluster changed kind; the clusters' quality value moved by median 0.000, 90th percentile +0.026, at most +0.17. Off by default until it is checked on curated units.

## [0.84.10] — fiber-polish's GPU merge scores in one batch per template

- **Changed:** with `FIBER_KIT_GPU=1` the merge scored each pair on its own and copied each share back, one GPU synchronisation per pair. It now sends all of a template's partners through in one batch (up to 400,000 windows), each row at its own pair's tails, with one copy back. The shares are exactly the pair-by-pair ones (a test runs the GPU path on numpy and compares). Not timed on a GPU here.

## [0.84.9] — fiber-clean runs its core cuts in parallel

- **Changed:** fiber-clean's core cut (one ordering per cluster, the stage's cost) now runs in forked worker processes before the per-cluster pass, largest clusters first: `--jobs` (plan param `jobs`), default 0 = one per core; 1 = in this process. The labels, report and doubtful list are identical (0312 g8 minutes 146–206, stage P: 107 s serial, 51 s on 2 cores).

## [0.84.8] — fiber-pcatree fits its nodes in threads

- **Changed:** `fiber-pcatree record` fitted each new node in turn. A node's id and parents need only its members' hash, so the fits now run in up to 16 threads while the walk goes on, and the nodes are filled in, in order, before the write. The .pct is byte-identical (checked on 0312 g8 minutes 146–206, step P → C: 178 nodes).

## [0.84.7] — fiber-unmix runs its blocks in parallel

- **Changed:** fiber-unmix's blocks are independent, so they now run in forked worker processes: `--jobs` (plan param `jobs`), default 0 = one per block up to the core count; 1 = the old serial run. Each block's calibration subsample is drawn from a random stream seeded by (seed, block), so the result is the same for any `--jobs`. It differs slightly from 0.84.6, whose single stream ran across the blocks in turn (on 0312 g8 minutes 146–206, 62 of 2,950 pursued spikes changed kind).
- The .fil reads are not the bottleneck once the file is in the page cache (1 s of 27 s on four 6-minute blocks); the pursuit's scoring is, and that is what the workers split.

## [0.84.6] — fiber-polish realign no longer wraps the window ends

- **Fixed:** `fiber_polish.shift_windows` (used by `--realign-topch` and its medians) shifted windows with a circular FFT, so a spike shifted by d samples took its first d samples from the far end of its window. The windows are now padded with their own end samples before the shift and cropped after it.

## [0.84.5] — fiber-session reports failed fiber geometry builds

- **Fixed:** when `fiber_geom` failed for collision, assign-unsorted, keep-small or no-noise groups, fiber-session dropped the exception silently and the spikes stayed where they were. It now counts the failures and the spikes involved and logs them, with the first error, beside the unsorted-by-cause table.

## [0.84.4] — atomic writes for the residue record and session TSVs

- **Fixed:** fiber-clean's residue record (`<base>.polish.<method>.<group>.<stage>.tsv`) and fiber-session's deconvolution and merge-candidate TSVs were written in place, so a crash mid-write left a truncated file that the next stage read. They are now written through `neuro_io.atomic_write`.

## [0.84.3] — knob reads keep an explicit 0; session chunks run in parallel by default

- **Fixed:** `FK_SESSION_JOBS: 0` (and every other knob read as `int(env or cfg or default)`) turned an explicit 0 into the default, because 0 is falsy. A yaml setting `FK_SESSION_JOBS: 0` ran the session's chunks one after another. fiber-session, fiber-backbone-link, fiber-consensus and fiber-anchor-link now read these knobs through `config.knob_value`, which treats only a blank as unset.
- **Changed:** `FK_SESSION_JOBS` defaults to 0 (one worker per chunk, capped by memory) in fiber-kit.yaml and the generated profiles. When the chunks do run serially the log says how to change it.

## [0.84.2] — every stage finds a _D method's waveforms the same way

- New `neuro_io.method_spk_path(base, group, method)`: the .spk holding a method's own waveforms -- its own
  file or, for a feature-space token (`stderiv_C5_D34`), its waveform token's (`stderiv_C5`); never another
  family's, never the raw fallback.  fiber-polish and fiber-clean use it (as 0.84.1 did inline), and so now do:
  - **fiber-unmix's .spkc** and **fiber-spkc**, which wrote only `.spkc.standard` for a `_D` method: they now
    also write the corrected records of the method's waveforms, named by the waveform token
    (`.spkc.stderiv_C5`, as the .spk is).
  - **fiber-pcatree**, which fitted every node on the whole record with 3 components when only
    `.pca.stderiv_C5` existed: it now takes the window and components of the waveform token's .pca, as
    Klusters does (claude/fiber-kit-correctness-audit-2026-12-01, finding 1).

## [0.84.1] — fiber-polish and fiber-clean find a _D method's waveforms

- With a feature-space method such as `stderiv_C5_D34` (no `.spk` of its own: its waveforms are
  `stderiv_C5`'s), fiber-polish and fiber-clean refused the `.spk.stderiv_C5` the lookup found and fell back to
  the raw windows: polish built its pool features on the standard basis instead of the hybrid, and clean took
  its quality value on raw windows against a `--q-dirty` set for stderiv ones (it said so in its log).  Both now
  accept the method's waveform token (`neuro_io.waveform_token`); another waveform family (C6 for a C5 file)
  is still refused.  Expect polish's pool features to change to the hybrid and clean to flag more clusters dirty.

## [0.84.0] — fiber-polish keeps its cores busy after the island workers

- **Islands are judged as they arrive.**  Each island's medians and its fit to its parent and to every other
  template used to run on one core after the workers had found it; they now run in `jobs` threads while the
  workers find the rest, and an island is scored against all templates at once (6x faster per island at 1,119
  templates: 21.8 -> 3.6 ms).  The subsamples are still drawn in order and the moves made in cluster order.
- **The merge's pair scores run in `jobs` threads**, or on the GPU with `FIBER_KIT_GPU=1` (CuPy; the clusters'
  windows kept on the device).  The cluster entries are built in threads too; the greedy merges stay in order,
  one at a time, each rescoring the new cluster against the rest in parallel.  The merge's log line now says
  how many pairs it scored, where, and how long it took.
- Same labels: on 0312 g8 minutes 162-198 the island pass (local PCA + rkk, margin 0.7) and the merge give the
  serial result with 1 and 2 threads, and the merge on the GPU code path (run with numpy standing in for CuPy;
  not run on a CUDA device here).  Merge: 23 s on 1 thread, 11 s on 2.
- `FK_POLISH_JOBS` (fiber-polish and fiber-polish-pca) now also sets those threads.

## [0.83.1] — the tree starts at fiber-session

- `fiber-pcatree record` for a step with no `in:` (fiber-session) recorded nothing: it looked for the base
  `.clu` (no stage tag), which a session that starts from fiber-session does not have.  Such a step now
  starts from no clustering -- all spikes one cluster, ROOT -- and each cluster it makes is a node from ROOT.
  The next step's tree carries those on instead of opening an OPEN node for each of its in clusters.  An
  `in:` stage that is named but missing still records nothing.

## [0.83.0] — one look for the run log

- fiber-pipeline / `fk run` send every stage's stdout and stderr through the new `fiber_kit/fklog.py`, which
  writes the three styles the stages use (`▸ name · ...` blocks, `[tag] ...` prefixes, `fiber-x: ...` lines)
  as one: blocks with their details indented under the head.  stdout stays stdout, stderr stderr, and a
  stage's exit status is the run's.  The stages are not changed.
- Each plan step opens with a rule line (`── step 2/11 · flag-collisions ─── fiber-flag-collisions · in → out ──`),
  the stage's own `== ... ==` header becomes a detail line under it, and the step ends with `✓ <name> took <t>`
  (`✗ <name> stopped after <t>` on stderr when it fails).  The timing table opens with a rule.
- Colour only on a terminal; `NO_COLOR` or `FK_COLOR=0` off, `FK_COLOR=1` forced.  `FK_LOG=plain` gives the
  log exactly as before.  docs/pipeline.md, "The run log".
- New test_fklog; test_runner_timing checks the new marks; test_plan_steps parses the plain headers.

## [0.82.0] — the tree of local PCA spaces (`.pct`)

- New **`fiber-pcatree`** (`fiber_kit/fiber_pcatree.py`) reads and writes neurosuite-3's `.pct`
  (`doc/ndmanager-plugins/formats/pct.md` there; `neurosuite/core/pcatree.hpp`). This is the tree
  of local per-channel PCA spaces of a clustering: a node per cluster per step, with the basis
  fitted on that cluster's spikes, aligned inside it, and every eigenvalue of each channel aligned
  and as stored. Its parents are the nodes of the clusters its spikes came from. Klusters records
  one as it curates and moves through it. `fit_node` is a port of `pcatree::fitNode`: the same
  thinning, the same two-pass alignment and tie rule, and the same signs.
- **fiber-pipeline** runs `fiber-pcatree record` after every plan step but fiber-rdr and
  fiber-realign. It writes `<base>.pct.<method>.<elec>.<out>`: the `in:` stage's tree (when it is of
  the same space), plus a node for each `out:` cluster with new members, from the nodes of the `in:`
  clusters it took spikes from. Nodes are per step, not per operation inside a step. The record
  never stops the run; `FK_PCT=0` turns it off. See docs/pipeline.md, "The tree of local PCA spaces".
- **Contract 5:** `pct: {read: 1, write: 1}`; `ndm_fiber-kit --ndm-version` prints `format pct 1 1`.
  `test/golden/` gains `golden.pct.1`, which `fiber_pcatree.write` reproduces byte for byte, and
  `pct_fit_case.spk` / `.pct`, which `fit_node` fits again within tolerance. Both are from
  neurosuite-3's `core_test_golden_formats`, and their hashes are in `contract.yaml`.
- `test_pcatree` covers:
  - the round trip and the refusals;
  - `members_hash`;
  - two chained steps on a session of three units: merge, split, rename; then re-join, and part of
    a cluster moved. NEGATIVE CONTROLS: a rename, a re-join and the noise bin make no node;
  - in == out, different spike counts, an unreadable `.pct`, and a `.pct` of another space;
  - the command line;
  - the runner's call. NEGATIVE CONTROLS: none after fiber-rdr, none with `FK_PCT=0`; a failing
    record does not stop the run.

## [0.81.2] — the polish-pca branch at island margin 0.7

- The collision plan's `polish-pca` step adds `island-margin: 0.7` (plans/12-collisions.yaml and every shipped
  profile; fiber-polish's own step and FK_POLISH_ISLAND_MARGIN stay 0.5).  Scored by each spike's fit to its
  cluster's median waveform (mean squared residual in noise SD per channel), on 0312 g8 minutes 162-198:
  1.635 at 0.7 against 1.642 at 0.5 and 1.685 with islands off, with 119 clusters against 127; of the spikes
  whose fit changed against islands off, 9,013 fit better and 3,685 worse (claude/polish-pca-first-test-2026-11-30).

## [0.81.1] — the polish-pca branch runs t-SNE on the local space

- The collision plan's `polish-pca` step (plans/12-collisions.yaml and every shipped profile) now runs
  `pca-finder: tsne` with `jobs: 0` (one worker per core); the margin stays 0.5.  On 0312 g8 minutes 162-198
  that finder gave the most complete sort, separated curated unit 83 best and cut a piece of curated units
  30/109 out of the largest cluster, while rkk at a looser margin (0.9) mostly grew the two largest clusters
  -- its higher ARI was lumping, which a coarse reference rewards (claude/polish-pca-first-test-2026-11-30).
  The stage takes ~3.7x as long as with rkk.

## [0.81.0] — fiber-polish-pca: t-SNE on the local PCA space

- `FK_POLISH_PCA_FINDER: tsne` (`--pca-finder tsne`): fiber-polish's resampled t-SNE consensus run on each
  leaf's local per-channel PCA space (2 components per channel, z-scored), instead of on the session feature
  space where the largest channel sets most of the distance.  Leaves of `FK_POLISH_LEAF`, `FK_POLISH_ISLAND_RUNS`
  runs; needs the `[consensus]` extra.  `rkk` stays the default.
- `FK_POLISH_PCA_MIN_SNR` (0 = off): channels on which a leaf's median peaks below that many noise SDs are
  left out of its local PCA (either finder).
- The island pass (fiber-polish and fiber-polish-pca) logs why the islands that did not move stayed: closest
  to their own cluster, closer to another but not by ISLAND_MARGIN, or no candidate within the cosine gate.
- Measured on 0312 g8 minutes 162-198 from fc_session, against the in-progress curation (ARI on curated
  spikes; claude/polish-pca-first-test-2026-11-30): islands off 0.581; session-space t-SNE 0.558 (purity
  78.6 %); local PCA + rkk 0.586; local PCA + t-SNE 0.579 (completeness 54.6 %, the highest); the same at
  SNR 3 0.548 (purity 78.6 %, good 69.9 %).  Every t-SNE variant ~18.5 min against ~5 min for rkk.  In every
  finder only 1-5 islands per round had no candidate cluster; most stayed because they fit their own cluster
  best (887-1484 per round) or fell under the margin (610-918).

## [0.80.0] — the Klusters plugin descriptors are YAML

- **`fk install klusters-plugin`** installs `fiber-kit-recluster.yaml` and `fiber-kit-manifold.yaml`:
  neurosuite-3's Klusters reads YAML plugin descriptors only since 2026-11-30 (its
  `src/klusters/docs/PLUGIN_API.md` §3), so the XML ones no longer load there. Field by field the
  YAML reads as the XML did; the header comments are carried over. The installed `config` path is
  written as a quoted YAML string (a Windows path's backslashes stay backslashes). The
  `fiber-kit-recluster.xml` / `fiber-kit-manifold.xml` that an older fiber-kit installed in that
  directory are removed; any other file is left. A Klusters older than that reads none of the YAML
  descriptors: keep fiber-kit 0.79 with it.
- `fk subsession export` copies `<base>.yaml` / `.yml`, no longer a `<base>.xml`; the fiber-bench
  input fingerprint no longer lists `<base>.xml` (a session that has one gets new step hashes once; `docs/bench.md` says so).
- `test_klusters_contract` reads the descriptors as YAML (every scalar as its text, as Klusters
  does), checks the install's `config` paths, a Windows path's round trip, and the removal of the
  old XML copies (NEGATIVE CONTROL: another `.xml` is kept); `test_profiles` and
  `test_bench_inputs` follow.

## [0.79.1] — the collision plan runs a fiber-polish-pca branch

- The collision plan (plans/12-collisions.yaml and every shipped profile's embedded plan) gains four steps
  after `unmix`: `polish-pca` (fiber-polish-pca, realign-topch 2) -> `clean-pca` -> `merge-pca` ->
  `unmix-pca`, the main line's steps 4-7 from the same fc_session with the local-PCA + rkk islands.  Tags
  fc_ppca, fc_ppca_clean, fc_ppca_xcm, fc_ppca_unmix (+ fc_ppca_unmix_h for Klusters).  Being last, the
  branch runs alone on a session whose main line has run: `fiber-pipeline <elec> --from polish-pca`.
- docs/pipeline.md's collision-plan table, test_plan_steps and test_profiles updated.

## [0.79.0] — fiber-polish-pca: polish with local-PCA + rkk islands

- New post stage `fiber-polish-pca` (plannable, chunk-shielded like fiber-polish): fiber-polish with the
  island finder swapped.  Per cluster, leaves of at most `FK_POLISH_PCA_LEAF` (2000; 0 = the whole cluster)
  spikes; on each leaf a LOCAL PCA, `FK_POLISH_PCA_PCS` (2) components per channel, each channel fitted
  separately, on the raw windows at the current realignment (`FK_POLISH_PCA_SPACE raw`, or `method` for the
  clu method's `.spk`); rkk (fiber-session's, starting K `FK_POLISH_PCA_K` 8) on those; every rkk cluster but
  the leaf's largest is an island.  The loops, realign, island move rule, merge and residue record are
  fiber-polish's own code, and every other `FK_POLISH_*` knob sets both stages.  Writes `.<in>_polish_pca`.
  No `[consensus]` extra.  Unmeasured against curated labels.
- On the 0312 g8 slice (60 min) the finder took ~0.4 s per 2000-spike leaf (a 41k-spike cluster: 32 leaves,
  15 s) against ~1 s per 300-spike leaf for t-SNE.  rkk cuts a leaf into many parts: 148 islands holding
  75% of that cluster's spikes; ISLAND_MARGIN decides which move.
- fiber_polish: `island_pass` takes a pluggable `finder`, and `main` is `cli()` with the stage name, knob
  table, output suffix and an island hook as arguments.  fiber-polish's own behaviour is unchanged.

## [0.78.1] — fiber-polish realigns on the top two channels by default

- `FK_POLISH_REALIGN_TOPCH` defaults to 2 (was 0) in the code and in every shipped profile: before every
  loop and round each cluster is realigned in memory to its own median on its two largest channels
  (Klusters' Realign top-ch).  The collision plan already set it for its polish step; now a polish run by
  hand, or from another plan, does the same.  Measured on two chunks of 0312 g8 (fiber_polish.py's
  header): ARI 0.68 -> 0.76 with islands off; with islands on 0.46 -> 0.72 and curated cells found 11 -> 14.
  `--realign-topch 0` / `FK_POLISH_REALIGN_TOPCH: 0` turns it off.

## [0.78.0] — doubtful clusters: nothing the clean distrusts goes to the noise

On sirotaA-jg-000005-20120312 group 8 the collision plan left 170,063 spikes in clusters 0/1 after
fiber-unmix, and the curator found nearly all of them to be real units' spikes, pooled away from the
clusters they came from.  They came from fiber-clean (whole dirty / small clusters and the polish residue:
102,011 left after unmix; core-cut spikes: 42,252) and from the collision flag (25,800 left in cluster 0).

- **fiber-clean** sends nothing to the noise by default.  The core cut's spikes become one cluster per
  source; dirty, small and junk clusters keep their ids.  All of them are listed in the new
  `<base>.doubtful.<method>.<g>.<stage>.tsv` (`fiber_doubtful`: cluster, kind, source, n, level).
  `--to-noise cut,dirty,small,junk` (any subset) is the old behaviour.  The report gains `cut_cluster`.
- **fiber-xcorr-merge / fiber-residual-merge** do not merge a doubtful cluster (it would spoil a clean
  unit's template) and write the list for their output, sources sent through the merges
  (`--merge-doubtful` to merge them).
- **fiber-unmix** (`--doubtful auto`) explains the doubtful clusters like the noise: no template from
  them, and what nothing explains keeps its doubtful cluster.  Flagged collisions (the mask's value 2)
  left unexplained in cluster 0 go to a cluster of their own (`--collision-mask`); cluster 0 keeps the
  artefacts.  The list is written for the output stage.
- **fiber-unmix-children** puts each cut cluster under the cluster it was cut from, as a child of its own,
  so the cut spikes are seen in the unit's feature subspace (`--no-cut-children` to leave them parents).
- Measured on one hour of group 8 (146-206 min, 178,137 spikes; polish -> clean -> merge -> unmix, old
  vs new): the same 149 clean clusters, the same 41 merges and the same explained rows.  Cluster 1 after
  unmix 20,499 -> 0.  The 20,499 stay with their origin: 6,287 as cut children under their units, 3,841 in
  62 dirty clusters, 1,718 in 188 small ones, 8,653 in the polish residue.  The collision mask was not part
  of the upload, so the unresolved-collision cluster is tested on synthetic data only.
- Tests: `test_doubtful` (merge pass-through, unmix on a synthetic .fil, the hierarchy), `test_clean`
  (the default and `--to-noise`).

## [0.76.0] — fiber-morpho identify: what a probe geometry can resolve about a cell

- **`fiber-morpho identify`** (`morpho_identify`, `morpho_probes`): by simulation, how often a
  probe resolves a cell's morphology and orientation from its average footprint, and how far the
  indistinguishable positions spread, at a given noise, spike count and model error. Geometries:
  Buzsaki64, Neuropixels 2.0 four-shank in both 384-channel read-outs (96 x 4 at one depth, 384 on
  one shank; Steinmetz et al. 2021), or a `.probe`. Currents simulated once per cell, low rank; the
  grid is around the probe's centre. `test_morpho_identify`. docs/morphology.md has the method, the
  limits and a first check on two archetypes; docs/neuropixels-plan.md's 4-shank spacing is now
  sourced.

## [0.75.0] — fiber-footprint: each unit's average on every channel of the probe

- **`fiber-footprint SESSION GROUP`**: each unit's average waveform on every channel of every spike
  group, from the `.fil`, with two co-firing controls. Per group's channels, only the unit's spikes
  with no other detection of that group within `--isolate-ms` (1.3 ms) are averaged; detections
  within `--same-ms` (0.2 ms) are the unit itself and do not count. The average at `--shift-ms`
  (5 ms) before and after is subtracted (broad co-firing, reference residue). A channel carries the
  unit when the footprint's peak-to-peak exceeds `--k` (3) x a random-time noise level scaled to the
  footprint's null variance. Writes `.footprint.<method>.<group>[.<stage>].npz` (A, C, F) and
  `.tsv` (`two_shank`: signal on another group). `test_footprint`: a 6-count far field under
  20-count noise found on the right channel; a cell locked 0.3-0.6 ms to another unit fools the
  plain average and is removed by isolation; a unit detected on the second shank keeps its spikes.
- **`plans/tune/polish-search.yaml`**: a fiber-tune spec for fiber-polish alone on the collision plan, with
  fiber-session, clean, xcorr-merge and unmix held.  `collision-search.yaml` gives polish five knobs; this
  searches its whole surface, upstream first: the top-channel realign (`polish:realign-topch`, a step
  parameter because the plan step sets it; `FK_POLISH_REALIGN_MAXLAG` / `_MIN`), the strip / pool loop,
  the island pass, the reverse-strip merge (`MERGE_THR` from 0.75 up, `MERGE_Q_MAX`), the hybrid feature
  weights, and last the `ROUNDS` / `ISLAND` controls.  Scored at `unmix`, chunks 2-7, `search_realign`
  false (the session is sorted once and shared; `confirm` runs the full plan, realign included),
  `FK_POLISH_JOBS` 0 under `set:`.  The core cut is left out (measured worse on 0312 g8).  Truth as
  `collision-search.yaml`: the 0316 g6 curation, not the 0312 g8 one, which began from this polish.

## [0.74.1] — the tools that name a group's files by hand, in a units session
- These output files were named from the session base. They are now named in the group's directory, through
  `neuro_io.layout_base`: `.calib`, `.cfiber`, `.chansvd`, `.qrn`, `.env`, `.nco`, `.envmerge`, `.gtreview`,
  `.localize`, `.lmx`, `.mft`, `.position`, `.psame`, `.geom`, `.geomchunk`, `.bundles`, `.refine` (tsv),
  `.rsm`, `.merge_candidates`, `.fiberens`, `.fiberview`. Also `fiber_realign`'s own scans and outputs (the
  `.spk`/`.pca` token scans, `.res.<g>.realigned`, `.offsets.<g>.npy`), `fiber_cpos`'s untagged `.spk`,
  `fiber_pca`'s alias scan, `fiber_tune`'s clu paths and truth stage, `fiber_unmix_children`'s `.spkc`, and
  `fiber_bench`'s output check and input fingerprint. The fingerprint reads the group's directory first,
  then the session's for the `.yaml`/`.xml`; its keys are file names, so they match a flat session's.
- `fiber-pipeline` computes `$GSESS` once: the group's base, from `neuro_io.layout_base`. It uses it for every
  group file it names itself: the method-token scan, clu paths, plan in-stage checks, banners, `--drift-fibers`
  and the chunk-shield state. The stages are still given `$SESS`. A layout this fiber-kit does not know
  stops the run.
- `fiber_subsession export` reads the group's files from its directory and links them with relative paths.
  A sub-session is flat, so when the session's YAML names another layout, the copy says flat
  (`neuro_io.write_flat_copy`, new, beside `set_databank_text`; mirrors of `ndm_resolve_io`'s). A flat session's
  YAML is still copied byte for byte.
- `fiber_tune`'s workspace of a units session is flat: the group's files beside the session's, and the YAML a
  flat copy instead of a link.
- Tests:
  - `test_neuro_io_units_layout.py` runs `fiber-pipeline` with a one-step plan (`fiber-clean`) on a flat and
    a units copy. The step's `.clu` and report land in the group's directory, byte for byte the flat ones.
    With 0.74.0's runner the plan stops: its in-stage "is not on disk".
  - It also exports a sub-session from a units session and runs a stage on it.
  - `test_tune.py`: a units workspace. With 0.74.0's `fiber_tune` its group files are missing and its YAML
    is a link.
- `docs/pipeline.md`: the layout under *Running it* and *Reclustering a selection*.

## [0.74.0] — the tools read and write a units session's group files
- `neuro_io.layout_base(base, type, group[, variant])` gives the base under which the session's databank
  layout keeps a group's file. In a units session that is the group's directory,
  `units/probe_<id+1>/spk_group_<g>/<session>`. Otherwise it is `base` itself: a flat session, a base with no
  YAML beside it (a group's base, a sub-session), a type that is the session's own (`.evt`, the EMG files) or a
  group that is not a number. A layout or version neuro_io does not know raises `ValueError`, so nothing is
  guessed or written. The session is cached by the YAML's path and modification time.
- The path functions ask it: `session_path`, `resolve_input`, `resolve`, `resolve_any`, `supersampled_res`,
  `sibling_variants`, `spk_variant`, `apply_spike_keep`. So does everything built on them: `read_res`,
  `read_clu_at`, `write_clu`, `open_spk`, `write_fet` and the rest. A tool that passes the session base therefore
  works in a units session unchanged.
- `atomic_write` makes a units group directory that does not exist yet (a group's first file). It makes no
  other missing directory.
- Tools that build a group file's name by hand are not converted yet: `fiber_realign`, `fiber_tune`,
  `fiber_cpos`, `fiber_subsession`, `fiber_unmix_children`, `fiber_bench`'s input fingerprint and `fiber_pca`'s
  alias scan.
- `test/test_neuro_io_units_layout.py` (new) covers the writers and readers with the session base: group 2 lands
  in `probe_0002`, and a flat copy's files are byte for byte the same. It also covers the pass-through cases.
  Negative control: with the key removed the group's `.res` is not found. A `version: 9` session raises and
  nothing is written. `fiber_clean` on group 2 of a flat and a units copy writes the same bytes in the group's
  directory. With 0.73.2's `neuro_io`, 7 of the checks fail. `run_all --fast`: 108/108 before this test.

## [0.73.2] — the EMG files stay at the session
- `neuro_io.group_of_file`: `ndm_extractemg`'s files are named by probe, not by spike group, so they are
  the session's in every layout. These are `.emg.<id>` and any type with the method `emg`
  (`.res.emg.<id>`, `.spk.emg.<id>`). New helper `is_session_method_for_layout`. Before this, a probe's
  `.res.emg.1` counted as spike group 1's file, and a migration would have moved it into that group's
  directory. This mirrors neurosuite-3 ns-0167.
- `test/databank_vectors.tsv`, neurosuite-3's table byte for byte, gains the EMG rows, and the
  `contract.yaml` hash is updated.

## [0.73.1] — every file of a group belongs to it, not only custody's types
- `neuro_io.group_of_file(file_name, name)`: a file of session `<name>` is group *g*'s when it is named
  `<name>.<type>[.<method>…].<g>[.<stage>…]`.
  - The type starts with a letter and is not one of the session's own: the session-wide types, `.yml`,
    `.probe.<id>.probe` or `.evt.<id>`.
  - The first all-digit token after the type is the group.
- `group_files` and `flat_group_files_exist` use it, so the writers' own types count with their group:
  `.shadowmark`, `.wti`, `.eap`, `.fibers` and so on. Until now only custody's types did. This mirrors
  neurosuite-3 ns-0162.
- `test/databank_vectors.tsv`, neurosuite-3's table byte for byte, gains the `group_of_file` rows, and the
  `contract.yaml` hash is updated. `test_databank_conformance` passes 92 checks.

## [0.73.0] — the databank layout: which directory a session's files are in
- `neuro_io` mirrors neurosuite-3's `databank.hpp` (and its `ndm_resolve_io`). It reads the session YAML's
  `databank: {layout, version}` key: `read_databank`, `read_databank_text`. A session without the key is
  flat, version 1.
- It has two layouts, `FlatLayout` and `UnitsLayout`. `units` 1 keeps each spike group's files in
  `units/probe_<probeId+1>/spk_group_<g>/`, at least 4 digits each. `make_layout` returns None for a layout
  or version it does not know; such a session is not `ok`, with the reason.
- `Session` has `base()`, `group_base(g)`, `base_for(type, g)`, `ensure_group_dir(g)`, `path(type, g, variant,
  tag)`, `resolve`, `resolve_any` and `supersampled_res`. `session_of_base` and `locate_session` read each group's
  probe from `spikeDetection`. Also `group_files`, and `flat_group_files_exist`: a new session YAML next to flat
  group files names the flat layout.
- `test/databank_vectors.tsv` is a copy of neurosuite-3's, byte for byte. It is in `test_shared_contract`, and
  `test_databank_conformance` runs it: 60 checks.
- The contract goes to 4 with session schema 1.1 (`SESSION_SCHEMA`, `ndm_fiber_kit.CONTRACT`), matching
  neurosuite-3: a 1.1 session YAML may carry the key.
- Not yet: the fiber-kit tools still build flat paths from the session base. A `units` session needs them moved
  onto `Session`, which comes in the next releases.

## [0.72.2] — a realign keeps the .res in time order
- `fiber_realign.realign()` (fiber-realign, fiber-session's end-of-run commit) moves a spike only as far
  as the spikes of the rows on either side of it, each where it ends (`keep_in_order`).  A spike that
  would pass a neighbour has slipped onto a colliding spike: its offset is set to 0 and the log's
  `slipped` line counts it.  Rows are never reordered, so a commit no longer leaves inversions in the
  `.res`; an inversion already there does not hold a spike back.  Klusters applies the same rule
  (neurosuite-3 ns-0151).  Two neighbours that would swap are both held back here; Klusters, going row
  by row, keeps one of them moved when that is in order.
- `test_realign_res_order`: 9 checks (negative control: the alignment's offsets applied to every spike
  leave the `.res` out of order).

## [0.72.1] — fiber-tune takes the truth from a clu stage of the session
- `--truth-stage <tag>` (every fiber-tune command; or `truth: {stage: <tag>, method: <m>}` in the spec)
  scores against `<base>.clu.<method>.<elec>.<tag>`: the stage's one `.clu`, or the one `--truth-method`
  names when it has several; with the stage's own `.res` when it has rows of its own (decollide, Add
  Residual Spikes), the group's shared `.res` otherwise.  It replaces the spec's `clu` / `res` and keeps
  its other truth keys (units, tol, core, ...).  A stage the session does not have, or two `.res` of it,
  stop the run.
- A truth stage whose name begins with one of the plan's output tags is reported: a curation that started
  from the plan's own sort favours the settings that change that sort least.
- `test_tune`: 9 checks (negative control: a stage the session does not have is refused).

## [0.72.0] — the shipped profiles run the collision plan
The chain that sorted sirotaA-jg-000005-20120312 group 8 for curation (2026-11-25..27) is now the plan of
every shipped profile: flag (fiber-flag-artifacts) -> flag-collisions -> session -> polish (each cluster
realigned on its two largest channels, `realign-topch: 2`) -> clean (`junk: residue`) -> merge
(fiber-xcorr-merge) -> unmix (`children: 1`: also fc_unmix_h for Klusters).  Tags `fc_*`; the final sort is
`fc_unmix`.  No fiber-realign step; it needs the `.fil`.

- `fiber-kit-exp.yaml`: the collision plan; its plan up to 0.71.24 (consensus, per-chunk P(same),
  anchor-link, xcorr-merge, P(same), realigns, rdr, the polish and residual-merge branches) is kept
  commented under it, with the older ones.  Header, layout and section banners say which stages run.
- `fiber-kit-best.yaml` / `-klusters.yaml` (`tools/gen_best_profile.py`): the same plan.  The knobs stay the
  exp-search / hybrid-search winner, which was found on the plan before: that plan, with the winner's plan
  part (no psame-chunk; psame theta 0.9, chunk-aware 1), is kept commented under the new one.  The
  generated layout lists the collision plan's stages as in the plan.
- `fiber-kit.yaml` (the default profile): the same plan.  Its knobs for the plan's stages are
  fiber-kit-best.yaml's: 26 changed in place (each marked `# 0.72.0:` with its old value; among them
  FK_SESSION_LINK 0 -> 1, since the plan has no other linker, and FK_SESSION_EXCLUDE 0 -> 1, which
  flag-collisions needs), 66 added at the end (fiber-flag-artifacts, fiber-session, the in-stage curator,
  the realign, fiber-xcorr-merge).  Run controls kept: FK_SESSION_SKIP_EXTANT, FK_REALIGN_VARIANT,
  FK_REALIGN_AFTER, FK_REALIGN_AFTER_MODE.  The fiber-link route is kept commented; the knobs of the
  stages only it runs are unchanged.  The header no longer claims its values are the built-in defaults.
- `plans/12-collisions.yaml`: the plan as a plan file, with the two-chunk measurements it rests on.
- `plans/tune/collision-search.yaml`: a fiber-tune spec for the plan (rkk effort, flag-collisions, polish,
  clean, merge, unmix; scored at `unmix`), 21 trials a pass.  Not run.  Tune on a truth that does not come
  from this plan: the 0312 g8 curation started from its output.
- `plans/tune/plan-exp-0.71.24.yaml`, `plan-best-0.71.24.yaml`: the plans the earlier searches ran on;
  exp-search, core-search and hybrid-search read them (`plans: {name: {file: ...}}`; an entry may now
  also drop steps from a file's plan, `{file: x.yaml, drop: [...]}`), so they still search that plan.
- Not measured: the plan as a whole on a ground truth; the default profile's new combination.
- `test_profiles`, `test_plan_steps`, `test_bench`, `test_gt_review`, `test_tune`: the new plans; the
  fiber-bench and fiber-tune mechanics cases (in-place realigns, a linker, a stage run twice) run on the
  plan before.

## [0.71.24] — a dedup moves Klusters' residual tables of the group aside
`.spkx`, `.spkr` and `.fetr` (neurosuite-3 doc/ndmanager-plugins/formats/) are Klusters' sparse tables
that name `.spk` rows: the extended records of a residual stage, and the residual spike of a collision
row and its features.  fiber-kit neither reads nor writes them, and a dedup used to leave them with
a warning about a file type it does not know: after dropping spikes 0 and 1 of 10, a `.spkx` still said
10 spikes and named rows 3 and 8, which had become rows 1 and 6.

- `apply_spike_keep` renames the group's `.spkx.*`, `.spkr.*` and `.fetr.*` (every method and stage) to
  `<file>.stalebkp` and prints, for each, how Klusters rebuilds it: Clusters > Rebuild Residual Spikes'
  Extended Records for the `.spkx`; Save with Preferences > Cluster view > Subtract the partner from
  collision rows on for the `.spkr` / `.fetr`.  Another group's are left alone.  Nothing Klusters needs
  for the rebuild is lost: the `.eap` collision marks are subset with the group, as before.
- `neuro_io.KLUSTERS_ROW_TABLES` lists the three with their rebuild; they join `_SWEEP_NAMED_TYPES`, so
  the dedup no longer calls them files of an unknown type.
- `test_dedup_klusters_tables`: 14 checks; 12 fail on 0.71.23.

## [0.71.23] — read_tcl reads what neurosuite-3's readTcl reads; an invalid .tcl is kept
`neuro_io.read_tcl` was lenient where `neurofileio::readTcl` is strict, and returned the entries in
file order while `fiber_decollide` indexes them by column.  On 21 edge-case files the two readers
disagreed on 13: fiber-kit read a table whose rows are out of order with its columns shifted, and
accepted unknown statuses, malformed rows, duplicate or missing columns and out-of-range `merged:`
targets that Klusters refuses.

- `read_tcl` applies readTcl's rules (doc tcl.md): a malformed row, an unknown status, a bad
  integer, a `merged:` target outside the table or equal to its own column, or anything but one row
  per column 0..nClasses-1 fails the whole read; `entries[c]` is column c.
- `fiber_decollide.write_eap_membership` (fiber-decollide, fiber-envelope, fiber-unmix) keeps a
  `.tcl` that is there but refused, and writes no `.eap`, as Klusters does; only a missing `.tcl`
  starts a fresh registry.  Before, it started from free slots and overwrote the session's classes.
- `test_tcl_reader`: the 21 files, each checked against what readTcl returned for it (libneurosuite-core
  at 12a9abf4), plus the column order, a write/read round trip and the kept registry.  15 of its 26
  checks fail on 0.71.22.

## [0.71.22] — fiber-profile: sample a command with py-spy, pool workers included
A way to see where a stage's time goes on the Python fiber-kit runs on now (3.12, 3.13), with no
code change. `fiber-profile record [options] -- CMD ...` runs the command under py-spy with
`--subprocesses`, so the `ProcessPoolExecutor` workers of fiber-session, fiber-refine and
fiber-stochastic are sampled too; `--pid PID --duration SEC` attaches to a running job.

- Writes `<name>-<time>.raw` (collapsed stacks; drag into speedscope.app), `.json` (wall, CPU time and
  peak RSS of the command and its children, versions, the `FK_*`/BLAS variables) and `.txt`.
- The summary: cores used on average; parent and workers with the workers' load balance; time spent
  importing, waiting, pickling and computing; computing by package and by function; the fiber-kit
  functions that include the most time. `fiber-profile summary RUN.raw [--json]` prints it again.
- `FK_PROFILE=<dir>` makes fiber-pipeline profile every command it runs (`FK_PROFILE_ARGS` adds
  record flags). py-spy exits 0 whatever the command did; the command runs under a small shell that
  keeps its exit status, so a failing step still stops the plan.
- `py-spy>=0.4` is a dependency (a binary wheel). `test_profile`: the stack parser (command lines
  holding `;` and quotes, the shell dropped from the chain), the summary arithmetic, and a real record
  of a two-worker pool that exits 3. Guide: `docs/profiling.md`.

## [0.71.21] — fiber-unmix-children: the collision files are copies, not hard links
`fiber-unmix-children` put the stage's `.eap` and `.spkc` under `<tag>_h` as hard links. Klusters
writes its stage's `.eap` (the fitted offsets, at Save) and `.spkc` in place, so a Save of the
hierarchical stage rewrote the flat stage's files as well.

- `copy_collision_files` (was `link_collision_files`) copies, through a temporary file and a
  rename, so a link left by an earlier version is replaced and not written through.
- Cost: the `.eap` is spikes x classes bytes, once more per `_h` stage.
- `test_unmix_children`: a write in place under the new tag leaves the stage's file as it was; a
  hard link from an earlier run becomes a copy.

A session made before this still has the two tags on one file: run `fiber-unmix-children` again,
or copy the files by hand. Found while checking the `.eap` contract with neurosuite-3
(`claude/eap-contract-fk-ns3-2026-11-26.md`, item 2).

## [0.71.20] — fiber-unmix: a second run does not keep the first run's .eap
`fiber-unmix` wrote its output stage's `.eap` by adding cells to the table already under that tag.
A second run under the same tag, after the clustering it reads had changed, left every kept row
naming its old class beside its new one -- to Klusters and `fiber-spkc`, a collision in every row.

- `write_eap_membership(..., fresh=True)` starts from a table that names nobody; `fiber-unmix`
  passes it. `fiber-decollide` and `fiber-envelope` annotate a stage they did not make and still
  add to its table. The `.tcl` is kept either way: its classes are shared by the session's stages.
- Tests: `test_decollide` shows the fault without `fresh` (2 classes per row) and one class with
  it, the registry and another stage's table untouched; `test_unmix` runs the command twice under
  one tag with two units' ids swapped in between (fails without the change).

Found while checking the `.eap` contract with neurosuite-3
(`claude/eap-contract-fk-ns3-2026-11-26.md`, item 1).

## [0.71.19] — fiber-polish finds the islands in worker processes
- The island pass was 84% of fiber-polish's time on the 0312 g8 test (two chunks, 121,352 spikes:
  1,547 of 1,800 s), and 95% of the pass is the search inside each cluster: kd leaves, eight
  subsampled t-SNE embeddings per leaf, co-neighbour communities.  The whole stage ran in one process.
- `--jobs` / `FK_POLISH_JOBS` (1 = none, 0 = one per core) runs that search in worker processes;
  the medians, residuals and moves stay in the parent, in cluster order.  Measured on the same test,
  2 cores: 25 min 50 s with no workers, 16 min 34 s with two (islands 1,294 s -> 738 s).
- **The labels do not depend on the worker count**: the `.clu` of the run with two workers is
  byte-identical to the run with none.  For that, a cluster's random subsets now come from a
  generator seeded by the pass and the cluster's id instead of one stream shared by all clusters.
- **This changes the stage's output once**, with or without workers: the subsets drawn are not the
  ones 0.71.18 drew.  On the test the two sorts agree with each other at ARI 0.824 and with the
  curations alike (previous curation 0.723 before, 0.747 after; the curation of 2026-11-26 0.705,
  0.724).  That 0.82 is how much the island pass depends on its random subsets; it is not new,
  it was not visible with one fixed stream.
- test_polish_jobs (new).  test_polish's island check passes for about half of the seeds, before
  and after (3 and 4 of 8); it uses one that does.

## [0.71.18] — fiber-pipeline's log says how long every step took
- The log of a `fiber-pipeline` run had no times; how long a stage took had to be read off the
  modification times of its output files.
- Each step's header is now followed by the clock time it started at, and its end by
  `<step> took <time>`.  The run ends with `== timing ==`: one line per step, in order, and the
  total.  A step that fails says `<step> stopped after <time>` and the finished steps are still
  listed.  The same for a run of named stages and for the realign that follows a stage.
- A `--dry-run` prints none of it.  test_runner_timing (new) runs plans of stand-in stages.

## [0.71.17] — cluster_chunk_fine takes its 85 settings as one object
- `fiber_session.cluster_chunk_fine` had 96 parameters.  85 were settings, passed one by one from
  the command line through `build_cf` and the chunk worker.  They are the fields of
  `fiber_session.FineSettings` (a frozen dataclass, grouped: coarse pass, energy band, dip split,
  nudge split, rkk, merge, re-split, refractory gate, adaptation, collision flag, neighbours,
  quality); the function takes the seven data arguments, `settings`, and `basis`, `shed`,
  `waves_std`, `candidates_out`.  Names and defaults are unchanged.
- A keyword the old signature took still works and replaces that field, so `build_cf`,
  fiber-refine, fiber-stochastic and `raw_vs_stderiv` call it as before.  The eighth positional
  argument used to be `method`; passing it positionally is refused now.
- The body was rewritten by program (`s.<name>` for each of 170 reads of a setting; none of the
  85 names is assigned anywhere in the function).  **No sort should change.**  Checked on a
  synthetic session under six configurations (`tools/audit/session_identity.py`): every output
  file byte-identical before and after.  Not checked on a recording.
- test_fine_settings (new).

## [0.71.16] — --in, --out and --method on every stage
- The stage of the clustering a stage reads was `--clu-stage` on 18 stages and `--in-stage` on two;
  the one it writes `--out-stage` on some and `--out-tag` on others; the method token `--clu-method`
  or `--method`.  Every stage that has them now also takes `--in`, `--out` and `--method`, the words
  a plan uses.  `fiber-polish <base> 8 --in fc_session --out fc_polish --method stderiv_C5`.
- The longer names keep working, and the runner still passes them.  Not given a short name: `--out`
  on fiber-session, fiber-stochastic and fiber-rdr, where `--out` already names a file.
- `stages.IO` is the table and `stages.add_io_aliases` applies it; test_stage_table checks it against
  every stage's parser and against what the runner passes for a plan's `in:` and `out:`.

## [0.71.15] — unused functions removed
- 20 functions that nothing in the repository names were removed (275 lines with their comments): `fiber_geometry`
  `temporal_offset`, `cross_spectrum_match`, `curl_feature`, `curl_distance`, `geo_veto`;
  `morpho_envelope` `fit_recovery`, `measure_recovery`; `morpho_features.realign_features`;
  `morpho_cable.find_spike`; `morpho_geom` `translate`, `is_soma`; `fiber_methods.truncated_channels`;
  `fiber_collision.detect_residual`; `fiber_tracer.convergence_radius`; `config.to_yaml`;
  `fiber_session.geoms_from_labels`; `graph_link.median_knn_edge`; `fiber_lib` `location_cy`,
  `align_channels`; a nested `_refrac` in `fiber_intrachunk`.
- Kept: `fiber_view.bundle_figure` and `default_mix`, `fiber_pca.realign_pca` and `stage2_shift`
  (the workflow notes describe them); `neuro_io.session_rates` (the morphology manual names it);
  the format readers `fiber_cpos.read_cpos` and `neuro_io.read_res_ticks`; the Qt overrides.

## [0.71.14] — a stage started by hand reads the knobs fiber-pipeline passes as flags
- `fiber-pipeline` hands about a hundred knobs to seven stages as flags (`FK_SESSION_*`,
  `FK_REFINE_*`, `FK_LINK_*`, `FK_PEEL_*`, `FK_STOCH_*`, `FK_FLAG_SPK` / `FK_FLAG_STAGE` and a few
  more).  A stage started by hand never saw them: `fiber-session <base> 8` beside a profile ran on
  its argparse defaults -- 37 of fiber-session's 42 such knobs were ignored, all of fiber-refine's 26
  and fiber-link's 21.
- `config.RUNNER_KNOBS` lists, per stage, the flag each of those knobs becomes (a value, or a
  switch passed when the knob is on or off); `config.apply_profile_knobs` makes them the parser's
  defaults in fiber-session, fiber-stochastic, fiber-refine, fiber-peel, fiber-realign,
  fiber-intrachunk, fiber-link, fiber-flag-artifacts and fiber-flag-collisions.  A flag on the
  command line still wins, so a run through `fiber-pipeline` is unchanged.
- **What changes:** a stage started by hand where a `fiber-kit.yaml` (or `$FK_CONFIG`, or an `FK_*`
  variable) sets one of these knobs now uses it.  With the exp, best, klusters or production
  profile in force the nine stages parse to the same settings by hand and through the runner.
- **What does not:** with no profile the stages keep their own defaults, and those are not the
  runner's.  23 settings differ (fiber-session 9: `--inclusion-k` 3.0 by hand, 2.5 through the
  runner; `--merge-algo` template / sliding; the cfiber gate and the inclusion-tail assignment off /
  on; fiber-refine 8: `--large` 800 / 150, `--merge-min-sim` 0.92 / 0.96; fiber-link 3: `--cos-thr`
  0.975 / 0.75; fiber-stochastic 3).  test_runner_knobs pins the list.  Which side is the default
  is left to decide.
- Two flags stay the runner's: `--exclude-clu` and `--artifact-clu` take the mask path it builds.
- test_runner_knobs: the table is what the runner's functions pass; under a profile that gives
  every such knob a value of its own, and under each shipped profile, the runner's command and
  the bare command parse to the same settings.

## [0.71.13] — FK_SESSION_DIPSPLIT 0 turns the dip split off
- `FK_SESSION_DIPSPLIT: 0` did not turn the dip split off through `fiber-pipeline`: the runner
  passed `--dipsplit` when the knob was on and nothing when it was off, and fiber-session's default
  is on.  It passes `--no-dipsplit` now.  Every shipped profile sets the knob to 1, so no shipped
  plan changes; a profile that set it to 0 gets what it asked for.
- test_runner_knobs (new): every switch flag the runner passes changes its stage's default in the
  state it is passed in, or is paired with the flag of the other state.  The dip split was the
  only one of 18 that did not.

## [0.71.12] — one table of the stages; fiber-plan-lint knows every stage the runner plans
- A stage was listed in the runner (five arrays, their summaries, two dispatch tables, the plan
  parser's known set), in the plan editor's catalogue and in its module map.  The lists had drifted:
  - `fiber-plan-lint` and the editor did not know `fiber-flag-artifacts`, `fiber-flag-collisions`,
    `fiber-peel` and `fiber-manifold`: the exp, best and klusters profiles stopped at step 0 with
    "missing or unknown 'stage'";
  - `fiber-pipeline --list` stopped with "POST_SUMMARY[$i]: unbound variable" (seven post stages,
    five summaries) and never printed the preprocessing stages;
  - a plan step `fiber-stochastic` was dispatched by the runner and refused by its plan parser.
- `fiber_kit/stages.py` is the one table (name, module, group, summary).  `--list` and the plan
  parser's known set are read from it; the editor's module map is derived from it and its catalogue
  has the five stages it lacked.  The runner's arrays and dispatch tables stay in bash and
  test_stage_table (new) compares them with the table, with the editor's catalogue and with the
  console entry points, lints every shipped profile and dry-runs a plan of every stage.

## [0.71.11] — the runner and the package it starts are one version
- pip copies `scripts/fiber-pipeline` to the bin directory when fiber-kit is installed.  An editable
  install keeps importing the checkout, so after an update the copy on `PATH` is older than the
  stages it starts; `fk run` took that copy first.  On a machine with a 0.67.9 copy on `PATH` a
  0.71.10 checkout's plan stopped at "unknown stage 'fiber-flag-collisions'".
- `plan_steps.runner_path()`: the checkout's script when the package is imported from a checkout,
  else the one beside this python, else the first on `PATH`.  `fk run`, the plan editor, fiber-bench
  and `ndm_fiber-kit` use it.
- The runner carries its version (`FK_RUNNER_VERSION`).  When the fiber_kit package python imports
  has another version it hands over to that package's own script and says so; with no such script it
  stops (exit 2) and names both versions.  `FK_RUNNER_ANY_VERSION=1` runs regardless.  After this
  version is installed once, an old copy on `PATH` can no longer run a newer checkout's stages.
- test_runner_version (new); test_version also compares the runner's version.

## [0.71.10] — fiber-clean --junk residue: polish and clean in one plan
- fiber-polish's residue cluster has an id that is only known once it has run, so a plan could not
  go from polish to clean: the id was read off the log and typed into the next plan.
- fiber-polish now writes `<base>.polish.<method>.<group>.<out-tag>.tsv` beside its `.clu` (the
  residue id, its spike count, the stage it read).  `fiber-clean --junk residue` reads the id
  recorded for its input stage; ids can still be given, alone or with the word (`residue,17`).
  On a stage without a record (not a polish output, or one from before this version) it stops and
  names the file it looked for.  A polish that made no residue cluster records that, and nothing is
  junked.
- test_clean, test_polish: the record is written and read back; the word, the word with ids, the
  missing record, the empty record.

## [0.71.9] — fiber-polish: realign each cluster on its largest channels (option, off)
- In Klusters, realigning a cluster on its two highest-amplitude channels (*Realign top-ch*) lets a
  recluster and the strips separate its spikes better.  fiber-polish scored every pass at the
  stored alignment.
- `--realign-topch N` (`FK_POLISH_REALIGN_TOPCH`, default 0 = as before): before every loop and
  every round each cluster of at least `--realign-min` (20) spikes is realigned to its own median,
  only its N largest channels voting; the shift moves every channel of the raw windows and of the
  method's, at most `--realign-maxlag` (3) samples from the stored position.  The strip, the pool
  rkk, the islands and the merge read the windows at that alignment.  Each realign starts from the
  stored windows and removes the cluster's median shift; no file is re-timed.
- Measured on 0312 g8, two chunks, islands off, against the curation in progress: ARI 0.682 off,
  0.756 / 0.757 / 0.755 at top 1 / top 2 / all channels; purity 71.4 / 72.4 / 72.6 / 71.2 %; spikes
  in clusters holding two curated cells 14.1 / 12.5 / 11.2 / 15.7 %.  Realigning at all is the
  large step; top 2 is the best count by a small margin.  The table and its limits are in
  `fiber_polish.py`'s header.
- With the island pass on (the full polish): purity 74.3 % with and without; ARI 0.456 off, 0.723
  at top 2; curated cells found 11 / 14; the island pass moves less than half as many spikes on
  realigned clusters.  Not measured: a whole session, a session with its `.fil`.
- With 0 the stage writes what it wrote before (test).  test_polish: the shifts recover a planted
  jitter, a third channel with its own timing does not vote at top 2, small / reserved / noise
  clusters stay as stored, repeated realigns do not accumulate.

## [0.71.8] — fiber-unmix-children: the one-unit spikes as children of their unit
- A flat `.clu` has to choose: the spikes `fiber-unmix` names one unit for sit apart from it
  (`--one-as cluster`, one cluster of 236,571 spikes of 342 units on 0312 g8; `units`, one more
  cluster per unit) or inside it (`assign`), where the one in ten that is wrong can no longer be
  told from the unit's own.
- `fiber-unmix-children <base> <g> --method M --stage S` writes the stage as the hierarchical
  triple under `S_h`: in the `.clu` each one-unit spike is in its unit; in the `.clc` the unit's own
  spikes are its self child (unit + 10000) and the one-unit spikes a second child (20000 and up);
  the `.clp` maps child to parent.  Klusters then shows a unit with what unmix would add, as one
  child to keep, cut or move.  It reads the stage's `.clu` and manifest only, so it runs on a
  finished stage, and gives the same files from any `--one-as` form.  A row moved by hand since
  stays where it is.  `--collisions` hangs the parked collision spikes under their first unit too.
  The stage's `.eap` / `.spkc` are linked under the new tag.
- `fiber-unmix --children 1` runs it at the end of the stage (plan: `params: {children: 1}`).
- test_unmix_children: the triple from the three forms, hand-moved rows, id ranges, the refusals.
  Opened in Klusters (offscreen, a synthetic session): the parents, children and sizes written are
  the ones loaded, nothing renumbered.  Not looked at on a real session in Klusters.

## [0.71.7] — fiber-unmix --spkc 2: cleaned rows by residual add-back
- The `.spkc` of 0.70.0 fits ONE partner template into a snippet by least squares, with two
  hand-set accept rules.  On the first real run (0312 g8) it left 10 % of the collision rows
  uncorrected and made 4.4 % of the corrected records larger.
- `--spkc 2`: the cleaned window is the raw window with every OTHER placement of the pursuit
  subtracted (`fiber_unmix.add_back`) -- what YASS and DARTsort call the cleaned waveform.  The
  pursuit is the one `fiber-unmix` already runs (whitened, sub-sample, amplitude prior, joint
  refit); the templates of the subtraction are taken in the raw signal at its own placements
  (`raw_templates`), so a placement's time and amplitude mean there what they meant to the pursuit.
  Any number of partners; kept spikes near a noise detection are cleaned too; no `.eap` needed.
- Written as the stage's `.spkc.standard` only.  `--spkc 1` (the two-template fit, both waveform
  variants) stays the default, and Klusters still rebuilds its own corrected rows from the `.eap`:
  this is a file to measure with, not yet what Klusters shows.
- test_unmix: 39 checks.  On the synthetic recording, 1,117 collisions with a hidden partner: the
  error against the record before the partner is 1.9 % of the raw row's (median), 10 % (worst);
  isolated spikes get no record; rows out of time order give the same records.
- Not measured: a real session (it needs the `.fil`), and two kept spikes that overlap far from
  any noise detection are not covered (the pursuit only runs around the spikes it explains).

## [0.71.6] — fiber-polish: the core cut and the quality value as options (off; no gain measured)
- `fiber-polish` used none of the tools ported from Klusters.  Three options, all OFF by default:
  - `FK_POLISH_CORE_CUT` 1 / 2 (`--core-cut`): `fiber_corecut`'s core cut beside / in place of the
    residual strip, on clusters of at least `FK_POLISH_CC_MIN` spikes.
  - `FK_POLISH_MERGE_Q` (`--merge-q`): a union is refused when its quality value exceeds the worse
    of its two parts' by more than this.
  - `FK_POLISH_MERGE_Q_MAX` (`--merge-q-max`): a union is refused when its quality value exceeds
    this.
- **Measured** on sirotaA-jg-000005-20120312 group 8 against the curated file, island pass off
  (table in the module header): the core cut beside the strip gives +2.1 points of purity for a
  quarter of the spikes held (85.8 -> 59.6 %); in the strip's place it is worse than the strip
  (82.3 % against 83.8 %).  "Worse than the worse part" does not separate wrong unions from right
  ones (AUC 0.48 on 242 judged unions, 46 of them wrong).  The union's quality value does better
  (AUC 0.74), but a bound of 0.2 run for real moved purity by 0.2 points: the merge made other
  unions in place of the refused ones (33 wrong in place of 46, about the same number of spikes).
- So: no default changes, and with the options off the result is the one before (the merge draws
  the same samples in the same order).  Not measured: a full polish with islands, and `MERGE_Q`
  run for real.
- test_polish: 31 checks (the guard and the bound refuse a union of two amplitude levels and keep
  two fragments of one cell; the core cut parks an intruder and leaves a cluster of one kind).
  `analysis/polish-corecut-quality` in the project has the runs.

## [0.71.5] — fiber-pipeline: a super-sampled .spk beside the base-rate one is the same method
- A group holding `.spk.stderiv_C5.<g>` and Klusters' super-sampled `.spk.stderiv_C5_U4.<g>` made
  the launcher report "cannot pin ONE method token" and name everything `stderiv`; `fiber-session`
  then stopped on "several 'stderiv' variants exist" (sirotaA-jg-000005-20120312 group 8).
- `infer_session_variant` leaves `_U<f>` tokens out, as it does `_D` aliases: the token is the
  base-rate one and the stages are handed it.  Two different base-rate methods are still not
  pinned.  The resolver itself (`neuro_io.resolve_input`) is unchanged: a stage called by hand
  with the bare family name still asks for the exact token.
- test_pin_method_supersampled (4 checks, dry runs).  Checked on the launcher's dry run only;
  the later stages were not run on a session that holds a `_U` copy.

## [0.71.4] — a reference .spkc and shared cases for the collision fit
- `test/golden/golden.spkc.standard.1` (written by neurosuite-3's `writeSpkc`): `read_spkc` reads
  every field and `write_spkc` reproduces the bytes.
- `test/golden/spkc_fit_cases.bin`, written by `tools/gen_spkc_fit_cases.py`: 26 collision records
  with the result `fiber_spkc.fit_partner` gives -- accepted or not, the offset, the corrected
  record (21 accepted, 5 refused).  test_golden_formats checks `fiber_spkc` still gives it;
  neurosuite-3's `core_test_golden_formats` runs `decollide_fit.hpp` on the same file (26 of 26
  identical there).  A change of the fit on one side now fails the other's test.
- Both files are in `contract.yaml` and `test_shared_contract.py`.

## [0.71.3] — a dedup renumbers the .spkc instead of moving it aside
- `apply_spike_keep` (fiber-refine --dedup) moved every `.spkc` of the group aside as `.stalebkp`,
  because its index names spike rows.  A `.spkc` over the spike set being subset is now rewritten:
  the records of the rows kept, under their new row numbers; the dropped rows' records go with them.
  A record is its row's own corrected waveform, so it stays right when other rows are removed; the
  `.eap` is subset with the same mask, and `fiber-spkc` rebuilds the file from it at any time.
- A `.spkc` over any other count, or unreadable, is still moved aside.  The rewrite runs after the
  group's files are committed and is not part of that transaction: if it fails the file is moved
  aside as before.
- test_dedup_perspike: 6 new checks (renumbering, the row still holds its own raw waveform, another
  count moved aside, another group untouched, a second run changes nothing).

## [0.71.2] — the .spkc: three faults found in a review
- **A class's home could be a mixture.**  It was the cluster holding most of the rows naming only
  that class, and `fiber-unmix` leaves every unit's one-unit spikes in ONE cluster: for a unit that
  lost more spikes than it kept, that cluster was the largest holder and its mean the "template".
  `fiber_spkc.prefer_provenance`: the cluster the `.tcl` says the class was made from, while it
  still holds 30 of those rows.
- **`--eap resolved` named no unit's own spikes**, so the only rows naming a class alone were those
  one-unit spikes: every class's home was that mixed cluster.  It now also marks the kept spikes of
  the units the explained detections name (the same `.spkc` as `--eap all`: test_unmix).
- **A partner was fitted and subtracted without the row's own template.**  Fitted alone, a
  look-alike partner within reach of the peak takes the own spike for itself (test_spkc shows it
  accepted at 0.8+ of its template on a row that holds only the own spike).  `correct_row` subtracts
  nothing from a row whose own unit has no template.
- The same rules are in neurosuite-3 (Klusters).  Parity re-measured: the same `.spkc` as Klusters,
  byte for byte, on a synthetic session where three in four spikes of both units sit in one mixed
  cluster.
- test_unmix now runs the stage with the `.spk` present: 1,724 of 1,745 collisions are in the
  `.spkc`, with 310 `partial` rows that also hold a second kept unit, and nothing else.

## [0.71.1] — docs: the plan for high-density probes
- `docs/neuropixels-plan.md`: the design plan for Neuropixels 1.0 / 2.0 (2026-11-22), linked from
  `docs/index.md`.  A plan only: nothing in it is built, and no such recording has been sorted.

## [0.71.0] — fiber-flag-collisions: two-spike windows flagged before the sort
- **New stage `fiber-flag-collisions`.**  A label-free score per spike from the `.spk` alone: how
  far the noise-normalised energy away from the peak rises above what spikes of the same peak
  energy have there (in MADs).  A spike above `--score-min` (default 12), or with another detection
  within half a window, is added to the exclusion mask `fiber-session --exclude-clu` reads (as 2;
  an existing artifact mask is kept).  The sort then runs without them and `fiber-unmix` explains
  them afterwards.  Plannable, not in `all`.
- Measured on sirotaA-jg-000005-20120312 group 8 against the 7,418 spikes with another detection
  9-26 samples away: AUC 0.969 against kept, isolated spikes; at the default 66 % of those pairs,
  5.8 % of all spikes and 1.5 % of kept, isolated spikes are flagged (docs/stages.md has 8-20).
  How often a collision with an UNDETECTED partner is flagged was not measured on real data.
- **What it does NOT do** (same group, chunks 2-5, 130,441 spikes, `fiber-session` with and without
  the flags, against the curated file, time-local purity): the sort is no better for having been
  made without the flagged spikes.  Purity 75.0 % without the flags, 76.5 % with them excluded --
  and 76.4 % when the same spikes are simply dropped from the sort made WITH them; clusters >= 90 %
  pure 26 %, 25 % and 29 %.  The gain is the spikes removed, not better clusters.  The run with
  the flags took 27 minutes against 33, but other jobs shared the machine: not a timing.
- The threshold is on the score, not on a quantile of it: a quantile flags a fixed share whatever
  the group holds (with one spike in ten a collision, the top 2 % is a fifth of them).
- **`fiber-unmix` and a `.res` that is not sorted.**  `unmix()` refused one, and the real session's
  `.res` has 74 rows out of time order (a realign leaves them).  It now works in time order and
  returns in row order; the same answers, row for row (test_unmix).

## [0.70.0] — the sparse .spkc: collision rows with the partner subtracted
- **`.spkc`** (`neuro_io.read_spkc` / `write_spkc`, `SPKC_VERSION` 1; `contract.yaml` `contract: 3`):
  the corrected records of the FEW spike rows whose `.eap` row names a partner unit, as a row index
  plus those rows' records.  The `.spk` stays the raw cut of the recording.  The format is
  neurosuite-3's (`doc/ndmanager-plugins/formats/spkc.md`); Klusters builds the same rows in memory
  and serves them in place of the `.spk`'s.
- **`fiber_spkc`** and the **`fiber-spkc`** command: the numpy mirror of neurosuite-3's
  `core/decollide_fit.hpp`.  A partner's template is fitted into the record within a few samples of
  the offset the `.eap` holds, jointly with the row's own template and to a fraction of a sample,
  and subtracted when its amplitude is plausible and it removes at least 5 % of the residual.  The
  amplitudes are not stored: the fit is redone each time and returns the offset it found
  (`--write-offsets` puts it in the `.eap`).
- **`fiber-unmix`**: a collision goes INTO the unit on its detection when that label is confident
  (`--collision-as unit`, the new default; `cluster` is the 0.68 behaviour), and the stage's `.spkc`
  is written for the standard and the method `.spk` (`--spkc 1`).
- A dedup of a group moves its `.spkc` files aside as stale (they name rows).  Not covered by a test.
- Parity, measured 2026-11-23 outside the test suite: on 2,000 random cases `fit_partner` and
  `decollide_fit::fitPartner` made the same accept decision and found the same offset, the shift
  within 2e-10 sample, and the corrected int16 records were identical; on a synthetic session with
  40 planted collisions `fiber-spkc` wrote the `.spkc` Klusters wrote, row for row and record for
  record.  `test/test_spkc.py`: 60 planted collisions among 900 rows are exactly the rows corrected
  (error against the record before the partner under 0.1 % of the raw row's), rows naming a partner
  that is not there are left alone, the fitted offsets are the planted ones.
- Synthetic data only: no real session has been through it.

## [0.69.0] — fiber-clean: the core cut and the quality value as a stage
- **New stage `fiber-clean`.**  One pass over a flat `.clu`: the core cut on every cluster of at least
  `--cc-min` spikes (RAW `.spk.standard`), then the quality value of what is left (method `.spk`);
  cut-off spikes, clusters at or above `--q-dirty`, clusters left under `--min-keep` and the `--junk`
  clusters go to the noise cluster.  Cluster 0, the noise and reserved clusters are untouched.  Writes
  the stage's flat `.clu` and `<base>.clean.<method>.<g>.<stage>.tsv`.  Plannable, not in `all`.  With
  `fiber-unmix` it closes the loop clean -> unmix -> sort what is left (docs/stages.md).
- **`fiber_corecut`**: a numpy port of neurosuite-3's `corecut.h` (Klusters' Split Off Spurious Spikes)
  and of `waveformquality.h` (the waveform view's quality dot).  Against the header on
  sirotaA-jg-000005-20120312 group 8: the same keep mask, spike for spike, on 40 clusters of 200-5,000
  spikes, 8 of 6,000-22,000 and (ordering a subset of 2,000) 4 of 6,400-10,400; `fiber_clean.clean`
  relabels 643 clusters (279,964 spikes) exactly as the analysis script that drives the header.  No
  cluster above 40,000 spikes was compared.  The port was 3 x faster than the header's serial loop on
  the large clusters (BLAS).
- It trades yield for purity (same group, fs_polish, time-local purity against the curated file):
  purity 93.0 -> 95.8 %, clusters >= 90 % pure 57 -> 66 %, curated spikes held 77.1 -> 53.7 %.
- Run through `fiber-pipeline` on that group (fs_polish, `junk: 2769`, 4 minutes): 456 clusters kept,
  the same labels as the analysis script's except that the 3 artefact spikes stay in cluster 0.

## [0.68.0] — fiber-unmix: the noise cluster explained on the .fil
- **New stage `fiber-unmix`.**  After a cleaning pass the noise cluster is mostly spikes of units the
  sort already holds, alone or summed (sirotaA-jg-000005-20120312 group 8: about 7 in 10 fit one kept
  unit, 1 in 10 is a detectable sum of two; re-sorting that noise gave units 84 % pure against 96 % for
  the kept ones -- analysis/fs-polish-clean-resort).  The stage takes the kept units as a MASK and as
  templates, and pursues only the noise detections, on the continuous `.fil`, with `fiber_deconv`, per
  block of the recording.  Each gets a kind: `one` (a kept unit), `collision` (two kept units in one
  waveform, the second detected or hidden), `shadow` (a second detection of a neighbour's flank),
  `partial` (a kept unit and a remainder) or `unexplained`.  The first three leave the noise cluster
  (`--one-as cluster|units|assign`); the last two stay for the next sort.  Writes the stage's flat
  `.clu`, `<base>.unmix.<method>.<g>.<stage>.tsv` and the `.eap`/`.tcl` membership (kept spikes: own
  class at offset 0; explained detections: the classes in them).  Nothing is subtracted from a file.
  Plannable (`{stage: fiber-unmix, in: ..., out: ...}`), not in `all`; skips reserved clusters itself.
- **Templates reach beyond the `.spk` window** (`--extend`, default 8 samples each side).  With the
  window's own length a spike's tail stays in the signal as if it were somebody else's: on the test
  recording 37 % of the second detections on a flank were left unexplained at `--extend 0`, 4 % at 8.
- `fiber_deconv.build_model` (noise model + atom bank + equivalence classes, what `deconvolve` built
  inline) and `deconvolve(..., equiv=, thr=)`, so templates can come from other detections than the
  ones pursued.  `deconvolve`'s results are unchanged (test_deconv, test_session_deconv).
- `fiber_decollide.write_eap_membership(..., own=(rows, units))` marks spikes with their own class at
  offset 0, and a manifest row with a negative `k1`/`k2` writes no cell for that slot.
- Limits: only DETECTED events are examined -- a spike under a kept spike that never crossed the
  threshold still needs a subtraction from the recording; two spikes a few samples apart are mostly
  read as `one`; the `.eap` is spikes x classes bytes (`--eap resolved|off` for less).
- Checked on a synthetic 150 s recording with planted cases (test/test_unmix.py: one 95 %, collision
  94 % with both units right, shadow 96 %, unit + unknown cell 100 % kept in the noise, a cell without
  a template 100 % kept in the noise, detections on bare noise 0 %).  NOT run on a real session: the
  machine it was written on has no `.fil`.

## [0.67.37] — dedup: super-sampled spaces, the EAP table, Klusters working copies
- **`fiber-refine --dedup` no longer breaks a super-sampled space.**  `neuro_io.apply_spike_keep` read
  every `.spk` of the group at the session's `nSamples`.  A `<base>.spk.<token>_U4.<g>` (Klusters'
  super-sample mode, `ndm_extractspikes --supersample`) holds 4 x that per channel, so it came out at
  4 x the spike count, was judged stale and moved to `.stalebkp` -- while the same space's `.fet`,
  `.clu` and tick `.res` were subset.  Each waveform file is now read at its token's geometry
  (`perspike_row_samples`) and subset row for row.
- **The EAP membership table is subset with its stage.**  `<base>.eap.<g>[.<stage>]` has one row per
  spike and was not in the sweep: after a dedup every row past the first dropped spike named another
  spike.  `read_eap_file` / `write_eap_file` take a path.
- **A Klusters working copy refuses the dedup.**  With any `<file>.pending` of the group present the
  dedup raises before writing: Klusters has the session open (or crashed with it), and its copies were
  being treated as a stage named `pending` -- subset or quarantined under it.
- **Files of a type the sweep does not know are named.**  `neuro_io.PER_SPIKE_TYPES` and
  `NOT_PER_SPIKE_TYPES` list what a group's files are.  A binary group file in neither gets a warning
  on stderr after the dedup (it may be per-spike, and is then stale); `--dedup-stale error` refuses
  before writing.  Text sidecars and backups are not asked about.
- Found by running the dedup on a 100-spike group with `standard` and `standard_U4` files
  (claude/pipeline-audit-2026-11-20.md, H1).  Not run on a real session.
- Tests: `test/test_dedup_perspike.py` (16 checks; on 0.67.36 it fails at the first: the `_U4` `.spk` is quarantined).

## [0.67.36] — fiber-config-edit: a form editor for fiber-kit.yaml
- **New command `fiber-config-edit [fiber-kit.yaml]`** (Qt >= 6.8, the `[editor]` extra; opens `$FK_CONFIG`,
  else `./fiber-kit.yaml`).  The file's own banner sections are drop-downs; each `FK_*` knob is a row typed
  from the lead of its comment -- `0 | 0/1` and `0 = off, 1 = on` are switches, `auto | nst | fil | spk` a
  choice list, the rest a text field (numbers right-aligned, outlined when outside the documented `lo-hi`).
  A knob that is off is greyed, and so is every `FK_X_*` under an off `FK_X`, with the gate named beside it.
  A value that differs from the documented default shows that default and a button back to it; an edited
  value shows what the file had.  The embedded plan's steps are rows with a tick (commented in or out).
  Pointing at a knob, a section heading or a note between knobs shows its whole comment in a side pane.
  Filter by name / value / help text, "Edited only", "Hide off", a review dialog with the diff.
- **Lossless.**  The file is never re-serialised: only the value token of an edited line is rewritten (the
  padding absorbs the width so the comment column stays), and a toggled step gains or loses its `# `.  All
  five shipped configs round-trip byte for byte; a save is YAML-checked first and written atomically.
- The typing is a heuristic read of the comments, not a schema: on fiber-kit-exp.yaml it finds 45 switches,
  29 choice lists, 349 numbers and 29 text knobs; 33 numbers have no documented default, and the off/gating
  rule (name prefix) marks 5 knobs as gated.  A knob it types wrongly is still editable as text-in-a-list;
  the stage's own check of the value is unchanged.  `fiber-config-edit --check FILE` prints the reading.
- Structural plan edits (add, reorder, rewire) stay in `fiber-plan-edit`.
- Tests: `test/test_config_editor.py` (49 checks; the window is built off-screen when PySide6 is present).

## [0.67.35] — fiber-residual-merge tuned; a threshold sweep from one run (--replay)
- **Tuned defaults: `FK_RSM_ACC_THR` 0.7 -> 0.675, `FK_RSM_SHIFT` 0 -> 2, `FK_RSM_STRIP_K_ON` 3 -> 6.**
  g6 of 0316, 80 min sorted without cross-chunk linking (1,961 fibers), curated `.clu` (contaminated:
  read differences).  35 configurations searched on minutes 0-54, the choice checked on 54-80 and run
  through the command on the whole session:

  | whole session | clusters | acc | purity | good | complete | mixed | time |
  |---|---|---|---|---|---|---|---|
  | input | 1961 | 0.119 | 73.4 | 59.6 | 8.3 | 19 | — |
  | fiber-xcorr-merge, tuned profile (knn split off) | 1388 | 0.176 | 73.2 | 65.2 | 24.9 | 18 | 337 s |
  | fiber-xcorr-merge, plan 10 | 837 | 0.317 | 69.1 | 66.1 | 43.9 | 13 | 66 s |
  | fiber-residual-merge, 0.67.34 defaults | 1562 | 0.187 | 73.0 | 62.2 | 21.4 | 21 | 240 s |
  | **fiber-residual-merge, tuned** | 1345 | 0.241 | 72.1 | 62.5 | 27.8 | 16 | 407 s |

  | acc / purity / mixed | 0-54 min (tuned on) | 54-80 min (held out) |
  |---|---|---|
  | input | 0.124 / 77.0 / 12 | 0.165 / 61.8 / 7 |
  | fiber-xcorr-merge, tuned profile | 0.176 / 77.0 / 12 | 0.199 / 61.3 / 3 |
  | fiber-residual-merge, 0.67.34 defaults | 0.205 / 76.7 / 11 | 0.205 / 61.3 / 10 |
  | fiber-residual-merge, tuned | 0.266 / 75.9 / 9 | 0.244 / 60.7 / 11 |

  `acc` is fiber-tune's `all_acc`.  What tuning bought: accuracy and completeness, for about a point of
  purity; the gain holds on the held-out minutes (0.205 -> 0.244).  What it did not buy: against the
  tuned fiber-xcorr-merge it is more accurate and more complete but a point less pure, with less `good`,
  and on the held-out minutes it leaves 11 mixed clusters to that stage's 3.  It still replaces
  fiber-xcorr-merge in no shipped plan; the exp plan keeps it as a branch.
- **The selection rule is not fiber-tune's objective.**  `all_acc - 0.005 * merges` rises all the way
  into a collapsed sort: the best objective of the whole search (0.317) is a run that fuses 1,169
  fibers into 40 clusters and counts 4 "merges" -- a blob of ten units has no second unit at 20 %, so
  the penalty goes DOWN as the sort gets worse.  (With the 0.67.34 values, acceptance 0.2 takes 745
  fibers to 37 clusters at 0.290 and 3 merges.)  The rule used instead: the highest
  `all_acc` whose spike-weighted purity stays within one point of the INPUT sort's (over-split before
  false merges).  Worth knowing for any fiber-tune search that can reach a collapse.
- What the search found, per knob (all at equal purity unless said; details in section [I]):
  `SHIFT` 2 alone 0.231 -> 0.252; `STRIP_K_ON` 6 (with `K_OFF` 4) 0.250; both 0.265.  The on-channel
  term OFF scored a little higher (0.255; 0.271 with `MERGE_ALIGN` klusters) and was not taken -- it is
  what keeps a different cell at the same site out, and this curation cannot price that.  The
  off-channel term off: per-unit precision 0.58 -> 0.51; it carries the purity.  `MERGE_ALIGN` klusters:
  helps alone (0.241), not on top of the two (0.260).  `MIN_N` 25: more `good` (67 -> 71-75), no more
  accuracy, twice the time.  `K` 2.5, `MERGE_ALIGN` peak: worse.  `COS` 0.3 / 0.7, `WIN` 16, no
  refractory veto, `K_OFF` 4: no difference worth a default.
- **`--replay <table>`.**  A run at threshold t is exactly a run at any lower threshold truncated at
  the first pair popped below t (the heap pops in descending acceptance; a lower threshold only adds
  pairs below the others).  The `.rsm` table is that pop log, now with the run's settings in its first
  line and six decimals of acceptance; `--replay` reproduces the run at any `--acc-thr` at or above the
  table's without scoring a pair, and refuses a table written at a HIGHER threshold than
  the one asked for, with other settings, or for other clusters.  This is what made the search affordable: every
  configuration gave its whole `ACC_THR` curve from one agglomeration.
- `test_residual_merge.py`: the tuned defaults keep the fixture's partition; replay == direct run at
  five thresholds; the `--replay` CLI and its refusals (30 checks).

## [0.67.34] — fiber-residual-merge: the reverse residual strip in fiber-xcorr-merge's flow
- **New stage `fiber-residual-merge`** (`fiber_residual_merge.py`, `FK_RSM_*`, section [I] of the config).
  fiber-xcorr-merge's flow, step for step -- clusters >= `MIN_N` on the standard `.spk`, a
  confidence-ordered agglomeration (best pair first, re-template after every union), the refractory
  CCG veto, `--chunks`, the `.clc`/`.clp` hierarchy carried, the drift table emitted, `--gt-clu` -- with
  a different SCORE.  Instead of the roll cosine of two median waveforms: the share of each cluster's
  SPIKES that land inside the other cluster's residual-strip tails (the gain-free on- / off-channel
  residual of 0.67.31), the minimum of the two directions, under the CLEANER cluster's tails.  The
  rules are the ones measured for fiber-polish's merge (0.67.33): cleaner tails, greedy with
  re-templating, `ACC_THR` 0.7.  Two conservative pre-filters keep it affordable: template cosine >
  `COS`, and each cluster's MEDIAN must itself pass the other's strip.  Writes
  `<base>.rsm.<group>.<out>.tsv`, every pair at or above the threshold with its verdict.
- **Not a win yet.**  Measured 2026-11-19 on g6 of 0316, five 18-min chunks sorted without cross-chunk
  linking (1,961 fibers), against the curated `.clu` (itself contaminated; read differences):

  | run | unions | clusters | purity | good | complete | mixed | time |
  |---|---|---|---|---|---|---|---|
  | input | — | 1961 | 73.4 | 59.6 | 8.3 | 19 | — |
  | fiber-xcorr-merge, tuned profile (knn split off) | 573 | 1388 | 73.2 | 65.2 | 24.9 | 18 | 337 s |
  | fiber-xcorr-merge, plan 10 (cos 0.96, min-n 15) | 1124 | 837 | 69.1 | 66.1 | 43.9 | 13 | 66 s |
  | **fiber-residual-merge, defaults** | 399 | 1562 | 73.0 | 62.2 | 21.4 | 21 | 240 s |
  | `--min-n 15` | 798 | 1163 | 72.2 | 68.5 | 19.7 | 23 | 709 s |
  | `--acc-thr 0.8` / `0.9` | 149 / 1 | 1812 / — | 73.6 | 60.8 | 15.6 | 19 | 153 s |
  | `--shift 2` | 428 | 1533 | 72.8 | 62.4 | 22.4 | 21 | — |
  | `--merge-align klusters` | 596 | 1365 | 72.7 | 63.1 | 22.2 | 22 | — |

  At its defaults it is the conservative of the two: the same purity as the tuned fiber-xcorr-merge,
  fewer unions, less `good`, less completeness.  `--min-n 15` has the most `good` of any run and pays a
  point of purity and 3x the time.  `ACC_THR` is read against a cluster's acceptance of itself, ~0.85-0.9
  at k 3 / 3, so 0.9 merges nothing.  One sort, one curation, nothing searched; the input is the
  unlinked session sort, not the linker output the exp plan hands a merge.
- **So it does not replace fiber-xcorr-merge in any shipped plan.**  `fiber-kit-exp.yaml` runs it as a
  BRANCH: `merge-resid` (exp_linked -> exp_rsm) beside `merge`, and `psame-resid` (exp_rsm ->
  exp_rsm_psame) beside `psame`, so one run gives both lines from one linker output.  The swap is one
  line (in the plan's notes).  `fiber-kit-best.yaml` / `-klusters.yaml` do not inherit the branch.
  `plans/11-session-residual.yaml` is plan 10 with the stage swapped, carrying the table above.
- What the synthetic test pins (`test_residual_merge.py`, 22 checks): fragments of one cell fuse; a
  different shape at the same site is kept out by the on-channel term and the same shape at the next
  site by the off-channel term; a population at 0.65x amplitude is kept apart (the residual is
  gain-free but normalised by the spike's own energy, so it sits at ~2.4x the noise residual); a
  half-and-half mixture is judged under the clean fragment's tails and not merged, though under its own
  it would accept 97 % of the clean one; the refractory veto; `--shift`; order independence; the CLI
  with its hierarchy and table.  The chunk-run contract is in `test_chunks.py`.
- `fiber_xcorr_merge.carry_hierarchy` / `emit_drift`: the two blocks of that stage's `main()` lifted
  into functions, unchanged, so both merges share them.
- Wired into `fiber-pipeline` (an alternative-linker stage, native `--chunks`), the plan editor,
  `fiber_bench`'s knob prefixes and `fiber_chunks.SUPPORTED_STAGES`.

## [0.67.33] — fiber-polish: strip + pooled rkk, small-leaf t-SNE islands, reverse-strip merge
- **New stage `fiber-polish`** (`fiber_polish.py`, `FK_POLISH_*`, section [H] of the config). Four
  operations on a finished `.clu`, all scored on the RAW windows at their stored alignment:
  - *loop* × `LOOPS`: strip every cluster ≥ `STRIP_MIN` with the gain-free on/off residual (0.67.31),
    pool the parked spikes with every cluster < `POOL_MAX`, and re-cluster the pool with a
    full-dimensional rkk (every column of the session's feature space). The pool's remainder goes
    to a residue cluster with a real id — nothing the stage parks ends in cluster 0 or 1.
  - *islands*: each cluster is cut into ≤ `LEAF`-spike leaves by median bisection along its first two
    PCs; each leaf gets a resampled t-SNE consensus; every community but the leaf's largest is an
    island, and moves only when its median fits another cluster's median `ISLAND_MARGIN` better than
    its own parent's (gain-only residual, the parent's median taken without it).
  - *merge*: the residual strip in reverse. A pair merges when at least `MERGE_THR` of each cluster
    survives the other's strip. Greedy with re-templating after every union (no union-find chaining),
    under the cleaner cluster's tails.
- Measured 2026-11-18 against the curators' labels (`good` = kept spikes in a ≥50-spike cluster whose
  dominant curated label is their own; `complete` = share in the largest cluster of their unit):

  | sort | clusters | purity | good | complete |
  |---|---|---|---|---|
  | 0312 g6 chunk 19, standard | 178 → 80 | 63.6 → 73.8 | 62.7 → 78.7 | 33.8 → 42.6 |
  | 0312 g6 chunk 19, hybrid | 110 → 63 | 64.1 → 72.8 | 63.5 → 77.9 | 71.8 → 56.4 |
  | 0312 g6 t 24–36, hybrid | 110 → 71 | 68.1 → 70.7 | 67.8 → 73.7 | 51.3 → 55.5 |
  | 0316 g6, hybrid, 5 unlinked chunks | 750 → 322 | 73.4 → 71.9 | 59.6 → 77.1 | 8.3 → 25.2 |

  The CLI reproduces the chunk-19 hybrid row stage for stage. **Untuned**: every default is the value
  those runs used. What the table does not hide: the island pass buys purity and costs completeness
  (4–15 points a pass) — on a sort that starts complete, the chain is a trade; the loop cost 6.6
  points of purity on the multi-chunk 0316 run and none on single-chunk windows (cause untested);
  and the curated labels are themselves contaminated.
- **`MERGE_THR` does not transfer from clean pairs.** 0.3 separated 29 clean fibers at AUC 0.99
  (template cosine 0.97) and collapsed a whole sort to 9 clusters: a contaminated cluster's own tails
  are inflated, so it accepts everything, and union-find chained the acceptances. Hence the cleaner
  cluster's tails, the re-templating, and a default of 0.7.
- Two fiber-session knobs for what the route needed: `FK_SESSION_RKK_REALIGN_MAXLAG` (the lag
  half-width of the rkk realign loop and Block N — a literal 6 at both sites) and
  `FK_SESSION_RKK_DIMS` (`--rkk-dims` had no knob). Measured with `RKK_REALIGN_ITERS` 5 / 12 / 9 on
  chunk 19: 248 → 325 fibers, `good` 62.7 → 62.1 %, 345 s → 597 s — finer splitting, not more correct
  spikes; it pays only with a merge after it.
- **Config.** `fiber-kit-exp.yaml` runs the route: `RKK_REALIGN_ITERS` 5, `MAXLAG` 12, `RKK_DIMS` 9,
  and the plan gains a BRANCH at its end — `polish` (fiber_session → fs_polish) and `rdr-polish` — so
  one run of the exp plan yields both `exp_psame` and `fs_polish` to compare. The branch is last on
  purpose: every other step runs exactly as before. `fiber-kit-best.yaml` / `-klusters.yaml` do NOT
  inherit any of it (`BRANCH_DROP_STEPS`, `HELD` in `gen_best_profile.py`): the profile was confirmed
  without the branch and at 2 / 6 / 6. `fiber-tune`'s default `score_at` now follows the plan's main
  line, so it is still `psame`.
- **Repairs to 0.67.31 / 0.67.32**, which shipped with the repo's own checks failing: the ten
  `FK_CONS_RESID_*` knobs were in no config template (now in section [6]); `docs/stages.md` and
  `plans/TEMPLATE-all-stages.yaml` were stale; `__init__.__version__` was still 0.67.30.
- Wired into `fiber-pipeline` (post-sort stage, shielded), the plan editor, `fiber_bench`'s knob
  prefixes and `fiber_chunks.SHIELD_STAGES`; cluster 0 is never touched, so a shielded chunk stays
  shielded. Writes a flat `.clu` — the `.clc`/`.clp` hierarchy is not rebuilt. The island pass needs
  the `[consensus]` extra. 21 + 3 tests.

## [0.67.32] — realigning before the residual strip spends the signal it needs
- Gravio, on the previous entry's claim that the residual-covariance mixture test failed because a
  clean unit's residual is dominated by alignment jitter: *"There should be no alignment jitter if
  the spikes are realigned before stripping."* He is right that the pipeline realigns —
  `consolidate` does one `fl.realign` per chunk and hands that frame to every pass — and neither of
  0.67.31's two measurements did it. Both redone, in three frames, on the same 22 clusters.
- **The jitter diagnosis was correct and does not rescue the test.** `rho(r1, contamination)` goes
  **−0.361 → +0.103** (chunk realign) **→ +0.134** (per-cluster), and `r1` itself collapses on the
  clean clusters exactly as the mechanism predicts (cluster 4: 0.507 → 0.184; 110: 0.474 → 0.181;
  12: 0.427 → 0.201). So jitter *was* what made clean units look structured. But +0.10 is not a
  detector, and cluster 229 — 0.0 % contamination — still carries the highest `r1` in its window
  (0.658) while cluster 3 at 53 % sits at 0.242. The blind spot stands; the reasoning for it was
  right and the conclusion unchanged.
- **Realigning does not help the strip and slightly hurts it**, which was not expected:

  | `align` | clusters | parked | precision | recall | keepers lost |
  |---|---|---|---|---|---|
  | `chunk` (the frame every pass gets) | 22 | 10504 | 0.43 | 0.27 | 11.0 % |
  | `cluster` (realigned to its own median) | 22 | 10319 | 0.43 | 0.26 | 10.8 % |
  | `stored` (chunk realign bypassed) | 22 | 10148 | **0.49** | 0.29 | 9.5 % |

  The reason is the one the template and the threshold already ran into: a contaminated cluster's
  own median is a **polluted alignment reference**, so aligning to it pulls the contaminant into
  the cell's frame and shrinks the residual that would have exposed it. The cost lands exactly
  where the strip was working — cluster 3 drops 0.80 → 0.63 precision, 11 drops 0.61 → 0.31, 184
  drops 0.27 → 0.08. A timing offset against the template is *information* about contamination,
  and a self-derived realign spends it.
- `FK_CONS_RESID_ALIGN` = `chunk` (default) / `cluster` / `stored`, validated like `--cons-mode`.
  **The default stays `chunk`** because of a confound that decides it: `stored` in that table is
  not an unaligned session, it is *this* session's curator-committed per-cluster realign, done
  after splitting — a good frame no fresh pipeline run has. The table shows a well-seeded alignment
  beating a self-derived one; it does **not** show that skipping the realign helps a raw session,
  which is not measured. `stored` is the lever for a `.spk` that already carries a curated realign.
- The template now comes from the same array the spikes are scored from, so frame and template can
  never disagree — unlike `strip`'s `tpl_align`, which sharpens the template alone (harmless for
  its calibrated quantities, but here it would inflate every residual it is subtracted from).
- 5 tests, including the mechanism in miniature: 30 spikes rolled 4 samples late read as residual
  at `stored` and are realigned away under `chunk`. 85 checks / 0 failed.

## [0.67.31] — the gain-free residual strip in fiber-consolidate, and an IQR gate that measured backwards
- `resid_pass` + `FK_CONS_RESID_*`: the pipeline twin of Klusters' "Strip Residual Outliers"
  (ns3 patches 1094/1095). `shed` scores a gain-blind distance under a `|T|` point kernel, so
  amplitude counts as distance and the off-template channels — where a spatially displaced
  intruder lands — carry almost no weight. This fits a per-spike gain on the template's own
  channels, takes `r = x − a·T`, and splits the residual's power by `u_c = E_c/max_c E_c`:
  `onr = Σ u_c q_c /(a²Eon)`, `offr = Σ (1−u_c) q_c /(a²Eon)`, each with its OWN robust tail and
  the flagged sets **unioned** — their sum scores 0.869 against 0.887 for the on-channel term
  alone, so summing dilutes whichever term carries the signal. A sibling of `shed`, not a
  replacement: `shed` stays calibrated to `FK_CONS_SHED_K`. Independent of `--cons-mode`, so it
  composes with strip/knn/shed or runs alone (`mode=off` with a tail set is a valid request, in
  `fiber-consolidate` and in `fiber-session`).
- **The IQR gate was asked for as a ceiling and measured as a mistake.** Requested: gate on the
  waveform IQR so the strip "only runs on relatively clean clusters" — the automated reading of
  the GUI finding that it works while the cluster is well defined. Measured over 22 clusters in
  two verified 12-min windows of `jg05-20120312` group 6 (t 24–36 and t 228–240 min, 192 min
  apart on purpose), scored against the curator's own `.clu`:

  | gate | clusters | parked | precision | recall | keepers lost |
  |---|---|---|---|---|---|
  | none | 22 | 10148 | 0.49 | 0.29 | 9.5 % |
  | `giqr ≤ 0.25` | 12 | 6119 | **0.27** | 0.15 | 9.2 % |
  | `giqr ≤ 0.20` | 11 | 6083 | **0.27** | 0.15 | 9.2 % |

  The ceiling halves precision, and structurally, not through a bad threshold: it rejects the
  clusters the strip is informative on (cluster 104 at 57 % contamination runs at precision 0.94
  / recall 0.85; cluster 2 at 78 % at 0.99) and admits the ones the curator left clean, where
  there is nothing to remove and the strip parks 6–14 % of good spikes at precision 0.00 —
  cluster 4 parks 1,354 of 9,673 and loses 14.0 % of keepers. Corrected for each cluster's own
  base rate the strip is most useful in the middle band, 15–40 % contamination (lift 1.6–3.0),
  and purely costly at 0 %. So the gate that matches the data is a **floor**. Both `iqr_max` and
  `iqr_min` ship, both default to **0 (off)**, because the clusters the curator left at 0.0 % may
  be clean or may be untouched and that confound decides how hard a floor is justified.
- The gate reuses `giqr`, the own-gain IQR `pure_iqr` already gates the claim on, because it was
  the best of six label-free predictors of the curator's contamination (Spearman ρ **0.743**;
  shape IQR 0.600, median `onr` 0.589, IQR of `onr` 0.666, median `offr` 0.680, no-gain fraction
  0.643). No new statistic was added.
- **One blind spot no candidate covered**, stated because it is the dangerous one: a near-even
  mixture of two cells of similar amplitude *and* similar shape. Cluster 3 at 53 % contamination
  scores `giqr` 0.188, inside the band of clusters at 0.0 % — and 53 % is past the per-point
  median's breakdown point, where the template is no longer the dominant cell's. A
  residual-covariance test was tried for it and **refuted** (ρ −0.361: a *clean* unit's residual
  is dominated by alignment jitter, so one dominant direction marks cleanliness, not mixture).
  The protection for that case is a seeded template (ns3 1095), not a gate.
- Per-cluster log lines carry the sited tails, which is the only way to see whether the
  thresholds are near the data; `FK_CONS_RESID_QUIET=1` silences them. 15 tests: both terms
  separately, each disabled on its own, the gain divided out (a half-amplitude spike of the same
  cell is not an outlier), the gate in both directions, independence from `--cons-mode`, the
  exclude list, `resid_min`, and the taper.

## [0.67.30] — the time-column guard failed on every realigned session
- Found by running 1088 on real data for the first time (`kern_pipe/ws_hyb`, a 30-min g6
  subsession with both `.fet` spaces staged). `looks_like_time_column` returned **False** for
  `sub.fet.stderiv_C5_D34.6` and `sub.fet.standard.6` even though the last column of each is
  `np.array_equal` to the `.res`.
- Cause: 0.67.27's guard required `np.all(np.diff(c) >= 0)`. A committed realign reorders spikes —
  `res_corr = res + ioff`, integer shifts of up to 10 samples a pass — so neighbours cross. On this
  file: **5 backward steps in 113,515 gaps (0.004 %), worst −14 samples, 121 exact duplicates**.
  Five spikes out of 113,516 were enough to make the guard reject a real time column.
- The effect was the opposite of the guard's purpose: `--fet-drop-time` silently did nothing on
  exactly the files it exists for, so `--fet-hybrid` would have stacked 33 + 25 = 58 columns
  carrying **two** time ramps — the configuration 1088 added the flag to prevent.
- `looks_like_time_column(values, monotone=0.9)` now takes a FRACTION of non-decreasing steps. A
  PCA component sits near 0.5 on this measure and a time column at 0.99996, so the separation is
  not delicate; `monotone=1.0` restores the old behaviour. On the real files the blocks now come
  out 33 → 32 and 25 → 24 as intended. 1 test, with realign-sized inversions and a duplicate.
- The lesson is the one the session keeps teaching: this passed seven tests and two generator
  gates, and was wrong on the first real file it saw, because every test fixture built its time
  column with `np.arange`.

## [0.67.29] — the residual terms reach the merge table
- `<base>.psame.<g>.<tag>.tsv` carried `into merged p rc dbic geo_z how` and stopped there, so the
  scale residual was computed, logged to stderr on a veto, and then thrown away. With 0.67.28 that
  table is the diagnostic: **the floor of each accepted merge is how a session's
  `FK_PSAME_SRESID_REF_MAX` gets chosen**, and the excess is what the score term actually charged.
  Four columns added: `sresid`, `sresid_ref`, `sresid_exc`, `sresid_pen`.
- `merge_table_rows(merges)` / `MERGE_TABLE_COLUMNS` pulled out of `main()` so the formatting is
  testable at all — it never was. A term the run did not compute (NaN, e.g. the floor with
  `sresid_ref` off) writes as an **empty cell**, not the string `nan`, so the column reads as
  missing in a spreadsheet rather than as a value. 4 tests.

## [0.67.28] — the scale residual as a score term, over the pair's OWN noise floor
Splitting a multi-unit cluster puts every child in the regime where the merge guards stop working.
Measured on the shipped defaults:

| guard | stops protecting below | why |
|---|---|---|
| scale-residual veto | `scale_min_n` 100 spikes — and `FK_PSAME_SCALE_VETO` is `0` in both profiles | a small fragment's mean is not a cell's template (AUC 0.943 → 0.764) |
| refractory cannot-link | **~1,101 spikes per cluster** at a 12-min chunk | `c_exp = 2.475e-6 · n_a · n_b`, and `refractory_gate` abstains below `min_exp` 3 |
| ΔBIC | never off, but biased **toward** merging as n falls | `dbic = [2ΔLL + k·ln n]/n` with `w_dbic` +0.6144: the complexity term is positive and grows as `ln n / n` |

A 757-spike cluster is already below the refractory threshold (`c_exp` 1.42) before any split; four
~190-spike children give `c_exp` 0.09. The ΔBIC bias moves from +0.15 to +0.48 logit (k=28) over the
same split — a free push toward merging, applied to exactly the units just separated.

- `split_half_residual(W)` — a cluster's spikes in two **interleaved** halves (so its own drift lands
  in both, not in the reference), each averaged, one fitted to the other as a scaled copy. That is the
  residual template NOISE alone produces at that spike count and SNR.
- `residual_reference(sr0_lo, m_lo, m_hi, sc, k)` = `k · sr0_lo/4 · (1 + sc²·m_lo/m_hi)`, from noise
  falling as 1/m. Validated against same-cell pairs: 2–5 % optimistic above 200 averaged spikes, ~17 %
  at 60–100. `m_*` are the spikes actually averaged (psame caps at 1000), not the cluster sizes.
- `FK_PSAME_W_SRESID` makes the residual a **score term**: the logit loses
  `w · max(0, sresid − reference)`. The veto could not do this — refusing the top pair leaves the loop
  to take the next-best, so it **reroutes** a merge instead of preventing it, and it has a cliff at
  `scale_min_n`. Only an EXCESS costs; a residual at or below the floor says nothing and must not read
  as evidence *for* one cell either.
- **Measured** (`analysis/sresid-reference/`, synthetic 32×8 template, per-spike noise sd 15): the
  different-cell excess beats the same-cell excess by 500–25,000× above 100 spikes, **74× at 50 spikes
  and 13× at 20** — the regime where `scale_min_n` switches the veto off entirely. At 20 spikes the
  same-cell cross residual reaches 0.189, so the fixed `scale_thr` 0.20 is about to start refusing
  correct merges; the adaptive floor keeps tracking.
- `FK_PSAME_SRESID_REF_MAX` refuses a merge whose noise floor alone exceeds it: at that spike count
  the shape test cannot tell the templates apart, and over-merging is the irreversible direction.
  Unlike the shape veto it does **not** reroute — the floor belongs to the dimmer cluster, so a
  cluster refused against one partner is refused against all. It also catches a *contaminated*
  cluster, whose own halves disagree and whose floor is therefore high.
- All off by default (`w_sresid` 0.0, `sresid_ref_max` 0.0): the logit is unchanged bit for bit, and
  `test_psame.py` asserts the merge list is identical. Known limitation carried over from 0.67.24 and
  now asserted in the tests: a look-alike cell that really *is* a scaled copy of its partner slips
  both the veto and the term — only `dbic` separates that one. 16 tests.

## [0.67.27] — only drop a column that IS the time, and say so when one is embedded
- Follow-up to 0.67.26, from the obvious question: *wasn't the time feature turned off?* It is — everywhere
  else. KlustaKwik's `useFeatures` default masks the last column off, which is **why** the time goes
  last (`ns3_sort_bench/adapters/fiber_kit.py::_compute_features`: "the last column is the spike sample
  index (time feature) so KK's `useFeatures` default of masking that one off works as expected"). In
  fiber-kit it is off more thoroughly still: `klustakwik.py` and `fiber_session` never read a `.fet` at
  all, they build features from the waveforms via `fiber_pca.cluster_features`. Of every `.fet` reader in
  `src/fiber_kit/`, only `fiber_consensus` uses one as a feature matrix (`fiber_subsession` slices rows to
  copy a subsession); so fiber-consensus was the one place without the mask.
- **Chunking does not mitigate it.** `consensus_neighbourhood` z-scores `features[idx]` where `idx` is the
  CHUNK's rows, so the ramp is renormalised to unit variance inside every chunk exactly like every PCA
  column. A shorter chunk narrows what the ramp spans, not what it costs: 1/d of the embedding, whatever
  `FK_CONSENSUS_CHUNK_MIN` is.
- `looks_like_time_column` — non-decreasing over the whole file — gates the drop. Not every `.fet` has one:
  `fiber_session`, `fiber_realign` and `fiber_manifold` write the time last, but `fiber_decollide`'s `.fet`
  is `cluster_features` alone, and blanket-dropping its last column would have eaten a real PCA component.
  `--fet-drop-time 1` is now safe to leave on across a whole session.
- The run log now states what happened to each block's last column, and says so loudly when one is being
  embedded: *"time column KEPT in the embedding -- KlustaKwik's useFeatures masks this one off;
  --fet-drop-time 1 does the same here"*. The default is unchanged (`auto` = drop only under
  `--fet-hybrid`), so no number already measured moves — but it is now an informed default rather than a
  silent one. 2 tests (9 on the feature path).

## [0.67.26] — fiber-consensus can embed TWO feature spaces at once (`--fet-hybrid`)
- The curator's case: a large multi-unit cluster in the 0312 g6 sort whose children separate into clean,
  well-spaced islands under t-SNE **in the standard space** — while the sort, and therefore fiber-consensus,
  clusters in `stderiv_C5_D34`. The consensus runs embed `--fet-variant`'s `.fet` and nothing else, so a
  separation that lives in the other space is invisible to them no matter how many runs they average.
- `--fet-hybrid 1` stacks a second `.fet` beside the first: `--hybrid-fet-variant` (default `standard`,
  falling back to the canonical `<base>.fet.<elec>` a Klusters session from ndm_pca holds),
  `--hybrid-scale`, `--hybrid-pcs`. This is `FK_SESSION_FEAT_HYBRID` one stage later and at the `.fet`
  level instead of the waveform's — the session knob was adopted ON (`PCS 3`, `SCALE 2.0`) in the g6
  profile, so the same argument applies to the stage that decides what a cell IS.
- `stack_blocks` divides the column counts out before weighting: after `consensus_neighbourhood`'s
  per-column z-score a block of n columns carries variance n, so a 24-column space would outweigh an
  8-column one 3:1 — a statement about how many components ndm_pca wrote, not about the spikes. Block i
  is weighted `scale_i * sqrt(n_0/n_i)`, so `--hybrid-scale 1` means "both spaces count the same".
  The weight is applied **after** the z-score, inside `consensus_neighbourhood` (`col_weight=`), because
  the z-score would otherwise flatten it away.
- **Observation, not a fix:** a Klusters `.fet`'s LAST column is the spike TIME (`data.cpp` requires the
  timestamp last; `fiber_session` and `fiber_realign` write it there). fiber-consensus passed `fet.values`
  whole into the embedding, so every consensus run up to 0.67.25 z-scored a monotonic ramp into the t-SNE
  as a drift coordinate worth 1/d of the variance. `--fet-drop-time` defaults to `auto` = drop only under
  `--fet-hybrid` (two blocks would carry two ramps); the single-space path is unchanged and still carries
  it, so nothing already measured moves. Whether dropping it helps on its own is **unmeasured** — it wants
  its own A/B before the default changes.
- Off by default; `--fet-hybrid 0` embeds exactly what 0.67.25 embedded, column for column, with
  `col_weight=None`. Three spaces are now one flag apart on the same neighbourhood: the clustering variant,
  `--fet-variant standard` (which already existed), and the two stacked. 7 tests.

## [0.67.25] — stamp each trial with its RESOLVED config: `overrides` alone never identified one
- `overrides` records only the delta from the profile, so when patch 1084 moved the realign gate, `COS 0.6`
  and `NEIGH_PASSES 2` into `fiber-kit-best.yaml`, one override dict started meaning two different
  configurations — and summary.md printed them as one row type and ranked them against each other:

  | override dict | results |
  |---|---|
  | `{}` | 0.3671 (0.67.9), 0.3817 (0.67.10), 0.3863 (0.67.12), 0.3863 (0.67.13) |
  | `{FEAT_HYBRID 1, HYBRID_PCS 3, HYBRID_SCALE 2.0}` | 0.3851, 0.3850, 0.3850, 0.3892 (0.67.10 → .15) |
  | `… + NEIGH_PASSES 1` | 0.3944 (0.67.21), 0.4180 (0.67.24) |

  `{}` — "the base profile untouched" — is the worst case. **No measurement was wrong**: fiber-bench's step
  hash distinguished every one of these and nothing was wrongly cached or conflated. Only the label was.
- `Tuner.cfg_of(cfg_run)` returns `(cfg_id, resolved surface)`. `cfg_id` is a blake2b digest of every `FK_*`
  value except `fiber_bench._PERF_KNOBS` (throughput knobs cannot change a result, so they must not change
  the identity); the surface is `Tuner.knob_surface()` — `start` plus every stage's `FK_*` knobs — resolved,
  which is the human-readable "which knob moved". All six knobs 1084 moved are on that surface.
- Both record constructors stamp `cfg_id` and `cfg` on every trial. trials.tsv gains `cfg_id`, `fiber_kit`
  and `cfg` (the resolved surface as JSON); summary.md gains `cfg` (the digest, 8 chars) and `fk` columns.
- summary.md now **warns** when an override string in the displayed table covers more than one
  configuration, listing each `cfg_id/version`. Rows written before this release have no `cfg_id`, so they
  are grouped by `fiber_kit` version instead — which is enough to flag all three cases above. They cannot be
  backfilled: reconstructing a historical resolved config would need the profile as it was then.
- Nothing that runs is changed: this is the record and the tables only. No knob added, no step hash touched,
  so no cached artifact is invalidated.

## [0.67.24] — psame: a scale-residual veto on over-merges (prototype, off by default)
- New `fiber_psame.scale_residual(Ta, Tb, shift)`: roll A's template onto B's, fit ONE amplitude scalar,
  return the residual energy relative to B's.  Distance attenuates a waveform without changing its shape,
  so one cell's energy bands differ by a scalar while two cells at matched amplitude do not.
- `psame_merge(..., scale_veto=False, scale_thr=0.20, scale_min_n=100)` refuses a merge the P(same) score
  has already accepted when the dimmer cluster's template is not a scaled copy of the brighter one.  Every
  merge record now carries `sresid`, so the statistic is visible even with the veto off.  Knobs
  `FK_PSAME_SCALE_VETO` (0), `FK_PSAME_SCALE_THR` (0.20), `FK_PSAME_SCALE_MIN_N` (100), and the CLI flags
  they generate.  **Off by default — it changes merge decisions.**
- MEASURED on g6 (`analysis/scale-residual-veto-g6-0316/`), extending the 0312 band result
  (`analysis/adaptation-energy-band-residuals-g6-0312/`) to the tuning session and then to the pipeline's
  own clusters:

  | pair set | same unit 10/50/90 % | different 10/50/90 % | AUC |
  |---|---|---|---|
  | 0316 truth templates, own energy quartiles vs other cells | 0.002 / 0.011 / 0.054 | 0.076 / 0.197 / 0.329 | **0.968** |
  | pipeline pre-psame clusters, purity >= 0.85, n >= 100 | 0.013 / 0.046 / 0.137 | 0.093 / 0.215 / 0.323 | **0.943** |
  | pipeline clusters, n >= 30, any purity | 0.018 / 0.071 / 0.278 | 0.080 / 0.201 / 0.323 | 0.764 |

  `theta 0.20` keeps 93 % of correct merges and refuses 71 % of over-merges; `0.15` keeps 90 % and
  refuses 90 %; `0.33` keeps 100 % and refuses 8 %.
- Two design questions the measurement settled against the obvious choice.  A channel mask HURTS (AUC
  0.928 at 0.25 x peak, 0.914 at 0.50, against 0.943 for the full template).  And projecting out the
  cell's amplitude-shape direction `S` — CellModel's adaptation term, and the natural way to tell an
  adapted tail from a more distant cell — hurts too (0.928 -> 0.913 at the same mask): adaptation here is
  a <= 10 % amplitude effect (amp(ISI<10 ms)/amp(ISI>100 ms) 0.90–1.01 across six GT cells) and its
  direction is nearly shared between the look-alike pairs (|cos| 0.95 for units 5 and 8).  Scale
  invariance is the whole statistic; the adaptation signature contributes nothing.
- The guard matters more than the threshold: the AUC falls 0.943 -> 0.764 once small or contaminated
  fragments are included, because such a mean is not a single cell's template.  Hence `scale_min_n`.
- Known blind spot, asserted in the tests: two genuinely different cells whose templates really are
  scaled copies of one another pass the veto.  On 0316 those are the ~10 % it misses — pairs at roll-cos
  >= 0.99 with residuals of 0.004–0.016 and amplitude ratios up to 4.9 (truth 10 vs 9, 10 vs 4, 4 vs 21).
  Shape cannot separate them; that is the de-collision/timing problem, where the earlier timing evidence
  also failed (AUC 0.40–0.60).
- Adding three `FK_PSAME_*` knobs changes `stage_params("fiber-psame-merge")`, so the cached `exp_psame`
  artifacts rehash and that one step re-runs (1 of 10) on the next bench run; the upstream steps are
  untouched.

## [0.67.23] — regenerate plans/TEMPLATE-all-stages.yaml (it had lagged four patches of new flags)
- `tools/gen_stages_doc.py --check --template` had been failing since 0.67.11: the template documents the
  argument parsers, and four patches added fiber-session / psame flags without regenerating it —
  `hybrid-gain-fit` and `hybrid-deriv-basis` (0.67.11), `align-pairs` (0.67.12), `neigh-passes` /
  `neigh-k` / `neigh-cos` / `neigh-seed` (0.67.13), and `jobs` (reworded) with `job-mem-gib` (0.67.17 /
  0.67.19).  Documentation only: the flags themselves have worked since those patches, and `docs/stages.md`
  was never out of date.  `test/run_all.py` goes back to green.

## [0.67.22] — the round-2 winner is adopted: the realign gate, the hybrid space and Block N
- **The first search winner here to survive a confirm.**  The 0.67.21 search (chunks 2-7, the realign
  inside the search) ranked winner > PASSES 1 > +RKK_MIN 20 > plain at 0.3777 / 0.3757 / 0.3752 / 0.3500,
  and `fiber-tune confirm --chunks all` reproduced that order exactly at **0.4253 / 0.4180 / 0.4068 /
  0.3724**.  Every earlier round inverted at full scale; the difference is that the search now runs the
  realign steps it is judged on (`search_realign: true`, 0.67.21).
- `tools/gen_best_profile.py`: six knobs added to `WINNER`, and `fiber-kit-best.yaml` /
  `fiber-kit-klusters.yaml` regenerated.  Against the round-1 profile with the hybrid on, at full scale:

  | | obj | acc | int | pyr | ARI | comp | purity | frag80 | merges | pyr-pyr | clusters |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | round 1 + hybrid | 0.3944 | 0.434 | 0.220 | 0.441 | 0.270 | 0.541 | **0.838** | 4.516 | 8 | 2 | 471 |
  | **round 2 (adopted)** | **0.4253** | **0.450** | **0.485** | **0.449** | **0.423** | **0.651** | 0.816 | **3.600** | **5** | 2 | 500 |

  `FK_REALIGN_MIN_SCORE` 0.10 -> 0.70, `FK_SESSION_FEAT_HYBRID` 0 -> 1, `_HYBRID_SCALE` 1.0 -> 2.0,
  `_HYBRID_PCS` 2 -> 3, `FK_SESSION_NEIGH_COS` 0.7 -> 0.6, `FK_SESSION_NEIGH_PASSES` 0 -> 2.  Purity is
  the only axis that gives ground.
- The gate is the round's largest single move (+0.028 at search scale) and it is the *label-conditioned*
  realign it tames: at 0.10 a mis-assigned spike is rolled onto the template of whatever cluster holds
  it, writing the error into the window and the `.res`
  (`claude/realign-label-conditioning-2026-11-14.md`).
- `NEIGH_PASSES 2` over 1 was a 0.0073 call on the objective, decided by the per-type columns rather than
  the merge count: **pyramidal-pyramidal merges 5 -> 2** and frag80 4.433 -> 3.600 at equal pyramidal
  accuracy (0.451 vs 0.449).  PASSES 1 keeps more interneuron accuracy (0.527 vs 0.485) and a tidier
  partition (ARI 0.455, completeness 0.679), so a run that cares about the broad high-rate units should
  set it back.
- The hybrid's case is settled at full scale and it is the opposite of the 2026-11-14 three-way: with the
  gate and Block N tuned, plain reaches **pyramidal 0.396** against the hybrid's **0.449**, while winning
  interneuron accuracy (0.603 vs 0.485), ARI (0.522 vs 0.423) and completeness (0.716 vs 0.651).  Plain
  is the choice for interneurons and the wrong one for low-amplitude broad pyramidals.
- `RKK_MIN 20` is rejected again at full scale (0.4068): it cuts 500 clusters to 372 and takes
  interneuron accuracy 0.485 -> 0.342 with it.
- `plans/tune/hybrid-search.yaml`: `start: {}` -- the winner is the shipped profile now, so the start row
  *is* the profile and every stage still has something to try (the gate sees 0.10 / 0.40 against 0.70,
  neigh sees COS 0.7 / 0.8 and PASSES 1 / 0, the control sees the hybrid off).
- `fiber-kit-exp.yaml`: the `FK_REALIGN_MIN_SCORE` comment no longer claims 0.10 is "used here" and now
  records the label-conditioning measurement and which units a 0.70 gate protects.

## [0.67.21] — tune spec: the search now runs the realign it is judged on, and the alignment gate is searched
- **The search and the confirm were not running the same pipeline.**  `search-base.yaml` is
  `flag > session > clean > cpos-clean > link > merge > psame` with no `fiber-realign` step, and
  `search_realign: false` also forces `FK_SESSION_REALIGN` off; `confirm-base.yaml` interleaves
  `realign-1/-2/-3` and turns the end-of-run commit back on.  Every knob was therefore tuned on a
  pipeline that never moves the data and then judged on one that re-cuts it between every stage.
  `plans/tune/hybrid-search.yaml` sets `search_realign: true`.  No code change — the facility was
  already there and its docstring already carried the consequence (one 6-min 0316 chunk at identical
  parameters: search ARI 0.675 / acc 0.376, workspace run ARI 0.503 / acc 0.417).
- Measured on 0316 g6 (138,319 spikes, 42x8 windows, the profile's realign settings;
  `analysis/realign-influence-g6-0316/`): the realign is label-conditioned — each spike is rolled onto
  the template of whatever cluster currently holds it — so it is a function of the labelling under test.
  89.2 % of spikes get a nonzero committed shift (mean -0.85, sd 1.86, max |21|); the fragments of one
  truth unit end up with mean shifts a median 1.83 samples apart (25/30 units >= 1 sample), so the merge
  stages must undo an offset the realign introduced; of 23,094 spikes seated in a cluster another unit
  dominates, 52 % are committed to a different time than their own unit would give (mean |d| 1.03
  samples); and it is not idempotent at fixed labels (a second pass still moves 3.6 %).
- Ruled out by the same measurement, and recorded so they are not re-chased: cumulative interpolation
  loss (the commit is integer — `roll_spikes` or a re-extraction at the corrected sample, never a
  resample), the chunk restriction (a chunks 2-3 realign agrees with the all-chunk one on 94.7 % of the
  shared spikes, median |d| 0, and no cluster falls below `min_n`), and `PARK_DUPS` attrition (7 spikes).
- New `realign` tuning stage, searched FIRST: `FK_REALIGN_MIN_SCORE [0.10, 0.70, 0.40]` and
  `FK_REALIGN_MAX_SHIFT ["", 4]`.  The profile's 0.10 is the curator's Klusters setting, not Klusters'
  factory 0.70, so the gate is effectively open.  A 0.70 gate would freeze 61.3 % of foreign-seated
  spikes against 34.4 % of own-unit ones, and it is selective for the low-amplitude broad units —
  89.3 % of unit 2's foreign-seated spikes (amp 1782, half-width 9, 0.06 Hz) score below 0.70, as do
  88.0 % of unit 34's and 96.5 % of unit 6's, while the high-amplitude units' foreign spikes mostly
  clear it (unit 13 9.5 %, unit 10 12.4 %).  Both knobs are INERT unless `search_realign: true`: the
  search plan has no realign step, and fiber-session's own rkk cluster<->realign loop uses
  `fl.align_xcorr` (ref=median, iters 6, maxlag 6) and reads none of them — the FEAT_HYBRID /
  NEIGH_PASSES stage-order trap a third time, which is why the two changes arrive together.

## [0.67.20] — fiber-bench: performance knobs out of the step hash; fiber-tune: `confirm --extra`
- `stage_params` drops a `_PERF_KNOBS` set (`FK_SESSION_JOBS`, `FK_SESSION_JOB_MEM_GIB`) from the step hash:
  without this, 0.67.17/0.67.19 adding those keys to the profiles would have invalidated every cached
  artifact and forced a full re-sort.  The older `*_JOBS` / `*_WORKERS` keys are deliberately not listed --
  they are already inside existing hashes, and removing them would invalidate the same artifacts this set
  exists to protect.
- `fiber-tune confirm --extra JSON` (repeatable) confirms configurations the search did not rank highest, and
  `--top 0` runs exactly the start plus those.  A re-baseline of several configurations under one code version
  needs this: ranking by the search objective cannot reach a row that the search scored badly (the plain
  control) or scored as a no-op (`DIP_ALPHA 0.02`, whose effect only appears across many chunks).
- `plans/tune/hybrid-search.yaml`: `start:` no longer carries `RKK_MIN 35` / `XCM_COS_THR 0.96` -- the full-plan
  confirm rejected them (0.3701 / acc 0.420 / ARI 0.280 / 10 merges against the start's 0.3892 / 0.429 / 0.378
  / 8) -- and `chunks` widens from `2-3` to `2-7`, because three search winners in a row have now reversed on
  the full plan: on two chunks anchor-link, xcorr-merge and psame have almost no cross-chunk work to get wrong.

## [0.67.19] — fiber-session: `FK_SESSION_JOB_MEM_GIB` bounds `--jobs 0`, because memory is the real limit
- Measured while testing 0.67.17: a chunk worker holds 2.5-3.4 GiB of anon RSS for a 50k-spike 12-min g6
  chunk with the hybrid stack (its chunk's windows, their realigned copies and the per-cluster work in
  flight), and TWO of them OOM-killed a 7 GiB cgroup.  0.67.17's "~1-2 GiB per worker" was an estimate from
  array sizes and it was too low; one worker per chunk on a 25-chunk session wants ~100 GiB, not ~40.
- `--jobs 0` is now additionally bounded by `MemAvailable // FK_SESSION_JOB_MEM_GIB` (default 4.0 GiB; 0
  disables the cap), read from this process's cgroup v2 limit when there is one, else `/proc/meminfo`, and the
  log says when the memory cap bit.  An explicit `--jobs N` is never reduced: whoever names a number owns the
  memory.  Scale the budget with the chunk's spike count, not the core count.
- `test_session_jobs.py` covers the memory cap, the 0 = no-cap case, unknown memory, and the one-worker floor.

## [0.67.18] — fiber-consensus: the pool is capped by the task count and reused across a neighbourhood's bursts
- `_pool(workers, ntasks)` never starts more workers than there are tasks.  Before, `workers 0` meant
  `cpu_count()` for every burst, so on a 64-core box the watershed's 5 maps started 64 processes to keep 5
  busy and the 40 consensus runs started 24 workers that got no work at all.
- One pool per `consensus_neighbourhood` call, shared by the runs and the watershed maps, instead of one
  created and torn down per burst: a spawned worker costs ~1-1.5 s of interpreter start and imports, and that
  was paid twice per neighbourhood.  `tsne_runs` / `watershed_categories` take an optional `pool=` and shut
  down only a pool they created themselves.
- CORRECTION to 0.67.14's note: there is NO numba JIT penalty on the first embedding in a process.  openTSNE's
  gradient code is compiled Cython; measured, three successive fits in one process took 19.5 / 17.2 / 18.2 s.
  The per-worker cost is the ~1-1.5 s of imports, not ~20 s of compilation.
- Occupancy note for a many-core box: a burst cannot use more cores than it has tasks, so with
  `FK_CONSENSUS_WORKERS 0` the run burst tops out at `FK_CONSENSUS_RUNS` cores (40 of 64) and the watershed at
  `FK_CONSENSUS_WS_RUNS` (5 of 64).  Raising both to the core count costs no wall clock -- 64 runs on 64
  workers take as long as 40 -- and makes the consensus and the basins more stable.  Neighbourhoods are still
  processed one at a time, and the serial sections between the bursts (envelope fit, Louvain, the quarantine
  rules) are single-threaded: cross-neighbourhood parallelism is the remaining structural win.
- `test_consensus.py`: the knob-coverage test allows `FK_CONSENSUS_TSNE_BACKEND` (a `choices=` flag, so it
  cannot live in the scalar `_KNOBS` table); it had been failing in script mode since 0.67.15.

## [0.67.17] — fiber-session: `FK_SESSION_JOBS`, and `--jobs 0` = one worker per chunk
- `--jobs` now resolves from `FK_SESSION_JOBS` (env > global config > 1), so the chunk pool is reachable from
  a profile instead of only from a hand-typed command line -- nothing in fiber-bench or fiber-tune ever passed
  `-j`, so every pipeline and tune sort has been serial.  `0` means one worker per chunk, bounded by
  `sched_getaffinity` (a cgroup or taskset quota, not `cpu_count`); `_resolve_jobs` is a module-level helper
  and never returns more than one worker per chunk, since chunks are the unit of parallelism.
- Why it matters on a big box: with `--jobs 1` the only parallelism left is BLAS inside one chunk, on matrices
  (a chunk's windows, 6-12-dim features, the per-cluster CEM) far too small to repay a wide fork/join barrier,
  and NumPy's bundled OpenBLAS has a build-time thread ceiling -- commonly 64 -- that no fiber-kit setting
  raises (`openblas_get_config()` prints `MAX_THREADS`).  Pool workers pin BLAS to one thread each, so N
  workers use N threads rather than N*N.  Budget ~1-2 GiB resident per worker (a 70k-spike 18-min g6 chunk is
  0.22 GiB per float64 window array, several in flight; the `.spk`/`.res` memmaps are shared page cache).
- The log line now names the worker count, says when `--jobs` was capped by the chunk count, and states that
  BLAS is pinned per worker.  `FK_SESSION_JOBS: 1` in the four profiles, so no cached sort changes.
- CAVEAT, documented with the knob: the serial path leaves BLAS threaded while the pool pins it, so `> 1` can
  differ from `1` in the last bits of a reduction.  It is a speed knob, not a tuning one, and it is not part
  of fiber-bench's step hash.  `test_session_jobs.py`.

## [0.67.16] — hybrid-search spec: Block N on by default in `start:`, its PASSES last; the 2026-11-14 findings
- The 2026-11-14 search on 0316 g6 chunks 2-3 (45 trials, 2 passes, core truth) put `FK_SESSION_NEIGH_PASSES`
  FIRST in the `neigh` stage; 1 and 2 both lost to the start, so coordinate ascent kept 0 and then searched
  `NEIGH_K` and `NEIGH_COS` with Block N OFF -- five trials, five no-ops.  The stage now mirrors the hybrid
  stage: `start:` carries `NEIGH_PASSES: 1` and the stage tries K / COS / the retry first, PASSES last.
- `start:` also carries the run's winners, `FK_SESSION_RKK_MIN: 35` and `FK_XCM_COS_THR: 0.96` (best 0.3889 vs
  the start's 0.3818; acc 0.419, merges 6, 175 clusters), and the `session` stage gains `FK_SESSION_COARSE_DR`
  [0.09, 0.06].
- Recorded in the spec header: `RKK_PTS_PER_START` is a no-op on 0316 chunks 2-3 (CHUNK_MIN 18, so no group is
  small enough for the CEM's start to die out); `FK_PSAME_ALIGN_PAIRS` 0 == 1 at search scale but lifts the
  full plan's plain sort (int_acc 0.363 -> 0.451, ARI 0.345 -> 0.400, merges 9 -> 7); `COARSE_DR` 0.06 trades
  all_acc 0.415 -> 0.390 and pyr_acc 0.419 -> 0.387 for int_acc 0.278 -> 0.504, ARI 0.433 -> 0.521 and
  completeness 0.622 -> 0.714 -- the largest effect in the table, which this objective rejects.

## [0.67.15] — fiber-consensus: cuML (GPU) t-SNE backend, `FK_CONSENSUS_TSNE_BACKEND`
- `auto` (default) uses RAPIDS cuML's t-SNE when `cuml` and a CUDA device import, else openTSNE; `opentsne`
  / `cuml` force one.  Parameters mapped one to one (FFT gradients, random init, early exaggeration 12 for
  TSNE_EE_ITER iterations, TSNE_ITER main iterations, the perplexity cap); the runs and the watershed maps go
  serially on the one device instead of the worker pool.  The backend is logged at start.  NOT measured here
  (no GPU on the dev box): compare one neighbourhood's communities with the CPU's before trusting it (two
  CPU schedules agree at ARI ~0.73; UMAP, tried as a cheaper embedding, agrees at 0.54-0.58 and loses 0.04-
  0.05 ARI against the curated units, so it is not a substitute -- `analysis/consensus-tsne-schedule-g6-0312/`).

## [0.67.14] — fiber-consensus: t-SNE schedule knobs, short schedule in the profiles (1.8x faster)
- `FK_CONSENSUS_TSNE_EE_ITER` / `FK_CONSENSUS_TSNE_ITER`: the early-exaggeration and main-phase iteration
  counts of every t-SNE run (consensus runs and watershed maps); code default 250 / 500 (openTSNE's), the
  profiles set 125 / 250.  Measured on a 9,655-spike g6 neighbourhood (0312, units 12/27/49, 32-dim .fet, 40
  runs at 70 %, 1 thread): a run is 25 s of which 90 % is gradient iterations (affinities 2 s, so precomputing
  the high-dim kNN once was not the lever; PCA-12 input saved 15 % but moved the embedding, kNN overlap 0.29);
  125 / 250 takes 13 s and gives the same consensus -- Louvain communities at ARI 0.73 to the full schedule's,
  which is where two full schedules land against each other (Barnes-Hut vs FFT gradients 0.74, the first 20
  of 40 runs 0.71), ARI to the curated units 0.40 vs 0.41.  The first openTSNE call in a process is a ~20 s
  numba compile, paid once per spawned worker.  `analysis/consensus-tsne-schedule-g6-0312/`.

## [0.67.13] — fiber-session: Block N (neighbourhood re-cluster), the rkk die-out retry; hybrid-search spec
- **Block N** (`FK_SESSION_NEIGH_PASSES` 0-2, `_K` 3, `_COS` 0.7, `_SEED`; default off): after the resplit
  block, each cluster in random order draws 1..K untouched neighbours (template cosine >= COS), the union is
  realigned per cluster and featurised on the clustering basis (hybrid block included), and KlustaKwik runs
  ONE seeded CEM from the current labels (`klustakwik.klustakwik_refine`, which returns the penalised score
  before and after on the same normalised data).  The new partition is adopted only when KK's own score
  improved; spikes KK sends to its noise cluster keep their old label (the pass moves, splits and merges, it
  never unsorts); new clusters inherit the id of the old cluster holding most of them.  Per-cluster rkk can
  only split, so a boundary the coarse pass drew through one unit was never revisited.  0312 g6 chunks 0-1
  (hybrid scale 2 / 3 PCs, Hamming pre-aligned, units >= 300 spikes): acc 0.582 -> 0.600 (1 pass) -> 0.609
  (2), int_acc 0.509 -> 0.568, ARI 0.564 -> 0.654, completeness 0.738 -> 0.808, core precision 0.720 ->
  0.751, merges 4.5 -> 4.5, no unit worse by > 0.01; the big interneuron 0.67 -> 0.85 from two fragments to
  one.  `test_neigh_recluster.py`.
- **rkk die-out retry** (`FK_SESSION_RKK_PTS_PER_START`, default 0; 21 to try): the CEM starts at --rkk-max
  (50) clusters whatever the group size, and the M-step deletes every cluster with n <= dims -- at N <= ~120
  spikes that is all of them in the first step, and the whole group lands in the reject cluster (0312 g6:
  single curated units at 25-100 spikes -> 0 clusters, 100 % reserve, at any min group; a 12-min chunk holds
  144 spikes of a 0.2 Hz unit).  With the knob > 0, a first start that returns no cluster is retried with K
  capped at N // knob (>= 2): a 60-100-spike unit then keeps 65-95 % of itself in one cluster; groups the
  first start clusters are untouched (identical labels).  A general cap was measured to send 30-60 % of
  150-250-spike units to the reject cluster, hence a retry.  `test_rkk_small_group.py`;
  `analysis/rkk-min-spikes-g6-0312/` has the full count sweep (pairs at cosine <= 0.42 separate at 150-250
  spikes per unit; cosine >= 0.8 never, at any count).
- `plans/tune/hybrid-search.yaml`: `start:` is the clean run's winner (hybrid on, scale 2, 3 PCs); a `neigh`
  stage (NEIGH_PASSES / K / COS, RKK_PTS_PER_START) is searched first; `FK_PSAME_ALIGN_PAIRS [1, 0]` joins
  the psame stage; the hybrid stage is the on/off control, last.
- fiber-tune (0.67.10 follow-up): `Tuner._inputs` defaults to None so a Tuner built without `__init__`
  (test_gt_review.py) skips the inputs check instead of failing.

## [0.67.12] — fiber-psame-merge: dbic on pair-aligned windows (`FK_PSAME_ALIGN_PAIRS`, on)
- The ΔBIC evidence is now scored with B's windows rolled by the shift that maximises the pair's roll-cos
  (`rollcos_shift`, `project(..., roll=)`), so it is about shape, as rc already was, and not about where each
  cluster's realign put its peak.  Why: in the full plan an in-place per-cluster realign (`realign-3`) runs
  before psame and leaves two fragments of one unit at an offset to each other; on raw windows the union
  model reads that offset as a shape difference and calls them two cells.  On g6 0316 (2026-11-13) the same
  hybrid xcm sort scored 0.397 through the plan's psame (after realign-3) and 0.440 on un-realigned windows
  (units 9/10/14/15 and the big interneuron merged or not), and the plain sort flipped other units
  (21, 28 vs 9, 14, 15) for a net 0.406 vs 0.399 -- the search-time hybrid margin (+0.03) was being
  undone by this, not by the features.  `FK_PSAME_ALIGN_PAIRS 0` restores the raw-window dbic.
  `test_psame.py`: an offset fragment collapses dbic on raw windows (0.31 -> -3.0) and merges again
  pair-aligned.

## [0.67.11] — fiber-session: energy-aware hybrid knobs (measured: not an improvement)
- `FK_SESSION_HYBRID_GAIN_FIT` (all | low | high): the energy half of the sample the block-equalising gain is
  fit over.  Over `all` the top energy quartile (4x the per-spike feature variance of the bottom one) sets the
  gain and the low three quartiles load 0.45 on the raw block at scale 1 (nominal 0.50; 0312 g6).
  `FK_SESSION_HYBRID_DERIV_BASIS` (session | high): the derivative block's basis refit per channel on the
  high-energy half (`fiber_pca.refit_basis`, `energy_half`) -- the low half's derivative variance is nearly
  flat across components (0.10/0.13/0.10 of it on the session basis, a third in all) where the standard
  space keeps 0.58.  Both default off.  Measured on 0312 g6 chunks 0-1 (Hamming pre-aligned, hybrid scale 2 /
  3 PCs, units >= 300 spikes): base 0.582, deriv basis high 0.572, gain fit low 0.579, both 0.577 -- every
  well-sorted unit identical, the fragmented small ones a little worse; the imbalance is too small to matter and
  the clusters that move have the least signal.  `analysis/pca-low-vs-high-energy-g6-0312/loading.py`,
  `test_hybrid_energy.py`.

## [0.67.10] — fiber-tune: confirm and the summary rank the latest run, trials carry an inputs id
- Every trial record is stamped with `inputs`, a digest of fiber-bench's input fingerprint (the session
  files the run reads); `_current` requires it to match the files on disk now, as it already required the
  truth id.  `confirm` picks the start and the `--top` best from the LATEST search run only (from its last
  `start` record on) and from current rows; the summary's search table does the same and says how many
  earlier rows it leaves out; `rescore` skips rows sorted from other files.  Why: on g6 0316 the stale first
  run's rows (0.416, sorted from the pre-realign .spk) outranked the clean run's (0.376) in one trials.tsv
  and `confirm --top 3 --chunks all` spent 4 x 44 min on them -- plain-config rows (`FK_SESSION_FEAT_HYBRID`
  0) whose SCALE/PCS knobs were no-ops, so four identical runs (acc 0.412, objective 0.367 on the full plan,
  which is at least the plain control).  `test_tune.py` covers the inputs stamp and the latest-run selection.

## [0.67.9] — fiber-realign: Hamming window, on by default (+-16 samples)
- `--kernel hamming` (0.54 + 0.46 cos over +-width; Klusters 0972), and the window is now the DEFAULT:
  `FK_REALIGN_KERNEL hamming`, `FK_REALIGN_KERNEL_WIDTH 16` (samples of the recording, 0.49 ms at 32,552 Hz).
  Measured on the 0312 g6 sub-session (113,516 spikes, 21 curated units >= 200 spikes, the commit judged on
  its re-cut raw windows): in the standard space the trough-position SD per unit 0.80 -> 0.78 samples at
  +-16 (0.76 at +-10, 0.74 with the template window), on the 12,235 spikes with a second trough in their
  window 1.08 -> 1.05 (1.01 / 0.98), central residual 197.0 -> 196.3, 81-90 % of units tighter; in the
  stderiv_C5 space no measurable change (the derivative already localises the energy).  `none` restores
  the pre-0.67.9 kernel.  `test_realign_kernel.py` covers the window.

## [0.67.8] — fiber-tune: score each truth unit on its core (`truth: core:`)
- `truth_core` / `Truth(..., core=)`: per unit, the spikes within `k` robust SDs of the median residual RMS
  from the unit's realigned median template (on the session's raw windows) are the core; the rest are
  matched to no truth at all.  A curated interneuron holding other cells' spikes no longer caps the
  accuracy of a sort that cleans it, nor charges a merge to the cluster that isolates its contamination.
  Spec `truth: core: {k: 3.0, min_n: 50, variant: standard}`; the truth id carries it, so `rescore`
  re-scores recorded trials without re-sorting; per-unit cores logged.  `test_truth_core.py`; docs/bench.md.

## [0.67.7] — fiber-realign: Klusters' correlation window (--kernel)
- `klusters_offsets(kernel=, kernel_width=)`, `realign_kernel_weights`: the window Klusters' realign gained in
  neurosuite-3 patch 0971 (`--kernel none|gauss|hann|template`, `--kernel-width`), ported step for step.
  Under a window the score is the template's correlation with the part of the spike the window admits,
  normalised by that part's energy at each lag, so a collision in the tail or lead-in cannot steer the lag;
  `none` is the classic kernel, bit-identical to before.  CLI `--kernel` / `--kernel-width`, knobs
  `FK_REALIGN_KERNEL` (none) / `FK_REALIGN_KERNEL_WIDTH` (0 = half the peak position), in the profiles and
  so in fiber-session's end-of-run commit and `fiber-tune confirm`.  `test_realign_kernel.py` reproduces the
  C++ test vector (two collided spikes: whole window loses them, Gaussian +-4 and template align both).

## [0.67.6] — fiber-realign: a commit leaves super-sampled (_U) spaces alone
- `fiber-realign --variants all` (what fiber-session's end-of-run commit and `fiber-tune confirm` run)
  listed the `_U<factor>` super-sampled spaces among the waveform variants to refresh and derived each as
  its base-rate family: a 52-sample window written under the `_U4` name (a corrupt space, factor x
  nSamples ticks expected), its tick `.res` and phase column never touched.  Reachable the moment a session
  has a Klusters- or ndm-built `_U` space beside the spaces the pipeline commits (g6 0316, 2026-11-12).
  `supersampled_variants_on_disk` / `_drop_supersampled`: `_U` tokens are skipped with a log line naming
  the file and how to rebuild it (Klusters' Sync Feature Spaces, `ndm_extractspikes --supersample`); a
  realign asked for IN a `_U` variant is refused with the base-rate token named.  `test_realign_supersampled.py`.

## [0.67.5] — fiber-bench: the session files a run reads are in its step hashes
- `fiber_bench.input_fingerprint(base, elec)`: size + mtime of every `<base>.<spk|pca|nst|res>.<method>.<elec>`
  without a hash tag (stage outputs and `.fet` excluded) plus `<base>.xml` / `.yaml`, folded into every step's
  hash by `build_run(..., inputs=)`; `fiber-bench run` and `fiber-tune` pass it, `--no-input-hash` leaves it
  out.  Why: on g6 0316 (2026-11-12) the `.spk` files were realigned between two `fiber-tune` runs; the second
  reused the first's cached sorts (made from the old windows) and re-ran the merge stages on the new ones --
  its "start" rows mixed two spike files and its fresh re-sorts disagreed with its cached ones (0.4026 vs
  0.3487 for the same config), and nothing in the table was comparable.  A rewritten input now gives every
  step a new tag.  `fiber-tune`'s confirm workspace copies with `cp -p`, so the planned hash is the one the
  workspace run makes.  `test/test_bench_inputs.py`; `docs/bench.md`.

## [0.67.4] — merge-stage templates keyed by the cluster, not by the run's random stream
- `fiber-xcorr-merge`, `fiber-anchor-link`, `fiber-psame-merge`: the `SPK_CAP` sample a cluster's template
  (anchor-link: fragment template; psame: model cap, mean and geometry fit) is built from was drawn from one
  `default_rng(seed)` shared by the whole run, so which spikes a cluster got depended on how many draws came
  before it -- on every other cluster of the partition.  Traced on g6 0316 chunks 2-3 (the hybrid-search
  trials `93098823` / `a579931f`): from spike-identical linked clusters, one run's xcm fused units 34+32+33
  into a 2,740-spike cluster and 19+14+8 into another, the other kept them apart -- 0.036 of the tune
  objective (18 x `min_gain`), attributed to the hybrid feature space until the chains were compared stage
  by stage.  Now `fiber_lib.content_rng(idx)` / `fiber_lib.subsample(idx, cap)` seed the draw from the
  cluster's own sorted spike set: a template is a function of the cluster alone.  Knobs
  `FK_XCM_SAMPLE_KEYED`, `FK_ALINK_SAMPLE_KEYED`, `FK_PSAME_SAMPLE_KEYED` (1; 0 = the old shared stream),
  listed in the profiles so fiber-bench's stage hashes change and cached link/merge outputs are rebuilt
  while the sorts are reused.  `test/test_sample_keyed.py`.
- Every fiber-tune table scored at or after `exp_linked` so far carries merge-stage noise of this size
  between re-sorting trials; `fiber-tune search` in an existing tune directory re-runs the link/merge
  steps of every recorded trial (cheap: ~1-2 min per trial) and rescores.

## [0.67.3] — hybrid-search: start with the hybrid on, try off last
- `plans/tune/hybrid-search.yaml`: the first 0316 run (chunks 2-3) tried `FK_SESSION_FEAT_HYBRID 1` at the
  defaults first; it did not beat the start, and coordinate ascent then searched `HYBRID_SCALE` /
  `HYBRID_PCS` with the hybrid OFF -- six re-sorts identical to the start (0.4159 to the last digit).
  The spec now `start:`s with the hybrid on and tries `FEAT_HYBRID 0` as the LAST value of the stage,
  against the best scale / pcs / lag found; a rerun in the same `fk-bench/tune/hybrid-search/` reuses the
  two sorts it already has (hash-matched).  `test_gt_review.py` checks the order.

## [0.67.2] — hybrid-search: the rkk stage ordered by what was measured
- `plans/tune/hybrid-search.yaml`: on the three messiest clusters of the 0312 chunk, rkk restarts
  without the starting-K sweep changed nothing, the sweep acted (completeness 0.26 → 0.76 at unchanged
  purity, reserve 244 → 41) and restarts helped on top of it; the rkk stage now searches
  `FK_SESSION_RKK_MIN` first, then `RKK_STARTS` [1, 4, 8], `RKK_REALIGN_ITERS` [2, 4].

## [0.67.1] — rkk effort knobs and the hybrid-search tune spec
- **`FK_SESSION_RKK_STARTS`** (random restarts per starting K, best score wins), **`FK_SESSION_RKK_MIN`**
  (a starting-K sweep from this value up to `--rkk-max`, as the classic KlustaKwik driver does; 0 = one
  start at `--rkk-max`, the behaviour so far) and **`FK_SESSION_RKK_REALIGN_ITERS`** (the
  `--rkk-realign-iters` default): the "let rkk work harder on a coarse fiber" knobs.  The CEM itself
  always runs to convergence, so effort means more of the search around it; `klustakwik.py` had
  `n_starts` and the sweep already, `_rkk_labels` now passes them.  On a 3-cluster toy a sweep 4..12 × 3
  starts scores −755 against the single start's −685 and returns 3 clusters where the single start
  returned 5.  `test/test_rkk_effort.py`.
- **`plans/tune/hybrid-search.yaml`**: a fiber-tune spec on `fiber-kit-best.yaml` (the previous
  fk-tune run's best.yaml folded into the profile) searching the hybrid feature space
  (`FEAT_HYBRID` / `HYBRID_SCALE` / `HYBRID_PCS` / `FEAT_LAG`), the rkk effort and dimensionality
  (`RKK_STARTS` / `RKK_MIN` / `RKK_REALIGN_ITERS` / `session:rkk-dims` / `DIP_DIM`), then DIP_ALPHA /
  INCLUSION_K and the downstream merges; knobs the exp-search found inert are left at the template.
  Checked by `test/test_gt_review.py`; `docs/bench.md`.

## [0.67.0] — hybrid standard × stderiv fine-split features
- **`fiber-session --feat-hybrid` (`FK_SESSION_FEAT_HYBRID`, with `FK_SESSION_HYBRID_PCS`,
  `FK_SESSION_HYBRID_SCALE`)**: the fine-split features become `[stderiv block (lag space under
  `--feat-lag`, else PC1-3) | scale × standard-basis PCs of the paired raw `.spk.standard` window]`.
  Why: the derivative spaces lose broad, low-energy units -- d′(C5)/d′(standard) = 0.93 / 0.61 /
  0.44 / 0.26 at 1× / 1.5× / 2× / 3× the pyramidal width on 20120312 g6, at every amplitude -- and
  the C5 operator is near-singular, so the raw window has to be read, not reconstructed
  (`analysis/derivative-penalty-g6-0312/`).  Plumbing: `fiber_pca.hybrid_stack` appends the raw
  windows as trailing channels of the fine-split arrays and the basis carries `_hyb`
  (`hybrid_basis`, `hybrid_features`, `fit_hybrid_gain`), so the same call sites that take `_lag`
  take the hybrid; `fiber_lib.set_align_channels(n)` (`FIBER_ALIGN_CHANNELS`) makes the aligner's
  xcorr and centroid seed vote on the first `n` channels only while the shift applies to all, so the
  raw block follows the stderiv alignment.  `--emit-fet` names the space `<method>_D<lag><per+pcs>`
  (`stderiv_C5_D36` at lag 3 with 2 PCs); no `.pca` is written for it (two bases), so Klusters shows
  it but cannot refeaturize or realign in it, and a later standalone `fiber-realign` leaves its
  `.fet` stale (the in-run `--realign` commit rewrites it).  Off by default; untuned
  (`claude/hybrid-feature-tuning-plan-2026-11-11.md`).  `test/test_session_hybrid.py`.

## [0.66.8] — one tick `.res` per factor, named after the shared `.res`
- **`neuro_io.supersampled_res(base, group, factor, preferred)`** / **`read_res_ticks`**: the
  group's tick `.res` at a factor is ONE file for every `_U<factor>` space, named after the shared
  base-rate `.res` (`.res.stderiv_S3.6` → `.res.stderiv_S3_U4.6`; `standard_U4` for an untagged
  one) -- neurosuite-3 0962 corrects 0958's per-space naming.  `custody_vectors.tsv` synced (+7
  rows, kind `supersampled_res`; contract hash updated).

## [0.66.7] — a `.res` under a `_U` token is in ticks; the shared `.res` stays base-rate
- **`neuro_io.base_rate_token(variant)`**: the `_U<factor>` dropped, kind and lag kept
  (`stderiv_C5_U4_D34` → `stderiv_C5_D34`).  Klusters (neurosuite-3 0958) now writes a
  super-sampled session's spike times in **ticks** (`sample × factor + phase`) to
  `<base>.res.<token>_U<f>.N`; it is never the shared base-rate `.res`: `resolve()` takes a `_U`
  method's `.res` at the base rate (its `.spk` stays its own), `resolve_any()` tries a `_U`
  preferred as its base-rate token and never scans to a `_U`-tagged copy.  `read_res` of a session
  that carries both therefore still returns acquisition samples, as `fiber-manifold` assumes.
  `custody_vectors.tsv` synced from neurosuite-3 (+19 rows, kind `base_rate_token`; contract hash
  updated); `test_custody_token_conformance` 182 checks.

## [0.66.6] — the manifold plugin follows the space Klusters shows
- **`fiber-kit-manifold.xml`**: `FK_MANIFOLD_SPK` defaults to `%spk`, the context token neurosuite-3
  0951 substitutes with the shown `.spk`'s method token (`standard`, `stderiv_C5`, `standard_U4` in
  super-sample mode), so a refine run from Klusters fits in the space on screen; a named variant
  still overrides it.  `test_klusters_contract.py` +1 (the argv Klusters assembles carries
  `FK_MANIFOLD_SPK=standard_U4` from the context); an unsubstituted `%spk` (an older Klusters) falls
  back to `standard`, `test_manifold.py` +1 (38).

## [0.66.5] — the `_U<factor>` super-sampled token; `fiber-manifold` in a super-sampled space
- **Token grammar** (neurosuite-3 0949): `<family>[_<kind><order>][_U<factor>][_D<lag><dims>]`.
  `_U<factor>` (one digit, 2-9) marks a super-sampled waveform space (Klusters' super-sample mode:
  factor ticks per acquisition sample, the `.spk` factor × nSamples long, the peak at 0-based tick
  (peakSampleIndex − 1) × factor); it belongs to the waveform token.  `neuro_io.parse_variant_token`
  gains `supersample`, `waveform_token` keeps the suffix, `supersample_of` and `waveform_geometry`
  are new; `test/custody_vectors.tsv` carries the canonical table's 19 new rows (contract.yaml hash
  updated), `test_custody_token_conformance.py` runs the `supersample_of` kind.
- **`fiber-manifold --spk-variant standard_U4`**: the geometry follows the token (factor × nSamples
  ticks, the peak scaled), lags are searched in ticks (`FK_MANIFOLD_LAG_MS` × factor) and the lag
  column stays in µs; with no `.nst` of the space, the base space's covariance is super-sampled by
  the same natural cubic spline (`spline_interp_matrix`, `supersample_cov`; C_up = L C Lᵀ plus a
  small diagonal for the rank the interpolation lacks and the int16 rounding) -- a white model
  would have seen fields in the correlated noise of the interpolated ticks (39% false at ×2);
  `--signal` is not used in such a space.  `test_manifold.py` +2 (37).

## [0.66.4] — `fiber-manifold` in any waveform space (`FK_MANIFOLD_SPK`)
- **`FK_MANIFOLD_SPK`** (`--spk-variant`, default `standard`): the `.spk.<variant>.<g>` the fields are
  fitted in -- the raw waveforms, `stderiv`, a whitened space, any variant the session holds (every
  one goes into the Klusters sub-session).  The model is the same in any space (the unit's own
  dominant-channel shape in that space, a spatial decay); the noise covariance comes from the matching
  `.nst.<variant>`, else `--signal`, else white.  A named variant that is absent is refused by name
  (custody's fallback to `standard` no longer applies to an explicit choice).  A `text` parameter of
  the Klusters descriptor, a knob of the `klusters-manifold` profile; `test_manifold.py` +3 (34): the
  planted field is found in the temporal-derivative space as well.

## [0.66.3] — the manifold plugin is a Klusters REFINE
- **`fiber-kit-manifold.xml`** declares `<integration>refine</integration>`: Klusters (neurosuite-3 0948)
  runs it on the atoms of the selected units -- the sub-session's seed `.clu` carries the parent ids and a
  seed `.clc`/`.clp` the atoms -- and reads the final `.clc` back as the new atoms of the same parents,
  so the parents keep their ids (a `recluster-integrate` plugin would have replaced them with new
  ones).  `fiber-manifold` already honours a seed hierarchy at its input tag (the atoms of the units it
  does not examine are kept; the `.clp` maps every child to its parent); `test_manifold.py` +4 (31)
  exercises exactly that contract on a sub-session, `test_klusters_contract.py` +1 (17).
  The wheel's *Recluster ▸ Plugin* ring carries it as **Refine**.

## [0.66.2] — the shipped Klusters descriptors were not well-formed XML
- **Fix**: `fiber-kit-recluster.xml` and `fiber-kit-manifold.xml` carried `--` inside their header
  comment, which XML forbids; Klusters' parser refused both, so neither plugin appeared in its
  *Plugins* menu or *Preferences → Plugins* (neurosuite-3 0947 now says so instead of staying silent).
  The comments use a dash.
- **`test/test_klusters_contract.py`** (16 checks): every shipped descriptor parses, follows the schema
  Klusters reads (`<n>`/`<value>`, known `<type>`, `<choices>` for a choice, defaults within min/max,
  the `<klusters>` block with `%params`/`%final`), every `FK_*` parameter of the manifold descriptor is
  a knob the stage reads and `FK_MANIFOLD_CHANNELS` is the `off|full` choice; and the argv Klusters
  assembles from the INSTALLED descriptor (its `paramArgs` rule, the run dialog holding
  `FK_MANIFOLD_CHANNELS=full`) is accepted by `fk run` and reaches the stage.

## [0.66.1] — `fiber-manifold --channels-set off | full`
- **`FK_MANIFOLD_CHANNELS`** (`--channels-set`, default `off`): the channels the field is fitted on.
  `off` = the unit's off-spike channels (the neighbours' fields, the unit's own template kept out of the
  fit); `full` = every channel of the group, the unit's own included -- the residual on its strong
  channels (shape / amplitude misfit, a collision on its own channels) is fitted with the same model and
  the position spans the whole group.  g6 0312 unit 5: 22.4% at SNR ≥ 4 on `full` against 19.6% on
  `off`, 63% of them coincident, 5% coincident at the dominant channel.  A `choice` parameter of the
  Klusters descriptor; in the `klusters-manifold` profile.  `test_manifold.py` +3 (26).

## [0.66.0] — `fiber-manifold`: a unit's off-spike-channel field manifold, in sliding windows, as children and a feature space
- **`fiber-manifold`** (new stage, `src/fiber_kit/fiber_manifold.py`; section [G] of `fiber-kit-exp.yaml`,
  `FK_MANIFOLD_*`): after a unit's own template is subtracted, the channels it has little power on still
  carry the fields of neighbouring cells that fired within the window and its own far field.  Per spike
  the stage fits one field event, A·g((t−τ)/w)·exp(−|ch−p|/λ), on those channels (noise-whitened matched
  filter from the group's `.nst` or `--signal`'s spike-free snippets; coarse lag × position × decay grid
  then refinement) in **sliding windows** (`FK_MANIFOLD_WINDOW_MIN` 20 every `FK_MANIFOLD_STEP_MIN` 5), each
  window with its own template (the per-sample median of its best-fitting spikes: drift followed, a
  minority's fields kept out of the template).  Writes `.clc`/`.clp` at `<stage>_manifold` (children =
  time bin × class: plain | position bin × before / coincident / after; ≤ `FK_MANIFOLD_MAX_CHILDREN`; the
  `.clu` unchanged -- nothing moves between units), `.fet.manifold.<g>` (snr×100 | lag_µs | position×100 |
  decay×100 | amplitude | window | class | isi_flag | amp_dom | time: a feature space Klusters lists
  under *Space*) and `.mft.<method>.<g>.<tag>.tsv`.  The ISI flag marks, of each pair closer than
  `FK_MANIFOLD_REFRAC_MS`, the member farther from the unit's median waveform.  g6 0312 unit 5 (311k
  spikes, 67 windows): 19% of spikes carry a field at SNR ≥ 4 (noise 0.7%), 119 children, 20 s serial.
- **Multi-CPU and GPU**: units run in parallel (`FK_MANIFOLD_JOBS`, 0 = one process per CPU, fork; the
  BLAS threads split between the workers); `FIBER_KIT_GPU=1` puts the matched-filter products on the GPU
  through `fiber_kit.backend` (CuPy).  Both paths give the serial result bit for bit.
- **fiber-pipeline**: `fiber-manifold` is a POST stage (plannable, shielded in chunk runs; `in: ""` reads
  the base clu and writes tag `manifold`); the post-run summary lists the rdr and manifold outputs.
- **Klusters plugin**: `fk install klusters-plugin` now also installs `fiber-kit-manifold.xml` (a
  `recluster` plugin on the sub-session with the `FK_MANIFOLD_*` knobs as parameters) and the
  **`klusters-manifold` profile** (`fiber-kit-klusters-manifold.yaml`: the one step) it points at.  The
  Klusters side (neurosuite-3 0946) carries the sub-session's `.fet.manifold.<g>` back as a
  session-level feature space.
- **`fk run --FK_<knob> value`** (or `--FK_<knob>=value`): any knob on the command line, exported for the
  run so it wins over the config (how a descriptor's parameters reach the stage); refused outside `fk run`.
- Docs: `docs/pipeline.md` "Refining a unit", `docs/stages.md`, `docs/config.md`, README; tests
  `test_manifold.py` (23 checks: the planted field found, lag and position right, children ≤ N, the
  parallel path identical, the pipeline step, the `klusters-manifold` plan on a sub-session) and
  `test_profiles.py` (+5).

## [0.65.0] — the `klusters` profile: what a Klusters recluster runs, whatever the session
- **`fiber-kit-klusters.yaml`** (profile `klusters`), generated by `tools/gen_best_profile.py` beside
  `best`: the tuned profile made session-agnostic for a recluster SUB-SESSION -- `FK_CHUNKS ""`
  (a selection is reclustered whole), `FK_SESSION_SKIP_EXTANT 0` (never resume), `FK_REALIGN_VARIANT ""`
  (the plugin's `method` decides), `fiber-rdr` dropped from the plan.  `fk list config` / `fk set config
  --profile klusters` / `fk run --profile klusters` know it.
- **`fk install klusters-plugin`** installs it beside the descriptor and points the descriptor's `config`
  parameter at that copy, so Klusters passes it at run time whatever session is open; the session
  folder's `fiber-kit.yaml` is no longer what a recluster runs.  An edited installed profile is kept by
  a later install (`--force` restores the shipped one).  The descriptor's `method` default is `%variant`
  (the open clustering's; neurosuite-3 0941 substitutes it) and `profile` offers `klusters`.
- test_profiles: 43 checks; `gen_best_profile --check` covers both generated profiles.

## [0.64.0] — the Klusters plugin descriptor, `fk run --profile`
- **`fk install klusters-plugin`** copies the shipped Klusters plugin descriptor
  `src/fiber_kit/klusters/fiber-kit-recluster.xml` into Klusters' plugin directory (per-user data
  location, or `$KLUSTERS_PLUGIN_PATH`; `--dir` elsewhere; a differing copy needs `--force`).  It is a
  `recluster` plugin on the sub-session (the Klusters <-> sorter contract: neurosuite-3 PLUGIN_API.md):
  `<command>fk run %group --session %base --final-clu %final %params</command>`, with typed parameters
  `profile` (choice), `config` / `plan` (path), `method` edited in Klusters' Preferences → Plugins.
- **`fk run --profile <name>` / `--config <file>`** run with that config (knobs and plan) instead of
  the session folder's fiber-kit.yaml (`FK_CONFIG` for the run).
- test_profiles: 40 checks.

## [0.63.0] — sub-sessions: a plan on the spikes of chosen clusters (the Klusters recluster contract)
- **`fk subsession export <base> <g> --clu <clu> --clusters ...`** writes a sub-session: the selected spikes
  as a session of their own in the session directory -- row subsets of every `.res`/`.spk`/`.fet` variant
  (time order, the same in every file), a seed `.clu` with their current ids, copies of the parameter files,
  and symlinks to `.fil`/`.dat`/`.nst`/`.pca`/`.eap`/`.tcl` so realign, deconv, consensus and refeaturize read
  the real recording.  `fk subsession clean` removes it with everything a run wrote.
  `fiber_subsession.export()` is the reference implementation of the files Klusters writes for *Recluster
  with fiber-kit* (neurosuite-3 0938).
- **`fiber-pipeline` / `fk run`: `--session <base>`** (the CLI spelling of `FK_DIR`/`FK_SESS`) and
  **`--final-clu <path>`** (copy the run's last `.clu` -- the plan's last `out:` step or the last canonical
  stage -- and its `.clc`/`.clp` to `<path>`; the dry run names it).
- docs/pipeline.md "Reclustering a selection"; test_subsession (23 checks: subsets equal the originals' rows,
  a stage and a plan run on the sub-session and deliver one id per selected spike, refusals, clean).

## [0.62.0] — the `best` config profile, `fk set config` / `fk list config`, shell completion
- **`fiber-kit-best.yaml`**, a third shipped profile: fiber-kit-exp.yaml with the fiber-tune exp-search
  winner on g6 0316 (2026-11-07) applied -- the plan without the per-chunk P(same) step, `psame` at theta
  0.9 chunk-aware, `FK_SESSION_CFIBER_Q` 0.85, `FK_SESSION_INCL_ASSIGN` 1, `FK_SESSION_DIP_ALPHA` 0.03,
  `FK_CONSENSUS_THETA_CELL` 5.0, `FK_XCM_COS_THR` 0.94 -- and its knobs ordered by RELEVANCE: [T1] the
  knobs the search moved (each with the value it replaced), [T2] the ones it tried that were inert, [T3]
  what is set per session (chunks, variant, resume, chunk grid, realign modes), then the stages the plan
  runs in plan order, then the stages it does not.  GENERATED from fiber-kit-exp.yaml by
  `tools/gen_best_profile.py` (every knob once, comments verbatim); `run_all.py` checks it is current, and
  docs/config.md gains a `fiber-kit-best.yaml` column (bold where tuned).  Not yet confirmed with
  `fiber-tune confirm --chunks all`.
- **`fk set config --profile <name>`** writes a profile (`base`, `exp`, `best`; a file name or a path) as
  `./fiber-kit.yaml` in the working directory, refusing to overwrite without `--force`; **`fk list config`**
  lists the profiles (tagline, knob count, plan steps) and which one `./fiber-kit.yaml` is (`*` exact, `~`
  edited).  `fiber-kit-init` gains `--profile` / `--list` and is the same operation.
- **`fk completion bash|zsh`**: tab completion for `fk` -- subcommands, `config`, `--profile` with the
  profile names, and the plan's step names (read from `fk list --names`, honouring `--plan`).
- test_profiles: 33 checks.

## [0.61.0] — clean-core metrics, fiber-tune rescore, fiber-gt-review
For the goal of clean-but-incomplete cores linked across the session, and for refining the curation
they are scored against.
- **Clean-core metrics** (`fiber_bench.core_metrics`; fiber-bench `score` and every fiber-tune trial):
  `<g>_core_prec` (a unit's core = the cluster holding most of its spikes; only other curated cells count as
  contamination, not spikes the curator left in noise), `<g>_noise_share` (those, reported), `<g>_link`
  (share of the unit's sorted spikes in its core: linking across the session), `<g>_cov` (share kept at
  all), `<g>_clean` (precision >= 0.95 and link >= 0.8) and `core_purity`.  An unsorted spike costs only
  coverage, so a cleaner, less complete sort no longer scores worse.  The fiber-tune summary shows them.
- **`fiber-tune rescore`**: scores every recorded trial again from its stored .clu with the current truth
  and metric set; nothing is re-run.  Trials record the metric set (`SCORE_VERSION` s2 in the truth id), so
  a resumed search re-scores older trials instead of lacking the new names.
- **`fiber-gt-review`** (new stage): where a sort and the curation disagree, waveform (raw roll-cosine)
  and refractory (cross-refractory ratio) evidence for which is wrong -- curated units violating their own
  refractory period, sort clusters holding two curated units or curator-noise spikes, curated units split
  over sort clusters -- as a TSV and a review .clu with every listed spike set as a cluster.  On the g6
  0316 curation, unit 21 (10 Hz, 39% of the spikes) shows 549 intervals of (0.6, 1.5] ms against 431
  expected at chance: not one cell.
- **`plans/tune/core-search.yaml`**: a spec for clean, linked cores -- objective `pyr_link - 10*max(0,
  0.95 - pyr_core_prec) + 0.2*pyr_cov - 0.02*merges_pyr_pyr`, three chunks, starting from the exp-search
  winner, without the knobs that search found inert, with the strip / shed / quarantine dials added.
- **Fix:** `fiber_bench.match_gt(units=None)` (keep every truth label) returned no match: `np.asarray(None)`
  is not None.  Caught by the new test before anything used it.
- test_gt_review: 21 checks.

## [0.60.3] — fiber-cpos survives a near-flat edge cluster
- **fiber_localize._fit_edge** (the one-flank refit fiber-cpos runs when a cluster's depth fit leaves the
  array end) started its source amplitude at `a.max()*30` without clipping it into its bounds
  `[1, 1e9]`, as `_fit` does.  A near-flat cluster -- peak amplitude below 1/30 ADU -- at a terminal
  channel raised "ValueError: Initial guess is outside of provided bounds" and killed the stage: on
  g6 0316 the exp plan's cpos-clean step, and with it the fiber-tune trial
  (`FK_SESSION_CFIBER_Q=0.85, FK_SESSION_DIP_ALPHA=0.01`).  The start point is now clipped into the
  bounds (unchanged for any profile that was feasible before), and a single-depth-row geometry gets a
  nonzero axial step instead of empty bounds.
- test_localize_edge: both checks fail on 0.60.2 with the error above.

## [0.60.2] — fiber-tune checks the truth before scoring
- **fiber-tune refuses a truth that is not the session's spike set.**  A spec whose `truth: res:` named
  group 1's `.res` beside group 6's `.clu` ran 60 trials (8 hours) that all scored nothing
  (`units_scored 0`, objective -inf), and coordinate search had nothing to compare.  Now the truth `.clu`
  and `.res` must hold the same number of spikes, and at least 20% of the truth's unit spikes must match
  the session's `.res` within `tol`; otherwise the run stops with the counts before any trial is scored.
- **Trials record their truth** (`truth` in trials.jsonl / trials.tsv).  A resumed search re-scores trials
  recorded under another truth (the sorts are re-used through fiber-bench's tags), and summary.md lists
  only the trials scored against the current one.
- test_tune: 4 new checks (3 fail on 0.60.1).

## [0.60.1] — fiber-kit.yaml runs the P(same) merges
- **The default template's plan** (fiber-kit.yaml, the fiber-link route) gains the exp plan's two
  fiber-psame-merge steps: `psame-chunk` (`per-chunk: 1`, fiber_session -> fk_psc) before intrachunk, and
  `psame` (fk_linked -> fk_psame) after the linker; realign-final re-extracts fk_psame.  `cpos-session`
  now runs on fk_psc, the tag intrachunk reads its positions from.  psame-chunk sits before intrachunk,
  not just before the linker as in exp, because fiber-link reads intrachunk's units.npz.  The template
  gains section [F] (`FK_PSAME_*`, the built-in defaults); the old plan stays commented out.
  This plan has NOT been scored on a ground truth (the exp plan's 0.60.0 numbers are anchor-link's).

## [0.60.0] — fiber-psame-merge per chunk and chunk-aware; the exp plan merges within chunks before linking; fiber-tune searches plans and per-step parameters
- **fiber-psame-merge `--per-chunk 1`** (`FK_PSAME_PER_CHUNK`): only clusters of the same chunk merge (the
  partition fiber-anchor-link uses).  For a plan step before the linker: the cell model has no drift term, and
  inside a chunk there is no drift.
- **fiber-psame-merge `--chunk-aware 1`** (`FK_PSAME_CHUNK_AWARE`, `FK_PSAME_MIN_CHUNK_N`, `FK_PSAME_MAX_GAP`):
  each pair is scored inside the chunks both clusters occupy, else across their two nearest chunks (at most
  MAX_GAP apart).  The merge log gains a `how` column (lifetime / shared / adjacent).
- **The exp plan** (fiber-kit-exp.yaml, "SINCE 0.60.0") gains step `psame-chunk` (fiber-psame-merge
  `per-chunk: 1`, fs_clean -> fs_psc) before `link`, which now reads fs_psc.  Measured on g6 0316 (four 18-min
  chunks, real anchor-link -> xcorr-merge -> psame-merge, GT cells, no oracle; three seeds and the stage CLI):
  ARI 0.617-0.635 -> 0.677-0.685, completeness 0.785-0.793 -> 0.828-0.854, purity 0.779-0.793 -> 0.762-0.770;
  ARI after the linker 0.203 -> 0.631-0.660.  `--chunk-aware 1` on the final step instead is the purest
  (0.800-0.808) at completeness 0.744-0.774; the two together do not add up (0.664 / 0.780 / 0.786).
  Not covered: overlapping chunks, realign / consensus / cpos, deconv.
- **fiber-tune** searches **plans** and **per-step parameters**: spec key `plans:` (named alternatives:
  `base`, a step list, `{file: ...}`, or `{drop: [steps]}` with the dropped step's readers re-wired), the
  pseudo-knob `@plan`, and `<step>:<param>` knobs that set one step's `params:` (fiber-psame-merge runs twice
  in the exp plan).  Each trial carries its plan to fiber-bench as a `pipeline` override, so unchanged steps
  are still re-used; best.yaml carries the winning plan.  `plans/tune/exp-search.yaml` is reorganised in plan
  order: plan, session, consensus, psame-chunk, link, merge, psame.
- fiber-bench prints a plan override as its step names.
- docs: methods.md "P(same cell)" -> Chunks; pipeline.md plan table; bench.md (knob kinds, plans);
  config.md, stages.md and the plan template regenerated.
- Tests: test_psame (per-chunk never merges across chunks and still merges within one; chunk-aware joins a
  cell's time halves across adjacent chunks, keeps a look-alike apart, and refuses with max-gap 0);
  test_tune (plan derivation and re-wiring, step parameters, knob checks, the plan's hash round trip, a
  search over @plan); test_plan_steps and test_bench for the new step.

## [0.59.0] — fiber-tune: a knob search against a ground truth on a subset of chunks
- **New tool `fiber-tune`** (`fiber_tune`): `search` runs a coordinate search over the knob groups of a spec
  file, each trial a `fiber-bench run` of the plan up to `score_at` on the spec's chunks, scored on a
  ground truth (fiber-bench's truth metrics plus ARI, purity, completeness) with a user objective;
  steps whose parameters did not change are re-used through fiber-bench's hashed tags, and a search
  resumes from `trials.jsonl`.  `confirm` re-runs the best configurations with the full plan, in-place
  realign steps included, each in a private workspace with its own `.res`/`.spk`/`.fet` copies.  Writes
  `fk-bench/tune/<name>/` with `best.yaml` (the base config with the winning overrides).
  `search_realign: true` runs every search trial that way.  Measured on g6 0316 (one 6-min chunk, the
  same parameters): search ARI 0.675 / accuracy 0.376, workspace run ARI 0.503 / accuracy 0.417 -- the
  realign changes what the later stages see, so the search ranks and `confirm` decides.
- **Example spec** `plans/tune/exp-search.yaml`: the exp plan's session, consensus, link, xcorr-merge and
  psame knobs (about 44 trials per pass, 18 of which re-sort the session).
- **Fix (fiber-bench): an annotating step keeps its input's tag.**  The exp plan's `cpos-clean` step
  (`fiber-cpos`, `in: fs_clean, out: fs_clean`) writes a .cpos table, never a .clu, but bench gave its
  `out:` a new hashed tag, so the next step (anchor-link, `in: fs_clean`) looked for a labelling nobody
  wrote and `fiber-bench run` of the exp plan stopped there.  A fiber-cpos step with `out:` equal to its
  `in:` now keeps the input's tag (its table is named for the labelling it describes) and its done-check
  is the .cpos table.  test_bench checks both.
- **plans/TEMPLATE-all-stages.yaml regenerated:** 0.58.2 changed fiber-psame-merge's `--spk-method` help
  without regenerating the template, so `gen_stages_doc --check --template` (in run_all) failed from 0.58.2.
- docs/bench.md section "fiber-tune", docs/stages.md entry, README tool row.  test/test_tune.py: the
  objective parser, the search plan, the override/hash round trip, the coordinate search on a known
  objective, the workspace layout and the scoring.

## [0.58.3] — fiber-kit-exp.yaml: narrower coarse bands, and the session gates strip instead of forcing
- **Embedded plan's knobs:** `FK_SESSION_COARSE_DR` 0.15 -> 0.09, `FK_SESSION_INCL_ASSIGN` 1 -> 0,
  `FK_SESSION_ASSIGN_UNSORTED` 1 -> 0.  The plan steps are unchanged.
- **Measured** on sirotaA-jg-000005-20120316 group 6, four 18-min chunks (0-72 min), real anchor-link ->
  xcorr-merge -> psame-merge, GT cells only: ARI 0.587 -> 0.635, purity 0.778 -> 0.793, completeness 0.785
  both, 2.3% of spikes left unsorted.  Not covered: overlapping chunks, realign / consensus / cpos, deconv,
  and the band and the strip separately.  Header note "SINCE 0.58.3" in the yaml; docs/config.md regenerated.

## [0.58.2] — fiber-psame-merge finds the .spk of a _D feature-space method
- **Fix:** with a `_D` feature-space `--clu-method` (e.g. `stderiv_C5_D34`, as the pipeline passes) and no
  `--spk-method`, fiber-psame-merge opened `.spk.stderiv_C5_D34.<elec>`, which never exists (there is no `_D`
  waveform set), and stopped with FileNotFoundError.  The default is now the method's waveform token
  (`nio.waveform_token`: stderiv_C5_D34 -> stderiv_C5), as fiber-realign resolves it.  An explicit
  `--spk-method` / plan `spk-variant` is used as given.  Found running xcorr-merge -> psame-merge on g6 0316.

## [0.58.1] — fiber-kit-exp.yaml carries the lab's production plan, with the P(same) merge
- **Embedded plan** replaced by the one that worked on the lab's sessions: flag -> session -> realign ->
  consensus (quarantine-only) -> realign -> cpos -> anchor-link (units) -> realign -> xcorr-merge ->
  **psame** (fiber-psame-merge, new in 0.58.0) -> realign-final -> rdr, both last steps on exp_psame.
- **Knob values** from that config: FK_SESSION_CHUNK_MIN 18, FK_SESSION_OVERLAP_MIN 8, FK_SESSION_INCLUSION_K
  3.0, FK_REALIGN_VARIANT stderiv_C6_D34.  The knob set is unchanged (every FK_* of 0.58.0, FK_PSAME_* included).
- **Kept as comments:** the plan without the psame step, and the 0.52.0 plan.
- **Note in section [F]:** psame's weights were calibrated on stderiv_C5; with stderiv_C6_D34 check the
  .psame tsv on a known session, or pin `spk-variant: stderiv_C5` on the step.
- docs/pipeline.md plan table and docs/config.md follow.  No GT score for the plan as a whole.

## [0.58.0] — fiber-psame-merge: merge by a calibrated P(same cell) from history-conditioned cell models
- **New stage `fiber-psame-merge`** (`fiber_psame`; opt-in, ALT stage, plan step commented in
  fiber-kit-exp.yaml section [F]; knobs `FK_PSAME_*`).  Each cluster gets a cell model whose expected amplitude
  comes from its own preceding spikes (EWMA adaptation state, best of 30 ms - 1.2 s, plus a burst term) and
  whose shape follows the amplitude.  A pair's evidence is the BIC of one model of the union against two;
  P(same) = logistic(bias + w_rc roll-cos + w_dbic dbic), calibrated on g6 0316 (2,026 GT pairs).
- **Merging** is sequential with refit, while P >= theta (0.5), with a member-level cannot-link (0.3) that
  stops one growing cluster from absorbing its neighbours.  Writes the `.clu`, carries `.clc/.clp`, and logs
  every merge to `<SESS>.psame.<group>.<tag>.tsv`.
- **g6 fix_linked -> GT** (ARI / purity / completeness): fiber-xcorr-merge 0.577 / 0.758 / 0.598; this stage
  0.603-0.668 / 0.723 / 0.701-0.769 over two runs; merging by the GT itself 0.692 / 0.759 / 0.764.  A
  completeness step at a purity cost.  Held-out-sort pair AUC 0.961 (roll-cos alone 0.910).
- **`--geo 1`** adds `fiber_srcgeom`'s shared-geometry z with its own calibrated weights (off by default).
- **Limits, in docs/methods.md "P(same cell)"**: a cell cut by a hard amplitude threshold scores dbic < 0;
  the per-spike version of the model does not clean clusters; the weights are session-calibrated.
- **test_psame**: EWMA state against fiber_adapt.ewma; a bursting cell cut in time is merged; a tonic cell
  with the same average waveform (roll-cos as close) is not.

## [0.57.7] — fiber_srcgeom: a 6-source chain fits a unit's footprint to the noise; the shared-geometry test
- **New module `fiber_srcgeom`.**  A unit's raw template is the field of six point current sources on one axis
  through the soma (currents summing to zero); given the geometry the currents are linear, so a fit is a
  projection onto a 5-dim channel subspace and only the geometry (soma position, axis, scale) is searched.
  On g6 0316 it reaches the template noise (median misfit / noise 1.05), where the reconstructed CA1 cable
  cells of fiber-morpho stayed ~60x above it.
- **`shared_geometry_z`**: the cost, in noise units, of fitting two templates with ONE geometry and their own
  currents.  g6 GT pairs: AUC 0.78-0.94 alone, roll-cosine 0.878 -> 0.914 with it (held-out sort).
- **Resolution is coarse** (synthetic: 80 um in depth z 5.1, 40 um 2.2, 20 / 40 um laterally 0.1 / 0.3).
  As a veto in fiber-xcorr-merge it changed nothing, and its soma position in place of fiber-cpos's lost
  merges in fiber-intrachunk / fiber-link -- so it is not wired into a stage.  docs/methods.md
  "Shared source geometry".
- **test_srcgeom**: refit to the noise, one place with different currents (small z), and the negative control
  (80 um apart: large z).

## [0.57.6] — tools/fil_noise_rhythms.py: how does a group's noise vary with theta and gamma?
- **What it reads.**  One group's channels of the `.fil` in 1-s windows, keeping the spike-free samples
  (`fil_noise_states.py`'s mask), in the space the pipeline sorts in (`--variant`).  The LFP is `<base>.lfp`,
  else `<base>.eeg`, or `--lfp`.  Its reference is the median of `--lfp-channels` (default the group's;
  `--theta-channels` for a separate theta reference), band-passed (zero-phase Butterworth, Hilbert) for delta,
  theta and each `--gamma-bands` band (default slow 30-50, mid 55-90, fast 90-150 Hz).
- **Four answers.**
  1. *State*: the noise level in theta windows against non-theta windows, overall and per channel.  Its
     correlation with the theta index and with each band's power, raw and given the detection rate.
  2. *Phase*: noise power per phase bin, each window normalised by its own mean, so slow level changes drop out.
     - Theta is measured in the theta windows; each gamma band in its bursts and in its exclusive bursts
       (every other band below its own threshold).
     - Output: modulation m, preferred phase and max/min, per channel and for the channel mean.
     - The null rotates each window's phase histogram by a random offset.
     - The detection rate per phase bin is the comparison.
  3. *Amplitude*: noise power and detection rate per decile of each gamma band's instantaneous envelope, with a
     block-bootstrap interval.  A joint regression on all the bands' envelopes gives each band's unique slope
     (% noise power per SD, the other bands held fixed) beside its marginal one.
  4. *Coupling*: each gamma band's envelope by theta phase, and the correlation between the bands' envelopes.
- **Windows left out:** flat windows (a channel's robust SD below 1 file unit), dropouts (a channel below
  `--drop-frac` of its median) and `--exclude-minutes` spans.  The report counts them.
- **Outputs.**  `<out>.npz`, `<out>.png`, and a printed report.
- **Why the exclusive bursts and the joint regression.**  A strong gamma burst leaks into the neighbouring band.
  In the test, mid-gamma bursts gave the fast band, which held no fast gamma, a noise phase modulation of 0.098
  at the mid phase and a +0.8%/SD marginal slope.  In its exclusive bursts the modulation drops to 0.010; with
  the mid envelope held fixed, the fast slope is -0.8%/SD.
- test_fil_noise_rhythms, on synthetic 20-kHz sessions with a 1250-Hz LFP:
  - **Modulated file** (theta on channels 0-3 at 180 deg, mid-gamma phase on channels 4-7 at +90 deg, a theta
    state x1.2, theta-coupled slow gamma, a 4-s flat stretch and a 3-s channel dropout):
    - the flat and dropout windows are found;
    - the theta windows, the state ratio, the per-channel theta and mid-gamma modulations and phases;
    - the detections' theta modulation;
    - no slow-gamma relation;
    - the leak into the fast band, and its removal in the exclusive bursts;
    - the joint-regression slopes (+15%/SD on channels 4-7 for mid);
    - the slow-gamma coupling at -90 deg;
    - the stderiv_C5 space also runs.
  - **Stationary control:** no phase modulation, amplitude relation or state change.
  - Three planted bugs are each caught: negated phase, non-exclusive bursts, and the flat test without the
    robust-SD floor.

## [0.57.5] — tools/fil_noise_states.py: is a group's noise stationary, or does it come in states?
- **What it measures.**  It streams one group's channels of the `.fil` in 1-s windows and keeps the
  spike-free samples (at least `--guard-ms` outside every detected spike's window).  It measures them in the
  space the pipeline sorts in: `--variant standard` is the `.fil` itself, a stderiv token goes through
  `fiber_stderiv.space_transform` with the session's sdiffPairs.  Per window:
  - the level: robust SD, dithered, because a MAD of int16 data is quantised;
  - the tails (plain over robust SD);
  - the common share (0 = independent channels, 1 = all common);
  - the spectral tilt and band powers;
  - the detection rate;
  - with an LFP (`<base>.lfp`), the theta index and ripple-band power.
- **Four answers.**
  1. *Structure*: the share of the window-to-window variation of the level that is real.  The measurement
     noise comes from even against odd 25-ms sub-blocks.  The level's autocorrelation is reported at 1 s to
     10 min.
  2. *States*: a Gaussian mixture on (level, tails, common share, tilt), K by BIC.  Per state: the features,
     the detection rate, theta, and dwell times.  A small state of single windows is marked *transient*:
     windows straddling a switch, or holding a ripple.
  3. *Fast structure*: noise power by theta phase in theta windows, and the noise level around ripple events.
  4. *Pipeline impact*: the block-Toeplitz noise covariance over the session mask, for the span, each state
     and each 12-min chunk.  It reports the eigenvalues of `Cs^-1/2 C Cs^-1/2`, i.e. how far from white each
     state's noise is under one span whitener (a common factor = a level change, a spread = a change of shape).
- **Outputs.**  `<out>.npz`, `<out>.png` and `<out>_fast.png`, plus a printed report.
- test_fil_noise_states, on synthetic 20-kHz sessions:
  - **Two-state file:** the real share is high, and the two dominant states match the built ones (99% of
    windows). Further checks:
    - the level ratio, common shares, tail order and dwell times;
    - theta-phase modulation x2.9;
    - a noise rise at the ripples x1.8;
    - the whitener mismatch;
    - the stderiv_C5 space separates the states too.
  - **Stationary control:** real share 0%, one state, no phase modulation.  Without the dither, the
    quantised level splits the stationary control into three spurious states.

## [0.57.4] — fiber-bench hashes the consolidation knobs into fiber-session's tag
- **The bug.**  fiber-bench listed `FK_CONS_` among fiber-consensus's prefixes, so fiber-session's hash left out
  every `FK_CONS_*` knob.  Those are fiber-consolidate's knobs, read by the consolidation pass fiber-session runs
  inside the stage (`FK_SESSION_CONS_MODE`), not by fiber-consensus (`FK_CONSENSUS_*`).  Two variants that
  differed only in a consolidation knob (`FK_CONS_AGG_IQR`, `FK_CONS_PURE_IQR`, `FK_CONS_ITERS`, ...) got the
  same session tag: the first variant ran, every other was skipped as cached and scored with the first's
  output.  Sweeps over `FK_CONS_*` made before 0.57.4 compared one sort with itself; run them again.
- **The fix.**  fiber-consensus owns `FK_CONSENSUS_*` only.  `SHARED_PREFIXES` lists the prefixes several stages
  read: `FK_CONS_*` goes into the hash of fiber-session, fiber-intrachunk and fiber-anchor-link, the stages that
  host the pass.  docs/bench.md's hash table says so.
- test_bench: a consolidation knob changes the session hash and not the flag's; a consensus knob leaves the
  session hash alone; intrachunk's and anchor-link's hashes carry `FK_CONS_*` and fiber-consensus's does not
  (the first and third fail on 0.57.3).

## [0.57.3] — the .clu header is the number of distinct ids
- **The header.**  Every `.clu` and `.clc` fiber-kit writes carries its number of distinct ids as its int32
  header, as Klusters writes it on Save; a `.clp` carries its number of entries (`neuro_io.clu_header`).
  - Until now the header was the highest id + 1.  In a chunk run (`FK_CHUNKS`, 0.56.0) the reserved
    clusters 16777116+chunk made that about 16.8 million, and Klusters, which accepts 0-65536, refused
    every output: "Invalid or missing .clu header (nClusters=16777136)".
  - `write_clu_file` takes the header from the ids.  The `n_clusters=` that callers passed are gone
    (fiber-contam, fiber-defrag, fiber-decollide, fiber-intrachunk, fiber-link, fiber-peel,
    fiber-anchor-link, fiber-backbone-link, fiber-flag-artifacts, fiber-realign's duplicate parking, the
    spike-keep subset); the argument is accepted and ignored.
- **`fiber-clu-header FILE...`** repairs a file written before: it rewrites the 4 header bytes in place and
  leaves the ids alone.  `--check` reports without writing and exits 1 when a header is off.  It skips
  names that are not `<base>.<clu|clc|clp>[.<variant>].<elec>[.<tag>]`, text `.clu` files and odd sizes,
  so a glob over a stage's files (`.res`, `.spk`, `.units.npz`, ...) is safe.
- **No reader takes the header for a count.**
  - fiber-refiber cut its per-spike atom labels to the file's header as if it were the spike count.  Its
    atom templates came from the first N spikes only (N = the number of atoms), and atoms absent from those
    were dropped.  It now requires the atom labels and the raw `.spk` to have the same number of rows.
  - fiber-realign's log counted units from the header; it counts them from the labels.
- test_clu_header:
  - a chunk run's `.clu` gets the distinct-id count, within 0-65536;
  - a `.clc` its distinct atom ids, a `.clp` its entry count;
  - `n_clusters=` is ignored, through `write_clu` too;
  - `fiber-clu-header --check` finds the files a 0.57.2 chunk run left and writes nothing; the repair
    changes only the header bytes and skips the `.res`, `.units.npz` and text `.clu` the same glob caught;
  - negative control: on 0.57.2 the headers are 16777119, 41 and 16777117.
- test_chunks: every `.clu`/`.clc`/`.clp` the chunk run writes has the right header.

## [0.57.2] — fiber-pipeline checks a plan's inputs before step 1
- **Preflight.**  Before running anything, fiber-pipeline checks that every selected step's inputs (`in:`,
  `units:`, `cpos:`, `drift:`) are written by an earlier selected step or are already on disk under any
  method token.  For each that is not, it names the step and the tag, and says where its writer is: a later
  step ("move it before step N"), an unselected step, or none.  It then exits 2 without running step 1;
  `--dry-run` warns and carries on.
  - Until now a plan whose backbone step read `exp_xcm` with the merge step that writes it commented out
    ran its first seven steps and failed at step 8.
  - A `drift:` no step writes was not even an error: fiber-backbone-link printed "--drift ignored" and linked
    without the transform.
- The chunk shield reports a step input that does not exist as a message, not a traceback.
- test_plan_steps:
  - a writer that runs after its reader stops the plan before step 1, naming both steps;
  - a dry run only warns;
  - the same steps in order pass;
  - an unselected writer is named;
  - a tag already on disk passes;
  - an unwritten `drift:` stops the plan.
- test_chunks: the shield's missing-input message.

## [0.57.1] — fiber-rdr counts FK_CHUNKS in the session's chunks
- In a chunk run, fiber-rdr mapped `FK_CHUNKS` onto chunks of its own template length (`--chunk-min`,
  `FK_RDR_CHUNK_MIN`, 12 min) instead of fiber-session's (`FK_SESSION_CHUNK_MIN`).  With 18-minute session
  chunks, `FK_CHUNKS: 12-14` selected minutes 144-180 instead of 216-270: every sorted spike was outside the
  selection, rdr scored nothing and exited 1.  rdr now takes `--chunk-length` (default
  `FK_SESSION_CHUNK_MIN`), as fiber-flag-artifacts, fiber-xcorr-merge, fiber-realign and the chunk shield do.
  `--chunk-min` stays the template bin.
- test_chunks: rdr with `FK_CHUNKS=1` on 30-second session chunks scores chunk 1's clusters.  0.57.0, on the
  same session, scored none ("chunks 1 of 12 min").

## [0.57.0] — chunk runs through every relabelling stage (the chunk shield)
- fiber-pipeline runs fiber-cpos, fiber-intrachunk, fiber-link, fiber-anchor-link, fiber-backbone-link,
  fiber-consensus, fiber-lowmix, fiber-peel and fiber-refit on a chunk run (`FK_CHUNKS`) **shielded**.
  These stages only relabel spikes.
  - **Before the stage:** `fiber_chunks.shield` sets the spikes of the chunks not computed to 0 in the
    step's input .clu (and their atoms to 0 in the .clc).  Every stage leaves cluster 0 out of its units.
    The input is saved as `<file>.chunkshield`.
  - **After the stage:** `unshield` puts those spikes back into their reserved clusters 16777116+chunk in
    the .clu the stage wrote, with one atom per chunk under the reserved id in the .clc/.clp.  It then
    restores the input byte for byte.
  - **On failure:** an EXIT trap restores the input when the stage fails.  The next shield undoes a run
    killed between the two.
  - **Tags:** shield and unshield use the plan's `in:`/`out:` tags.  A `--clu-stage`/`--out-stage`
    override in `params:` is not followed.
- Still refused while FK_CHUNKS is set: fiber-refine (its dedup changes the spike set) and fiber-stochastic
  (its own chunking).
- test_chunks:
  - backbone-link and anchor-link run shielded through the runner;
  - the other chunk comes back in its reserved cluster, and the hierarchy reproduces the .clu;
  - the input is restored byte for byte;
  - a failing stage still restores its input;
  - a killed run's shield is undone.

## [0.56.5] — review fixes to 0.56.1–0.56.4
An independent review of the four previous releases found these; each now has a test.
- **fiber-realign keeps a commit journal.**  Writing the .res last (0.56.1) was not enough for `--shift-spk`.
  A roll is relative, so after an interruption a re-run measured ~0 shift on the already-rolled windows
  and left them shifted beside an uncorrected .res.  A commit now records the corrected times, the
  offsets, the mode and the variants written in `<base>.realign.<group>[.<tag>].pending.npz`.  A run that
  finds the journal first finishes that commit (the remaining variants, the lag-alias .fet, the .res),
  removes the journal, and then runs the alignment it was asked for.  Interrupted then re-run now ends
  byte-identical to an uninterrupted commit (test_atomic_io).
- **fiber-pipeline's 0/1 switches accept on/off.**  With YAML 1.2 loading (0.56.2), `FK_SESSION_LINK: off`
  reached bash as "off", which the `= "0"` tests ignored, so linking ran.  Every switch test now goes
  through `_on`/`_off`: they take 1/on/yes/true and 0/off/no/false in any case, and stop the run on
  anything else.
- **The dedup commit rolls back.**  Every live file is moved aside before the subsets go in.  A rename
  that fails puts all of them back; on Windows that happens when another handle maps the file.
  `stale='error'` now refuses before anything is committed.
- The last spike of an exact-multiple span is in the last chunk in fiber-refine, fiber-stochastic,
  fiber-stats and fiber-position too (`fiber_chunks.chunk_hi`); 0.56.3 fixed only fiber-session.
- A GT .clu of another length is reported ("GT not scored") by fiber-xcorr-merge and fiber-backbone-link,
  not a traceback after their output is written.  fiber-session's `--exclude-clu` length error is a
  message again.
- The deconvolution manifest names the unsorted fiber for spikes the sweep moved there; it used to say 0.
- An integer knob of nan/inf is a KnobError.

## [0.56.4] — docs/config.md generated from the yaml; README and config drift
- **docs/config.md is generated** by the new `tools/gen_config_doc.py` from fiber-kit-exp.yaml's own
  comments: one section per `[X]` banner and `-----` sub-header, each knob with its value in both shipped
  yamls.  run_all runs `--check`.  The handwritten page had drifted:
  - it documented 23 knob names no code reads (e.g. FK_ALIGN_LAG, FK_DIP_ALPHA);
  - it missed about 170 knobs the exp yaml sets (FK_RDR_*, FK_FLAG_*, FK_LOWMIX_*, FK_CONSENSUS_*, ...);
  - it quoted 12 defaults the yaml no longer had (chunk length 18 vs 12, FK_XCM_COS_THR 0.99 vs 0.96, ...).
- The check also fails when the code reads an FK_* knob that neither shipped yaml lists.  Added to
  fiber-kit-exp.yaml with their code defaults: FK_XCM_MERGE_ALIGN(_MIN_SCORE), FK_SESSION_RKK_SPLITS /
  _PENALTY_MIX, FK_CONS_SHED_K / _MIN, FK_ALINK_FEAT_LAG, FK_BBLINK_DRIFT_RECENTER, FK_LOWMIX_SIGNAL.
  FK_SESSION_FINE_METHOD, deleted from the exp yaml by accident in 1f896f1 (its description stayed
  behind as stray comment lines), is restored.
- fiber-session reads FK_SESSION_RKK_SPLITS / _PENALTY_MIX through `config.knob_value`; they were read from
  the environment only, so a yaml value was ignored on a direct call.
- The exp yaml's section banners name the current plan steps; they still described the pre-0.52 plan.
  FK_REALIGN_AFTER / _AFTER_MODE / _FINAL_MODE are marked "canonical mode only" in both yamls: a plan's
  own fiber-realign steps decide, and these three knobs are not read.
- README:
  - the version badge said 0.21.0;
  - the CLI reference now lists all 52 commands (it covered 10, and its fiber-session table gave `--fine-algo`
    a default of gmm where the parser says rkk) and points to the generated stages.md / config.md;
  - the project layout describes the directories instead of 18 of 83 modules.
  test_readme (new) keeps the badge and the command table current.
- Removed `klustakwik_classic.py` (328 lines, referenced nowhere).  `python -m fiber_kit.klustakwik`
  writes `<base>.clu.<method>.<elec>.kk` by default, no longer the canonical `<base>.clu.<elec>`.
  `tools/hier_diag.py --help` prints its usage and exits 0.

## [0.56.3] — no merge without its vetoes, no chaining, and cluster 0 only for derivative outliers
- **fiber-session merges through every veto, with complete linkage.**  The re-split loop's merge (Block C,
  on in the exp plan via `FK_SESSION_RESPLIT_PASSES: 3`) used no veto at all.  Because resplit replaces
  Blocks A/B, the yaml's `FK_SESSION_CFIBER_GATE` and `FK_SESSION_OFF_THR` did nothing.  Blocks A, B and C
  now go through one `_merge_vetoes`: the cfiber shape veto, inter-channel timing, and the refractory gate
  when `--refrac-ms` is set.  The resulting edges are joined by `_complete_link`: best pair first, and a
  group joins only if every cross pair is itself an edge.  Union-find had chained A~B and B~C into A+B+C
  (the reviewer's case had cos(A,C) = 0.978).
- **fiber-xcorr-merge's knn split folds only through the merge tests.**  When a candidate failed the RVU
  test, the knn split folded buckets into neighbours chosen by cosine rank, with no threshold, no
  refractory, timing or band check, and the twin guard off.  A bucket now folds into a reference only if
  the pair passes the roll cosine (complexity-scaled), the refractory gate, the timing gate and the band
  overlap.  Otherwise it becomes a new cluster.  The log counts the refusals.
- **fiber-session never writes an unplaced spike to cluster 0.**  Spikes still in 0 after deconvolution
  that the artifact mask did not put there go to one "unsorted" fiber per chunk, a real cluster with one
  atom.  This covers a chunk too small to sort, a failed fiber geometry and rejections
  `--assign-unsorted` did not cover.  The last spike of a session whose span is an exact multiple of the
  chunk length is now in the last chunk; `res < hi` used to leave it out of every chunk.
- **fiber-realign's duplicate parking** (`FK_REALIGN_PARK_DUPS`, and fiber-session's own commit) puts the
  second detection of a spike in a new duplicates cluster (the next free id) instead of cluster 0.
- **fiber-relink** numbers units from 2.  Until now they started at 1, so the first real unit landed in
  Klusters' noise cluster.  Clusters 0/1 and reserved chunk ids pass through unchanged.
- **fiber-refine** stops when `--in-clu` names a missing file.  It used to refine whatever canonical .clu
  was in the folder, or ran a fresh sort.  It also stops with a message when two stderiv clus make the
  fallback ambiguous.
- fiber-intrachunk / fiber-link log it when the source .clc/.clp cannot be read, before writing a flat sort.
  fiber-session reports a timing veto that has no .spk.standard to work on, and refuses a .spk.standard
  of another length.
- test_merge_rules (new).  On 0.56.2 the knn fold moved all 120 spikes into the dissimilar cluster, and
  the session put 33 spikes in cluster 0.  test_session_no_shed's control, test_session_deconv ("from
  noise" is now "from the unsorted fiber"), test_realign_duplicates and test_relink_ids are updated.

## [0.56.2] — FK_* knobs: one precedence, YAML 1.2 booleans, validated values
- **`off` is off.** PyYAML read a bare `off` as False, which reached the stages as "0" (fiber-pipeline) or
  "False" (a direct call).  So `FK_SESSION_REALIGN: off` ran the realign and rewrote the shared .res/.spk,
  and `FK_INTRA_RECUT: off` ran the `all` recut.  `config.yaml_load` now reads every FK config, plan and
  fiber-bench `--set` value with YAML 1.2 booleans: only true/false are booleans.  fiber-pipeline's config
  reader does the same.
- **Values are validated.**  `config.knob_value` / `coerce_knob` convert a knob and stop the stage with its
  name and source when the value is not one of the choices, not a number, or not an integer.  An off/on
  spelling (False, "0", "no", ...) maps onto the choice that means it.  `check_choice_defaults` does the same
  for every argparse default that comes from a knob, before parsing; argparse itself never checks defaults.
  The cases this stops: `FK_INTRA_GATE=Band` silently ran the cosine gate; `FK_CONS_MAX_DIST=0,4` silently
  became 0.5; an int knob of 6.7 in the yaml was truncated to 6.
- **One precedence: env over yaml.**  Every stage's `_knob_default` delegates to `config.knob_value`
  (CLI > FK_* env > $FK_CONFIG > default).  fiber-xcorr-merge, fiber-rdr, fiber-backbone-link, fiber-session's
  chunk/overlap/off-thr/whiten-source knobs and `fiber_chunks.config_value` read the yaml first, so an
  exported one-off value was ignored whenever the yaml set the key.
- A `$FK_CONFIG` that exists but does not parse is an error.  It used to read as an empty config, which ran
  every stage on built-in defaults.
- test_knobs (new).  On 0.56.1 the dry run showed `--realign 0` for `FK_SESSION_REALIGN: off`, and
  fiber-xcorr-merge read 0.96 from the yaml over 0.995 from the environment.

## [0.56.1] — shared files are never left cut short, half-written or half-deduped
- `neuro_io.atomic_write` (new): every writer goes to a temporary file beside the target and moves it in with
  `os.replace`.  This covers .res/.clu/.fet/.spk/.nst/.wti/.wtl/.eap/.tcl, plus .pca, .cpos, .position,
  .fibers, the fiber-stats and fiber-stochastic tables, and the xcorr-merge drift table.  A crash, a full disk
  or Ctrl-C leaves the previous file, never a truncated one.
- fiber-realign refuses a clu whose length differs from the .res or .spk.  Until now it aligned "the first
  n" spikes and committed them, which cut the shared .res and every .spk/.fet down to the clu's length.
- fiber-realign writes the .res last, after the windows, .fet and clu.  A run that died after the .res left
  shifted times beside the old windows, and the re-run shifted those spikes a second time.
- `apply_spike_keep` (dedup) is two-phase: every subset is written beside its file, and only when all of them
  succeeded are they moved in.  A failed rewrite now raises and leaves the group as it was.  It used to
  truncate the file, quarantine the now empty file as .stalebkp and report success.
- `read_clu_file(n_spikes=)` raises on a .clu of another length instead of truncating it or returning it
  short, so a stale or foreign sort can no longer be row-aligned with the wrong spikes.
- An empty .spk reads as 0 spikes; `np.memmap` used to raise on it.
- test_atomic_io (new).  The negative control on 0.56.0 fails 6 checks and reproduces the quarantined
  .spk.

## [0.56.0] — chunk runs (`FK_CHUNKS`) and reserved cluster ids
- `FK_CHUNKS` (global; `--chunks` on each supporting stage) runs only some chunks, e.g. `14-16`.
  Chunks are fiber-session's own `FK_SESSION_CHUNK_MIN` chunks, 0-based.  Every spike of a chunk that
  was not run goes to that chunk's reserved cluster, 16777116+chunk.  These are the top 100 ids a
  float32 holds exactly (2^24-100 .. 2^24-1), so a partial sort still opens in Klusters (docs/pipeline.md,
  Chunk runs).
- Supported by fiber-flag-artifacts, fiber-session, fiber-xcorr-merge, fiber-realign and fiber-rdr.
  These stages never merge, realign, score or flag a reserved cluster.  fiber-session's .clp gives each
  reserved chunk one atom.  fiber-pipeline refuses every other stage while FK_CHUNKS is set.
- `fiber_chunks` (new): the constants, chunk indexing and `next_free_id`.  fiber-session's unit carry,
  fiber-xcorr-merge and fiber-consolidate allocate below the reserved block.  `refiberize` keeps reserved
  ids fixed and no longer builds a lookup table as large as the largest id.
- fiber-bench: `run --chunks`.  `FK_CHUNKS` and `FK_SESSION_CHUNK_MIN` are in every step's hash.  `score`
  leaves reserved spikes out, drops truth units with no spikes in the chunks run, and records
  `units_scored` and `chunks_left_out`.
- test_shared_contract checks the reserved ids against neurosuite-3's types.h when NS3_ROOT is set
  (neurosuite-3 0889, which makes Klusters' id allocators skip the block).
- test_chunks (new): 22 checks.

## [0.55.0] — fiber-bench: parameter variants under a config hash
- `fiber-bench` (new; docs/bench.md).  `run` executes a config's plan (default: up to fiber-session) for
  every `--set` / `--grid` / `--sweep` variant; each clustering step writes under `<out>_<hash>`, the hash
  covering the FK_* knobs that stage reads, its plan params, the method token and the hash of its input
  step -- so equal parameters reuse the cached output, a downstream knob leaves upstream outputs alone,
  and an upstream knob re-tags everything after it.  Each run gets its own config and log under
  `fk-bench/runs/<hash>/`, runs with FK_* stripped from the environment, and is registered in
  `fk-bench/runs.jsonl` with its overrides, timing and fiber-kit version.  fiber-session's end-of-run
  realign (which rewrites the shared .res/.spk in place) is forced off unless `--keep-realign`.
- `score`: against a curation, per truth unit the best cluster's accuracy, recall, precision, frag80
  and the merges, typed pyramidal / interneuron (rate >= 5 Hz or `--interneurons`); truth-free per
  cluster: size, ISI violations, fiber-rdr score, gain IQR, RVU -- and their AUC for impure clusters.
  On the reference g7 data it reproduces the tuning scorer (accuracy 0.3651 vs 0.3655; 11 of 150,243
  spikes matched differently) and types units 6 and 22 as the interneurons.
- `report`: sortable table, pyramidal accuracy vs false pyramidal merges, per-parameter effects, a
  per-unit accuracy heatmap and the truth-free measures against purity, in one HTML file.
- plans/sweeps/session-first-pass.yaml: a one-knob-at-a-time first pass over fiber-session.

## [0.54.0] — fiber-rdr: lower-envelope line, in the exp plan
- fiber-rdr fits the clean line as the 0.25 QUANTILE REGRESSION of median D² on A² (`--fit quantile`,
  `--fit-quantile`), the lower envelope: contamination only raises D.  The 0.53.0 least-squares fit with a
  symmetric 3-MAD clip (`--fit clip`) followed the bulk, so on a sort where most clusters are dirty or small
  it was dragged up (g7 0312 merged sort of minutes 168–352, clusters down to 15 spikes: excess 0.074/SD
  against 0.041) and stopped flagging (24% of the mixed clusters).  The quantile line gives 0.036–0.046/SD
  on all three g7 sorts and at both size floors; AUC equal or better (0.87 / 0.79 / 0.85).
- `--thr` default 1.7 -> 2.0 (the lower line raises every score): 50–78% of mixed and 9–22% of pure
  clusters flagged on those sorts.
- Knobs `FK_RDR_*` (THR, MIN_AMP, MIN_N, CHUNK_MIN, FIT, FIT_QUANTILE, LINE, ALIGN_MIN_SCORE, CAP) from
  `$FK_CONFIG` / the environment; section [E] of fiber-kit-exp.yaml.
- fiber-pipeline knows the `fiber-rdr` stage (post-sort, not in `all`; writes the table, no `.clu`), and
  fiber-plan-edit lists it.  The embedded exp plan ends with `{stage: fiber-rdr, name: rdr, in: exp_xcm}`.

## [0.53.0] — residual-derivative contamination score; merge-align threshold 0.10
- `fiber-rdr` (new, QC only): per-cluster contamination from the RMS of the residual's temporal
  derivative (aligned spike − per-chunk median template, in units of the noise derivative RMS from the
  `.nst`, or from the windows' lead-in when there is none), scored against the clean line
  median D² = D0² + k·A² fitted on all clusters (3-MAD clip) or fixed with `--line`.  Score = largest
  observed/expected excess over channels ≥ `--min-amp` (4) SD; `--thr` (1.7) flags.  Writes
  `<base>.rdr.<clu-method>.<group>[.<stage>].tsv`.  From the g6 0316 residual-derivative report (dirty
  units 1.77–2.57, clean ≤ 1.65 with per-chunk templates); replicated on g7 0312 minutes 168–204 against
  the old curation: AUC 0.87 for clusters below 90% purity, the same level as the gain IQR (0.86) and
  RVU (0.85), and a line slope of 0.041/SD fitted without labels against g6's 0.039–0.042.
- fiber-xcorr-merge `--merge-align-min-score` (`FK_XCM_MERGE_ALIGN_MIN_SCORE`, default 0.10):
  `--merge-align klusters` used Klusters' realign threshold 0.70.  The template is pre-rolled to
  peakSampleIndex − 1 while raw troughs sit 2–3 samples later, so every spike below 0.70 stayed 2–3
  samples behind the rest of its cluster (g6 0316: 26–94% of the spikes of large or dirty units),
  widening the template.  At 0.10 at most 2.4% stay; `--merge-align-min-score 0.70` restores the old
  behaviour.  The default alignment (`peak`) is unchanged.

## [0.52.0] — no real spike in cluster 0; amplitude-aware merging
- fiber-session `--keep-small-groups` (`FK_SESSION_KEEP_SMALL`, `--keep-small-min`, default 5): a fine
  group below `--fine-min-group`, or whose inclusion core falls below it, becomes a fiber of its own
  instead of going to cluster 0 -- the skips that dropped every cell with < 40 spikes in a chunk.
- fiber-session `--assign-unsorted` (`FK_SESSION_ASSIGN_UNSORTED`): every spike still unsorted at the end
  of a chunk is placed in the chunk's whitened, realigned features: within its nearest fiber's own
  spread (median + inclusion-k x MAD) -> that fiber; outside every fiber's spread -> GMM groups of their
  own; the rest -> the nearest fiber.  The "unsorted spikes by cause" table reports what was kept and
  assigned.  With fiber-flag-artifacts -> `--exclude-clu`, cluster 0 holds exactly the flagged artifacts.
- fiber-xcorr-merge, amplitude-aware gates (all off by default): the roll cosine is scale-invariant, so
  two co-shaped cells of different amplitude merged.
  - `--rvu-thr` / `--rvu-rise` (`FK_XCM_RVU_*`): per-channel residual-variance uniformity within
    +/- `--rvu-win` (12) samples of the peak; any channel failing fails the candidate merge.
  - `--rvu-knn 1`: a failing candidate is first waveform-knn-split (fiber_consolidate.knn_pass, Klusters'
    split-by-knn-vs-references), each of its two clusters against the other and its nearest clusters,
    then retried once; spikes moved this way become new child atoms in the carried `.clc`/`.clp`.
  - `--giqr-thr` / `--giqr-rise`: own-gain IQR veto (Klusters strip gain on the raw waveforms).
  Measured on minutes 168-204 of the reference session's group 7 (29 clean units of the old curation,
  fiber-session fibers, cos 0.96, min-n 15): accuracy 0.293 -> 0.365, merges between truth units 4 -> 0
  with `--rvu-thr 0.5 --rvu-rise 0.05 --rvu-knn 1`; clusters per 80% of a unit 4.3 -> 7.9.
- fiber-xcorr-merge `--merge-align klusters` (`FK_XCM_MERGE_ALIGN`); plans/10-session-xcorr.yaml.
- fiber-kit-exp.yaml: the embedded plan is now fiber-flag-artifacts -> fiber-session -> fiber-xcorr-merge
  -> fiber-realign (the previous plan is kept, commented), with `FK_SESSION_EXCLUDE`, `KEEP_SMALL`,
  `ASSIGN_UNSORTED`, `DECONV_ASSIGN` on and the merge at cos 0.96, min-n 15 with the RVU test + knn split.
  Consensus quarantine and intrachunk, which move clean-unit spikes to cluster 0/1, are out of the plan.

## [0.51.1] — fiber-cpos on large clusters
- `fiber-cpos --max-spikes` (default 20000): a cluster's template and position come from a seeded random
  sample of at most this many spikes.  It loaded every spike as float64 before; one 380k-spike cluster
  (group 7 of the reference session) took several GB and the stage was killed on an 8 GB machine.
  Positions move by < 0.1 um; `n` still reports the full count; `--max-spikes 0` is the old behaviour
  (byte-identical output).
- Clusters are grouped once by a sort instead of a `clu == c` scan of every spike per cluster (three
  places), so the stage scales with the spike count, not spikes x clusters.

## [0.51.0] — realign commits on their target; fiber-session out of the reserve ids
- **fiber-realign cuts committed windows where it aligned them**: the spike time at `peakSampleIndex - 1`,
  neurosuite-3's window and the klusters target (`timestamp_index`).  Until now a `--reextract` commit
  cut at `peakSampleIndex`, one sample late: committed templates peaked one sample after the target, a
  second realign moved nearly every spike by +1 to undo it (96 % on sirotaA-jg-000005-20120316 group 6
  with the exp knobs), Klusters' re-cut and fiber-realign's disagreed, and the `.pca` basis was projected
  onto shifted windows.  `--peak` is the YAML's 1-based value.  **Sessions committed by 0.38.1-0.50 keep
  their old windows until repaired**: docs/pipeline.md, "Repairing a session committed before 0.51".
- **A realign aligns in the geometry the windows on disk were cut with**: with a `.fil` it locates them
  first (`window_index`, logged as `windows`).  On windows an older commit cut at `peakSampleIndex` it
  aligns there and re-cuts at `peakSampleIndex - 1`, so one pass repairs them; aligning at the group's
  index would have left every window one sample early and the next pass moving every spike back.
- fiber-session's end-of-run commit cuts at the group's YAML `peakSampleIndex`, or, without one, at the
  index the windows on disk were cut with (located in the `.fil`; without a `.fil`, the median template
  peak of its largest units).  It used build_masks' 15/32 guess, read as 1-based.
- `fiber-realign --check` (report what a realign would do: the windows' geometry, moves, template peak vs
  target, same-sample pairs, inversions; writes nothing) and `--recut` (re-extract every variant at the
  current `.res`, move nothing).
- `fiber-realign --park-duplicates` (`FK_REALIGN_PARK_DUPS`, on in the shipped profiles and always in
  fiber-session's commit): the later of two spikes of one unit that a commit puts on one sample goes to
  cluster 0 as one child atom under 0 (in fiber-session's `--out-variant` copy too; with `--out-tag`
  only in the clu emitted under the tag); cross-unit pairs and inversions are listed in
  `<base>.realign.<variant>.<group>[.<stage>].tsv`.  No row is removed or reordered.
- **fiber-session numbers fibers and atoms from 2**: its first fiber was cluster 1 and its first atom 1,
  Klusters' noise bin for every later stage, so both were lost downstream.  `.fibers` gains `clu_id` (each
  row's cluster in the written `.clu`) and `meta_n_spikes`; the merge-candidate list gains `clu_a` /
  `clu_b`; fiber-relink and fiber-validate-merges read them (pre-0.51 files: gid + 1, with a warning).
- The deconvolution manifest is written after the hierarchy save and the commit: written cluster ids,
  committed `res`, and a new `res_detect` column (the time the pursuit saw).
- `FiberHierarchy.refiberize` parents the empty children of a vanished fiber to 0 instead of keeping an id
  that can alias a live cluster; `FiberHierarchy.load` keeps a 0 parent for a child that holds spikes.
- `nio.apply_spike_keep` (fiber-refine `--dedup`) subsets the `.clc` with its `.clu` (a `.clc` an earlier
  dedup left at the old count is quarantined on its own, not with its stage), subsets the realign
  offsets, and moves the group's deconvolution manifests and realign pair lists aside as `.stalebkp`.
- fiber-validate-merges on a pre-0.51 candidate list keeps the pairs of fiber 0 (cluster 1 there).
- **Sorts change**: cluster and atom ids shift by one (and are recorded), and a commit's windows move one
  sample earlier.

## [0.50.0] — fiber-session commits its own realign
- At the end of a run fiber-session aligns every spike to its fiber's template, writes the shifted
  times to the shared `.res` (+ `<base>.offsets.<group>.npy`), and rebuilds EVERY waveform variant's
  `.spk` on disk at those times, each with a fresh `.fet` from its `.pca` (`_D` alias `.fet` too).
  `--realign auto|reextract|shift-spk|off` (`FK_SESSION_REALIGN`, default `auto`: re-extract from the
  `.fil` when there is one, else roll the `.spk`); `--realign-algo` (`FK_REALIGN_ALGO`);
  `--realign-fil`.  It runs fiber-realign's own `main()` with the flags of the plan step it replaces
  (`--reextract --refeaturize --variants all` on the `.clu` just written): byte-identical output.
  `--emit-fet` now writes its `.fet` from the committed waveforms and times.
- The shipped plans drop the `realign-session` step (fiber-kit.yaml: 7 steps, fiber-kit-exp.yaml: 10);
  `--emit-plan` drops its `fiber-realign` after fiber-session; a stage-list run skips the stage-2
  fiber-realign when fiber-session committed one.  `--realign off` brings back the old outputs.
- fiber-realign `--reextract`: a variant no `.fil` transform derives (fiber-adlp's `standard_ADLP`,
  a `_C` token without a usable sdiffPairs) is now rolled by the offsets instead of skipped, so its
  `.spk`/`.fet` no longer go stale against the shifted `.res`.  fiber-realign takes `--sdiff-pairs`.

## [0.49.2] — the configuration templates name their steps
- The embedded plans in `fiber-kit.yaml` and `fiber-kit-exp.yaml` give every step a `name:`
  (`session`, `realign-session`, `chunk`, `realign-chunk`, `link`, `realign-final`, ...), so
  `fk run 6 realign-chunk` or `fk run 6 chunk..link` works on them; the `<stage>-<k>` ids still do.
  The commands each step runs are unchanged.
- `fiber-pipeline --emit-plan` and `plans/TEMPLATE-all-stages.yaml` document `name:`, `fk list`
  and `fk run`.  The template's stray fiber-stochastic stub (inside the header) is now a
  generated block like every other stage.

## [0.49.1] — `fk run <elec>` runs the whole plan
- `fk run 6` runs what `fiber-pipeline 6` runs (the plan, or the canonical stages without one);
  steps, `--from` and `--to` narrow it.

## [0.49.0] — unique plan step names; `fk list` / `fk run`
- Every plan step has a unique id, `<stage>-<k>` (its k-th run of that stage in plan order:
  `fiber-realign-1/2/3` in fiber-kit-exp.yaml), and may carry its own `name:` alias.
  `fiber_kit.plan_steps` holds the rule for the runner, `fk` and fiber-plan-lint.
- `fk list` prints the steps of the plan `fiber-pipeline` would run; `fk run <elec> <step>...` runs chosen ones.
- `fiber-pipeline <elec> --step <s>` (repeatable), `--from` / `--to`, and positional step names
  (`fiber-pipeline 5 fiber-realign-2`) run selected plan steps with their plan tags and params.
  A bare stage name keeps its stand-alone meaning; a stage that runs several times is refused
  with its ids.
- fiber-plan-edit keeps `name:`; fiber-plan-lint flags malformed or duplicate names.

## [0.48.0] — whitening without a .fil; `.nst`; amplitude-dependent low-pass
- `fiber-session --whiten-source` (`FK_SESSION_WHITEN_SOURCE`): `nst` = the `.nst.<variant>.<group>`
  neurosuite-3's `ndm_extractspikes` now writes beside the `.spk` (noise in the `.spk`'s own transform,
  spike-free windows, outliers rejected; one whitener per session); `spk` = per chunk, the snippets'
  pre-peak samples (stationary block-Toeplitz; no file, any variant); `fil` as in 0.47.1; `auto` (default)
  = `nst` when the opened `.spk`'s `.nst` exists, else `fil`.  The `.fil` is opened, and the variant's
  `.fil` transform required, only when the `.fil` source is used.
- `neuro_io.read_nst` / `write_nst` (NSTE v1, byte-identical to neurosuite-3); `nst` is a
  MethodSpecific custody type; `contract.yaml` lists `nst` and moves to contract 2 with neurosuite-3;
  `custody_vectors.tsv` is neurosuite-3's new copy.
- `fiber-adlp`: amplitude-dependent zero-phase low-pass of the snippets, `fc = clip(fc_ref (A/A_ref)^gamma,
  fc_min, fc_max)` (filtfilt of a digital Butterworth per spike), written as a new variant with its own
  `.pca` and a per-spike cutoff sidecar; sort it with `--whiten-source spk`.
- `fiber-anchor-link` prints the anchor-vs-null AUC and TPR at 1 % FPR of its own score.

## [0.47.1] — the chunk whitener's noise model follows the .spk
- The chunk whitener built its noise model in the all-pairs stderiv space for every session, so a
  `stderiv_C5` session was whitened in the wrong space (on the reference session 80% of the whitened
  noise and ~93% of each spike's whitened energy sat in 15 common-mode-like directions) and a
  `.spk.standard` session got a derivative noise model.  The model is now built with
  `fiber_stderiv.space_transform` of the `.spk` each stage opens (`neuro_io.spk_variant`): fiber-session,
  fiber-stochastic, fiber-refine, fiber-stats, fiber-position, fiber-view, fiber-raw-vs-stderiv.
  Reference session, minutes 180-210: whiteness assignment 0.856 -> 0.948, coarse fibers 49 -> 35.
  **Sorts of C5 and standard sessions change: rerun fiber-session.**  `stderiv` sessions are unchanged.
- A `stderiv_C<n>` `.spk` needs the group's `sdiffPairs`: from the session YAML, or the new
  `--sdiff-pairs` on those stages.  Without it they refuse up front.  Stage logs name the noise model.
- `fiber_stderiv.space_transform` / `space_label` are the one definition of a variant's waveform
  transform (fiber-envelope / fiber-consensus delegate to it and now accept `_S` tokens);
  `fil_chunk_whitener` requires `transform=`.

## [0.47.0] — fiber-session re-sorts around kept units
- `fiber-session --in-stage <stage> --exclude-units 3,7,12-15`: the listed clusters of the input clu
  (`<base>.clu.<in-method>.<elec>.<stage>`; `--in-method` defaults to `--method`) never enter a chunk.
  `--exclude-as carry` (default) writes each back as one cluster and one atom of its own after the new
  fibers and logs `input -> output` ids; `--exclude-as noise` makes them cluster 0.  Refuses an input
  clu not aligned to the `.res` (a stage with its own `.res`), a malformed list, `--exclude-units`
  without `--in-stage`, and an output that would overwrite the input clu.
- `fiber-pipeline`: a fiber-session plan step's `in:` becomes `--in-stage`; the list rides `params:`.

## [0.46.0] — template deconvolution; burst-signature merges
- `fiber_deconv`: detection-anchored sub-sample template deconvolution -- continuous signal, R = 4
  Fourier phases, VAR(4) noise whitening, amplitude prior with a joint refit after every placement,
  stopping threshold from off-spike noise, agreement and partners judged up to a noise-corrected,
  lag-tolerant template equivalence (0.93).  Synthetic: 0.76-0.87 vs 0.53-0.62 for
  `fiber_collision` on collision-affected detections, timing error 0.3 vs 0.76 samples, 0.23 % of
  pure-noise pseudo-detections placed.
- `fiber-session --deconv` (`FK_SESSION_DECONV`; exp profile on): `deconv_agree`,
  `deconv_partner_frac`, `deconv_n_equiv` in `.fibers` and a `.deconv.<method>.<elec>.<stage>.tsv`
  manifest; changes no label.  `deconv_agree` tracks purity where the contaminant is distinguishable.
  `--deconv-assign` (`FK_SESSION_DECONV_ASSIGN`, off: 70-95 % precision on synthetic sessions) parks
  attributed noise spikes as child atoms.
- `fiber_ccg.burst_evidence` and `fiber-peel --burst-foot-lo` (`FK_PEEL_BURST_FOOT_LO`; exp profile
  0.80): below the footprint floor, merge only on a powered refractory dip AND the complex-spike burst
  signature (smaller fragment follows the larger by 2-15 ms).  Simulated: 10/15 bursting cells,
  0/25 negatives including a monosynaptic pair.
- fiber-session takes the detection peak from `build_masks` when the YAML has none (it was
  `int(None)` on the new path); fiber-stochastic slices `_process_chunk`'s result.
- Neither method has been run on a real session yet: docs/methods.md says what to read first.

## [0.45.0] — reference files shared with neurosuite-3; committed-model readers
- `test/golden/`: small `.wti`/`.wtf`/`.wtl`/`.eap`/`.tcl` files, `golden.*` written by neurosuite-3's
  C++ writers and `fk.*` by `neuro_io`, byte-identical in both repositories (hashes in `contract.yaml`).
  `test/test_golden_formats.py` reads every field of `golden.*`, checks that `write_wtf`, `write_eap`
  and `write_tcl` give the C++ bytes and that the writers still produce `fk.*`; neurosuite-3 reads `fk.*`
  with its C++ readers.
- `neuro_io.read_mti` / `read_mtf`: the committed template model Klusters renders from the lineage
  (`.mti`, `.wti` v2 schema; `.mtf`, `.wtf` schema).
- `doc/` (figures only) is merged into `docs/`.

## [0.44.1] — custody token bound; two int-range fixes
- `neuro_io.parse_variant_token`: an `S`/`C` order longer than 9 digits makes the token opaque, as in
  neurosuite-3 (whose parser overflowed).  `custody_vectors.tsv` is neurosuite-3's updated copy.
- `fiber_template.generate(eap=True)`: a class that is not a column of the `.eap` raises `ValueError`
  (it raised `IndexError`, and a negative class read a column from the end).
- `fiber_decollide.decollide_spikes`: output waveforms saturate to int16 instead of wrapping.
- `contract.yaml`: the contract number is bumped only when the protocol, the session schema or a format
  changes.

## [0.44.0] — contract.yaml; format versions in --ndm-version
- `contract.yaml` (repository root) records the ndm plugin protocol, the session-schema version, the
  version read and written of each version-tagged format (`.pca` 2/2, `.wti` 2/2, `.wtl` 2/1, `.tcl`
  1/1, `.eap` 1/1) and the hashes of the shared tables.  `test/test_contract.py` checks it against the
  code: the constants, what each writer puts on disk, and that each reader refuses the next version.
- `test_shared_contract.py` checks the tables against those hashes on its own; with `NS3_ROOT` it also
  checks that neurosuite-3's `contract.yaml` agrees and that each side reads every version the other
  writes.
- `ndm_fiber-kit --ndm-version` adds `format <name> <read> <write>` lines, which ndmanager uses to warn
  about a mismatch, and reports the source version when the package is not installed.
- `neuro_io`: the version literals are named constants (`WTI_VERSION`, `WTL_VERSION`, `TCL_VERSION`,
  `EAP_VERSION`); an unreachable copy of the old v1 `.wtl` reader is gone.
- Releases are tagged from this version on (`v0.44.0`).

## [0.43.0] — shared stderiv and grammar tables; one token rule
- `test/stderiv_vectors.tsv` (shared with neurosuite-3, where every engine now takes its spatial
  derivative from one header) is run against `fiber_stderiv.apply_stderiv_transform`: all 27 rows
  fiber-kit covers match to the sample, saturation and halves included.
- `test/sdiff_grammar_vectors.tsv` (shared) pins the order-4/5 sdiffPairs grammar.  fiber_stderiv's
  parsers now follow the C++ exactly: positions are ASCII digits only ('1_0', '+0', non-ASCII digits
  refused), a blank token is refused, a repeated set member is refused.  `morpho_eap.parse_sdiff_sets`
  delegates to fiber_stderiv instead of carrying a third copy.
- `parse_variant_token`: ASCII digits only, and a `_D` with lag 0 makes the token opaque, as in the
  three neurosuite-3 mirrors; `test/custody_vectors.tsv` gains `waveform_token` rows (run here) and
  `drops_last` rows (not mirrored -- fiber-kit never drops channels itself).

## [0.42.0] — sdiffPairs expressions; .wtl v2; CI and one version
- `sdiffPairs` can give one arithmetic expression per output channel over `c0`, `c1`, … (`+ - * / ^`,
  parentheses, usual precedence): spatial order 6, method token `stderiv_C6`, PCAE method 9, the
  same grammar and results as neurosuite-3's `channel_expr.hpp`, held in step by
  `test/sdiff_expr_vectors.tsv`.  Older patterns keep their meaning; in a session that mixes the
  forms, the others are evaluated as the expressions they compute.  The order-4 root output and
  cycles now follow the extractor (the root is wired to its predecessor).
- `neuro_io.read_wtl` reads `.wtl` version 2, the version neurosuite-3 writes (running mean/std per
  node), as well as version 1; it returned no nodes for every file Klusters saves.  `write_wtl` still
  writes version 1.
- CI (`.github/workflows/ci.yml`) runs `test/run_all.py` on every push with a neurosuite-3 checkout,
  so the shared vector tables are compared.  `test_shared_contract.py` fails when a table is missing
  on the other side (it skipped).
- `docs/stages.md` and `plans/TEMPLATE-all-stages.yaml` regenerated from the parsers (the drift check
  was failing).
- One version: `fiber_kit.__version__` said 0.25.0 and `PKG-INFO` 0.1.0 while `pyproject.toml` said
  0.41.0.  `PKG-INFO` (generated) is removed, and `test/test_version.py` checks that
  `pyproject.toml`, `__version__` and the newest CHANGELOG heading agree.

## [0.41.0] — theta_bg_topology: one latent map per theta phase bin
- analyze `--map-mode per-bin`: a separate map for each phase bin from that bin's own channel pattern
  (plus that bin's unit counts with --features units/both); per bin TwoNN, H1, continuity against the
  feature-shift null, and PHASE-SPECIFIC unit fields (spikes fired in that bin on that bin's map).
  Across bins: the fraction of a cycle's k nearest neighbours shared between two bins' spaces, real vs
  the second bin feature-shifted -- a code that names the same place at every phase gives high
  overlap, a phase-shifted code lower but above the null.  `--map-mode concat` (default) is the
  previous whole-cycle map.  Writes <out>.json, <out>_maps.npz (one map per bin), <out>.png.
- g6 full session, 3 bins, --smooth 1: per bin 6 PCA dims, TwoNN 8.1-8.2 vs null 8.1-8.3, H1 at the
  null, continuity 0.84-0.90 vs 0.88-0.93; k-NN overlap between bins 0.001 (chance 0.0006, null 0.001);
  the strongest fields are the same rate gradients in every bin (6:3, 6:90, 6:104).

## [0.40.6] — theta_bg_topology figure: the longest theta run is the longest
- The trajectory panel took `run[argmax(bincount(run))]` -- the run id OF the cycle whose index equals
  the longest run's id -- so it drew an arbitrary run (10 cycles on the g6 3-bin session; the longest
  has 157).  Figure only; the JSON metrics were unaffected.

## [0.40.5] — theta HMM fitted on usable cycles only
- The dropout cycles (flat .fil, theta index ~log(1e-30) = -69) were in the HMM fit and became the
  "non-theta" state on the full g6 session (mean -30, sd 33; 99.6 % of cycles called theta).  The HMM
  now fits only cycles that pass the flat/guard and sample checks, winsorised to the 0.5-99.5 % range.
  Full g6 session (3 phase bins): states 0.13 / 1.46 (sd 0.57 / 0.51), dwell 2.8 / 3.1 s, 53 % theta.

## [0.40.4] — fiber-session runs on non-32-sample spike windows (nSamples 64 / peak 33)
- The chunk whitener drew its spike-free baseline as fixed 32-sample snippets, but the feature mask is
  built peak-relative for the session's window (build_masks): with nSamples 64 / peak 33 (Plexon
  session) MASK_FULL is samples 29..43 -> "IndexError: index 32 is out of bounds".  The baseline
  snippets now have the spike window's length (`fil_chunk_whitener` passes nsamp; the other entry
  points size them from the mask).
- cluster_chunk (the coarse pass and the fine/reseed re-cuts in cluster_chunk_fine) was called without
  the session mask and fell back to the 32-sample MASK_FULL (samples 11..25), while the whitener was
  fit on the session mask: the features and the whitener described different samples.  On the 64-sample
  window that left every spike coarse-unassigned (0 fibers); on 42/peak-21 sessions (the reference)
  the coarse features sat 6 samples before the peak-relative span.  All three calls now pass the mask.
- Test session built from the 36-47 min g6 data re-extracted at 64/33: 0 -> 224 global fibers (42/21
  on the same spikes: 225).  42/21 sorts change with the corrected coarse mask (ARI 0.19 vs before --
  fiber-session over-splits, so the partition is not stable to feature changes); re-run fiber-session
  on existing sessions before comparing against earlier fiber_session outputs.  test_spike_window
  (fails on the old code with the reported IndexError).

## [0.40.3] — theta_bg_topology: log theta index and a two-state HMM for theta epochs
- extract: the per-cycle theta index is now log( P[5-12] / (P[0-4] + P[13-15]) ) (band powers of the
  reference LFP, zero-phase Butterworth, 1-s window `--ratio-win-s`, averaged over the cycle); the cycle
  filter band is 5-12 Hz.  Stored as `ratio` with `ratio_kind = log_theta_index`.
- analyze `--theta-state hmm` (default): a two-state Gaussian HMM (Baum-Welch + Viterbi, no extra
  dependency) over the time-ordered per-cycle index; the high-mean state is theta.  Reports both
  states' means/sds, stay probabilities, mean dwell times and the theta fraction.  `--theta-state
  threshold` keeps `--theta-min` (absolute, on the log index) or the `--theta-q` quantile.  Old npz
  files (amplitude ratio) are fed to the HMM as log(ratio).
- 11-min g6 test: states at 0.55 / 1.95 (sd 0.54 / 0.51), dwell 2.7 / 3.8 s, 59 % theta; theta runs
  190 -> 108 (longer, contiguous epochs instead of single cycles over a median cut).  Synthetic
  two-state sequence: 99.6 % of samples labelled correctly.

## [0.40.2] — theta_bg_topology: drop dropout epochs before mapping
- Cycles on flat signal (zero background in the .fil: dropouts or blanked stretches) and within
  `--flat-guard-s` (150 s) of them are excluded; `--exclude-min` drops manual windows.  On the g6
  session (6 phase bins) the detached islands of the latent map (69.9-72 and 78-80.5 min, around the
  three dropouts) carried ALL of the long H1 bars (3.5 vs null 0.6) and the largest H0 gap; with them
  excluded the map is one component, H1 0.29 vs null 0.22, dimension 18.5 vs 18.0, continuity = null.

## [0.40.1] — theta_bg_topology: bins of the Hilbert theta phase
- extract `--phase-mode phase` (new default): `--phase-bins` equal bins of the Hilbert theta phase from
  the trough (6 bins = 60 deg each); theta is asymmetric, so these differ in duration.  `--phase-mode
  time` keeps the previous equal-duration bins.  The mode is recorded in the npz meta.

## [0.40.0] — every package installs by default; theta_bg_topology maps cycles without position
- pyproject: all optional packages are core dependencies (diptest, matplotlib, pyqtgraph, PySide6,
  holoviews, bokeh, openTSNE, networkx, scikit-image) plus umap-learn and gudhi for the topology tool.
  The extras keep their names; only `gpu` (cupy, CUDA-specific) stays optional.  Resolves in a fresh venv.
- tools/theta_bg_topology.py
  - extract: `--phase-bins` (default 8, was 4 fixed quarters); a `--clu-stage` whose `--clu-method`
    file is missing now falls back to the stage's single `.clu.*.<g>.<stage>` (a mistyped
    stderiv_C4_D34 silently dropped every group's unit counts) and errors out when no group resolves.
  - analyze: the map is the point now, not time.  Slow drift is removed per feature (`--detrend-s`,
    60 s running mean) -- the previous Isomap was ordered by session time.  A 2-D LATENT MAP of the
    theta cycles (UMAP, else Isomap) from the phase x channel background pattern; continuity of
    consecutive cycles on it; place-like FIELDS of the sorted units on the latent map (Skaggs
    information vs a 60-s circular-shift null, odd/even-run stability) -- with `--features bg` the map
    is background-only, so a stable unit field means the background pattern predicts that unit.
    Saves `<out>_map.npz` (map coordinates per cycle) and a figure (map by time, occupancy, longest
    theta run as a trajectory, null map, top unit fields).

## [0.39.2] — anchor-link translates fiber-session's anchors into the fragment layer
- fiber-session writes its overlap anchors as pairs of its own .clc ATOM ids.  With `frag-layer: units`
  on exp_chunk (the exp plan) there is no exp_chunk .fibers, so the linker fell back to fiber-session's
  and read those atom ids as exp_chunk UNIT ids: any number that exists in both layers became a pair
  of unrelated units, and seeds bypass the score floor (g8 run: "72 -> 17 usable ... recovers 6% of the
  anchors ... seeded 16/17").  Now each anchor atom maps to the fragment holding >= 0.6 of its spikes
  (`--anchor-stage`, default fiber_session; `--anchor-majority`), pairs inside one fragment or without
  a majority drop out, and with no .clc to resolve against nothing is seeded.  Mini session (overlap
  sort, units layer): the old path read 10 arbitrary pairs; translated, 16 of 17 anchors map to pairs
  already in one unit and 1 has no majority, so nothing is (wrongly) seeded.  test_anchor_link_reserve.

## [0.39.1] — tools/theta_bg_topology.py: theta-cycle background and place-like topology over a session
- `extract` streams the session once: theta cycles (5-11 Hz troughs of the group-median LFP; theta/delta
  ratio, duration, amplitude per cycle), the spike-free background per cycle x theta quarter x channel
  (.fil mean-square >= --guard-ms from any spike of the channel's group), optional unit counts per
  cycle quarter from a clu stage.  `analyze` (iterate on the npz): background pattern / units / both,
  smoothed over consecutive cycles, PCA; TwoNN dimension, revisit structure, persistent homology
  (ripser or gudhi) and an Isomap embedding against a per-feature circular-shift null of the same
  dimension; with --pos (.whl) blocked-CV position decoding and feature-vs-place distance.
- Smoke-tested on the 11-min group-6 window (8 ch, no position): runs end to end in ~2 min; there the
  background pattern is ~10-dimensional and its H1 bars match the null -- too little coverage to judge,
  the full-session multi-group run is the test.

## [0.39.0] — fiber-lowmix: split low-amplitude mixture units after noise whitening
- New stage `fiber-lowmix` (opt-in plan step, POST stage; knobs FK_LOWMIX_* in fiber-kit-exp.yaml [D]).
  Per low-amplitude unit: standard .spk, per-channel Legendre smoothing (deg 20), whitening with the
  covariance of spike-free .fil snippets, GMM split gated by a null that keeps each spike's fitted
  amplitude/jitter/position.  Each group: copy of another unit (cos >= 0.95 and a local-rate refractory
  ALLOW relative to the target's own ratio) -> returned; largest other group keeps the unit; others new
  or novel (novel -> noise as reviewable .clc children).  Writes .clu/.clc/.clp + `<base>.lmx.<g>.<tag>`.
- g6 (fix_final): purity 0.805 -> 0.806, ARI 0.525 -> 0.532, 429 -> 466 units; the cores are not more
  refractory than before.  Measurements and the analysis behind it: docs/methods.md "Low-amplitude
  mixtures".  test_lowmix (two-source split vs a one-source negative control, refractory one vs two
  neurons, verdict rules, spike-free snippets).

## [0.38.6] — backbone-link writes the noise bin's children under parent 1
- backbone-link's .clp mapped every child through the fragment->unit table, which has no entry for the
  reserve bin, so the children of cluster 1 got parent 0 and the .clc/.clp triple disagreed with the
  .clu on every reserved spike (16,975 on g6) -- a later stage carrying the hierarchy fell back to .clu
  only.  Children of 1 now map to 1; verified: the rebuilt triple equals the .clu, .clu unchanged.

## [0.38.5] — xcorr-merge's drift table lands where backbone-link looks for it
- fiber-xcorr-merge wrote its drift transform with `np.savez(<path>)`, which appends `.npz`, while
  fiber-pipeline passes backbone-link the canonical `<base>.fibers.<method>.<group>.<stage>`: the
  `drift: exp_xcm` step printed "--drift ignored: ... not found" and ran without drift.  The table is
  now written through a file handle (as fiber-session writes its .fibers), and backbone-link also
  accepts a `<path>.npz` left by earlier runs.  Verified on the g6 run: drift ON from the canonical path.

## [0.38.4] — fiber-anchor-link holds the reserve bins (0, 1) out of the link
- The quarantine re-entered the merge at the linker.  fiber-consensus (quarantine-only) parks its
  quarantine in cluster 1 and intrachunk keeps it there, but fiber-anchor-link took every `clu > 0`
  as an atom: cluster 1 spans the session, so it (a) fused all chunk intervals into one and forced
  the fixed-bin chunk fallback, (b) was chained onto real cells -- on the g6 reference run 14,190
  quarantined spikes ended in exp_final cell 90 together with three real units (15,933 spikes) --
  and (c) the linker numbered its largest chain 1, which xcorr-merge and backbone-link (units are
  `clu > 1`) then treated as noise: a real 7,513-spike chain sat in cluster 1 through exp_final.
- Now: reserve atoms are neither linked nor chunk-assigned, 0/1 pass through unchanged, cells are
  numbered from 2 (`cells_from_links`), the per-spike consolidation excludes both, and on the atom
  (.clc) layer children whose flat label is 1 are folded back into 1.  Re-run on the uploaded
  exp_chunk: all 14,190 quarantined spikes stay in 1, the chunk partition recovers 9 chunks from
  the atom spans, and the three units form their own cell.  test_anchor_link_reserve.

## [0.38.3] — realign = new .res times + every variant re-extracted from the .fil; custody .spk resolution
- A realign changes ONLY the `.res` times; every waveform variant is then re-extracted from the `.fil`
  at the corrected times and its `.fet` regenerated (`_D` alias `.fet` re-projected from its waveform
  token).  `fiber-realign --variants all` = every `.spk.<token>.<group>` on disk (+ the `--variant`'s
  waveform token); fiber-pipeline passes it for the plan's realign and the post-step re-rolls, and
  fiber-kit-exp.yaml sets `FK_REALIGN_AFTER_MODE: reextract`.
- `_S1/_S2/_S3` (the extractor's plain spatial derivatives: nearest-neighbour / Laplacian / all-pairs)
  are re-derived (`fiber_stderiv.plain_order_spec`; tested against a literal port of computeSDiff)
  instead of skipped -- `stderiv_S3` waveforms were left stale against the realigned `.res`.
- `neuro_io.resolve` / `classify_type` / `waveform_token`: the neurosuite-3 custody contract
  (doc/ndmanager-plugins/formats/naming.md).  `.spk`/`.res` are Shared: exact token -> its WAVEFORM
  token for a `_D<lag><dims>` token (`stderiv_C5_D34` -> `.spk.stderiv_C5`) -> standard -> untagged;
  `.clu/.clc/.fet/.pca/...` strict.  test_custody_token_conformance runs the shared table's `classify`
  and `resolve` rows too (87 checks).  fiber-realign resolves its waveforms through it and refuses raw
  waveforms for a stderiv token; `open_spkD` tries the waveform token before the family walk.  With
  `FK_REALIGN_VARIANT: stderiv_C5_D34` and no `_D34` `.spk` the plan's realign failed ("no .spkD/.spk");
  the misleading "spkD" wording is gone from the error.
- fiber-pipeline: the plan's realign step passes `--no-emit-clu` (it re-emitted a stage-tagged `.clu`
  over the base `.clu.<method>.<elec>`).
- Checked on a copy of the g6 mini-session laid out like the reference session: `.res` moved for 6,040
  spikes; standard / stderiv_C5 / stderiv_S3 `.spk` re-extracted (300/300 sampled spikes equal the `.fil`
  window, resp. its transform, at the new time); `.clu/.clc/.clp/.pca/.yaml` untouched; no `_D` `.spk`.

## [0.38.2] — fiber-kit-exp.yaml: realign threshold 0.10 (the curator's Klusters setting)
- `FK_REALIGN_MIN_SCORE: 0.10`; parity with the compiled Klusters code re-checked at 0.10 on the g6
  sort (every spike, both `.spk` variants); template correlation 0.618 / 0.707 vs 0.592 / 0.652 at
  0.70.  Golden 0.10 shifts added to test_realign_parity.  The code default stays Klusters' 0.70.

## [0.38.1] — fiber-realign: exact parity with Klusters' realign, RMS mode
- `klusters_offsets` follows `KlustersDoc::realignSpikes` step for step: int16-truncated mean template,
  circular pre-roll to `peakSampleIndex - 1` for every variant, float32 scores, cumulative per-pass lag
  search, Klusters' defaults (threshold 0.70, 2 iterations, max shift `(peak-1)//2`).  New
  `--recenter-rms` (Klusters realign mode 2) and `--rmin`; knobs `FK_REALIGN_MIN_SCORE / _ITERS /
  _MAX_SHIFT / _RECENTER_RMS / _RMIN` (fiber-kit-exp.yaml: RMS mode on).
- Against the compiled Klusters code on the g6 36-47 min sort (19,543 spikes): identical shift on every
  spike, standard and stderiv_C5_D34, both modes.  Before: 17.6 % / 51.6 % agreement with mode 2.
- Behaviour change: fewer spikes move (the 0.70 threshold), so units are slightly less tight than with
  the old settings (template correlation 0.592 vs 0.617 on stderiv); set MIN_SCORE 0 / ITERS 4 for the
  old behaviour.  `test/test_realign_parity.py`: golden shifts from the compiled code.

## [0.38.0] — fiber-consensus cleans before merging: quarantine-only mode, plan placement
- `--quarantine-only` / `FK_CONSENSUS_QUARANTINE_ONLY`: kept spikes keep their input labels,
  quarantined spikes go to noise (1); the `.clc/.clp` hierarchy is carried (one new atom -> parent 1;
  the rebuilt `.clu` must match or the triple is not written); island / rim clusters go to a
  `<out>_qreview` stage.  `carry_quarantine` + test.
- fiber-kit-exp.yaml: plan runs fiber-consensus (quarantine-only) right after fiber-session's
  realign, so intrachunk and the linkers merge cleaned fragments (`fiber_session -> fs_clean ->
  exp_chunk ...`); `FK_REALIGN_VARIANT: stderiv_C5_D34` and `FK_CONSENSUS_RES_VARIANT: stderiv_S3`
  for the reference session.
- `.res`: fiber-consensus and fiber-envelope resolve the shared `.res` like every other stage unless
  `--res-variant` / `FK_CONSENSUS_RES_VARIANT` pins one (was a hard-coded `stderiv`).
- docs/pipeline.md: the plan order and the order of operations inside fiber-consensus.
- Not yet measured: whether intrachunk / the linkers produce cleaner units from `fs_clean`.

## [0.37.4] — refractory cannot-link in the envelope / consensus merge
- `fiber_envelope.refractory_cannot_link` (fiber_ccg.refractory_gate, power-aware, (0.6, 1.5] ms by
  default) and `any_cannot_link`; on by default in `fiber-consensus` (`FK_CONSENSUS_REFRAC_MS`,
  `FK_CONSENSUS_REFRAC_MIN_EXP`) and in `fiber-envelope --merge` (`--refrac-ms`, `--refrac-min-exp`).
  Judged without ground truth on the g6 11.7 k-spike neighbourhood: the merge without it built an
  8.5 k-spike cell and raised violating pairs from 2 / 2 (fragments) to 38 / 69 (0.6-1.0 / 1.0-1.5
  ms); with it 13 / 20, the largest cell 3.2 k, 13 of 14 powered pairs vetoed.
- docs/methods.md: GT-free evidence -- the round-1 quarantine is refractory-enriched 3.8x; exp_final
  cell 21 (7.2 k spikes) has no refractory gap (autocorrelogram at chance from 1 ms) and small
  amplitude: multi-unit background, not a fast-spiking interneuron; a region-local Legendre
  oblique-axis library finds no axis that splits it into refractory halves.

## [0.37.3] — fiber-consensus: neighbourhood cap off by default; findings
- `FK_CONSENSUS_MAX_SPIKES` default 4000 -> 0 (off).  On g6 the 11.7 k-spike group d' 12 forms
  holds 9 GT cells that are genuinely confusable; consensus on the whole group gives 7 cells at
  purity 0.872 / completeness 0.81 / ARI 0.59 against 26 cells at 0.874 / 0.58 / 0.17 when the
  0.37.1 cap splits it, with higher quarantine precision (0.73 vs 0.70).  The cap stays as a
  run-time bound.  The lone-cell crash fix of 0.37.1 is unaffected.
- docs/methods.md: measured and not adopted -- quarantine held out of a fiber-session rerun;
  fiber direction-profile / Jacobian neighbourhoods; contamination orthogonal to the fiber
  Jacobian; t-SNE stratification of dense cells with median-waveform collision tests.

## [0.37.2] — fiber-consensus: parallel t-SNE runs
- `--workers` / `FK_CONSENSUS_WORKERS` (default 0 = every core): the independent t-SNE runs and
  watershed maps -- ~93 % of a neighbourhood's time -- run in parallel processes (spawn; BLAS/OMP
  threads pinned to 1 per worker).  Subsets and seeds are drawn up front, so results are identical
  for any worker count (tested).  A 1.5 k-spike neighbourhood takes ~3.5 min serially.

## [0.37.1] — fiber-consensus: neighbourhood cap, lone-cell crash
- `--max-spikes` / `FK_CONSENSUS_MAX_SPIKES` (default 4000): a neighbourhood holding more spikes is
  re-cut on its own linkage at theta*0.8, *0.64, ... until every piece fits.  Average linkage at
  d' 12 chained a whole chunk's low-SNR fragments into one group (g6: 11.7 k spikes; a full chunk
  elsewhere: 180 units / 33.5 k spikes merged into 8 cells), far beyond the 1-3 k spikes per
  neighbourhood the consensus was measured on.
- fiber_envelope: a neighbourhood whose communities merge into ONE cell no longer crashes
  (`partner_dictionary` on an empty dictionary -> `ValueError: need at least one array to stack`);
  a lone unit gets no partners.
- fiber-pipeline banner notes that a `--clu-stage` / `--out-tag` override wins over the default tags.

## [0.37.0] — fiber-consensus: watershed categories, FK_CONSENSUS_* knobs, plannable stage
- `watershed_categories`: each quarantined spike is sorted by t-SNE watershed basins voted over
  `--ws-runs` maps into island / own-rim / other-cell.  On g6, islands (20-38 % of the quarantine) are
  66-98 % foreign or noise; own-rim in a clean cell is mostly the cell's own.  Two quarantine clusters
  per neighbourhood (island, rim); `.qrn` gains `category`, `ws_agree`, `ws_dest` (output ids).
- Chunked processing (`--chunk-min`, default the session chunk) and `--keep-ids` (cells keep the
  majority input unit's id), so the stage runs on a chunk-local or a linked sort; `--window`,
  `--min-spikes`, `--seed`.
- Knobs resolve CLI > `FK_CONSENSUS_*` env > `$FK_CONFIG` > default; documented section [C] in
  fiber-kit-exp.yaml.  `fiber-consensus` is a plannable fiber-pipeline stage and a plan-editor node.
- A second quarantine round was measured (purity -0.002..+0.004) and not implemented.
- `scikit-image` joins the `consensus` extra.  fiber-pipeline `-l` no longer fails on the missing
  fiber-stochastic summary line.

## [0.36.0] — fiber-consensus: perimeter rule, cell-relative envelope
- `perimeter_rank`: a spike's average 2-D radial rank inside its cell.  On g6 the rim of a
  contaminated cell holds its collisions (20-38 % vs 1-2 % in the core) and foreign spikes.
- Quarantine now uses the envelope refitted ON THE CELLS and defaults to collision OR perimeter
  (rank >= 0.8 and residual energy / bump score >= 2 robust z): 6.7-7.8 % of spikes at 0.40-0.85
  precision, purity +0.02-0.05 on four neighbourhoods.  Cell switching is opt-in (`--rules`).
- `Envelope.resid_energy` (per-spike residual energy after a T + b T'); `.qrn` gains perimeter,
  residual / bump z.
- docs/pipeline.md: where fiber-envelope and fiber-consensus sit (within-chunk, before linking).

## [0.35.0] — fiber-consensus: resampled t-SNE consensus + quarantine
- New stage `fiber-consensus` (`fiber_consensus`): R subsampled t-SNE runs (openTSNE) of a
  neighbourhood of similar clusters in the `.fet` space, Louvain communities on the co-neighbour
  probability, communities joined into cells by the envelope merge, and a quarantine cluster for
  spikes that switch cell across runs or carry a near collision, with a `.qrn` reason table.
- On four g6 neighbourhoods the quarantine takes 4.7-10.2 % of spikes at 0.34-0.83 precision
  against base rates of 0.08-0.42, and lifts cell purity by 0.02-0.03.  Across-run distance variance
  was measured and rejected (a density measure; AUC 0.25-0.55).
- Optional extra `consensus = [openTSNE, networkx]`; test_consensus (slow, ~3 min).

## [0.34.0] — fiber-envelope: cell layer, cell-aware merging, cell type; probe top-to-bottom fix
- Cell layer (`fit_envelope(times=...)`, `run(sr=...)`): amplitude-dependent shape S, within-window
  drift D and the fiber_adapt adaptation law per unit; `amp_model()` / `channel_ratio()` measure spread
  beyond what one cell does (single-cell ratio 1.28 -> 1.23 in stderiv_C5; bursting cell 28 2.12 -> 1.45).
- `merge_units` / `fiber-envelope --merge THETA`: average linkage on envelope d' with merge inflation
  as a cannot-link (31/32 vetoed g6 pairs were different cells); keeps GT2 ARI at 0.68-0.70 for
  THETA 7-10 where d' alone falls to 0.66.  Writes a `.envmerge` clu stage + per-pair evidence.
- `type_features` (raw width, burst index, rate) in `.env`; `cell_type_conflict` behind
  `--type-veto` (off: it cost 0.11 ARI on fragments).  Adaptation-coupling and position vetoes and a
  residual-bimodality split were measured and NOT adopted (docs/methods.md).
- `fiber_localize.load_geometry(flip_y=...)` / `FIBER_PROBE_FLIP_Y`: mirror each shank of a .probe
  top to bottom; `morpho_eap.group_geometry` now reads through it.  On g6, 71 CA1 pyramidal
  reconstructions fit the recorded footprints in their canonical orientation only with the mirrored
  geometry (docs/morphology.md).
- test_envelope: 12 checks (adapting synthetic cell, energy-band fragment re-joining, probe mirror,
  type features, CLI merge).

## [0.33.0] — fiber-envelope: amplitude-scaled channel check
- `Envelope.amp_model()`: noise_c + var_a T^2 + var_b T'^2 with one var_a / var_b for every channel,
  so the expected spread widens with each channel's amplitude (a near unit's big channels may vary
  more; a distant unit stays noise-dominated).
- `Envelope.channel_ratio(which)`: observed / amplitude-predicted variance per channel; `kept`
  (default) excludes only near collisions a partner explained, so a merged minority -- flagged by the
  bump test but not explainable -- is still counted.  `.env` gains chan_ratio_max + per channel.
- Real g6: independent of unit SNR (Spearman ~0, vs +0.5 for the noise-relative excess) and a
  better merge detector (10 % look-alike admixture AUC 0.75 vs 0.53-0.55).  docs/methods.md also
  records the expected effect on fiber_session output: the envelope d' merge lifts GT2 ARI
  0.10 -> 0.61-0.70 within a chunk; the collision-robust noise estimate itself adds <= 0.004 at the
  best threshold.
- test_envelope: channel_ratio ~1 for single units of different amplitude, > 1.5 with 10 % merged.

## [0.32.0] — fiber-envelope: collision-robust variance envelope + near-collision partners
The per-unit spread used by band_overlap / dispersion_profile is a plain std over cluster
members, which near collisions (a second spike inside the window, often hidden by the detector's
dead time) inflate.  New module + stage `fiber_envelope` / `fiber-envelope`:
- noise floor from off-spike windows of the continuous trace; per-spike amplitude/jitter fit
  against [T, T']; a time-localised bump score with an empirical noise null; iterative exclusion,
  so the envelope sigma^2 = noise + var_a T^2 + var_b T'^2 + robust excess is not contaminated.
- near-collision partners: extended templates matched at non-circular shifts, gated by the
  bump test and a noise-calibrated gain threshold; written as `.nco` (per spike) and `.env`
  (per unit) tables and, with `--eap`, as `.eap` membership on the analysed stage.
- `separation()` -- envelope-normalised d' merge statistic with the estimation-noise term removed.
- test/test_envelope.py: synthetic recording with known truth (5 checks incl. the CLI).
- `space_transform()`: standard | stderiv | stderiv_C<order> (the session's sdiffPairs, read
  from the yaml), via fiber_stderiv.apply_stderiv_transform -- the .spk's own math.  The CLI's
  space defaults to the --clu-method token (stderiv_C5_D34 -> stderiv_C5).
- Real g6, exp_final cells: the plain std overstates the variance by ~22 % in the standard space
  and ~5-10 % in the stderiv spaces; recovered hidden partners fill 74-92 % of the CCG-predicted
  dead-time hole.  The bias does not change fragment merge decisions in any space (d' AUC equal to
  the third decimal), so no existing gate's default is switched.  Details: docs/methods.md.

## [0.31.0] — reduce global-basis features to the caller's dims before the CEM
Fixes the dimensionality mismatch introduced in 0.29/0.30: the channel-major basis
projection is nCh*nComp wide (14 at nFeatures=2, 28 at nFeatures=4), but it was fed
straight into klustakwik's full-covariance CEM (and the GMM split), which costs O(D^2)
params and needs >= D+2 points per cluster -- so the BIC penalty silently over-merged
(on real g5 data a 1500-spike cluster split into 5 instead of ~12, smallest survivor 148).
- `fiber_pca.cluster_features(..., dims=None)`: when `dims` is given, reduce the projected
  features to their top-`dims` SVD scores (mean-centred) -- exactly as `local_features`
  reduces raw waveforms -- keeping the drift-stable global basis as the feature SPACE while
  handing the splitter the dimensionality it is tuned for.
- Every basis->splitter site now passes its existing target dims, IDENTICALLY in
  fiber-session and fiber-refine (they mirror): gmm_split->pca_k, _aligned_pca->k,
  _rkk_realign->dims, the cluster_chunk_fine legacy rkk->rkk_dims / dip->dip_dim, and on the
  refine side _feats->d and _rkk_realign->dims.
- Result on g5: rkk on basis->6 gives 10 clusters (vs the bug's 5; local SVD-6 gives 12),
  so resolution is restored and nFeatures 2->4 no longer explodes the CEM parameter count.

## [0.30.0] — dipsplit & realign shape features from the global ndm_pca basis
Extends 0.29.0 (requires it) to the remaining `fiber_session` SHAPE featurizers, so the
DipSplit and rkk-realign paths cluster on the global basis like gmm/_feats already do.
- `_aligned_pca(..., basis=None)`: the hub for `_dipsplit_realign` and `_rkk_realign` --
  still realigns each node to its own median by circular xcorr (unchanged), but projects the
  aligned waveforms onto the global basis when given (else local SVD).
- `_dipsplit_realign(..., basis=None)` threads the basis through the recursion;
  `_rkk_realign(..., basis=None)` uses it for the seed AND the per-iteration re-featurize.
- `cluster_chunk_fine`'s legacy (non-realign) rkk and dip branches project onto the basis too,
  so every fine-split feature path is consistent; the basis already arrives via the 0.29.0
  `basis=` thread, so no new main wiring.
- The xcorr realignment itself is NOT changed -- only the feature projection moves to the
  basis. `realign_pca` already took a basis (projection-energy realign) and is untouched.
- Still LEFT LOCAL (different feature spaces, by design): `_energy_band_split` (PC1=energy
  confound gate) and `_variance_split` (channel-residual-profile discriminant).

## [0.29.0] — split-stage shape features from the global ndm_pca basis
Extends 0.28.0 (requires it) from `klustakwik` to the in-pipeline SHAPE splitters, so the
fine/refine splits cluster on the shared global basis instead of a per-call local SVD.
- `fiber_session.gmm_split(..., basis=None)` and `cluster_chunk_fine(..., basis=None)`:
  realign as before, then project onto the global basis when given (else local SVD).
- `fiber_refine`: `Ctx` gains an optional `basis` field (default None); `_feats` and the
  dipsplit re-featurize loop project the per-cluster-aligned waveforms onto it. `refine()`
  / `refine_chunked()` take `basis=` and thread it through both the direct and drift-aware
  paths.
- Both mains load the basis via `read_cluster_basis` (variant = `--method` / `--out-method`)
  and expose `--no-cluster-basis` to force the legacy local-SVD path.
- `_energy_band_split` is LEFT UNTOUCHED: its confound gate needs PC1 to be the local
  energy/drift axis, which a channel-major global projection does not preserve. Energy and
  whitener computations everywhere remain local; only the shape features feeding the
  BIC-GMM / rkk step are swapped.

## [0.28.0] — clustering features from the global ndm_pca basis
- `fiber_pca.cluster_features(spk, basis)`: project (realigned) waveforms onto the
  GLOBAL per-channel `.pca`/`.pcaD` basis (the ndm_pca / `process_pca` basis), returning
  the `.fet` feature space. One shared basis across every chunk/run, so features are
  comparable and a basis change (`session.yaml` `nFeatures` 2→4, `--varimax`) propagates
  into clustering with no code change. The stderiv all-pairwise derivative makes the
  trailing channel dependent, so a basis with one fewer channel than the input drops it
  (matching `process_pca_stderiv`); an unresolvable channel mismatch returns `None`.
- `fiber_pca.read_cluster_basis(base, elec, method)`: resolve+read the basis
  (`standard`|`stderiv`), or `None` when absent.
- `fiber_pca.local_features(...)`: the legacy per-call local-SVD feature path, factored
  out as the explicit fallback (its basis is refit per call, so it is NOT comparable
  across chunks).
- `klustakwik.py` CLI now clusters on the global basis when present (`--method`,
  `--no-global-basis`), falling back to local SVD only when no basis is found or channels
  mismatch. Splitter wiring in `fiber_session`/`fiber_refine` is deferred (each splitter's
  feature semantics — e.g. `_energy_band_split`'s PC1=energy axis — need per-site handling).

## [0.27.0] — pipeline driver: positional electrode + rename to `fiber-pipeline`
- `scripts/run_fiber_pipeline` renamed to `scripts/fiber-pipeline` (installed on PATH
  under the new name). The electrode group is now the FIRST positional argument:
  `fiber-pipeline <elec> [all | <stage> ...]`, e.g. `fiber-pipeline 5 fiber-refine`.
  `FK_ELEC` is retained as a fallback when no leading group is given.
- fiber-refine: `--out-variant` renamed to `--out-stage` (it is the output STAGE tag;
  `--out-variant` is reserved for the feature variant everywhere, as in fiber-realign).
- neuro_io.apply_spike_keep: dedup propagation no longer edits backups (dated snapshots,
  `*_bkp`), byte-split fragments (`.part.*`), or sidecars (`.units.npz`); electrode is
  matched exactly as the first numeric token (fixes a latent cross-group match).

## [0.26.0] — installed pipeline driver (`run_fiber_pipeline`)
- New `scripts/run_fiber_pipeline`, installed on PATH by pip (setup.cfg
  `[options] scripts`). Stage dispatcher: `run_fiber_pipeline [all | <stage> ...]`
  where a stage is a tool name (`fiber-refine`, `fiber-cpos`, ...). Requested
  stages always run in canonical order; unknown names are rejected before any work.
- Config is env-overridable (the installed script is not hand-edited):
  `FK_DIR` (default `$PWD`), `FK_SESS` (default basename), `FK_ELEC` (required),
  plus per-knob `FK_*` for the algorithm/warp thresholds.
- Encodes the verified call conventions (realign in-place; cpos after refine on the
  refine clu, from the raw spk) and wires the optional warp knobs (0083-0086),
  passing them only when set so it still runs on a tree without those patches.

## [0.25.0] — residual split integrated into fiber-refine (opt-out)
- `refine()` runs a final residual-split cleanup by default (`fiber_split`): each
  output fiber is split on the residual to its shared d(r) when that lowers
  held-out residual energy beyond a random split of the same cluster. Disable
  with `--no-residual-split`. Applies in single-pass and per-chunk (chunked) mode.
- Params `residual_split=True`, `residual_margin`; an "rsplit" row is logged.
- On the real g5 chunk it carved envelope-similar siblings out of coarse fibers
  (clu-free) spanning the discriminator types: a sub-sample timing shift
  (diff∥∂/∂t, cos 0.93), a distinct waveform shape (cos 0.26), and amplitude.
- NOTE: acceptance is residual-energy-vs-null only; a refractory-improvement /
  time-stability tiebreaker (esp. for pure-timing-shift splits, the most
  alignment-sensitive) is the recommended next gate.

## [0.24.0] — recursive residual splitting (fiber_split)
- `fiber_split`: refine a fiber by splitting on the residual to its single shared
  d(r) (where an envelope-similar second unit hides). A candidate binary split in
  the residual subspace is ACCEPTED only if it lowers OUT-OF-SAMPLE residual
  energy more than a random split of the same node (per-node null), so it never
  rewards the trivial decrease from adding clusters. `recursive_split`,
  `accept_split`, `total_residual_energy`, `shared_fiber_residual`.
- Validated clu-free on the real g5 chunk: refining a coarse CEM baseline cut
  held-out total residual energy ~32%, while a matched random refinement to the
  same cluster count did not (-2%) -> +33% over random at equal K. The splitter
  refines an existing fiber; it does not bootstrap a full sort from one root.

## [0.23.0] — fiber-realign reads the session YAML
- `fiber-realign` now takes `<session> <group>` (like `fiber-refine`) and reads
  group channels / nchan / nsamp from `<session>.yaml`, with `--channels`,
  `--ntotal`, `--nchan`, `--nsamp`, `--sr` overrides. `--nsamp`/`--nchan` are no
  longer required. Backward compatible: a bare file `base` still works (no-YAML
  fallback), and the old `--nch` is kept as an alias of `--nchan`.
- `--clu` unchanged; pass the refined labels, e.g. `<base>.clu.refine.<group>`.

## [0.22.1] — fix: chunked refine duplicate `min_group`
- `refine_chunked` passed `min_group` both explicitly and inside `refine_kw`,
  raising `TypeError: refine() got multiple values for keyword argument
  'min_group'` on any `--chunk-minutes` run. Pop it from `refine_kw` (the
  explicit arg is authoritative). Single-pass mode was unaffected.

## [0.22.0] — drift-predicted, signature-gated continuity linking
- `fiber-refine --chunk-minutes M --link-continuity`: after the overlap-anchor
  backbone, recover fibers too sparse to share enough overlap spikes by bridging
  global tracks across chunk gaps. Coherent drift Δz(t) is estimated from the
  well-linked multi-chunk globals; a track that *ends* is bridged to one that
  *begins* only if the drift-predicted depth matches AND the template signatures
  agree (cosine >= `--continuity-sig-thr`, default 0.6), within
  `--continuity-depth-gate` per chunk and `--continuity-max-gap` chunks. Bridges
  may refuse, preserving genuine discontinuities.
- API: `fiber_session.link_continuity`; `fiber_refine._chunk_fiber_features`
  (energy-weighted channel centroid + template signature). Opt-in; the overlap
  backbone is unchanged when the flag is off.
- The signature gate is what blocks identity swaps when a different unit appears
  on a vanished unit's drift path (validated on synthetic coherent-drift data:
  sig-gated recovers ground truth with 0 id-mixing; the ablation without the
  gate wrongly merges the swap).

## [0.21.0] — fiber-view: most-interesting projection tour
- `fiber-view-tour <base>.bundles.<group>.npz`: guided projection-pursuit tour
  over selected bundles — pools them into one shared PCA space, scores 3-D
  projections by between-bundle separation + drift (`tr(PᵀCP)`), and animates a
  smooth path through the highest-scoring frames (camera spinning). Writes `.gif`
  (Pillow) or `.mp4` (ffmpeg). GUI gains multi-select + a "tour video" button.
- API: `interesting_tour`, `render_tour`, `_select_bundles`.

## [0.20.0] — projection-mix sliders
- The bundle GUI exposes the projection as an editable `ncomp×3` mixing matrix
  (top-K PC scores → the 3 display axes): a slider grid (identity = PC1/2/3,
  each PC row labelled with its variance %) to rotate higher-PC contributions
  into view. PCA is fit once per bundle; slider moves only re-multiply scores.
- API: `projection_basis`, `default_mix`, `apply_mix`; `bundle_figure(..., mix=)`.

## [0.19.0] — fiber-view: figures + rotatable bundle GUI
- `fiber-view` (matplotlib): per-channel interpolated waveform-template montage,
  local-fiber PCA(3) manifold, ISI/`fiber_shape_stats` panels.
- `fiber-view-gui` (PySide6 + pyqtgraph): a **selectable bundle table** (one row
  per global fiber, sorted by drift score) that renders the chosen bundle in a
  rotatable 3-D view — per-chunk trajectories + transparent lofted drift sheet.
- Bundle data layer (`make_bundle`, `bundle_table`, `bundle_drift_score`,
  `bundle_figure`, `load_bundles_npz`); HDR spike-density isosurfaces helper.
- `fiber-refine --chunk-minutes M --bundles` writes `<base>.bundles.<group>.npz`
  (per-chunk un-whitened template curves, comparable across chunks).
- New `[viz]` extra (matplotlib + pyqtgraph + PySide6).

## [0.18.0] — geometry output as lossless npz
- `<base>.geom.<group>.npz` / `<base>.geomchunk.<group>.npz` replace the lossy
  `%.4g` TSV; long-format, no object arrays. Added `load_geometry`.

## [0.17.0] — drift-aware chunked mode
- `fiber-refine --chunk-minutes M`: window the session (disjoint cores + overlap
  exts), fit a separate whitener and run the full refine loop per quasi-stationary
  window, then link per-window fibers by overlap-anchor (`fs.link_chunks`); final
  label by core window. `--track-geometry` writes the per-window (drift) geometry.

## [0.16.0] — fit/reassign re-seed loop + geometry tracking
- `--reseed N`: each extra pass is split → merge_back → **refit fibers →
  reassign** (`run_from_seeds`), converging instead of drifting.
- `fiber_tracer.fiber_shape_stats`: per-fiber radius/cone/bend/smoothness/bimodality.
- `--track-geometry`: link each final fiber back through iteration snapshots by
  spike overlap and record its geometry time series.

## [0.15.0] — shape-distinctness split gate + merge-back on
- `--split-min-corr`: don't carve off a split piece / peeled bucket whose
  normalised median waveform matches its parent (stops energy-level
  over-fragmentation). `merge_back` on by default; `--reseed` (label re-feed).

## [0.14.0] — fiber-refine convergence + contamination-gated merge-back
- Early-stop once nfib/swBand/enCV hold steady; merge-back gated on the imposed
  refractory band.

## [0.13.0] — fiber-refine
- New tool: dedup at the imposed refractory, then an iterative gated
  split/peel/isolate cascade (rkk/dip/knn-peel), each split gated on
  per-channel residual-variance reduction without worsening <1 ms refractory.

## [0.12.0] — iterated circular-xcorr alignment
- `fiber_lib.align_xcorr`: align each spike to the cluster median by channel-summed
  xcorr with sub-sample Fourier phase shift, making the residual-variance measure
  meaningful.

## [0.11.0] — variance-driven auto-split
- Recursive KMeans bisection on the channel-weighted trajectory residual, with
  per-channel residual-variance reduction as the stop criterion.

## [0.10.0] — per-channel residual-variance membership
- `channel_residual_profile` / `split_meanvar`: tighten membership and gauge
  contamination by per-channel variance of the residual to the energy-local
  template; per-channel outlier cone + variance-margin split acceptance.

## [0.9.0] — fiber-position
- `fiber-position`: drift-independent per-spike normalized position along the
  consolidated fiber manifold (direction-based).

## [0.8.0] — fiber-drift
- `fiber-drift`: probe drift tracking from fiber depth trajectories.
  *(Base commit `d981297` for the current patch series.)*

## [0.7.0] — fiber-localize
- Monopole + dipole physical localization from raw-waveform spatial spread.

## [0.6.0] — performance
- Vectorized realign/predict/template alignment; optional CuPy GPU backend for
  the realign/whiten kernels; chunk-level CPU parallelism (`--jobs`); batched
  EWMA and collision decomposition; optimization verification/benchmark harness.

## [0.5.0] — standardized I/O
- `neuro_io`: variant resolution and `.res`/`.clu`/`.fet`/`.spk` readers + writers;
  all fiber-kit I/O routed through it.

## [0.4.0] — fiber-realign
- Per-spike fiber-template offsets + corrected `.res`.

## [0.3.0] — fiber-relink
- Post-hoc geometry-aware re-bundling / re-linking of an existing sort.

## [0.2.1] — whitener memory cap
- Sample the whitener baseline from the memmap; cap memory at O(n_base).

## [0.2.0] — session YAML
- `SESSION.yaml` autoloading; CLIs take `<session> <group>`.

## [0.1.0] — initial
- Coarse mean-shift fibers, cross-chunk overlap-anchor linking, per-fiber
  geometry + quality / firing / drift statistics; `fiber-session` pipeline.
