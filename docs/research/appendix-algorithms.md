# Appendix: the algorithms as formulas and pseudocode

The measures the sorting stages share (A.1 to A.3), the stages of the `cluster-gates` plan from
`fiber-cluster` to `fiber-collide` (A.4 to A.11), and the measures used in the journal's tests
(A.12).  Written for fiber-kit 0.199.0.  The papers behind them are in
[references.md](references.md); a number in square brackets is its entry there.

**How to read it.**
- A formula marked *(code)* was read from the function named beside it.  The pseudocode follows the
  description at the top of each stage's module and the stage reference
  ([../stages.md](../stages.md)); it gives the order of the decisions, not every guard.
- A value in the text is the stage's default or the one `cluster-gates` sets, as named.  The profile
  (`src/fiber_kit/fiber-kit-cluster-gates.yaml`) and `fk knob <name>` are the reference for values.
- Not covered: `fiber-autoclean`, `fiber-sparse`, `fiber-lowmix`, `fiber-xcorr-merge` and the
  `fiber-morpho-*` steps of the same plan, and the stages of the older plans.
  [../methods.md](../methods.md) and [../morphology.md](../morphology.md) describe several of them.

The plan, in order: `fiber-cluster` → `fiber-autoclean` → `fiber-sparse` → `fiber-lowmix` →
`fiber-overlap-merge` → `fiber-morpho-localize` → `fiber-morpho-drift` → `fiber-autosort` →
`fiber-xcorr-merge` → `fiber-place-collided` → `fiber-cells` → `fiber-divide` → `fiber-sift` →
`fiber-collide` → `fiber-morpho-localize` → `fiber-morpho-drift` → `fiber-morpho-pack`.

## A.0 Notation

| symbol | meaning |
|---|---|
| `x[t, c]` | a spike's window: sample `t`, channel `c`, in noise SD of the channel unless said otherwise |
| `L`, `C` | samples and channels of the part of a window that is compared |
| `m` | the median waveform of a set of spikes |
| `n` | the number of spikes in a set |
| `<a, b>` | the sum over samples and channels of `a[t, c] * b[t, c]` |
| `mean_t`, `max_c` | the mean over samples, the largest over channels |
| `rest` / "what is left" | the energy of a spike less a fitted model: `sum (x - model)^2` |

A **child** is a leaf of a sort's tree (`.clc`): a small set of spikes that was never joined with
others inside it.  A **parent** (a cluster, a unit, a cell) is a set of children (`.clu`).  A
spike is **clean** when no collision record (`.eap`) names a second spike in it.

---

## A.1 The band and the band distance (`fiber_bands`)

A cell's spikes lie in a tight band about their median on every channel.  The band distance asks
whether two sets of spikes lie in one band, at their real size.

### A.1.1 The shape of a set — `shape_of` *(code)*

```
X   = up to CAP = 300 spikes of the set, each moved to its best shift (+-SHIFT = 3 samples)
      against the set's median, the window 9 samples before to 14 after the peak
m   = median over the spikes of X                                  (L x C)
s2[c] = mean_t ( (Q75[t, c] - Q25[t, c]) / 1.349 )^2               the band's square on channel c
w2[c] = s2[c] + grow^2 * mean_t m[t, c]^2                          the band with growth (A.1.3)
```

`(Q75 - Q25) / 1.349` is the SD of a normal distribution with that interquartile range.  A set of
fewer than 25 spikes has no shape.

### A.1.2 The distance of two shapes — `_pairs` *(code)*

For shapes `a` and `b`, with `b` available at every shift `k` in `-3..3`:

```
c_k = <b_k, m_a>            e_k = <b_k, b_k>
g_k = clip(c_k / e_k, 0.4, 2.5)                    the size of b that fits a best at shift k
k*  = argmin_k ( g_k^2 e_k - 2 g_k c_k )           the shift where b, its size free, fits a best
f   = g_k*  if the size is left free, else 1

D[c] = mean_t ( m_a[t, c] - f * b_k*[t, c] )^2
D[c] = max( D[c] - 1.57 * ( s2_a[c] / n_a + s2_b[c] / n_b ), 0 )      the noise of two medians off
D[c] = D[c] / ( ( w_a[c] + w_b[c] ) / 2 )                              in squared bands

d(a, b) = min( sqrt( max_c D[c] ), 8 )
```

`1.57 = pi / 2` is the variance of a median over that of a mean.  `w` is `w2` when the sizes are
compared as they are and `s2` when the size is free.  The shift is chosen with the size free, the
difference is taken at the real size: a cosine is blind to size, this is not.

### A.1.3 The distance of two groups — `distance` *(code)*

A group is a list of shapes (a cell's pieces: its children, or one child in several stretches of
time).  It is not reduced to one median, which would move with every join and let a chain of small
steps pass.

```
d(A, B) = sum_{a in A} sum_{b in B} sqrt(n_a) * sqrt(n_b) * d(a, b)
          / ( sum_a sqrt(n_a) * sum_b sqrt(n_b) )
```

A join is refused when `d(A, B) > limit`.  In `cluster-gates` the limit is 1.1 for the joins of
`fiber-cluster` and `fiber-overlap-merge`, with `grow` 0.15.

**Growth.** A cell's spikes differ in size by a share of their size, so on a large channel two sets
of one cell lie further apart, in noise units, than on a small one.  With `grow = g` the band a
distance at the real size is counted in is `sqrt( band^2 + (g * rms(m))^2 )` (A.1.1, `w2`).  With
the size free nothing grows.

### A.1.4 Does a set hold two shapes — `split_of` *(code)*

```
X  = the set's aligned spikes (up to 400), m their median, s2 their band (A.1.1)
g_i = <x_i, m> / <m, m>                           each spike's size
Z  = ( x_i - g_i * m ) / sqrt(s2)                 the size taken out, in bands
P  = the 4 strongest principal components of Z
best = 0
for each component j:
    for each starting cut (the cut of largest between-group variance, the 10 % and 90 % quantiles):
        q = spikes above the cut
        repeat up to 8 times: move each spike to the half whose mean in P is nearer
        skip when a half has fewer than 6 spikes
        d[c] = mean_t ( median(X[q]) - median(X[not q]) )^2 - 1.57 * s2[c] * (1/k + 1/(n - k))
        best = max( best, max_c sqrt( max(d[c], 0) / s2[c] ) )
return best
```

`split_limit(n)` is the value 95 of 100 sets of `n` spikes of one cell stay under (measured on 450
children: 1.34 bands for 80 spikes, 1.02 for 200, 0.85 from 400).

### A.1.5 Do the channels keep their proportions — `size_gap` *(code)*

A band says how far two medians lie apart on a channel, not whether the channels keep their
proportions.  For medians `m` and `a`:

```
e[c] = sum_t a[t, c]^2
r[c] = sum_t m[t, c] * a[t, c] / e[c]             the size of m on channel c, a = 1
seen[c] = the trough of m or of a on c is at least SEEN noise SD
c0   = max( sum_seen r[c] e[c] / sum_seen e[c], 0.2 )     the common size
z[c] = | r[c] / c0 - 1 | / sqrt( sizes^2 + 4.8 * noise[c] / e[c] )
gap  = max over the seen channels of z[c]
```

`sizes` is the share by which a cell's channels vary against each other; `4.8` allows for
neighbouring samples sharing their noise.  Off by default in `fiber-cells`.

---

## A.2 Timing

Shape measures cannot tell two cells that look alike; the spike times can, because one cell does
not fire twice inside its refractory period.  Background: refractory violations as a measure of a
sort [7]; the bursts of CA1 pyramidal cells [8]; bursts in a cross-correlogram [9].

### A.2.1 The refractory ratio and gate — `fiber_ccg` *(code)*

For two sorted spike trains `a`, `b` over a duration `T` (all in samples):

```
c_obs = number of pairs (i, j) with  censor < | a_i - b_j | <= refrac
c_exp = 2 * (refrac - censor) * n_a * n_b / T          independent firing at constant rates
r     = c_obs / c_exp

verdict = abstain   if c_exp < min_exp        (5: too few pairs expected to say anything)
          veto      if r > thr                (0.3: the two fire inside each other's refractory period)
          allow     otherwise
```

`censor` removes the same spike detected in both trains.  Across two time chunks the test runs on
the stretch both trains cover (`overlap_refractory_gate`).

### A.2.2 Close pairs against chance — the journal's measure

The journal reports the same ratio with a window that the detector's dead time does not hide,
usually 0.8–2.5 ms (1–2 ms inside `fiber-collide`), as "seen of expected":

```
seen     = pairs of spikes of the two sets 0.8-2.5 ms apart
expected = what independent firing gives: from the rates as in A.2.1, or, between two clusters that
           burst, from their pairs at 3-15 ms scaled to the width of the window
```

One cell gives a ratio near 0; two cells that fire independently give about 1 (measured between
truly different guide units: 0.8–1.2).  Within one set the same count is its **contamination**.

### A.2.3 Does B fire as A's burst spikes do — `follows` *(code)*

```
after[j]  = some spike of A lies 3-30 ms BEFORE spike j of B
before[j] = some spike of A lies 3-30 ms AFTER it
far       = the mean share of B's spikes with a spike of A in a stretch of the same length
            100, 150 and 200 ms earlier                              (chance)
got       = ( mean(after) - far ) / ( 1 - far )
near      = pairs of A and B within the refractory period (2 ms)

follows = got >= share (0.35)  and  sum(after) >= 2 * sum(before)  and  near <= 0.05 * sum(after)
```

A cell's later burst spikes are smaller and leave its band; this gives them back by their timing.

### A.2.4 Flips inside bursts — `fiber_divide.flips` *(code)*

When a cluster's spikes are put on two sides (two fitted shapes), take the successive spikes 3–20
ms apart, a cell's burst:

```
p     = the share of the spikes on one side
flips = ( share of such pairs whose two spikes lie on different sides ) / ( 2 p (1 - p) )
```

`2 p (1 - p)` is what a coin with the sides' proportions gives.  `turns_here` is the same for
spikes soon after each other, with `p` taken in each 10 minutes, so that units that are there
together only a part of the time are asked in that part; it says 0 where fewer than 60 changes of
side are expected.

Two cells: a burst is one cell's, so its spikes stay on one side and `flips` is near 0.  One cell:
which side a spike falls on is noise, and `flips` is near 1.

---

## A.3 The windowed cosine (`fiber_lib.wcos_*`) *(code)*

Klusters' correlation window, used for the cosine joins of `fiber-cluster` and
`fiber-overlap-merge`:

```
for a template T (samples x channels), a half-width hw and shifts s = -S..S:
    u_s = hamming(2 hw + 1) * ( T - mean_t T )[peak + s - hw .. peak + s + hw, :]   flattened
    u_s = u_s / | u_s |

wcos(A, B) = max( max_s <uA_0, uB_s>,  max_s <uA_s, uB_0> )
```

It is blind to size.  `fiber_lib.span_ok` therefore bounds the sizes of a whole group, and the band
distance (A.1) asks each join at the real size.

---

## A.4 `fiber-cluster`

Sorts a group from its waveforms in overlapping bands of log energy, the top band first, each band
seeded by what the bands above found.

```
set aside:  ARTIFACTS  a channel at or near zero for --zero-run samples in a row     -> cluster 0
            COLLIDED   a trough 5 samples or more from the peak that the 40 spikes
                       most like it about the peak do not have                       -> cluster 16777215

cut the group into time chunks (--chunk-min 30, neighbours sharing --chunk-overlap-min 10);
for each chunk, alone:
    cut its spikes into --bands bands of log energy, each sharing --overlap with the next
    for each band, from the top:
        1. CLUSTER  over-split the spikes not locked with a full-covariance Gaussian mixture on the
                    features (about one component per --k-per spikes); each component is a LEAF
                    CLEAN: a component whose residual variance is high gets one core cut and one
                           strip of residual outliers; what is taken out are leaves of their own
                    JOIN the components, the best pair first, while
                        wcos(templates) >= --x-open                              (A.3)
                        and their norms differ by no more than --amp-ratio
                        and the joined cluster's sizes span no more than --amp-span
                        and band distance <= --join-band                         (A.1; 1.1)
                        and the join adds no more than --isi-merge of refractory violations
        2. ATTACH   each joined cluster goes, in this order, to
                        a LOCKED unit of a band above at wcos >= --x-locked, unless the
                            refractory gate vetoes (A.2.1, on the unit's spikes outside the cluster)
                        a NEW LOCKED unit when it passes the lock test: enough spikes, a low
                            residual variance, few refractory violations, energy above a
                            quantile, isolation distance above a limit
                        an OPEN label of a band above at wcos >= --x-open
                        else a new open label
                    a locked unit's spikes are never relabeled by a later band
        3. ASSIGN   (the last band) each spike not yet labeled goes to the label whose spikes in
                    the band above it fits best as a Gaussian in the features, if inside the
                    --assign-chi2 quantile and --assign-margin nats better than the next;
                    then a refractory gate per label, and a veto per spike inside the refractory
                    period of the label's own spikes
        4. DUMP     an unlocked leaf whose spikes' median cosine to its template is below
                    --dump-coh, or with fewer than --dump-min-n spikes, goes to the noise cluster
    where two bands or two chunks overlap, a spike is sorted twice; the label of the higher band,
    or of the chunk whose half of the overlap holds it, stands, and the other is RECORDED
    (--overlap-record) for fiber-overlap-merge
```

`cluster-gates` also cuts a component until its spikes lie within `FK_CLUSTER_BAND_WIDTH` (1.1)
noise variances of its median: the first clusters are tight, and that cut does not grow with the
amplitude.

---

## A.5 `fiber-overlap-merge`

Joins the clusters that `fiber-cluster`'s overlaps kept together, and the time chunks.

```
record = for each cluster of a lower band or of a neighbouring chunk, the spikes it held that now
         carry another label

1. INSIDE each chunk, the clusters of one cell:
       repeat: take the most alike pair (wcos >= --join-cos), unless
                   the refractory gate vetoes the two trains                        (A.2.1)
                   or band distance > --join-band                                   (A.1)
               join it and take its median again
       then BURSTS (--bursts 0.35): a smaller cluster that follows a cell (A.2.3) and lies within
       1.5 bands of it with the size free joins it, though it is out of the cell's band

2. FROM ONE CHUNK TO THE NEXT, one piece to one:
       a. mutual best by the spikes both hold: share >= --link-shared, wcos >= --link-cos;
          the refractory gate is asked only of a pair sharing under --link-sure of the smaller
       b. of what is left, mutual best by wcos >= --alone-cos where the refractory gate allows
       c. a cell with nothing in one chunk: across it at wcos >= --gap-cos
       every link is also asked for the band (--join-band)
```

One to one keeps two cells' chains apart: with every supported pair joined, one wrong link joined
two cells over the whole recording.  Step 1 comes first, or each piece a cell has in a chunk would
start a chain.

---

## A.6 `fiber-autosort`

Groups the small fragments of a sort whose median waveforms agree, as a curator does by hand.

```
for each cluster: realign its spikes to its own median; prune those that do not fit
                  (for the median only: no spike is dropped)
repeat:
    for each pair of groups (A the larger), on the channels where A's spike is (--top-ch):
        fit m_B to m_A at the best sub-sample shift and a size near 1
        agree(A, B) = max( rest(m_A fitted by m_B) / <m_A, m_A>,
                           rest(m_B fitted by m_A) / <m_B, m_B> )
    take the pair with the smallest agree, if agree <= --thr                 (0.04 in cluster-gates)
    refuse it when
        VETO      on the channels outside the comparison the medians differ by more than --veto-k
                  standard errors of a median difference and by more than --veto-frac of the
                  larger trough
        TIMING    the refractory gate vetoes the two groups                    (A.2.1)
        SPIKES    one median fits the spikes of both worse than each group's own does, by more
                  than --residual noise variances on any channel within --spread-min minutes  (0.3)
    else join; realign and prune the joined group again
until no pair agrees
```

The agreement is relative on purpose: a measure scaled by the noise of a median stops joining as a
group grows, since its median becomes precise and any real drift then looks significant.

---

## A.7 `fiber-place-collided`

Gives the spikes `fiber-cluster` set aside (a second spike 5 samples or more away) back to their
units, each fitted as two cells.

```
for each collided spike x, against the units that fire at that time
        (template = the median of a unit's --local-n spikes nearest in time, raw windows):
    1. own  = the --own-top units closest to x about the peak (+-4 samples, shift up to --own-shift)
    2. for each u in own:
           r = x - u at its best shift
           p = the unit and lag (4 samples or more) that leaves least of r, or none
       pair = the (u, p) with the smallest rest over the whole window
    3. accept when, the partner taken off, x fits u about the peak as well as u's own spikes do:
           rest_peak( x - p, u ) <= the --accept-q quantile of rest_peak over u's spikes
       then x goes to u, as one child of u, and the record names u at its shift and p at its lag
    else x stays in the reserved cluster 16777215
```

Not covered here: a second spike under 5 samples away (`fiber-collide`), and a partner that is no
unit of the sort.

---

## A.8 `fiber-cells`

Builds the cells from the children: the pure ones first, across parents, then the rest.  Whole
children only; no spike leaves its child.

```
pieces(child) = its shape (A.1.1) in each stretch of --window-min minutes, from its clean spikes,
                --min-piece of them or more

1. CORES    a child is a core when
                split_of(child) <= --core-split * split_limit(n)             (A.1.4)
                and most of it is no collision
                and it does not fire inside its own refractory period

2. INSIDE each cluster (--agree 1.6):
       average linkage of its cores, the closest two first, by the band distance (A.1.3) of their
       pieces of the same stretch and the next; cores that stay apart are another cell

3. THE REST (--place 1.2, --place-ratio):
       for a child k and a cell Z, predict Z's spike at k's own time and drift position from Z's
       pieces near there (the child itself left out), and take the band distance to it
       k goes to the cell that fits when it fits clearly better than the next

4. ACROSS (--join 1.8):
       cells, and the children still left, are joined the same way, whatever cluster they come from
       pieces that no stretch holds together are compared where the shank stood at the same place
           (the drift table), at 1/GAP of the limit
       never join two groups that fire too close to each other                 (A.2.2)
       join more easily two that fire in each other's bursts but never inside the
           refractory period                                                    (A.2.3)

5. REVIEW   every child against every cell as in 3, itself left out; a child that fits another cell
            clearly better goes there, unless its spikes keep the refractory period of its own cell

6. SMALL    children with too few clean spikes follow the largest compared child of their old
            cluster; clusters under --min-cell spikes go to the nearest cell, or are gathered
```

The band of every comparison grows with the amplitude (`--grow 0.15`, A.1.3).  The prediction in 3
uses the pieces from the same place of the shank and not those nearest in time: of children hidden
from their cell, 4.4 % go to a wrong one that way, against 6.6 % by time and 10.8 % with all pieces
(journal, entry 8).

---

## A.9 `fiber-divide`

Takes the look-alike units inside each parent apart, then moves the children to the parent they
follow.  A parent isolates a small part of the space: two cells that look alike in the session's
features stand apart in features made from that parent alone.

```
for each parent, and again for each part it is divided into:
    1. TWO SHAPES
           r_i = x_i (size free) - the parent's shape at that time
           part the r_i along the directions they differ in most, and towards each child that
               differs from the parent
           fit each part's shape in moving windows (--window-min), so the drift moves the shapes
               and not the spikes
           the shapes are made from one random half of the spikes and judge the other half
           spikes with a known second spike shape nothing; they are judged with the second spike
               fitted beside the two shapes (from the stage's .spkc)

    2. TWO UNITS?  all must hold:
           dip   >= --dip (0.3)       the count between the two heaps falls by this share of the
                                      smaller heap
           flips <= --flips (0.45)    bursts stay on their side                 (A.2.4)
           the two take turns within the minute  (a cell that drifts faster than the windows follow
                                      also has two shapes, but one after the other)

    3. BY STRETCHES (--stretch-min 90), for a parent that stays whole:
           ask 1-2 of overlapping stretches, under stricter limits (20 burst pairs, flips <= 0.30,
               60 changes of side expected, and near the limit two of three random halves)
           from the best stretch that passes, carry both shapes along the drift, each window's
               children going to the nearer one

    4. THE CHILDREN  a child goes with the side most of its spikes are on; a clean spike surely on
           the other side goes to the child of that side with most spikes in the same minutes

5. MIGRATION (--migrate)
       link every child to every other, whatever its parent: the band distance in the same minutes
           and the next, or, where they never fire together, where the shank stood at the same place
       a child goes to the parent whose nearest five children it is linked to clearly better than
           to those of its own, in rounds until none moves

6. ONE CELL IN TWO PARENTS (--carry-on 0.65)
       two parents are put together where they meet: in the same minutes the children of each lie
           as near the other's nearest as those of one cell do, and the children that link them
           keep one refractory period
```

The dip — `fiber_divide._judge`, `heaps` *(code)*.  Each judged spike (whitened) is fitted by
least squares as `z_a * a + z_b * b`, the two shapes of its window; a spike with a known second
spike gets two more terms, that second spike and its time derivative, so that what is left of it
speaks for neither shape.  Its share is `u = z_b / (z_a + z_b)`, 0 at one shape and 1 at the other:

```
h   = the histogram of u from -1 to 2 in bins of 0.025, smoothed (Gaussian, 3 bins)
dip = max over the bins v with 0.15 < u_v < 0.85 of
          1 - h[v] / min( max h left of v, max h right of v )
```

0 is one heap, 1 an empty gap between two.

---

## A.10 `fiber-sift`

Sorts the noisy children of the units spike by spike.  A clustering cannot sort those: their
spikes differ by what lies on them, not by their cell.  The unit's clean children can.

```
noisy children = the collided spikes fiber-place-collided gave back, small pieces, children wider
                 than the unit or off its shape, children that hold two shapes (--child-split)

in stretches of --block-min minutes, for each noisy spike x of a unit U:
    rivals = the --rivals units most like U there, within --near-band bands           (A.1)
    for each cell Z in {U} + rivals:
        1. FIT        x as Z's shape (the median of Z's spikes nearest in time and those of its
                      clean children there), alone and with a second spike of any other unit at a
                      lag up to --lag samples
                      TAKE OFF the second spike where it explains enough (--min-score) and its size
                      is within --b-min..--b-max
        2. NEIGHBOURS the mean distance of x to the --k nearest clean spikes of Z from the same
                      minutes, in principal components of those minutes
        3. HISTORY    when Z fired last and next, and how often in the 0.1 to 120 s around
    p(Z | x) = a logistic rule on 2 and 3, learnt on clean spikes, half of them with a second
               spike added and taken off again
    x goes to another unit Z when p(Z | x) >= --sure and no clean spike of Z lies inside the
        refractory period of x; else it stays
    no clean spike moves; nothing leaves the units

tidy the children (--children 1): a unit's noisy spikes become new children by time stretch and
    kind -- alone, with a second spike, unclear (no cell is --sure likely), misfit (more left than
    --misfit x the 99 % quantile of the cell's clean spikes)
join the clean children of one unit and stretch whose medians lie within --join-children bands
```

Taking the second spike off first is what makes the neighbours' vote right: spikes of two
look-alike cells with another unit's spike added go to the right cell in 83 % as they are and 95 %
with it off (journal, entry 6).

---

## A.11 `fiber-collide`

Finds the second spikes inside the kept clusters, down to a lag of 0.  Background: overlapping
spikes as a sum of templates [14, 15], fitted jointly at short lags [16]; what collisions cost a
sorter [17].

### A.11.1 The fit of one spike

Per spike `x` (raw windows in noise SD), per time block:

```
shapes(U) = the medians of U's children that fire then (the --child-n spikes nearest in time each,
            up to --max-children) and the median of U's --local-n spikes nearest in time
            (nearest in the probe's position with a drift table)

1. UNIT ALONE     rest1 = min over shapes s of U, shifts d, size a near 1 of | x - a * s(t - d) |^2
2. KNOWN PARTNER  rest2 = the same with b * p(t - lag) added, p the local median of another unit
                  that fires then, | lag | <= --lag samples in half-sample steps,
                  b in --b-min..--b-max
3. ANY CELL       restA = one time, one shape per channel out of those the units' medians show,
                  any size on each channel                          (a partner the sort does not have)
4. ANOTHER UNIT   restO = another unit's children alone              (a mislabeled spike; listed only)
```

### A.11.2 The score *(code)*

```
score = ln( rest1 / rest2 ) * min( max(b, 0), 1 )
```

A clean spike asks for a second spike of about a quarter of a unit's size, a collision for a whole
one; weighting the gain by the partner's size keeps the first out.

### A.11.3 The limit

```
for each unit: run the same search on a NULL -- each spike's residual played backwards (its noise
               and power stay, no real spike in it lines up with a template) -- and take the
               --null-q quantile of the scores it reaches
LIMIT = max( median over the units of those quantiles, --min-score )

x is a collision when score > LIMIT
its second spike is UNNAMED when the known cell leaves much more than any cell would
    (--unnamed-gap), or when no known cell passes and any cell does
```

One limit for the group and not one per unit: in a cluster that holds many collisions a limit of
its own would hide them.

### A.11.4 A cluster that is two units firing together

```
a cluster K has no cell of its own when either
    (a) its median is two other units' medians added, or
    (b) TIMING    a larger unit V is silent around K's clean spikes: at most 0.35 of the chance
                  number of V's spikes 1-2 ms away, with 10 or more expected  (V fires IN them)
        CHILDREN  children holding half or more of K's clean spikes are V plus one other unit
                  (the other may differ from child to child)

then each spike of K goes to the LARGER of its two units, the smaller as its partner, where the
     two leave no more of the spike than K's own shapes do (--move-two-cells)
groups of moved spikes whose new cell is not silent around them go back
the rest goes to the reserved cluster 16777215 and names no cell; K is no unit and no partner
```

Shape alone does not decide (real cells are imitated by two other units to 2–3 %), and timing alone
does not either (pieces of one cell are silent around each other); the rule needs both.

### A.11.5 The reserved spikes given back — `set_aside`, `given_back` *(code)*

The reserved cluster is asked once more against the finished units.  For each of its spikes:

```
left   = the least a single unit leaves           (unit u, size a)
next   = the least another single unit leaves
left2  = the least two units added leave          (the larger: big, the smaller: small;
                                                    the BEAM = 60 best first shapes, each with
                                                    every unit at every lag)
turned = the same with the second unit's channels reversed
                                                   (what two shapes gain by their freedom alone)
usual, usual2 = what all but 1 in 100 of the unit's own spikes leave, for one and for two units

gain   = ln( left   / left2 )
margin = ln( turned / left2 )
other  = ln( next   / left  )

PAIR   when  gain >= 0.4  and  margin >= 0.1  and  left2 <= 1.3 * usual2
       -> the spike goes to `big`, with `small` as its partner
ONE    when not PAIR  and  other >= 0.1  and  0.75 <= a <= 0.75^(-1.5)  and  left <= 1.3 * usual
       -> the spike goes back to u
```

Then the timing has the last word, per unit and role (`heard`): the spikes that name a unit as the
larger one, as the smaller one or alone are asked together; where that unit would have enough
spikes 1–2 ms from them by chance and has more than half of that number, it did not fire in them,
and they are not moved.

---

## A.12 Measures used in the journal's tests

Background: how far a hand sort can be trusted [1]; cell type by the width of the waveform [10]; the
spike in the wide-band signal [19].

### A.12.1 Pairing the spikes of two sorts (entry 20)

```
for each spike i of sort A (time t_i): j(i) = the spike of sort B nearest in time
keep the pair when | t_i - t_j(i) | <= tol                       (4 samples)
where several spikes of A claim one spike of B, the closest keeps it; the others are unpaired
```

A spike of A is then "in" the cluster of its B partner, or in none.

### A.12.2 How well two cells split (entry 21)

For two cells' spikes with features `f_i` (three principal components per channel) and labels:

```
z_i   = features standardized column by column over both cells
wrong = share of spikes whose 10 nearest neighbours in z (itself left out) are mostly of the
        other cell

dist  = sqrt( (mu_1 - mu_2)^T S^-1 (mu_1 - mu_2) ),   S = ( Cov_1 + Cov_2 ) / 2
```

### A.12.3 How many channels carry a spike (entry 21)

```
e[c]    = sum_t m[t, c]^2                 the energy of the median on channel c
breadth = ( sum_c e[c] )^2 / sum_c e[c]^2
```

1 when one channel holds all the energy, `C` when all hold the same.

### A.12.4 Shape functions (entries 3, 4)

Each function is passed through the recording's filter before it is compared with a median.

```
skewed Gaussian (4 parameters: A, m, s, tau), pyramidal cells:
    V(t) = -A * c * exp( s^2 / (2 tau^2) - (t - m) / tau ) * erfc( ( s / tau - (t - m) / s ) / sqrt(2) )
    c sets the peak to 1

split Gaussian + Gaussian (7 parameters), interneurons:
    V(t) = -A * exp( -(t - t0)^2 / (2 sigma^2) ) + B * exp( -(t - t1)^2 / (2 sigma1^2) )
    sigma = sigma_L before t0 and sigma_R after

not explained = | median(half 2) - fit(half 1) |^2 / | median(half 2) |^2
                - half of the same between the two halves' medians
```

### A.12.5 A spike's waveform on the wide-band signal (entry 2)

The local, linear form of Zanos et al. 2011 [19].  `y` is the averaged wide-band window around a unit's
spikes with 10 ms on each side, `S` the samples of the spike's window (−1 to +2.5 ms), `G` the
Toeplitz covariance of the recording at those lags (from its spectrum), `G^-1` its inverse:

```
w = P y,      P = ( (G^-1)_SS )^-1 (G^-1)_S:
```

`w` is the window less the LFP interpolated under it by generalized least squares.  `P` is a fixed
matrix, so the sums can be kept while the recording is read.

### A.12.6 The size of a spike and its spread (entry 11)

```
size_i  = <x_i, m> / <m, m>           m: the cell's median of the same 20 minutes
SD      = sqrt( ( IQR(size) / 1.349 )^2 - the variance the noise gives the projection )
```

The noise of the projection is measured on windows about 1 ms before the cell's own spikes.

### A.12.7 Putting a template back at a known shift (entry 21, test 1)

```
x = T(t - s) + r,     s uniform in -3..3 samples,   r a real residual (spike - template) of another cell
s_hat = argmax_s' sum_{c in channels that count} sum_t x[t, c] * T[t - s', c]
wrong = share of spikes with s_hat != s
```

The channels that count are the template's `N` largest by energy (Klusters' top-channels box), all
of them, or the fewest that hold a given share of the template's energy.
