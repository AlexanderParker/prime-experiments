# Session 16: the corrected margin d'(h) and the unstick protocol on R.8.1

## T1 (pre-registered): d'(h), rows below h only

Correction (owner): row h has phase 0 at every h and the rows above h have phases (k - h)^2 fixed by
the gaps; changing them changes which h we are at, not the phase of h^2. d'(h) = the fewest rows
11 <= k < h whose phase must change, rows h..h4 and the frame at their true phases, for the run of
four from h to be fully struck (reopenings counted). Two phase ranges: d'(h), any residue mod k;
d'_sq(h), nonzero squares (the phases (n mod k)^2 of an integer n coprime to k). Exact by integer
programming, primes h from 17 to 400.

Predictions.
- d'(h) >= d(h) at every h; no covering at all (d' undefined) at h = 17, 19, 23 in the squares range
  (level ladder m = 1: no covering choice there), possibly also in the any-residue range.
- d'(29) = 1 (13: 9 -> 1, a row below 29); d'(97) >= 2 (session 15 used row 97 itself).
- d'(h) = d(h) at half or more of the h where d' exists; d' <= d + 2 everywhere.
Refuted by: d' < d anywhere (a code fault); d' > d + 2 somewhere.

## T1 results (`session16.py t1`; data `s16_dprime.json`, log `s16_t1.out`)

All 72 primes h in [17, 400] solved to optimality.
- d'(h) = d(h) at 69 of the 71 h where d' exists; d' = d + 1 at h = 19 (d' = 3: 11: 9 -> 4, 13: 10 -> 8,
  17: 4 -> 14) and h = 97 (d' = 2: 11: 4 -> 0, 53: 28 -> 48; squares: 19: 4 -> 11, 73: 65 -> 24).
  No covering by rows below h at h = 17 (any residue); none at 17, 19, 23 with square phases.
- h = 29 stays at 1 with a row below h: 13: 9 -> 2 (any residue), 13: 9 -> 1 (square).
- d'(h): 1 at 29 and 269; 2 at 16 h; 3 at 27; 4 at 16; 5 at 7; 6 at 313, 317, 389. d'_sq: 1 at 29, 269;
  2 at 11; 3 at 21; 4 at 19; 5 at 11; 6 at 5.
Scorecard: d' >= d holds (0 below); no square covering at 17, 19, 23 holds; d'(29) = 1 holds;
d'(97) >= 2 holds (2); d' = d at half or more holds (69 of 71); d' <= d + 2 holds.

# The unstick protocol on R.8.1

R.8.1: no four consecutive prime rows h >= 17 all have empty stretches. Equivalently (covering
condition, kernel `covering`): the phase vector of h^2, with its own J and band, lies outside the
covering set C(h).

## 1. The wall

- C4, R: GC_q fails only if every stretch of the window is empty, and the window holds at least four
  full stretches. Gives: one opening in four consecutive stretches suffices. Stops: says nothing
  about whether the opening exists.
- C5, C8 and the gap lemmas: one row never strikes two neighbours (h >= 11); two rows strike runs of at
  most 8, 6, 5, 4, 3, 2 positions. Gives: no single row or pair covers a long run. Stops: the run of
  four has about h G / 3 positions against about h / log h rows; run bounds per row do not add up to
  a bound on the union.
- C6, C7: inside stretch h the new strikes are h m with m prime; stretch h's openings are those open
  under the rows below h minus N_h. Gives: the openings one row at a time. Stops: openness under the
  rows below h is the same question one row down.
- C9: a row strikes two positions at distance d only if it divides (6d - 2)..(6d + 2); a row above
  6T + 2 strikes at most one position of a window of T. Gives: the large rows act one position at a
  time on short windows. Stops: there are more such rows than positions in any window inside the union.
- C10: stretch length (h' - h)(h' + h)/6. Gives: J grows with h. Stops: length alone does not force an
  opening (R.8.1.15: covering phase vectors exist; SL: the worst start strikes everything).
- C11: the frame leaves 16 classes per 210, set by h^2 mod 1260. Gives: the open classes of rows 2..7.
  Stops: says nothing about rows >= 11.
- X, PH, RF: row k strikes exactly when x mod k is in {0, 1, 2}; phase (h - k)^2; rows 2, 3, 5 by h mod 9
  and h mod 5. Gives: every strike as a residue condition on h. Stops: they place strikes; they do
  not bound them.
- I: offsets a row never reaches, for every h (island classes). Gives: positions with the fewest
  possible strikers (the family F_13). Stops: rows above 13 and rows 2, 3, 5 strike the whole family at
  239 of 291 h.
- M: a load-bearing closure is two primes and k^(a+1) q^b. Gives: what a position closed by one row
  is. Stops: describes near-openings; does not produce an opening.
- Covering condition: R.8.1 exactly when the phase vector of h^2 is outside C(h). Gives: R.8.1 as a
  statement about one vector. Stops: C(h) is nonempty at every h tested (session 9, R.8.1.15).
- W30 product rule: exact count of h-classes leaving a set of the first 30 offsets open. Gives: the
  part that does not grow. Stops: rows above 23 then strike those offsets (rows 11..23 close the
  window at 0.461 of the h; the rest close it at every h).
- The ladder: free phases of rows <= h/m cover the union from just above H(m) (23, 37, 79, 139). Gives:
  the opening comes from the actual phases of the rows below h/m. Stops: at every level, freeing the
  phases loses the opening.
- SL: the first opening has the same distribution from any start. Gives: openings are a property of
  length against rows. Stops: a distribution is not a forcing; the worst start strikes everything.
- The margin d, d': the actual vector is 1 to 6 row changes from C(h) for h <= 400 (d' = 1 at 29, 269),
  set by load-bearing closures. Gives: how far outside C(h) the vector sits, in rows. Stops: the
  distance is small and has no lower-bound mechanism.

## 2. The shadow

Every stopping point treats the phases of the rows below h as free coordinates: the ladder frees them,
the margin changes them one at a time, R.8.1.15 and SL realise any of them by some start. None uses
that the actual phases are the residues of one integer: (h mod k)^2 for all k < h come from the single
number h, which is smaller than k^2 for every k above sqrt(h), so that there the phase is h - mk (level
m = floor(h/k)) and the whole vector moves rigidly when h moves. A covering vector found by changing d'
rows is a vector of residues; the integers carrying it are the n with n^2 = h^2 (mod k) on the
unchanged rows and n^2 = v'_k on the changed ones.

The shadow, in the machine's words: the covering set C(h), read on the integer line. Let C~(h) be the
integers n whose small-row phases (n mod k)^2, rows 11 <= k < h, together with h's own band (rows
h..h4 at their true phases) and frame, strike every frame-open offset of h's union. R.8.1 is the
statement h not in C~(h). The statement that would force an opening: the integers of C~(h) lie away
from h, by a distance that no change of a few rows can bridge, because an integer moves all its
phases at once.

## 3. Ideas to build it

- Idea A, the integer line. Measure C~(h) directly.
  - A1: scan n in [2, N] for each h; list the covering n, the nearest one to h (delta*(h)), and their
    count.
  - A2: lift the margin's change sets: for a d'_sq-optimal change set, the integers n that carry it
    (n = +-h mod each unchanged row, n = +-sqrt(v') mod each changed row) and the smallest of them.
- Idea B, the levels as a rigid motion. For rows k > sqrt(h), phase h - mk: a shift of h by e moves
  every level-m phase by e.
  - B1: for each h, the shifts e with |e| <= E for which rows 11..h-1 at phases (h + e - mk)^2 (same
    levels) strike the union, against the actual e = 0.
  - B2: per level m, the offsets the level-m rows strike, read as the factorisations of x - t in the
    size band (h/(m+1), h/m] (C6), and how many offsets one level can strike at most.
- Idea C, fixed offsets as a sieve on h (the view from the offset, R.8.1.12).
  - C1: for the offsets j < T, the sets H_j of h at which j is open; whether their union covers every
    prime h from some point.
  - C2: the island family F_13 inside the band-open offsets, against the striker classes of the rows
    below h.

Pre-registered run: Idea A1. It builds the shadow object itself, exactly, with one parameter: it
tests whether the phases of the integers near h behave like the free vectors the margin used. If
covering integers sit next to h, the consistency of phases adds nothing; if they are absent near h
while d' is 1 to 6, the consistency is what keeps h out of C(h).

## T2 (pre-registered): the integer line C~(h), h prime in [17, 400], n in [2, 20,000]

For each h: U_band(h) = the frame-open offsets of h's union that rows h..h4 (true phases) leave open;
n covers when the rows 11..h-1 at phases n^2 mod k strike every offset of U_band(h) (phase 0 when
k | n).
Predictions.
- n = h never covers (R.8.1 measured for h <= 400).
- Covering n exist in [2, 20,000] for most h <= 60 (the margin there is 1 to 3 rows) and for no h >= 150
  (the union then holds tens of band-open offsets, each needing a row below h).
- Where covering n exist, the nearest to h is farther than h itself (delta*(h) > h) at most h >= 41.
Refuted by: n = h covering (a code fault); covering n within distance h of h at most h >= 41 (then the
integer line is as close to C(h) as the margin, and consistency adds nothing).

## T2 results (`session16.py t2`; data `s16_line.json`, log `s16_t2.out`)

- n = h covers at no h (0 of 72).
- Covering integers n in [2, 20,000] exist at 33 of the 72 h. None at 17 and 19 (no covering by rows below
  h at all), none at 109, 113, 127, 139, 157, 167, 173, 193, 197, 199, 211, 233, 239, 241, 251, 257, and none
  at any h from 271 to 397. The last h with a covering integer is 269 (ten of them: 1589, 1715, 3588, 4538,
  6982, 8108, 9546, 11130, 13595, 18292), the h where d' = 1.
- Their number falls with |U_band|, the band-open offsets the rows below h must all strike: mean count
  56.3 for |U_band| < 30 (15 h), 7.4 for 30..59 (5 h), 2.4 for 60..99 (19 h), 0.2 for 100..149 (8 h), 0 for
  150 and more (25 h). Most at h = 101 (335; |U_band| = 27) and 97 (221; 27).
- The nearest covering integer to h: farther than h at 26 of the 29 h >= 41 that have one; within h at
  h = 59 (n = 39), 97 (n = 73), 101 (n = 112).
Scorecard: n = h never covers holds; covering n at most h <= 60 holds (9 of 11: all but 17, 19); "none for
h >= 150" FALSE AS STATED (151, 163, 179, 181, 191, 223, 227, 229, 263, 269 have them); delta* > h at most
h >= 41 holds (26 of 29).

## What the run shows

The integer line carries the covering set at a frequency set by |U_band(h)|: the more offsets the band
leaves open, the fewer integers n in [2, 20,000] whose phases n^2 mod k strike them all, and from h = 271
to 397 there are none. Integers near h do cover at 59, 97 and 101 (n = 39, 73, 112), so the consistency of
the phases of one integer does not by itself keep the integers near h out of C~(h); what empties C~(h)
on [2, 20,000] is the number of band-open offsets. Built object: C~(h) and its count against |U_band|.
Where it stops: it is a frequency on an interval of n, not a statement about n = h.

## Next

R.8.1.18 (OPEN). The integer line below h^2. Statement to test: for every prime h in [271, 400], no
integer n in [2, h^2] has phases n^2 mod k (rows 11..h-1) that strike every band-open offset of h; that
is, C~(h) holds no n below h^2. Next test: the scan of n in [2, h^2] for h from 271 to 400, and the
smallest covering n for each h where one exists.

## The shadow, refined (owner, after run A1)

Being the residues of one integer does not keep h out: integers near h, paired with h's band, cover
(39 at h = 59, 73 at 97, 112 at 101). Session 14 family B (composite n with its own start n^2, its own
small rows, band and frame) found no empty union either. What keeps the union open is the whole machine
being one integer's: the small rows, the band and the frame all from the same start, with every row up to
the segment's root acting. Mixtures cover (small rows of n with the band of h); the whole machine of one
integer does not. The object is therefore the machine of h taken whole: for each offset j, the set S_j of
h whose rows strike j, every row read in the coordinate h mod k; R.8.1 at h is h outside the intersection
of the S_j over the frame-open offsets of its union.

R.8.1.18 (the scan to h^2) set aside (owner): a longer interval of the same frequency, silent on n = h.
