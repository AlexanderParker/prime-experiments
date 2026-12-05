# Session 50, line S: an unstick round at the brick, then one test

2026-11-28. Script: `session50.py` (parts J, N, A, and the test of section 7). Foreground only. Machines to 29 by
sieve; the stored stretches above 29 are read with big integers.

The machine: column c is struck by row p (a prime, 5 <= p <= q) iff p divides 6c - 1 or 6c + 1, i.e. c = +-u_p
(mod p), u_p = 6^(-1) mod p; the two teeth of row p stand a_p = 2 u_p = 3^(-1) (mod p) apart. An opening is a column
no row strikes. F(q) is the largest gap between consecutive openings, F_k(q) the largest sum of k consecutive gaps.
A stretch on a comb {x, x + a} + nZ is a run of consecutive gaps whose interior openings (the hits) all lie on the
comb; E_q(a, n) is the longest.

## 0. Corrections taken (owner)

- The lift (T4 of session 49) is the deletion ladder of card D02.b.7, `F_(r+1)(M) <= F(M + any r new rows)`, taken
  one row at a time. It is not new.
- EX1 (T2 of session 49) is the lift read on the machine without row p: inside the stretch the openings of M - p
  are the hit and the columns p alone strikes, so L_p, o, R_p are consecutive openings of M - p and
  R_p - L_p <= F_2(M - p) <= F(M). It is not new.
- The prediction of session 49, section 10, "with one row and the second tooth counted the pair 35, 20 of the
  machine 5..29 stays short (best gap under 26)" is FALSE AS STATED: row 11 builds a gap of 28 (owner's run I).
- `session49.md`, `TREE.md`, `STATE.md` corrected.

## 1. Owner's runs (recorded as the owner's)

I. The test proposed at the end of session 49, done by the owner: every stretch of two gaps longer than F at
   q = 5..29 (3, 4, 20, 88, 124, 400, 130, 216 of them), full search over the phases of one and of two moved
   rows, the gap around the old hit.
   - One row, second tooth counted: largest loss 2, 2, 4, 6, 12, 15, 19, 28; every stretch reaches S - q. The
     pair 35, 20 of the machine 5..29: row 11 builds a gap of 28 (its own columns at -15, 7, 18 stay under the
     second tooth; -30 and -8 reopen).
   - Two rows: largest loss 2, 2, 4, 5, 7, 10, 10, 23 against F_2 - F = 2, 2, 4, 5, 7, 6, 5, 12. Two rows reach a
     record gap on every long stretch at q <= 17, on 210 of 400 at 19, 14 of 130 at 23, 8 of 216 at 29. The
     two-gap records reach F at 7, 17, 23 (at 23 by rows 13 and 19) and reach 32, 35, 39 at 29.
J. The stored stretches above 29: pairs of adjacent old gaps inside the stored records, read with big integers.
   Three are longer than F.
   - Machine 5..43, gaps 85, 31 (S = 116, F = 103): one row builds 91 (row 29), loss 25; two rows build 95.
   - Machine 5..53, gaps 33, 118 (S = 151, F = 145): best window 77; one row with the second tooth builds 95
     (row 19), loss 56 against q = 53; two rows build 121 (rows 19 and 43), loss 30. "One moved row loses at most
     q" is FALSE AS STATED at q = 53.
   - Machine 5..59, gaps 102, 63 (S = 165, F = 161), the one pair on record with both gaps above the lap: needed
     104. Windows by row 5..59: 15, 16, 7, 13, 40, 19, 69, 58, 124, 83, 68, 86, 65, 35, 118. Row 31 gives 124 and
     row 59 gives 118: EX1 closes this pair. Two rows build 138 (rows 37 and 59).
K. One column per moved row gives nothing beyond one row. If a set K of rows is moved and an interval I around the
   hit holds at most |K| columns that no row outside K strikes (the hit among them), then some row of K has no
   column of its own in I, and that row alone, moved to the hit, covers I. So any gain of several moved rows over
   one comes from a moved row striking two or more reopened columns at once: reopened columns in one class of that
   row, or in two classes a_p apart.
L. Locked gaps (every row has a column of its own inside). Machine 5..23: locked gaps at 22 lengths from 12 to 34;
   every gap of length 26 or more is locked. Shortest locked length 2, 3, 5, 7, 8, 10, 12 and longest gap that is
   not locked 1, 2, 5, 7, 16, 21, 25 at q = 5..23. A climb by rows that have no column of their own stops at many
   lengths below F.
M. The forced range starts at F_2, not 2 F. For n > F_2 three consecutive hits lie within F_2 < n, so they fall in
   three classes mod n; a stretch has at most two hits and its length is at most F_3 <= F + F_2 < F + n. At
   q = 29 the laps 56..86 need no run.
N. H1 acts through size. From the session 48 table, on the laps that share no factor with a row, the step holds
   from lap 9, 16, 12, 16, 18 on at q = 11, 13, 17, 19, 23: below q at 11, 17, 19, 23. "The lap is above every old
   row" is sufficient on the record; it is not the threshold.
O. Two constructions screened by argument. Folding out one lap (drop n columns around the hit and join the ends):
   every row changes phase by n across the join, and H2 says no row divides n. Translation by the full period P: an
   opening y within F of the start has y + P and y + 2P as openings in three classes mod n, so a stretch on a comb
   is at most F + 2P for every lap prime to P; this uses H2 alone and is the classical step with the period in
   place of the lap.

Where this leaves the brick (owner): it stands as written in section 9 of `session49.md`. Moving rows certifies
each instance on record and carries no argument for every q.

## 2. Pre-registration of the checks (test 1: parts J and N)

J, from the definition.
- Statement. Each of the three stored stretches is three consecutive openings of the machine 5..q with the owner's
  gaps (the openings of 5..q inside the stored record, column by column from the definition). For each: the EX1
  window of every row; the longest gap around the old hit when one row is moved, over every phase of every row;
  the same for two moved rows, every pair and every pair of phases.
- Gate. No built gap is longer than F(q) = 103, 145, 161 (every configuration is a translate of the machine).
- Prediction: 0 differences from the owner's numbers (91 by row 29 and 95; best window 77, 95 by row 19, 121 by
  rows 19 and 43; the fifteen windows, 138 by rows 37 and 59).
- What refutes: any difference. Child then: the differing stretch, phase by phase.

K, checked on the same configurations.
- Statement as read: for two moved rows, a built gap whose interior holds at most two columns that no row outside
  the pair strikes, and no old opening other than the hit, is no longer than the best one-row gap of one of the
  two rows.
- Prediction: 0 configurations against it. In the best two-row configuration of each stretch one moved row strikes
  two or more reopened columns, in one class of that row or in two classes a_p apart.
- Reading note registered before the run: when the built gap reaches past an end of the old stretch, its interior
  holds a second old opening; the count of K then gives two rows of K without a column of their own, and the
  conclusion "that row alone covers I" is stated for an interval whose only old opening is the hit. The run counts
  the configurations of that kind apart.

N, against the session 48 routine.
- Statement. For q = 5..29 and every lap n >= 2 that shares no prime factor with a row 5..q: whether some tooth
  distance has E_q(a, n) > F(q) + n; the least lap from which the step holds at every such lap; at the last lap
  with an exception, the slices (numbers of hits) that exceed the bound.
- Prediction: thresholds 9, 16, 12, 16, 18 at q = 11..23 (0 differences from the owner); 4 at q = 5 and 8 at
  q = 7 (from the session 48 table); 24 at q = 29 (laps 24 and 27 hold; laps 12, 16, 18 fail in slice 2 because
  F_3 - F = 22). The last exception is in slice 2 at q = 11 (lap 8: 16 against 15), q = 17 (lap 9: 28 against 27)
  and q = 29 (lap 18: 65 against 61), and in a slice with three or more hits at q = 13 (lap 12), 19 (lap 12),
  23 (lap 16), where F_3 <= F + n.
- What refutes: a threshold that differs; a last exception in another slice.

## 3. Results of test 1: the checks

K and M read.
- K holds. The count: the columns of I that no row outside K strikes are the hit, the columns that one row of K
  alone strikes, and the columns struck by two or more rows of K and by no other row. The sets of the second kind
  are disjoint, one per row, so with at most |K| such columns in I some row of K has none of its own in I; every
  struck column of I keeps a striker when that row moves, and the row moved to the hit covers I. The statement
  about the gain is the same count read the other way: more than |K| reopened columns, each struck by a moved
  row. Reading note: the argument is for an interval whose only old opening is the hit; when the built gap passes
  an end of the old stretch the interval holds a second old opening, which the one row does not strike. No
  instance of that kind gains on the record (below).
- M holds, at every lap (H2 is not used): three consecutive hits span at most F_2 < n, so they lie in three
  classes. The same size argument slice by slice (PROVED, every machine, every lap): a stretch with t hits is
  t + 1 consecutive gaps, so slice t holds at every lap n >= F_(t+1)(q) - F(q).

J, from the definition (`session50.py J`, big integers, no sieve): 0 differences.

| machine | gaps; S; F | windows by row 5..q | one moved row, best | two moved rows, best | reopened columns of the best pair (offsets from the hit) |
|---|---|---|---|---|---|
| 5..43, in the record of 47 | 85, 31; 116; 103 | 8, 28, 22, 43, 17, 70, 65, 91, 21, 37, 82, 43 | 91, row 29 (loss 25) | 95, rows 19 and 29 (loss 21) | -60, 0, 3: row 19 strikes -60 and 3 (a_p apart), row 29 the hit |
| 5..53, in the record of 59 | 33, 118; 151; 145 | 7, 5, 33, 26, 23, 70, 23, 77, 63, 56, 41, 40, 48, 70 | 95, row 19 (loss 56) | 121, rows 19 and 43 (loss 30) | -13, -7, 0, 7, 63: row 19 strikes -13, 0, 63 (a_p apart; -13 and 63 in one class), row 43 strikes -7 and 7 (a_p apart) |
| 5..59, in the record of 61 | 102, 63; 165; 161 | 15, 16, 7, 13, 40, 19, 69, 58, 124, 83, 68, 86, 65, 35, 118 | 124, row 31 (loss 41) | 138, rows 37 and 59 (loss 27) | -20, 0, 43: row 59 strikes -20 and the hit (a_p apart), row 37 strikes 43 |

- The openings of the old machine inside each stored record, from the definition: offsets -1, 84, 115, 117 (record
  of 47); -1, 32, 150, 160 (record of 59); -1, 14, 116, 179 (record of 61). The three pairs are consecutive
  openings with the owner's gaps.
- Gate: no built gap exceeds F (5,808, 9,412 and 11,760 configurations of two moved rows that strike the hit).
- K on these configurations: 5,136, 8,857 and 11,192 configurations whose built gap holds at most two columns
  that no row outside the pair strikes and no old opening but the hit; 0 of them longer than the best one-row gap
  of the two rows. With a second old opening inside (the case of the reading note): 29, 64 and 37 configurations,
  0 of them longer. In each best pair one moved row strikes two or three reopened columns, a_p apart or in one
  class, as K states.
- One row, every phase, at the machine 5..59: the best gap is the window of row 31 (124); the second tooth adds
  nothing to it.

N, with the session 48 routine (`session50.py N`): 0 differences.

| q | F | F_2 - F | F_3 - F | the step holds from lap | last lap with an exception | slices over the bound there (hits: excess) | words |
|---|---|---|---|---|---|---|---|
| 5 | 2 | 2 | 3 | 4 | 3 | 3: 2; 4: 4 | 2, 1, 2, 2 |
| 7 | 5 | 2 | 6 | 8 | 6 | 3: 2; 4: 4 | 2, 5, 1, 5, 2 |
| 11 | 7 | 4 | 9 | 9 | 8 | 2: 1; 3: 3; 4: 6 | 3, 7, 1, 7, 3 |
| 13 | 11 | 5 | 12 | 16 | 12 | 3: 3 | 3, 7, 5, 11 |
| 17 | 18 | 7 | 10 | 12 | 9 | 2: 1; 3: 4; 4: 4; 5: 4 | 10, 5, 13, 3; 3, 7, 18, 2, 1 |
| 19 | 25 | 6 | 10 | 16 | 12 | 3: 1; 4: 3; 5: 3 | 21, 10, 2, 5; 11, 7, 5, 7, 10; 6, 12, 5, 7, 5, 5 |
| 23 | 34 | 5 | 16 | 18 | 16 | 3: 5; 4: 10 | 23, 4, 16, 12; 23, 4, 16, 12, 5 |
| 29 | 43 | 12 | 22 | 24 | 18 | 2: 4; 3: 4; 4: 7; 5: 2 | 12, 18, 7, 28; 8, 18, 7, 18, 17 |

- The owner's thresholds 9, 16, 12, 16, 18 at q = 11..23: same. Added: 4 at q = 5, 8 at q = 7, 24 at q = 29.
- Margins E - F - n on the laps that hold, largest first: q = 17: 0 at lap 12; q = 19: -3 at lap 16; q = 23: -1 at
  lap 27, -2 at lap 18; q = 29: 0 at lap 27 (E = 70 = F + 27), -2 at lap 24. Lap 27 is the closest lap at both
  23 and 29.
- Below each threshold the last exception is in slice 2 at q = 11, 17, 29 (F_3 - F above the lap) and only in
  slices of three or more hits at q = 5, 7, 13, 19, 23. The words there hold a gap equal to the lap (16 at lap 16,
  18 at lap 18, 12 at lap 12) or two inner gaps that sum to it.
- The word 2, 5, 1, 5, 2 at q = 7 is the stretch at the mirror centre P/2 (columns 10, 12, 17, 18, 23, 25 of the
  period 35): see idea 3.

Scorecard of test 1: J 0 differences; K 0 configurations against; N 0 differences, the three added thresholds as
predicted (4, 8, 24), the slice of the last exception as predicted at every q = 11..29.

## 4. The object, and every approach on record at it

EL'(q): for every lap n > q that shares no prime factor with a row 5..q (H2), and every tooth distance a,
E_q(a, n) <= F(q) + n. H1 is n > q.

Its smallest case, the brick: two adjacent gaps of the machine 5..q, both longer than the lap, sum to at most
F(q) + n. There is no comb in it: it is F_2(q) - F(q) <= n_min(q), "a hole is worth at most the least admissible
lap". On record: F_2 - F = 2, 2, 4, 5, 7, 6, 5, 12 at q = 5..29 (exact) and 10, 2, 12, 13, 16, 14 at q = 31..53
(cards: F_2 = 68, 90, 103, 116, 134, 159) against n_min = 6, 8, 12, 16, 18, 23, 24, 31, 32, 41, 43, 47, 48, 54. The
hard case on record: the machine 5..47, whose two-gap record is 54, 80 (card alignment-rules, L985; the card
gives the gaps and no column), and the machine 5..59, the pair 102, 63 of run J.

| approach | what it gives at the brick | hypothesis it uses | exact step where it stops |
|---|---|---|---|
| T0, the neighbour gap | S <= F + the smaller gap | size only | both gaps longer than the lap |
| T1 and M, forced sizes | at most two hits for n > F_2; slice t holds for n >= F_(t+1) - F | size only, every lap | slice 1 is the size statement n >= F_2 - F itself; nothing bounds F_2 - F |
| T2 = EX1, the lift on M - p | a gap R_p - L_p between the nearest columns p alone strikes | none | every row has a column of its own close to the hit on both sides: loss 32 at 29, 74 at 53 (best window 77 of 151) |
| T3, the pinning filter | which shapes of hits a small row allows | H2 | it removes shapes and gives no length; one hit pins nothing |
| T4, the lift (deletion ladder D02.b.7) | F_2(q) <= F(q'), and F_2(M - p) <= F(M) for every row p | none | it bounds the hole by the value of a row: F(q') - F(q) for the next row, F_2(M) - F_2(M - p) for a row of M; the bound on that value is a budget statement, EL' itself at the next row |
| I, one moved row, second tooth counted | S - q reached on all 985 long stretches at q <= 29 | none | loss 56 against q = 53 at the stored pair 33, 118 |
| I and J, two moved rows | loss at most 23 at q <= 29; 21, 30, 27 at the stored pairs | none | the two rows are found by search; no rule names them |
| K, the count per moved row | a gain of several rows needs one moved row on two reopened columns, in one class or a_p apart | none | no source of such a pair of columns for every q |
| L, the climb by rows with no column of their own | a longer gap from a gap that is not locked | none | locked gaps from length 12 at the machine 5..23, every gap from 26 on |
| O, folding out one lap | would give S - n directly | H2, read backwards | every row changes phase across the join; the one lap on record with a row unchanged across it (30, row 5) is the lap with the exception |
| O, translation by the period | E <= F + 2P | H2 only | the period in place of the lap |

What the table shows.
- Every approach that builds a gap out of the pair moves rows, and on the record the gap that carries the bound is
  not built from the pair: at the machine 5..29 the pair 35, 20 needs a gap of 24 and has one (35); two moved rows
  reach 39; F = 43 is elsewhere in the period. At 5..53 the pair 33, 118 needs 97 and has 118.
- Every approach that bounds the pair from above is the lift in one of two readings, and each replaces the brick
  by a budget statement one step away: the next row at depth 1 (F(q') <= F(q) + q'), or a row of M at depth 2
  (F_2(M) <= F_2(M - p) + n).
- No approach on the list uses H2 at the brick, and the brick needs none: slice 1 holds at every lap from
  F_2 - F on, shared rows or not.

## 5. Ideas

Each with the hypothesis it uses, its check against the exceptions on record before any run (the laps below the
thresholds of N; run C; lap 30 at the machine 5..29) and against the three stored stretches of J.

### Idea 1. The class machine: the dilation by the lap, and the family it closes

Mechanism (PROVED). H2 says the lap n is a unit in every row. Take one class x + nZ and number its positions,
j -> x + n j. Row p strikes position j iff x + n j = +-u_p (mod p), i.e. j = (+-u_p - x) n^(-1): two classes of j,
a_p n^(-1) (mod p) apart. So along every class of the lap the machine 5..q is a two-class machine T_n with the
same rows and the tooth distances a_p / n (mod p); T_n depends on n mod P only, T_1 is the machine itself, and
every two-class machine on the rows 5..q (one tooth distance tau_p in each row, defined up to sign) is T_n for
some n mod P (CRT; a phase is a translation). A row that divides the lap has no two-class action on a class: it
strikes all of it or none (session 49).
At the real row n = q' this is the axis of the cofactor of session 48, idea 2: the tooth position at lap j is the
column whose member is q' k, k = 6 j +- 1, and the old rows act on k.

A stretch on a comb of lap n, read on T_n: n windows of T_n, one per class, at phases that step by n^(-1); n - 2
of them struck through, two free (the tooth classes). Hits are the openings of T_n in the two free windows, pads
its struck positions there, two hits one lap apart a gap of 1 of T_n. The hard case of the brick is an opening of
T_n with both neighbours struck and n - 1 struck windows beside it.

Statement aimed at, for every q. EL*(q): EL' for every two-class machine on the rows 5..q, with BRICK*(q) its
smallest case: F_2 - F <= n_min(q) for every such machine. Reason for the family: an argument that passes through
a class of the lap, or through the cofactor axis, leaves the twin machine and lands on T_n; its hypothesis has to
hold there. If EL* has an exception, EL' uses a third hypothesis, the tooth distance a third of the period (H3),
and no argument blind to it proves EL'.

Hypotheses used: H2 is the definition of T_n. H1 (n > q) is kept as in EL'; the test measures it on the family.

Ways to realise it.
- 1a. Slide the teeth: EL', S2 and the brick on every two-class machine on the rows 5..q (the test of section 6).
- 1b. The cofactor word of the six stored records: the tooth positions of the top row in order, each a hit or a
  pad with the old rows on it (`session50.py Q`; idea 2a of session 48, not yet run).
- 1c. The n-window form of the tight words (5, 23, 4, 23, 5 at lap 27: 25 struck windows of two or three
  positions, two free windows). Not run.

Check before the run.
- Lap 30 at the machine 5..29: 5 divides 30, T_30 is not a two-class machine in row 5 (on the tooth classes it is
  the machine 7..29). EL* does not cover it. The four hits of that stretch (offsets 28, 35, 58, 65) lie on a comb
  only for laps dividing 30, so the stretch is on no admissible comb.
- The last laps with an exception in N are 3, 6, 8, 12, 9, 12, 16, 18 at q = 5..29, all below q. H1 excludes them.
- Run C: machines that lack a row below the lap. They are not on the full rows 5..q; EL* does not cover them.
- The three stored stretches: one hit each; EL* asserts the brick there, which holds (116 against 103 + 47, 151
  against 145 + 54, 165 against 161 + 61).
- The idea bounds no exception on record. It can fail on the machines it adds, which is what the test measures.

### Idea 2. A hole against a row: the array F_k(q)

The array has two moves, one more hole (k to k + 1) and one more row (q to q'). The lift says a hole is worth at
most the next row at the same depth, F_(k+1)(q) <= F_k(q'); on M - p it says F_2(M - p) <= F(M), so

  F_2(M) - F(M) <= F_2(M) - F_2(M - p) for every row p of M:

a hole is worth at most what any one row is worth to the two-gap record (the deletion ladder again, not new). On
the record the lift is nearly an equality: F(q') - F_2(q) = 1, 0, 0, 2, 0, 3, 4, 3, 20, 1, 0, 2, 11, 2 at
q = 5..53 (cards from 31 on; equal at 7, 11, 17, 41).

Statement aimed at, for every q. BUD_2(q): F_2(q) <= F_2(q-) + q, q- the row below: the top row is worth at most
its period to the two-gap record. It gives the brick at the lap q. In comb words: every stretch of the machine
5..q- on the comb of row q with one free hole is at most F_2(q-) + q.

Hypotheses used: H1 (the row is on top); H2 holds for a prime row; of the size only the period of the row.

Ways to realise it.
- 2a. The array to depth 12 at q = 5..29: the holes F_(k+1) - F_k, the defect of the lift, and the value of the
  new row at each depth against q' (`session50.py A`, test 2).
- 2b. The value of every row p of M to F and to F_2 (all sub-machines are inside the rows to 29): which row is
  the cheapest, and whether F(M) = F_2(M - p) for some p (a record gap in which one row has exactly one column of
  its own). Not run.
- 2c. The saturated row: a row whose teeth stand more than F(M) apart both ways is worth exactly a hole
  (D02.b.6), so F_2 - F is the value of every row above 2 F(M), and the brick says that this value is at most
  n_min.

Check before the run.
- Run C: (7, 11, 17, 19) + 5 is a row of period 5 worth 13. The lift is proved for every machine and bounds the
  hole there by a large row value; BUD_2 is stated with the row on top. No exception is bounded.
- Depth, an exception class found by this check: a new row multiplies the mean gap by q' / (q' - 2), so its value
  at depth k grows without bound in k (from 5 to 7 by 2/3 per gap). "A row is worth at most its period at every
  depth" is false; an argument for BUD_2 must use the depth. Part A measures where the depth breaks it.
- Laps below the thresholds and lap 30: no comb is in the statement; untouched.
- Stored stretches: 85, 31 at the machine 5..43 has S = 116 = F_2(43) (card): it is a two-gap record, and
  F(43) = 103 = F_2(41), so the hole of 43 (13) equals the value of row 43 to the two-gap record. 33, 118 at 53:
  151 against F_2(53) = 159. 102, 63 at 59: 165; F_2(59) is on no card.

Where it stops: the lift turns the brick into a budget statement and proves no budget.

### Idea 3. The lap enters through the spectrum only; the stretch at the mirror centre

Slice t holds at every lap n >= F_(t+1)(q) - F(q) (section 3). So at each q the comb and H2 are needed only in
the band of slices and laps with n_min <= n < F_(t+1) - F, and the thresholds of N are the top of the band on the
laps below q. The brick is the one slice with no band: it is the size statement n_min >= F_2 - F and uses no H2.

Statement aimed at, for every q. SPEC(q): F_3(q) - F(q) <= n_min(q), two holes inside one lap (it contains the
brick, and two hits lie on a comb at every lap, so EL' contains it). On record: 3, 6, 9, 12, 10, 10, 16, 22 at
q = 5..29 and 27, 9, 19, 22 at q = 31..43 (cards: F_3 = 85, 97, 110, 125) against 6, 8, 12, 16, 18, 23, 24, 31, 32,
41, 43, 47; closest 27 against 32 at q = 31 (this replaces the bound 33 against 32 of session 49).

Hypotheses used: none of H2; of the lap its size against the spectrum.

Ways to realise it.
- 3a. The band at q <= 29 from the array of part A: for each number of hits t, the admissible laps below
  F_(t+1) - F.
- 3b. An explicit stretch for every q, at the mirror centre. The column (P + t)/2, t odd, has members
  3 P + 3 t -+ 1, so it is open iff the consecutive integers (3t - 1)/2 and (3t + 1)/2 have no prime factor in
  5..q. Hence (P - 1)/2 and (P + 1)/2 are open for every q, and the next openings on both sides are at
  t = +-(2v + 1)/3 for the least v > 1, v = 1 (mod 3), with v and v + 1 free of the rows. The stretch there is
  g, A, 1, A, g with A = (v - 1)/3, on the comb of lap A + 1. v = 16 at q = 7..13 (A = 5, lap 6: the word of N at
  q = 7); v = 31 at q = 17..29 (A = 10, lap 11, a row); v = 73 at q = 31 (A = 24, lap 25). Its lap is above q only
  when v > 3q - 2.

Check before the run.
- Lap 30 at the machine 5..29: the forced range covers slices 1, 2, 3 there (12, 22, 27 <= 30) and the exception
  is in slice 4 (F_5 - F = 42). No conflict.
- Run C: the exceptions pass the bound at two or more hits, where F_3 - F is above the lap (18 against 12 + 5).
- The stretch at the mirror centre has laps 6, 6, 6, 11, 11, 11, 11, 25 at q = 7..31, never an admissible lap
  above q on the record; where its lap is admissible and below q it is one of the exceptions of N (q = 7).
- Stored stretches: one hit; the statement there is the brick.

Where it stops: the forced range proves nothing about the sizes F_(t+1) - F; the brick is the first of them.

### The strongest

Idea 1. It is the only one of the three whose test can change the statement: it returns either a third hypothesis
of EL' (the tooth distance of the old rows) or a family closed under the dilation in which EL' and the brick still
hold. Ideas 2 and 3 say where the brick sits (a budget one step away; a size with no comb) and their runs are
tables.

## 6. Pre-registrations

### Test 2, the array (part A; material of ideas 2 and 3)

- Statement. F_k(q), k = 1..12, q = 5..29; the holes F_(k+1) - F_k; the defect of the lift F_k(q') - F_(k+1)(q);
  the value of the new row at depth k, F_k(q') - F_k(q), against q'.
- Gates. Cards: machine 23, F_2..F_6 = 39, 50, 58, 65, 77; machine 29, F_2..F_6 = 55, 65, 70, 85, 90.
- Predictions. Every defect of the lift is at least 0 (proved). The value of the new row passes q' at the step
  5 -> 7 for some depth k <= 12 and stays at most q' at every depth k <= 12 from the step 11 -> 13 on.
- What refutes: a gate that differs; a negative defect; no depth k <= 12 with value above 7 at 5 -> 7.

### Test 3, slide the teeth (part T; idea 1, realisation 1a)

- Object. The two-class machine with rows 5..q in which row p strikes the classes 0 and tau_p (mod p),
  1 <= tau_p <= (p - 1)/2. Every two-class machine on these rows is one of them up to translation. The twin
  machine is tau = (2, 2, 4, 4, 6, 6, 8) at p = 5..23. For each machine: F, F_2, F_3, and the largest E - F - n over
  the admissible laps q < n <= F_2 (above F_2 the bound is forced, M) and all tooth distances of the comb, by the
  session 48 routine.
- Statements. EL*(q): no machine has E > F + n at an admissible lap. BRICK*(q): F_2 - F <= n_min(q) for every
  machine. S2*(q): F_3 - F <= n_min(q) for every machine.
- Range. Every vector at q = 5, 7, 11, 13, 17 (2, 6, 30, 180, 1440 machines). At q = 19: every vector if the time
  allows (12,960), otherwise the 2,880 with row 19 at distance 6 (twin) or 1. At q = 23: the sixteen vectors with
  one rational tooth distance D/m in every row: 1/3 (the twin machine, gate), 2/3, 1, 2, 3, 4, 6, 1/2, 3/2, 4/3,
  1/4, 3/4, 1/6, 8, 9, 1/9.
- Gates. The twin vector returns F, F_2, F_3 of the record and the closest margins -3, -2, -3, -2, -5, -9, -1 at
  q = 5..23. Every machine has prod (p - 2) openings.
- Predictions. BRICK* holds at every machine, largest hole at most 12 at q = 17 (against 18). S2* holds at every
  machine at q <= 17, closest margin between -3 and 0. EL* is FALSE AS STATED: between 1 and 60 of the 1,620
  machines at q = 13 and 17 have an exception, every one in a slice of three or more hits.
- What refutes. No exception at q <= 17: EL* then stands MEASURED on 1,658 machines and the tooth distance is not
  a hypothesis of EL' on that range. An exception in slice 1: BRICK* is false. More than 60 machines: the twin
  machine is not typical of the family at these sizes.
- Child. If exceptions: the rows whose tooth distance differs from the twin's in every exception, H3 stated on
  those rows, then one row slid at a time at q = 19 and 23. If none: every vector at q = 19, and the n-window
  form (1c) as the induction step.

## 7. Results of test 2: the array

Run: `uv run --no-project --with numpy python session50.py A <cache folder>`, 2 s. Gates: the card values of
F_2..F_6 at the machines 23 and 29 are reproduced.

| q | F_1 .. F_12 |
|---|---|
| 5 | 2, 4, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20 |
| 7 | 5, 7, 11, 13, 16, 18, 21, 23, 25, 27, 29, 30 |
| 11 | 7, 11, 16, 18, 23, 26, 28, 30, 32, 34, 35, 40 |
| 13 | 11, 16, 23, 26, 28, 31, 34, 38, 40, 47, 50, 55 |
| 17 | 18, 25, 28, 33, 35, 40, 43, 48, 58, 62, 64, 65 |
| 19 | 25, 31, 35, 38, 47, 50, 58, 63, 65, 77, 83, 88 |
| 23 | 34, 39, 50, 58, 65, 77, 83, 88, 90, 95, 97, 102 |
| 29 | 43, 55, 65, 70, 85, 90, 92, 97, 99, 110, 112, 121 |

- Holes F_(k+1) - F_k, k = 1..11. Machine 23: 5, 11, 8, 7, 12, 6, 5, 2, 5, 2, 5. Machine 29: 12, 10, 5, 15, 5, 2, 5, 2,
  11, 2, 9. Largest single hole to depth 11: 2, 4, 5, 7, 10, 12, 12, 15 at q = 5..29, against n_min = 6, 8, 12, 16,
  18, 23, 24, 31. The first hole is the largest only at q = 5; at 29 the fourth hole (15) is worth more than the
  first (12).
- Defect of the lift F_k(q') - F_(k+1)(q): at least 0 at all 77 cells; at depth 1 it is 1, 0, 0, 2, 0, 3, 4.
- Value of the new row at depth k, F_k(q') - F_k(q):

| step | k = 1 .. 12 | first depth above q' |
|---|---|---|
| 5 -> 7 | 3, 3, 6, 6, 7, 8, 9, 9, 10, 10, 10, 10 | 6 |
| 7 -> 11 | 2, 4, 5, 5, 7, 8, 7, 7, 7, 7, 6, 10 | none to 12 |
| 11 -> 13 | 4, 5, 7, 8, 5, 5, 6, 8, 8, 13, 15, 15 | 11 |
| 13 -> 17 | 7, 9, 5, 7, 7, 9, 9, 10, 18, 15, 14, 10 | 9 |
| 17 -> 19 | 7, 6, 7, 5, 12, 10, 15, 15, 7, 15, 19, 23 | 12 |
| 19 -> 23 | 9, 8, 15, 20, 18, 27, 25, 25, 25, 18, 14, 14 | 6 |
| 23 -> 29 | 9, 16, 15, 12, 20, 13, 9, 9, 9, 15, 15, 19 | none to 12 |

Scorecard. Gates hold. Defects at least 0: holds. "The value passes q' at 5 -> 7 for some k <= 12": holds (depth
6). "It stays at most q' at every depth k <= 12 from 11 -> 13 on": FALSE AS STATED at 11 -> 13 (15 at depth 11),
13 -> 17 (18 at depth 9), 17 -> 19 (23 at depth 12) and 19 -> 23 (27 at depth 6: F_6 = 50 -> 77).

What it gives.
- "The row on top is worth at most its period" (BUD_k) is a statement of small depth: on the record it holds at
  depths 1 to 5 at every step to 29 and is FALSE AS STATED at depth 6 (5 -> 7: 18 against 10 + 7; 19 -> 23: 77
  against 50 + 23). BUD_2, the one that gives the brick, reads 3, 4, 5, 9, 6, 8, 16 against 7..29.
- The band of idea 3 (the slices that need the comb at an admissible lap, from F_(t+1) - F): none at q = 5, 7, 11
  (every admissible lap is above F_2); q = 13: slice 4 at lap 16; q = 17: slice 5 at laps 18, 19; q = 19: slice 5 at
  laps 23, 24; q = 23: slice 4 at laps 24, 27, 29; q = 29: slice 4 at laps 31, 32, 36, 37, 41. Slices 1, 2, 3 are
  forced at every admissible lap of every q <= 29.

## 8. Results of test 3: slide the teeth

Runs: `session50.py T q` for q = 5..17 (18 s at 17); `session50.py T 19 6 0 720`, `T 19 6 720 1440`,
`T 19 1 0 720`, `T 19 1 720 1440` (341 to 357 s each; one earlier run of the 1,440 machines in one call reached
the ten-minute limit before printing and was split, nothing else changed); `session50.py T23` (281 s).
Gates: the twin vector returns F, F_2, F_3 of the record and the closest margins -3, -2, -3, -2, -5, -9, -1 at
q = 5..23; every machine has prod (p - 2) openings.

| q | machines | F | largest F_2 - F (n_min) | largest F_3 - F | machines with an exception | of them in slice 1 or 2 | largest excess | twin machine: closest margin; machines closer to the bound |
|---|---|---|---|---|---|---|---|---|
| 5 | 2 (all) | 2..3 | 2 (6) | 3 | 0 | 0 | -3 | -3; 0 |
| 7 | 6 (all) | 4..5 | 4 (8) | 6 | 0 | 0 | -2 | -2; 0 |
| 11 | 30 (all) | 6..11 | 7 (12) | 12 | 3 | 0 | +2 | -3; 5 |
| 13 | 180 (all) | 10..25 | 11 (16) | 14 | 4 | 0 | +4 | -2; 16 |
| 17 | 1,440 (all) | 14..32 | 14 (18) | 20 | 52 | 5 | +6 | -5; 528 |
| 19 | 2,880 (row 19 at 6 or 1) | 20..42 | 19 (23) | 25 | 60 | 2 | +8 | -9; 655 of the 1,440 with row 19 at 6 |
| 23 | 16 (one rational distance) | 31..45 | 14 (24) | 19 | 0 | 0 | -1 | -1; 0 |

- EL* is FALSE AS STATED. The smallest exception: rows 5, 7, 11 with tooth distances (2, 2, 5), F = 8, lap 12,
  word 2, 5, 7, 8 (three hits; 5 + 7 = 12): 22 against F + n = 20. It differs from the twin machine (2, 2, 4) in row
  11 alone. The other two at q = 11: (2, 2, 1), F = 11, lap 13, word 5, 2, 11, 2, 5: 25 against 24; (2, 2, 3),
  F = 7, lap 12, word 2, 7, 5, 6: 20 against 19. In all, 119 of the 4,554 machines run have an exception.
- The machines one row away from the twin machine. q = 11: 7 machines, 3 exceptions (the three above, all in row
  11). q = 13: 12 machines, 0 exceptions, closest 0 at (2, 2, 4, 1). q = 17: 19 machines, 1 exception,
  (2, 3, 4, 4, 6), +1 at lap 18. q = 19: the 19 with row 19 at 6: 0 exceptions, closest -1 at (2, 2, 4, 4, 8, 6);
  (2, 2, 4, 4, 6, 1) is no exception.
- Exceptions by the number of rows off the twin distance: q = 17: 1, 6, 12, 25, 8 with one to five rows off;
  q = 19, row 19 at 6: 5, 13, 8, 3 with two to five rows off.
- Laps of the exceptions: q = 11: 12 (2), 13 (1); q = 13: 16 (3), 17 (1); q = 17: 18 (29), 19 (23); q = 19: 23 (45),
  24 (13), 27 (2). At q = 19, 45 of the 60 are at the lap of the next prime row; the largest, (2, 3, 1, 6, 2, 6),
  F = 27, word 2, 23, 5, 18, 5, 5: 58 against 50.
- Where the twin machine stands in the family: 5 of 30, 16 of 180, 528 of 1,440 and 655 of 1,440 machines come
  closer to the bound than it does; the exceptions are 3, 4, 52 and 29 of the same sets.
- S2* is FALSE AS STATED at q = 17 (6 machines; (2, 1, 4, 5, 4): F = 17, F_3 = 37, 20 against 18) and at q = 19
  (3 of 2,880; (2, 3, 5, 5, 8, 6): F = 27, F_3 = 52, 25 against 23). It holds at q <= 13 (closest 12 against 12
  at q = 11) and on the sixteen machines at 23.
- BRICK* holds on all 4,554 machines. Largest hole 2, 4, 7, 11, 14 at q = 5..17 (every machine), 19 at q = 19
  (2,880 of 12,960), against n_min = 6, 8, 12, 16, 18, 23: it stays 4, 4, 5, 5, 4, 4 under the lap. The least F
  over the family is 2, 4, 6, 10, 14, 20. The largest holes sit on machines with a small record: (2, 2, 2, 2) at
  13: F = 14, F_2 = 25; (1, 3, 5, 1, 2) at 17: F = 16, F_2 = 30; (1, 3, 1, 6, 3, 6) at 19: F = 20, F_2 = 39, two
  adjacent gaps one short of twice the record.
- q = 23, one rational tooth distance in every row: closest margins -1 (1/3, lap 27, word 5, 23, 4, 23, 5), -1
  (2/3, lap 24, word 10, 10, 14, 10, 10), -2 (1/2), -4 (2), -5 (4/3 and 1/4), -6 (3/4 and 1/9), -8 (3 and 4),
  -9 (1, 1/6, 9), -10 (8), -12 (3/2), -15 (6). Holes 5, 8, 6, 11, 9, 9, 5, 13, 6, 12, 11, 14, 8, 7, 4, 3 in the order
  of section 6.

Scorecard.
- Gates: hold.
- "BRICK* holds at every machine": holds (4,554). "Largest hole at most 12 at q = 17": FALSE AS STATED (14).
- "S2* holds at every machine at q <= 17": FALSE AS STATED at q = 17 (6 machines).
- "EL* is FALSE AS STATED, between 1 and 60 of the 1,620 machines at q = 13 and 17": holds (56). "Every exception
  in a slice of three or more hits": FALSE AS STATED (5 at q = 17 are in slice 2). Not predicted: the 3
  exceptions at q = 11.

Realisation 1b, the cofactor words of the six stored records (`session50.py Q`; the offsets of the hits equal the
offsets of run B, session 48). Tooth positions of the top row in order, with the tooth and the old rows on each pad:

| record | tooth positions | hits | pads |
|---|---|---|---|
| 43 | 19- pad (17); 33+ pad (5); 62- hit; 76+ hit | 2 | 2 |
| 47 | 21- pad (5); 37+ pad (7, 11); 68- pad (5, 19); 84+ hit; 115- hit | 2 | 3 |
| 53 | 21- hit; 39+ hit; 74- hit; 92+ pad (17); 127- pad (13) | 3 | 2 |
| 59 | 12- pad (29); 32+ hit; 71- pad (5, 11); 91+ pad (5, 7, 17); 130- pad (11); 150+ hit | 2 | 4 |
| 61 | 14+ hit; 55- pad (5, 29); 75+ pad (5, 11, 43); 116- hit; 136+ pad (7); 177- pad (19, 23) | 2 | 4 |
| 67 | 7- pad (5, 11, 17); 29+ pad (11); 74- pad (7, 37, 43); 96+ hit; 141- hit; 163+ pad (7); 208- hit | 3 | 4 |

- 19 pads; the smallest row on a pad is 5 on 8 of them, 7 on 4, 11 on 2, and 13, 17, 17, 19, 29 on the others.
  Ten pads hold a single old row (2, 1, 2, 2, 1, 2 by record).
- The hard case of the brick in these words (the pair 102, 63 of the machine 5..59): the hit is 116-; its class
  holds 55- (pad: 5, 29), the hit, 177- (pad: 19, 23); the other class holds 75+ (5, 11, 43) and 136+ (7).

The word at lap 27 of the machine 5..29 (`session50.py W 29 27`): slice 3 reaches 70 = F + 27 with 12, 23, 4, 31
(two stretches): the flanks 12 + 31 equal F. Slice 4: 65, word 10, 23, 4, 23, 5. The inner word 23, 4, 23 is the
one of the machine 5..23 at the same lap (5, 23, 4, 23, 5).

What the test gives.
- The dilation by the lap shows, along each class, a two-class machine of the same rows with other tooth
  distances, and on those machines the bound F + n is exceeded from q = 11 on. The bound does not pass from a
  machine to the machines its laps show: EL' is a statement about the machine whose teeth stand a third of the
  period apart in every row. Third hypothesis, measured necessary: H3, the tooth distance of the old rows (first
  exception one row away from the twin machine).
- Inside the family the twin machine is an ordinary member on this range: a third to a half of the machines come
  closer to the bound, and 2 to 4 in a hundred pass it.
- The brick is the part that survives the family: no machine of the 4,554 has F_2 - F above the least admissible
  lap, and the largest hole follows the lap at a distance of 4 or 5.

## 9. Where line S stands

- EL'(q): PROVED at q = 5, 7, 11, 13; MEASURED at q = 17, 19, 23, 29 on every admissible lap; OPEN for every q.
  Three hypotheses, each measured necessary: H1, the lap above every row (sufficient; the step holds from lap 4, 8,
  9, 16, 12, 16, 18, 24 on at q = 5..29); H2, the lap shares no row; H3, the old rows' teeth a third of the
  period apart (EL* FALSE AS STATED: rows 5, 7, 11 with tooth distances (2, 2, 5), lap 12, 22 against 20).
- The brick, S1(q): two adjacent gaps of the machine 5..q, both longer than a lap n > q that shares no prime
  factor with a row, sum to at most F(q) + n; equivalently F_2(q) - F(q) <= n_min(q). PROVED at q = 5..29 (exact
  values). MEASURED at q = 31..53 from the exact F_2 of the cards (10, 2, 12, 13, 16, 14 against 32, 41, 43, 47,
  48, 54) and at q = 59, 61 from the lift and the ladder (at most 19, 34 against 61, 64). OPEN for every q. The
  hard case on record: 54, 80 at the machine 5..47 (card), 102, 63 at 5..59.
- BRICK*(q), the brick on every two-class machine on the rows 5..q: MEASURED at q = 5..17 on all 1,658 machines,
  at q = 19 on 2,880 of 12,960, at q = 23 on 16; 0 exceptions; largest hole 2, 4, 7, 11, 14, 19 against 6, 8, 12,
  16, 18, 23. OPEN.
- S2(q), F_3 - F <= n_min: PROVED at q = 5..29, MEASURED at q = 31..43 (cards; closest 27 against 32 at 31). On
  the family it is FALSE AS STATED at q = 17 and 19.
- BUD_k, "the row on top adds at most its period to F_k": holds at depths 1 to 5 at every step to 29; FALSE AS
  STATED at depth 6 (5 -> 7: 18 against 17; 19 -> 23: 77 against 73).
- PROVED for every q this session: the size form of M (slice t holds at every lap n >= F_(t+1) - F); the class
  machine (along a class of a lap that shares no row, the machine 5..q is the two-class machine with tooth
  distances a_p / n, and every two-class machine on the rows is one of these); the columns at the mirror centre
  ((P + t)/2 is open iff (3t - 1)/2 and (3t + 1)/2 have no prime factor in 5..q).

The exact step where the strongest idea stops. An argument that reaches the comb through a class of the lap, or
through the cofactor axis of the next row, works on the machine T_n, whose tooth distances are a_p / n. The bound
F + n is false on T_n in general (119 machines of 4,554, from q = 11). So the step "the class machine satisfies
what the machine satisfies" is false for EL', and stands, on the range run, for the brick alone.

## 10. Next test

BRICK* past the range run: is the brick a statement about every two-class machine on the rows 5..q, or about the
tooth distance a third?
- Object: F and F_2 only (no comb). (a) every one of the 12,960 machines at q = 19. (b) at q = 23, the 11
  extensions by row 23 of each of the 50 machines of (a) with the largest holes (550 machines of 142,560).
- Statement. BRICK*(19): F_2 - F <= 23 at every machine. BRICK*(23): F_2 - F <= 24 at every machine run.
- Prediction. (a) holds, largest hole between 19 and 21. (b) is FALSE AS STATED: some extension has
  F_2 - F >= 25. Reason for the number: the largest hole is 2, 4, 7, 11, 14, 19 while the least record of the
  family is 2, 4, 6, 10, 14, 20, and the extreme machine at 19 has F_2 = 2 F - 1; at 23 the least admissible lap
  is one above the row.
- What refutes: every extension at most 24. BRICK* then stands MEASURED at 23 on those machines and is the
  statement to prove, with no tooth distance in it.
- Child if (b) fails: the tooth distance is a hypothesis of the brick as well; then F_2 - F on the 37 machines one
  row away from the twin machine at q = 23, to find which rows carry it.
