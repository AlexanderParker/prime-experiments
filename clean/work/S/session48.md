# Session 48: line S at LC, an unstick round and one test

Parent: node S of `TREE.md`, at LC(q) (session 47, `work/S/session47.md`). Foreground only. No machine above 29.

## 0. Corrections (owner)

1. JL part 3. "Cannot be extended at either end" depends on the starting tooth: with o_1 placed on tooth s, the
   lap is fixed, and the chain is maximal for s when o_0 and o_(t+1) are off both teeth in that lap. The same
   openings can extend under the other starting tooth. Row p' joins, for each starting tooth s, the chains that are
   maximal for s. Corrected in `session47.md` section 2.
2. Ladder convention. The ILP logs in the owner's repository: at 59 the lengths 161, 162 are uncoverable and the
   certified run is 160; at 61 the lengths 180, 181 are uncoverable, certified run 179; at 67 the lengths 214, 215
   are uncoverable, certified run 213; at 71 the length 229 is coverable and 230 timed out. So 179 and 213 are run
   values: J(61) = 179, J(67) = 213, F(61) = 180, F(67) = 214, and J(71) is in [229, 230] (owner). Corrected in
   `TREE.md` and `session47.md` section 1.
3. "No record chain holds a pad" and "every inner run is exactly 2m - 1 or q - 2m - 1 long" hold to q = 29 only
   (run B below: pads from 59). Range added in `session47.md`.

## 1. The owner's runs (MEASURED, owner; A and D are recorded and not rerun)

A. The padded chains (the test proposed at the end of session 47).
- 19 -> 23: 86 old gaps of length 23; 172 padded chains; the longest is 31 = 3 + 23 + 5 (o_0 = 72872); the record
  is 34.
- 23 -> 29: 6 old gaps of length 29; 12 padded chains; the longest is 40 = 3 + 29 + 8 (o_0 = 21,627,515); the record
  is 43.
- Longest chain by kills: 25, 31, 33, 34 (0..3 kills) at 19 -> 23 and 34, 39, 43 (0..2 kills) at 23 -> 29.
- At both steps no chain spans more than one period of q' from the first kill to the last.

B. The stored record certificates decomposed by the top row (kill = a column whose only striker is the top row).

| q | J | start | kills | old runs between kills | inner part | first to last kill | end runs |
|---|---|---|---|---|---|---|---|
| 43 | 102 | 2042071875419561 | 2 | 62, 13, 25 | short arc | 14 | 87 |
| 47 | 117 | 54902277074690098 | 2 | 84, 30, 1 | long arc | 31 | 85 |
| 53 | 144 | 1249461754311661376 | 3 | 21, 17, 34, 69 | short, long | 53 | 90 |
| 59 | 160 | 247344541058571239023 | 2 | 32, 117, 9 | pad of two periods | 118 | 41 |
| 61 | 179 | 13169725611018917022346 | 2 | 14, 101, 62 | long arc + one period | 102 | 76 |
| 67 | 213 | 57893748420785405877249 | 3 | 96, 44, 66, 4 | long arc, pad | 112 | 100 |

In all six every row is somewhere the only striker and row 5 strikes its maximum. From 59 the records hold pads
and span up to two periods between kills; the kills stay 2 or 3; a record is 3 or 4 consecutive old gaps with a
congruence on the inner ones; the end runs and the padded comb both carry length.

C. The step inequality F(M + p') <= F(M) + p' off the ladder. M = every nonempty subset of {5, 7, 11, 13, 17, 19},
p' any prime up to 23 not in M: 249 steps.
- New row above every row of M: 120 steps, 0 violations, closest F' - F - p' = -4.
- Violations: 23, all with new row 5 (15) or 7 (8), up to 7 kills in one chain. Worst: (7, 11, 17, 19) + 5,
  F 8 -> 21, and (7, 11, 13, 17, 19) + 5, F 12 -> 25.
- New row 11 or larger: 0 violations, at most 3 kills.
The inequality is not a property of two-tooth machines; it fails when a small row comes last.

D. Slack in E4d. The least t with S_t(q) < W(q') is 2, 2, 3, 3, 3, 4, 3 at q = 5..23, against
t* = 2, 4, 4, 6, 6, 8, 10.

## 2. Pre-registration: reproducing B and C (`session48.py`)

R-B. Statement: each of the six starts is a struck run of J columns of the machine 5..q between two openings; the
columns whose only striker is q, the old runs between them, the first-to-last kill distance and the end runs are
the owner's table. Prediction: 0 differences; row 5 strikes J - floor(3J/5) = 41, 47, 58, 64, 72, 86; no row is
nowhere the only striker. Refuted by any differing cell.
R-C. Statement: the 249 steps by direct sieve of M and M + p'. Prediction: 120 top steps with 0 violations and
closest -4; 23 violations, 15 with new row 5 and 8 with new row 7; worst F 8 -> 21 and F 12 -> 25; new row >= 11:
0 violations. The comb routine of test T (below) reproduces F(M + p') at all 249 steps (its gate). Refuted by any
different count.

## 3. Unstick round on LC

### The object

LC(q): in the machine with rows 5..q, every chain of consecutive openings o_0 < o_1 < ... < o_(t+1) whose inner
openings o_1..o_t lie on the two teeth +-m (mod q') of the next row q' = 6m -+ 1 has o_(t+1) - o_0 <= W(q'). It is
FW(q') (JL). A chain is: a free end run, a comb part (old gaps equal to the short arc 2m, the long arc q' - 2m, or
these plus whole periods of q' when a tooth position is struck by an old row: a pad), a free end run.
The same object without the teeth: a stretch of the old machine whose interior openings all lie in two residue
classes mod q' at distance 2m.

### Every attack on record, and the exact place it stops

| attack | what it gives | where it stops |
|---|---|---|
| FW(q) as induction hypothesis (session 47) | each end run <= J(q) | the two end runs together reach 2 J(q) > W(q'); nothing on the comb part |
| Budget inequality F(q') <= F(q) + q' (cards; kernel at 31 -> 37) | FW by adding the steps | certified step by step, "never a law"; run C: false when a small row comes last, so no argument that is blind to the order of the rows proves it |
| Inside the record chain: "one old gap carries all but q'" | would give the budget from one chain | FALSE AS STATED at 61 -> 67 (owner's B): old gaps 97, 45, 67, 5; the three smaller sum to 117 > 67. The budget holds there because F(61) = 180 is reached elsewhere in the period |
| "No two adjacent old gaps both longer than q'" | would give the one-kill case | FALSE AS STATED at 59 -> 61 (owner's B): adjacent old gaps 102 and 63 |
| Saturation (D02.b.6) | F(M + q) = F_2(M) while F(M) < 2u_q | the ladder leaves this regime at q = 13 (F(13) = 11 > 2m = 6) |
| Deletion ladder (D02.b.7) | F_(r+1)(M) <= F(M + r rows) | a lower bound on the new record |
| Attainment identity, Kleene generator (D02.b.8) | F(q') exactly as a maximum over chains | it is JL part 4: LC restated |
| Word caps from rows 5 and 7 (kernel `BareAlt`, `LiteralCap`) | at most 5 or 6 kills in a row without a pad | pads: from 53 -> 59 no cap (card uniform-order-bound e1); owner's B shows pads in the records from 59 |
| Word length (D02.b.11) | kills <= 2 floor((F' - 2)/q') + 1 | it counts teeth in a length; it bounds kills by the length, the wrong direction |
| Increment law F(q') <= F_2(q) + s_min (kernel) | six steps | FALSE AS STATED at 31 -> 37 |
| E4c, E4d (field proof draft) | F(q') <= S_t*(q): interior gaps of a struck window are >= (q' - 1)/3 | S_t*(q) < W(q') is a new statement on the old machine with no proof for every q; it forgets the congruence and keeps the size (owner's D: t = 2..4 already suffices to 23) |
| E4e thin band, E4f one non-tooth class | F(q') <= q'(F_T + 1) | F_T is the longest run of a transversal machine with the same rows: as long as J(q) itself |
| (U') | more than 2 ceil(q'/6) openings in every window gives E4 | a count of openings in a short stretch |
| Fixed separation with free rows (D02.b.20) | finite certificates, K <= 10 | finite |
| Gear-5 lock, sole striker, mirror (exchange and symmetry laws) | necessary shape of a record | they hold for the violators' records too (the record of (7, 11, 13, 17, 19) + 5 is the ladder's record at 19); they do not see which row came last |
| JL (session 47) | the exact shape of one row's join | LC is FW restated; no part proved for every q |
| Padded chains (owner's A) | measured below the record to 29 | owner's B: at 59 the record is a padded chain |

What the list shows. Every attack that reaches a bound is either blind to the order of the rows (and then run C
refutes its step form) or uses the top row only through its size (t*, the tooth count). The one exact property the
top row has and the violators lack has not been stated as a law: the hypothesis under which the step holds.

### Ideas

Each idea names the ladder's property that the violators of C lack, and is checked against them.

Idea 1. Slide the comb: find the exact hypothesis of the step.
The join of JL uses nothing of the new row but its comb: lap n = q' and tooth distance a = 2m. Define for any
machine M, any lap n >= 2 and any a: E_M(a, n) = the longest stretch of M between two of its openings whose
interior openings all lie on a comb {x, x + a} + nZ (x free). Then F(M + p') = E_M(2m, p'), and E is defined on the
gap sequence of M alone (interior gaps 0, +a, -a mod n, the nonzero ones alternating), for every integer n, prime
or not, coprime to the period or not. Run C compares laps 5, 7 with laps 11..23 at fixed arc ratio. Sliding n and
a separately over every value shows which of "n is prime", "a is a third of n", "n is above every old row" the step
needs.
- Property used: the lap of the new comb is longer than the period of every old row (n > max M), so every old row
  has both teeth in every lap. The violators have laps 5 and 7 under rows up to 19: an old row is absent from most
  laps.
- Check against the violators: the idea asserts nothing for n < max M; its test must show the step breaking there
  (the two worst violators are gates of the routine).
- Realisation 1a: the table E_q(a, n) - F(q) - n for the ladder machines q = 5..23, every lap n = 2..29 and every
  a; the set of combs where the step breaks; the least lap from which it holds.
- Realisation 1b: the three-class form. max over a of E_q(a, n) is the longest stretch whose interior openings lie
  in at most two residue classes mod n. Statement TC(q, n): every stretch of the machine 5..q longer than the bound
  has interior openings in three classes mod n. It is teeth-free and residue-only; LC is its case n = q' with the
  two classes at distance 2m.
- Statement aimed at, for every q: EL(q): for every lap n > q and every a, E_q(a, n) <= F(q) + n. EL on the ladder
  gives the budget at every step and FW from 31 on by adding the steps (the cards' reduction).

Idea 2. The quotient axis: the kills of the top row are the open members one level down.
Real columns (every phase vector of the period occurs at real columns). With q' = 6m + e (e = +-1), the tooth s
(s = +-1) of lap j is the column c = q'j + sm, and 6c + es = q'(6j + s). So the tooth positions of row q', in order,
are the multiples q'k with k running through the numbers prime to 6 in order (k = 6j - 1, 6j + 1, 6j + 5, ...):
short arc = k to k + 2, long arc = k to k + 4. A tooth position is a kill exactly when no old row divides k and no
old row divides the other member q'k - 2es; it is a pad when one does. The kill word of a chain is the open / struck
word of a two-class machine with the old rows on the axis of k (classes k = 0 and k = 2es/q' mod p), and LC reads:
the stretch of k under a chain is shorter than q' - 1. Prior art: Buchstab's identity, at the level of positions.
- Property used: the old machine holds every row below the new one, 5 and 7 among them, so of the members k in
  order row 5 strikes two in five; the cards' caps (5 kills bare, 6 literal) are rows 5 and 7 of this machine. The
  violator (7, 11, 17, 19) + 5 has no row 5 on the axis of k and reaches 7 kills in a row.
- Check against the violators: the argument bounds kills in a row by the rows the old machine holds on the axis of
  k; for new row 5 it has no row 5 and gives no bound. It does not bound the step there.
- Realisation 2a: for the chains of 19 -> 23 and 23 -> 29, the word on the axis of k with the old row that strikes
  each pad; the longest stretch of k under any chain against q' - 1.
- Realisation 2b: descent. Two kills at a short arc are an open column j of the k-machine. Where q' = +-1 mod p the
  twist 2es/q' is +-2 and row p acts on k as it acts on members; state the chain as a statement about the machine
  on k and compare its record with the machine's own.
- Where it stops today: pads. It describes kills and pads; the cover off the comb is not on the axis of k.

Idea 3. Ends against the comb: the flanks of a gap of prescribed length.
A chain is two free end runs and a comb part whose first and last gaps are prescribed. For a = an arc, let T_q(a)
be the largest sum of the two gaps that flank an old gap of exactly a. Two-kill chains are a + T_q(a). In the
owner's B the end runs sum to 87, 85, 90, 41, 76, 100 against J of the row below 90, 102, 117, 144, 160, 179; at
13 -> 17 the ends are 5 + 7 = 12 against F(13) = 11, so "ends <= F" is FALSE AS STATED there.
- Property used: the arcs of the top row are at least the arcs of every old row (2m >= 2n_p), so the prescribed
  gap is long; the violators' prescribed gaps are 2 and 3, which occur everywhere with free flanks.
- Check against the violators: a flank law for a = 2, 3 gives no bound (flanks up to 2F); the step breaks there
  through many kills, not through the flanks.
- Realisation 3a: T_q(a) for every a at q <= 23 (the slice n -> infinity of the table of idea 1).
- Realisation 3b: the one-class chains (pads only): the longest stretch with every interior opening in one class
  mod n; it is E0 of the routine, common to every a.

### The strongest

Idea 1. It is the only one whose test can return the hypothesis of a law for every machine; ideas 2 and 3 are
slices of its table (the kill word; the limit of long laps). First test: T below.

## 4. Pre-registration: test T, slide the comb

Object. For the ladder machines M_q, q = 5, 7, 11, 13, 17, 19, 23 (full periods), every lap n = 2..29 and every
tooth distance a = 1..floor(n/2) (comb(a, n) = comb(n - a, n)): E_q(a, n) by the routine `comb` on the gap sequence
(one-class chains E0; maximal alternating runs of the nonzero gap classes; all a at once).
Gates. E_q(2m, q') = F(q') = 5, 7, 11, 18, 25, 34, 43 at the seven ladder steps. E = F(M + p') at the 249 steps of C.
The owner's worst violators: (7, 11, 17, 19) with comb (2, 5) gives 21; (7, 11, 13, 17, 19) with comb (2, 5) gives 25.
Statement EL(q), q <= 23: for every lap n with q < n <= 29 and every a, E_q(a, n) <= F(q) + n.
Predictions.
- P1. EL: 0 violations among the combs with q < n <= 29 (every a, prime and composite n). Closest margin
  E - F - n = -3 at (q, n) = (5, 6) (by hand: gaps 2, 1, 2 give E = 5).
- P2. For every q >= 7 the step breaks at some lap n <= q; n = 2 is unbounded (both classes are teeth); the largest
  lap with a break is below q.
- P3. Window form: E_q(a, n) <= floor((n^2 - n)/6) for every q < n <= 29 with n >= 11; breaks, if any, at laps
  n <= 10.
Refuted by: a comb with n > q and E > F + n (P1); a q >= 7 with no break at any n <= q (P2); a break of the window
form at n >= 11 (P3).
Child if P1 is refuted: the breaking combs listed by a/n, and the hypothesis restated on the arc (a against n/3,
or against the old arcs). Child if P1 holds: the mechanism, why a lap longer than every old period caps the gain at
one lap; first on the one-class chains E0.

## 5. Results: B and C reproduced (`session48.py`)

R-B. The six starts, by big-integer arithmetic over the rows 5..q: each is a struck run of J columns between two
openings (the owner's start is the first struck column).

| q | m, arcs | J | kills of q (offsets) | old runs | inner part | first to last kill | end runs | row 5 strikes (max) | rows nowhere the only striker | one-striker columns |
|---|---|---|---|---|---|---|---|---|---|---|
| 43 | 7, 14 / 29 | 102 | 2 (62, 76) | 62, 13, 25 | 14 = short arc | 14 | 87 | 41 (41) | 0 | 58 |
| 47 | 8, 16 / 31 | 117 | 2 (84, 115) | 84, 30, 1 | 31 = long arc | 31 | 85 | 47 (47) | 0 | 70 |
| 53 | 9, 18 / 35 | 144 | 3 (21, 39, 74) | 21, 17, 34, 69 | 18 = short arc; 35 = long arc | 53 | 90 | 58 (58) | 0 | 82 |
| 59 | 10, 20 / 39 | 160 | 2 (32, 150) | 32, 117, 9 | 118 = 2 x 59, a pad of two periods | 118 | 41 | 64 (64) | 0 | 89 |
| 61 | 10, 20 / 41 | 179 | 2 (14, 116) | 14, 101, 62 | 102 = 61 + long arc | 102 | 76 | 72 (72) | 0 | 94 |
| 67 | 11, 22 / 45 | 213 | 3 (96, 141, 208) | 96, 44, 66, 4 | 45 = long arc; 67 = one period, a pad | 112 | 100 | 86 (86) | 0 | 113 |

0 differences from the owner's table. Scorecard: holds.

R-C. The 249 steps, by direct sieve of M and of M + p', and by the comb routine on the gaps of M.
- Comb routine against the direct sieve: 0 differences at 249 steps.
- New row above every row of M: 120 steps, 0 violations, closest F' - F - p' = -4, at most 3 kills in any chain.
- Violations: 23; new row 5: 15 of its 31 steps (up to 7 kills in a record chain); new row 7: 8 of 31 (up to 6
  kills). Worst: (7, 11, 17, 19) + 5, F 8 -> 21, and (7, 11, 13, 17, 19) + 5, F 12 -> 25, 6 kills in the record
  chain of each; then (7, 11, 17) + 5 and (7, 11, 19) + 5, F 6 -> 16.
- New row 11 or larger: 187 steps, 0 violations, at most 3 kills in any chain.
0 differences from the owner's run. Scorecard: holds.

## 6. Results: test T, slide the comb

Gates. E_q(2m, q') = 5, 7, 11, 18, 25, 34, 43 at the seven ladder steps; the two worst violators give 21 and 25; the
249 steps of C: all reproduced. The one-class value E0 at laps 23 and 29 is 31 and 40: the owner's longest padded
chains of run A.

EL on the laps above q. 1086 combs (q = 5..23, q < n <= 29, every a): E_q(a, n) > F(q) + n at 0 of them.

| q | F(q) | F_2(q) | max over a and n in (q, 29] of E | at | closest E - F - n | laps n <= q where no a breaks the step | largest lap with a break |
|---|---|---|---|---|---|---|---|
| 5 | 2 | 4 | 5 | every n, a = 1, 2 | -3 (n = 6) | 4, 5 | 3 |
| 7 | 5 | 7 | 11 | every n, a = 1 | -2 (n = 8) | 7 | 6 |
| 11 | 7 | 11 | 16 | every n, a = 6 | -3 (n = 12) | 9, 10 | 11 |
| 13 | 11 | 16 | 25 | n = 16, a = 5 | -2 (n = 14, 16) | 13 | 12 |
| 17 | 18 | 25 | 31 | n = 18, 25 | -5 (n = 18) | 12, 14, 15, 16, 17 | 13 |
| 19 | 25 | 31 | 39 | n = 23, a = 2 | -9 (n = 20, 21, 23) | 11, 13..19 | 12 |
| 23 | 34 | 39 | 60 | n = 27, a = 4 | -1 (n = 27) | 18, 19, 21, 22 | 23 |

- Below q the step breaks at most laps: at n = 2 the chain is unbounded (both classes are teeth); at n = 3 the
  excess E - F - n is 4, 7, 11, 28, 39, 59, 71 at q = 5..23. The breaks thin out toward q and stop above it.
- At the lap n = q itself the step breaks at q = 11 (a = 5: gaps 2, 5, 6, 5, 2, E = 20 against 18) and q = 23
  (a = 4: gaps 5, 23, 4, 23, 5, E = 60 against 57), and holds at q = 5, 7, 13, 17, 19.
- The tightest comb above q: q = 23, lap 27, a = 4, E = 60 against F + n = 61. It reads the same old word
  5, 23, 4, 23, 5 of the machine 5..23 (o_0 = 2,082,575 and its mirror): at lap 27 the two gaps of 23 are long arcs
  (27 - 4), at lap 23 they are pads of one period.
- The tooth distance of the prime row is not the worst at its own lap. Lap 23 on the machine 19, E by
  a = 1..11: 31, 39, 34, 31, 36, 31, 35, 34, 31, 35, 34 (the row is a = 8: 34; a = 2 gives 39 through the gaps
  12, 2, 21, 2, 2). Lap 29 on the machine 23, a = 1..14: 40, 45, 43, 50, 42, 40, 42, 42, 40, 43, 40, 40, 40, 40 (the
  row is a = 10: 43; a = 4 gives 50 through the gaps 23, 4, 23).
- Window form: E_q(a, n) > floor((n^2 - n)/6) at 2 of the 1086 combs, both at (q, n) = (7, 8): a = 1 (11 against 9)
  and a = 2 (10 against 9). None from n = 9 on.

Scorecard.
- P1 (EL, 0 violations above q): holds, 1086 combs. "Closest margin -3 at (5, 6)" is FALSE AS STATED: the closest is
  -1 at (q, n, a) = (23, 27, 4).
- P2: the step breaks at some lap n <= q for every q: holds. "The largest lap with a break is below q" is FALSE AS
  STATED at q = 11 and q = 23 (breaks at the lap n = q).
- P3 (window form from n = 11): holds; the two breaks are at lap 8.

## 7. What the test gives for every q

The hypothesis of the step, measured: the lap is above every old row. With it the step holds at every tooth
distance and at composite laps (0 of 1086); without it the step breaks at the lap q itself (q = 11, 23) and at most
laps below. Primality of the new row and the third-of-the-lap tooth distance are not used: at its own lap the
row's tooth distance is beaten by smaller ones. (Corrected, session 49: of the lap, what is used is that it is
above every old row and shares no prime factor with one; lap 30 at the machine 5..29 is the exception.)

EL(q): for every lap n > q and every a, E_q(a, n) <= F(q) + n. (Corrected, owner, session 49: FALSE AS STATED at
q = 29, lap 30, a = 7, 77 against 73. EL'(q) of session49.md stands: laps that share no prime factor with a row.)
- The range where EL says something is q < n <= 2 F(q). For n > 2 F(q) it is forced by the sizes of the old gaps
  (PROVED): an interior gap of a chain is an old gap, at most F(q) < n/2, so it is in neither the class 0 nor the
  class -a, and it is in the class a only if it equals a; two gaps of the class a cannot follow each other; so a
  chain has at most two kills and E <= 2 F(q) + a <= F(q) + n.
- EL(5), EL(7), EL(11), EL(13): PROVED (the laps up to 2 F(q) = 4, 10, 14, 22 are all inside the table).
- EL(17), EL(19), EL(23): MEASURED for n <= 29, 0 exceptions; the laps 30..36, 30..50 and 30..68 are not run.
- EL(q) for every q: OPEN. It contains the budget inequality at every ladder step (n = q', a = 2m), which gives FW
  by adding the steps (the cards' reduction); it is a statement about one machine and every comb with a long lap.
- Three-class form of the same statement: for n > q, every stretch of the machine 5..q longer than F(q) + n has
  interior openings in three residue classes mod n.

Where the violators stand: their laps (5, 7) are below their old rows, the region where the table shows breaks at
almost every lap; (7, 11, 17, 19) with comb (2, 5) and (7, 11, 13, 17, 19) with comb (2, 5) are gates of the routine.
EL does not bound their step.

What the tight chain shows: the old word 5, 23, 4, 23, 5 is two gaps of exactly q = 23 around a short gap. A lap
n > q reads a gap of q as a long arc only when n - q is the tooth distance. The gaps of exactly q in the machine
5..q are the object that sits on the edge of EL.

## Where line S stands

FW(q): MEASURED for q = 5..29 on full periods, to q = 67 on the cards (J(61) = 179, J(67) = 213). OPEN at LC(q) for
every q. The step law in comb form, EL(q): PROVED for q <= 13, MEASURED for q = 17, 19, 23 on the laps to 29 (1086
combs, 0 exceptions, tightest 60 against 61), OPEN for every q.

## Next

Next test: finish EL at q = 17, 19, 23 on the laps 30..2 F(q) (36, 50, 68; combs on machines up to 23, no row above
29), and list for each q the old words that come within 3 of the bound, with the gaps equal to q in them.
Prediction to register then: 0 violations; the tightest words hold a gap equal to q.

## Corrections (session 49)

- EL(q) as stated above is FALSE AS STATED at q = 29: lap 30, a = 7, E = 77 against F + n = 73 (owner's run F,
  checked in session49.md). The statement that stands is EL'(q): laps n > q that share no prime factor with a row
  5..q. Where this document says the lap may be composite, read: any lap that shares no prime factor with an old
  row.
- The next test above was run by the owner (run E, session49.md): EL on every lap q < n <= 2 F(q) at q = 17, 19,
  23, 0 exceptions. The prediction "the tightest words hold a gap equal to q" is true at q = 23 and FALSE AS
  STATED at q <= 13 (2, 1, 2 at q = 5; 5, 1, 5 at q = 7; 5, 6, 5 at q = 11; 7, 5, 11 at q = 13).
